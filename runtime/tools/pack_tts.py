#!/usr/bin/env python3
"""Pack Sophia's Pocket TTS (ONNX weights, tokenizer, Vera voice KV) into one little-endian blob
for the Rust runtime. Order and layouts must match `src/tts.rs` (Weights::load).

Matrices are stored K x N ("x @ W", output contiguous). Conv1d weights [K][Cin][Cout],
ConvTranspose1d weights [K][Cin][Cout], depthwise upsample [128][32]."""
import json, struct, sys
import numpy as np, onnx
from onnx import numpy_helper

src, out = sys.argv[1], sys.argv[2]
ld = lambda n: {i.name: numpy_helper.to_array(i).astype(np.float32) for i in onnx.load(f"{src}/{n}.onnx").graph.initializer}
T, F, M = ld("text_embed"), ld("flow_lm_step"), ld("mimi_decoder")
tok = json.load(open(f"{src}/tokenizer.json"))
kvm = json.load(open(f"{src}/vera_kv.json"))
kv = np.frombuffer(open(f"{src}/vera_kv.bin", "rb").read(), np.float16).astype(np.float32).reshape(kvm["shape"])

buf = bytearray()
count = 0
def put(a, shape=None):
    global count
    a = np.ascontiguousarray(a, dtype=np.float32)
    if shape is not None: assert a.shape == tuple(shape), (a.shape, shape)
    buf.extend(a.tobytes()); count += a.size
mats = lambda W: sorted([k for k in W if k.startswith("onnx::MatMul_")], key=lambda s: int(s.split("_")[-1]))
lin_t = lambda w: w.T                                    # torch Linear (out,in) -> (in,out)
conv_t = lambda w: w.transpose(2, 1, 0)                  # Conv1d (Cout,Cin,K) -> (K,Cin,Cout)
convtr_t = lambda w: w.transpose(2, 0, 1)                # ConvT  (Cin,Cout,K) -> (K,Cin,Cout)

# ---- text embedding
put(T["embed.weight"], (4001, 32)); put(T["onnx::MatMul_6"], (32, 112))

# ---- flow LM transformer
fm = mats(F)
for l in range(8):
    p = f"layers.{l}."
    for n in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"]: put(F[p + n], (112,))
    put(F[fm[4 * l]], (112, 320)); put(F[fm[4 * l + 1]], (192, 112)); put(F[fm[4 * l + 2]], (112, 96)); put(F[fm[4 * l + 3]], (96, 112))
put(F["out_norm.weight"], (112,)); put(F["out_norm.bias"], (112,))
put(F[fm[32]], (112, 64)); put(F[fm[33]], (32, 112))
put(F["out_eos.weight"][0], (64,)); put(F["out_eos.bias"], (1,))
fn = "flow_net."
put(lin_t(F[fn + "cond_embed.weight"]), (64, 64)); put(F[fn + "cond_embed.bias"], (64,))
put(lin_t(F[fn + "input_proj.weight"]), (32, 64)); put(F[fn + "input_proj.bias"], (64,))
for i in range(4):
    p = f"{fn}res_blocks.{i}."
    put(F[p + "in_ln.weight"], (64,)); put(F[p + "in_ln.bias"], (64,))
    put(lin_t(F[p + "mlp.0.weight"]), (64, 64)); put(F[p + "mlp.0.bias"], (64,))
    put(lin_t(F[p + "mlp.2.weight"]), (64, 64)); put(F[p + "mlp.2.bias"], (64,))
    put(lin_t(F[p + "adaLN_modulation.1.weight"]), (64, 192)); put(F[p + "adaLN_modulation.1.bias"], (192,))
put(lin_t(F[fn + "final_layer.adaLN_modulation.1.weight"]), (64, 128)); put(F[fn + "final_layer.adaLN_modulation.1.bias"], (128,))
put(lin_t(F[fn + "final_layer.linear.weight"]), (64, 32)); put(F[fn + "final_layer.linear.bias"], (32,))

# ---- Mimi decoder
put(M["emb_std"], (32,)); put(M["emb_mean"], (32,))
put(M["mimi.quantizer.output_proj.weight"][:, :, 0].T, (32, 128))
put(M["mimi.upsample.convtr.convtr.weight"][:, 0, :], (128, 32))
mm = mats(M)
for l in range(4):
    p = f"mimi.decoder_transformer.transformer.layers.{l}."
    for n in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "layer_scale_1.scale", "layer_scale_2.scale"]: put(M[p + n], (128,))
    put(M[mm[4 * l]], (128, 384)); put(M[mm[4 * l + 1]], (128, 128)); put(M[mm[4 * l + 2]], (128, 384)); put(M[mm[4 * l + 3]], (384, 128))
d = "mimi.decoder.model."
def conv(n, cin, cout, k):
    put(conv_t(M[f"{d}{n}.conv.weight"]), (k, cin, cout)); put(M.get(f"{d}{n}.conv.bias", np.zeros(cout, np.float32)), (cout,))
def convtr(n, cin, cout, k):
    put(convtr_t(M[f"{d}{n}.convtr.weight"]), (k, cin, cout)); put(M[f"{d}{n}.convtr.bias"], (cout,))
conv("0", 128, 192, 3)
for ct, rb, cin, k in [("2", "3", 192, 12), ("5", "6", 96, 10), ("8", "9", 48, 8)]:
    c = cin // 2
    convtr(ct, cin, c, k); conv(f"{rb}.block.1", c, c // 2, 3); conv(f"{rb}.block.3", c // 2, c, 1)
conv("11", 24, 1, 3)

# ---- voice prompt KV cache, bos embed, sampling meta
L = kv.shape[3]
put(kv[:, :, 0, :, 0, :], (8, 2, L, 64))
put(np.array(tok["bos_embed"], np.float32), (112,))
put(np.array([tok["temp"], tok["eos_threshold"]], np.float32), (2,))
n_floats = count

# ---- tokenizer: u32 n, then per piece: f32 score, u16 byte_len, utf8 bytes (pieces starting with '<' marked by len 0)
tb = bytearray(struct.pack("<II", len(tok["pieces"]), tok["unk_id"]))
for piece, score in tok["pieces"]:
    b = b"" if (not piece or piece.startswith("<")) else piece.encode("utf-8")
    tb += struct.pack("<fH", score, len(b)) + b
header = struct.pack("<4sIII", b"STTS", 1, n_floats, L)
open(out, "wb").write(header + bytes(buf) + bytes(tb))
print(f"wrote {out}: {n_floats:,} floats ({n_floats*4/1e6:.2f} MB), voice KV length {L}, tokenizer {len(tb):,} bytes")
