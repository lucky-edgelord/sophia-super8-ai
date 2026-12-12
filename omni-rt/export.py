# Export Mini-Omni2 (Qwen2-0.5B LM + adapters, Whisper-small encoder, CLIP ViT-B/32, SNAC-24k decoder)
# into compact files for the Rust/WASM engine.
#   q8 : int8 weights in blocks of 32 along K, one f16 scale per block  (name.q, name.s)
#   f16: plain half floats; f32: plain floats
# File: b"OMQ1" | u32 header_len | JSON header {name: [dtype, shape, offset, nbytes]} | data (16-byte aligned)
import json, struct, sys, numpy as np, torch

OUT = "/home/claude/omni/export"


class Writer:
    def __init__(self, path):
        self.path, self.items, self.blobs, self.off = path, {}, [], 0

    def _add(self, name, dtype, shape, arr):
        b = arr.tobytes()
        pad = (-self.off) % 16
        if pad: self.blobs.append(b"\0" * pad); self.off += pad
        self.items[name] = [dtype, list(shape), self.off, len(b)]
        self.blobs.append(b); self.off += len(b)

    def f32(self, name, t): a = np.ascontiguousarray(t, np.float32); self._add(name, "f32", a.shape, a)
    def f16(self, name, t): a = np.ascontiguousarray(t, np.float16); self._add(name, "f16", a.shape, a)

    def q8(self, name, w):
        w = np.ascontiguousarray(w, np.float32)
        n, k = w.shape
        assert k % 32 == 0, (name, w.shape)
        b = w.reshape(n, k // 32, 32)
        s = np.abs(b).max(-1) / 127.0
        s16 = s.astype(np.float16); s = s16.astype(np.float32)
        q = np.where(s[..., None] > 0, np.rint(b / np.maximum(s[..., None], 1e-30)), 0).clip(-127, 127).astype(np.int8)
        self._add(name + ".q", "i8", (n, k), q.reshape(n, k))
        self._add(name + ".s", "f16", (n, k // 32), s16)

    def save(self):
        h = json.dumps(self.items).encode()
        h += b" " * ((-(8 + len(h))) % 16)
        with open(self.path, "wb") as f:
            f.write(b"OMQ1" + struct.pack("<I", len(h)) + h)
            for b in self.blobs: f.write(b)
        print(self.path, round((8 + len(h) + self.off) / 1e6, 1), "MB,", len(self.items), "tensors")


def T(x): return x.detach().float().cpu().numpy()


def export_lm():
    sd = torch.load("/home/claude/omni/ckpt/lit_model.pth", map_location="cpu", mmap=True)
    w = Writer(f"{OUT}/lm.bin")
    w.q8("wte", T(sd["transformer.wte.weight"]))           # also the (tied) output head
    hs, groups, qpk = 64, 2, 7
    for i in range(24):
        p = f"transformer.h.{i}."
        a, ab = T(sd[p + "attn.attn.weight"]), T(sd[p + "attn.attn.bias"])
        # litgpt layout: per group [7 q heads, 1 k, 1 v] -> [14 q | 2 k | 2 v]
        a = a.reshape(groups, qpk + 2, hs, 896); ab = ab.reshape(groups, qpk + 2, hs)
        a = np.concatenate([a[:, :qpk].reshape(-1, 896), a[:, qpk].reshape(-1, 896), a[:, qpk + 1].reshape(-1, 896)])
        ab = np.concatenate([ab[:, :qpk].reshape(-1), ab[:, qpk].reshape(-1), ab[:, qpk + 1].reshape(-1)])
        w.f32(f"h{i}.norm1", T(sd[p + "norm_1.weight"]))
        w.q8(f"h{i}.qkv", a); w.f32(f"h{i}.qkv_b", ab)
        w.q8(f"h{i}.o", T(sd[p + "attn.proj.weight"]))
        w.f32(f"h{i}.norm2", T(sd[p + "norm_2.weight"]))
        w.q8(f"h{i}.fc1", T(sd[p + "mlp.fc_1.weight"])); w.q8(f"h{i}.fc2", T(sd[p + "mlp.fc_2.weight"]))
        w.q8(f"h{i}.down", T(sd[p + "mlp.proj.weight"]))
    w.f32("ln_f", T(sd["transformer.ln_f.weight"]))
    for ad in ("whisper_adapter", "vision_adapter"):
        for part in ("fc_1", "fc_2", "proj"):
            w.q8(f"{ad}.{part}", T(sd[f"{ad}.{part}.weight"]))
    w.save()


def export_whisper():
    import whisper, os
    m = torch.load("/home/claude/omni/ckpt/small.pt", map_location="cpu")["model_state_dict"]
    g = lambda k: T(m["encoder." + k])
    w = Writer(f"{OUT}/whisper.bin")
    w.f32("mel_filters", np.load(os.path.join(os.path.dirname(whisper.__file__), "assets/mel_filters.npz"))["mel_80"])
    w.f32("conv1", g("conv1.weight").transpose(0, 2, 1).reshape(768, 3 * 80)); w.f32("conv1_b", g("conv1.bias"))
    w.q8("conv2", g("conv2.weight").transpose(0, 2, 1).reshape(768, 3 * 768)); w.f32("conv2_b", g("conv2.bias"))
    w.f32("pos", g("positional_embedding"))
    for i in range(12):
        p = f"blocks.{i}."
        for ln in ("attn_ln", "mlp_ln"):
            w.f32(f"b{i}.{ln}.w", g(p + ln + ".weight")); w.f32(f"b{i}.{ln}.b", g(p + ln + ".bias"))
        qkv = np.concatenate([g(p + "attn.query.weight"), g(p + "attn.key.weight"), g(p + "attn.value.weight")])
        qkv_b = np.concatenate([g(p + "attn.query.bias"), np.zeros(768, np.float32), g(p + "attn.value.bias")])
        w.q8(f"b{i}.qkv", qkv); w.f32(f"b{i}.qkv_b", qkv_b)
        w.q8(f"b{i}.out", g(p + "attn.out.weight")); w.f32(f"b{i}.out_b", g(p + "attn.out.bias"))
        w.q8(f"b{i}.fc1", g(p + "mlp.0.weight")); w.f32(f"b{i}.fc1_b", g(p + "mlp.0.bias"))
        w.q8(f"b{i}.fc2", g(p + "mlp.2.weight")); w.f32(f"b{i}.fc2_b", g(p + "mlp.2.bias"))
    w.f32("ln_post.w", g("ln_post.weight")); w.f32("ln_post.b", g("ln_post.bias"))
    w.save()


def export_clip():
    c = torch.jit.load("/home/claude/omni/ckpt/ViT-B-32.pt", map_location="cpu").state_dict()
    g = lambda k: T(c["visual." + k])
    w = Writer(f"{OUT}/clip.bin")
    w.q8("conv1", g("conv1.weight").reshape(768, 3 * 32 * 32))
    w.f32("cls", g("class_embedding")); w.f32("pos", g("positional_embedding"))
    w.f32("ln_pre.w", g("ln_pre.weight")); w.f32("ln_pre.b", g("ln_pre.bias"))
    for i in range(12):
        p = f"transformer.resblocks.{i}."
        for ln in ("ln_1", "ln_2"):
            w.f32(f"b{i}.{ln}.w", g(p + ln + ".weight")); w.f32(f"b{i}.{ln}.b", g(p + ln + ".bias"))
        w.q8(f"b{i}.qkv", g(p + "attn.in_proj_weight")); w.f32(f"b{i}.qkv_b", g(p + "attn.in_proj_bias"))
        w.q8(f"b{i}.out", g(p + "attn.out_proj.weight")); w.f32(f"b{i}.out_b", g(p + "attn.out_proj.bias"))
        w.q8(f"b{i}.fc1", g(p + "mlp.c_fc.weight")); w.f32(f"b{i}.fc1_b", g(p + "mlp.c_fc.bias"))
        w.q8(f"b{i}.fc2", g(p + "mlp.c_proj.weight")); w.f32(f"b{i}.fc2_b", g(p + "mlp.c_proj.bias"))
    w.f32("ln_post.w", g("ln_post.weight")); w.f32("ln_post.b", g("ln_post.bias"))
    w.q8("proj", g("proj").T.copy())                                   # [512][768]
    w.save()


def export_snac():
    from snac import SNAC
    m = SNAC.from_pretrained("/home/claude/omni/snac24").eval()
    w = Writer(f"{OUT}/snac.bin")
    for i, q in enumerate(m.quantizer.quantizers):
        w.f16(f"vq{i}.codebook", T(q.codebook.weight))
        w.f16(f"vq{i}.out", T(q.out_proj.weight)[:, :, 0]); w.f32(f"vq{i}.out_b", T(q.out_proj.bias))
    # decoder layers, in order; effective (weight-normalised) weights
    n = 0
    def conv(c):
        nonlocal n
        w.f16(f"d{n}.w", T(c.weight)); w.f32(f"d{n}.b", T(c.bias) if c.bias is not None else np.zeros(c.weight.shape[0 if not isinstance(c, torch.nn.ConvTranspose1d) else 1], np.float32)); n += 1
    def snake(s):
        nonlocal n
        w.f32(f"d{n}.alpha", T(s.alpha).reshape(-1)); n += 1
    mods = list(m.decoder.model)
    conv(mods[0]); conv(mods[1])
    for blk in mods[2:6]:
        L = list(blk.block)
        snake(L[0]); conv(L[1])
        w.f16(f"d{n}.noise", T(L[2].linear.weight)[:, :, 0]); n += 1
        for ru in L[3:6]:
            r = list(ru.block); snake(r[0]); conv(r[1]); snake(r[2]); conv(r[3])
    snake(mods[6]); conv(mods[7])
    w.save()


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["lm", "whisper", "clip", "snac"]
    for k in which: globals()["export_" + k]()
