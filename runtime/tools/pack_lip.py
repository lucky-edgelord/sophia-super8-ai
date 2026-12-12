#!/usr/bin/env python3
"""Pack SophiaTinyNet (lip sync, sophia_tiny.onnx) for the Rust runtime (src/lip.rs).

Every Conv node in graph order: u8 kind (0 dense, 1 depthwise, 2 pointwise), u8 kh, u8 kw, u8 stride,
u8 pad, u8 relu, u16 cin, u16 cout, then f32 weights and f32 bias.
Layouts: dense [kh][kw][cin][cout], depthwise [kh][kw][c], pointwise [cin][cout]."""
import struct, sys
import numpy as np, onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
W = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
consumers = {}
for n in m.graph.node:
    for i in n.input: consumers.setdefault(i, []).append(n)
out = bytearray(b"SLIP")
convs = [n for n in m.graph.node if n.op_type == "Conv"]
out += struct.pack("<I", len(convs))
for n in convs:
    a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
    w, b = W[n.input[1]], W[n.input[2]]
    cout, cin_g, kh, kw = w.shape
    g = a.get("group", 1)
    relu = any(c.op_type == "Relu" for c in consumers.get(n.output[0], []))
    if g > 1:
        assert g == cout and cin_g == 1
        kind, cin, data = 1, cout, w[:, 0].transpose(1, 2, 0)          # [kh][kw][c]
    elif kh == 1 and kw == 1:
        kind, cin, data = 2, cin_g, w[:, :, 0, 0].T                     # [cin][cout]
    else:
        kind, cin, data = 0, cin_g, w.transpose(2, 3, 1, 0)             # [kh][kw][cin][cout]
    s, p = a["strides"][0], a["pads"][0]
    assert a["strides"][0] == a["strides"][1] and len(set(a["pads"])) == 1
    out += struct.pack("<BBBBBBHH", kind, kh, kw, s, p, int(relu), cin, cout)
    out += np.ascontiguousarray(data, np.float32).tobytes() + b.tobytes()
open(sys.argv[2], "wb").write(bytes(out))
print(f"wrote {sys.argv[2]}: {len(convs)} convs, {len(out)/1e3:.0f} KB")
