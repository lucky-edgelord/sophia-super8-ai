#!/usr/bin/env python3
"""Append WebAssembly custom sections to a built module: llm.asm engines + Sophia's chat model.
Custom sections ride along in the file but are never copied into instance memory; the LLM
worker reads them with WebAssembly.Module.customSections(module, name).
usage: add_sections.py <module.wasm> name=path [name=path ...]"""
import sys

def leb(n):
    out = bytearray()
    while True:
        b = n & 0x7F; n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n: return bytes(out)

path = sys.argv[1]
data = bytearray(open(path, "rb").read())
assert data[:4] == b"\0asm"
for spec in sys.argv[2:]:
    name, src = spec.split("=", 1)
    payload = open(src, "rb").read()
    nm = name.encode()
    body = leb(len(nm)) + nm + payload
    data += b"\x00" + leb(len(body)) + body
    print(f"  + custom section {name}: {len(payload):,} bytes")
open(path, "wb").write(data)
