#!/usr/bin/env python3
"""
Extract a compact 15.73 MB `sgl.19 W_out` (rank=512) FLR1 file from the full 1.71 GB
`flux_klein_4b_compiled_lr.bin` by setting `rank=0` for the 20 unused `W_in` blocks.
Prevents unnecessary 1.7 GB unified-memory allocation on 16 GB Apple Silicon Macs.
"""
import argparse
import os
import struct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./flux_klein_4b_compiled_lr.bin")
    ap.add_argument("--out", default="./flux_klein_4b_sgl19_only.bin")
    args = ap.parse_args()

    with open(args.src, "rb") as f:
        magic = f.read(4)
        ns, r19 = struct.unpack("<II", f.read(8))
        assert magic == b"FLR1" and ns == 20 and r19 > 0, f"Unexpected header {(magic, ns, r19)}"
        tail_bytes = (r19 * 12288 + 3072 * r19) * 2
        f.seek(-tail_bytes, os.SEEK_END)
        tail = f.read(tail_bytes)

    with open(args.out, "wb") as out:
        out.write(b"FLR1")
        out.write(struct.pack("<II", ns, r19))
        for _ in range(ns):
            out.write(struct.pack("<I", 0))
        out.write(tail)

    print(f"Wrote {args.out}: {os.path.getsize(args.out)/1e6:.2f} MB (from {os.path.getsize(args.src)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
