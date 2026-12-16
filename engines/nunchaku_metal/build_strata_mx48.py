#!/usr/bin/env python3
"""
Splice a Strata-style sensitivity-guided mixed-precision DiT container (`MX48`, 2.80 GB)
for FLUX.2-klein-4B from existing Group-64 INT8 (`.sq8`) and Nunchaku-Metal (`NF4+r32`)
weight files:
  - 66 sensitive anchor/detail layers (`transformer_blocks.0..4` + `single_transformer_blocks.16..18`) -> INT8 (`SQ8`)
  - 34 bulk single-stream layers (`single_transformer_blocks.0..15, 19`) -> NF4+r32 (`NF4`)

Header magic: "MX48" (layer meta[4] bit 2 = SQ8, bit 1 = NF4, bit 0 = has_bias).
"""
import argparse
import os
import struct


def parse_container(path):
    layers = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        n_layers = struct.unpack("<I", f.read(4))[0]
        is_sq8 = (magic == b"SQ8\x01")
        is_nf4 = (magic == b"NF4\x01")
        assert is_sq8 or is_nf4, f"Unexpected magic {magic!r} in {path}"
        for _ in range(n_layers):
            nlen = struct.unpack("<I", f.read(4))[0]
            name = f.read(nlen).decode("utf-8")
            out_f, in_f, rank, gs, has_bias = struct.unpack("<IIIII", f.read(20))
            b_qw = out_f * in_f if is_sq8 else out_f * (in_f // 2)
            b_sc = out_f * (in_f // gs) * 2
            b_sm = in_f * 2
            b_l1 = out_f * rank * 2
            b_l2 = rank * in_f * 2
            b_bi = out_f * 4 if (has_bias & 1) else 0
            payload = f.read(b_qw + b_sc + b_sm + b_l1 + b_l2 + b_bi)
            layers[name] = (out_f, in_f, rank, gs, has_bias & 1, is_sq8, is_nf4, payload)
    return layers


def is_sensitive_layer(name: str) -> bool:
    if name.startswith("transformer_blocks."):
        return True
    for idx in (16, 17, 18):
        if name.startswith(f"single_transformer_blocks.{idx}."):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sq8", default="./flux_klein_4b_dit.sq8")
    ap.add_argument("--nf4", default="./flux_klein_4b_dit.nf4")
    ap.add_argument("--out", default="./flux_klein_4b_dit.mx48")
    args = ap.parse_args()

    sq8_layers = parse_container(args.sq8)
    nf4_layers = parse_container(args.nf4)
    names = list(sq8_layers.keys())
    n_sq8 = n_nf4 = 0

    with open(args.out, "wb") as out:
        out.write(b"MX48")
        out.write(struct.pack("<I", len(names)))
        for name in names:
            use_sq8 = is_sensitive_layer(name)
            out_f, in_f, rank, gs, bias_bit, _, _, payload = sq8_layers[name] if use_sq8 else nf4_layers[name]
            flags = bias_bit | (4 if use_sq8 else 2)
            nb = name.encode("utf-8")
            out.write(struct.pack("<I", len(nb)))
            out.write(nb)
            out.write(struct.pack("<IIIII", out_f, in_f, rank, gs, flags))
            out.write(payload)
            if use_sq8:
                n_sq8 += 1
            else:
                n_nf4 += 1

    print(f"Wrote {args.out}: {os.path.getsize(args.out)/1e9:.2f} GB ({n_sq8} SQ8 sensitive + {n_nf4} NF4+r32 bulk)")


if __name__ == "__main__":
    main()
