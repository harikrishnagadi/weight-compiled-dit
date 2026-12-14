#!/usr/bin/env python3
"""
Fast Streaming Group-64 Symmetric INT8 Exporter for FLUX.2-klein-4B DiT.
Writes ./flux_klein_4b_dit.sq8 (or $IRIS_SQ8_OUT) (~3.79 GB, >45 dB vs BF16, zero SVD needed!).

Binary format ("SQ8\x01", mirrors SQ4\x01):
  Header: magic[4] = "SQ8\x01", num_layers: uint32
  Per layer:
    name_len:   uint32
    name:       utf8[name_len]
    out_f:      uint32
    in_f:       uint32
    rank:       uint32 (0)
    group_size: uint32 (64)
    has_bias:   uint32 (0)
    qweight:    int8[out_f * in_f]
    scales:     fp16[out_f * (in_f // group_size)]
    inv_smooth: fp16[in_f] (all 1.0, kept for format parity)
"""
import json, os, struct, time
import numpy as np

SRC = os.environ.get("FLUX2_SAFETENSORS", "./flux-klein-4b/transformer/diffusion_pytorch_model.safetensors")
OUT = os.environ.get("IRIS_SQ8_OUT", "./flux_klein_4b_dit.sq8")
GROUP_SIZE = 64

SKIP_SUBSTR = ("embedder", "modulation", "norm_out", "proj_out", "time_text_embed", "norm_q", "norm_k", "norm_added")


def main():
    t0 = time.time()
    with open(SRC, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len

        eligible = []
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            shape = info["shape"]
            if len(shape) != 2:
                continue
            out_f, in_f = shape
            if out_f * in_f < 1_000_000 or (in_f % GROUP_SIZE) != 0:
                continue
            if any(s in k for s in SKIP_SUBSTR):
                continue
            eligible.append((k, info))
        eligible.sort(key=lambda x: x[0])
        print(f"Exporting {len(eligible)} INT8-G{GROUP_SIZE} layers -> {OUT}", flush=True)

        rel_errs = []
        with open(OUT, "wb") as out:
            out.write(b"SQ8\x01")
            out.write(struct.pack("<I", len(eligible)))

            for idx, (name, info) in enumerate(eligible):
                out_f, in_f = info["shape"]
                off0, off1 = info["data_offsets"]
                f.seek(data_base + off0)
                raw = f.read(off1 - off0)
                if info["dtype"] == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    W = (u16.astype(np.uint32) << 16).view(np.float32).reshape(out_f, in_f)
                else:
                    W = np.frombuffer(raw, dtype=np.float32).reshape(out_f, in_f).copy()

                ng = in_f // GROUP_SIZE
                Wg = W.reshape(out_f, ng, GROUP_SIZE)
                amax = np.max(np.abs(Wg), axis=2, keepdims=True)
                scales = np.maximum(amax / 127.0, 1e-8).astype(np.float16)
                scales_f32 = scales.astype(np.float32)
                q = np.clip(np.rint(Wg / scales_f32), -127, 127).astype(np.int8)

                # Measure exact relative reconstruction error
                W_rec = q.astype(np.float32) * scales_f32
                rel = float(np.linalg.norm(Wg - W_rec) / (np.linalg.norm(Wg) + 1e-30))
                rel_errs.append(rel)

                nb = name.encode("utf-8")
                out.write(struct.pack("<I", len(nb)))
                out.write(nb)
                out.write(struct.pack("<IIIII", out_f, in_f, 0, GROUP_SIZE, 0))
                out.write(np.ascontiguousarray(q).tobytes())
                out.write(np.ascontiguousarray(scales).tobytes())
                out.write(np.ones(in_f, dtype=np.float16).tobytes())

                if (idx + 1) % 25 == 0 or idx == len(eligible) - 1:
                    print(f"  [{idx+1:3d}/{len(eligible)}] {name:<58} rel_err={rel*100:.3f}%", flush=True)

    sz = os.path.getsize(OUT) / 1e9
    print(f"\nDone! {OUT} ({sz:.2f} GB) in {time.time()-t0:.1f}s | mean rel_err={np.mean(rel_errs)*100:.3f}% (max={np.max(rel_errs)*100:.3f}%)", flush=True)


if __name__ == "__main__":
    main()
