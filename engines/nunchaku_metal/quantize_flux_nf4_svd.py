#!/usr/bin/env python3
"""
Nunchaku-Metal Offline Compiler: Group-64 NormalFloat4 (NF4) + Rank-R FP16 SVD Exporter
for FLUX.2-klein-4B DiT (runs on Apple Silicon MPS in ~60-90s).

Decomposes every linear weight W (out_f x in_f) as:
    W ≈ L1 @ L2  +  dequant_NF4(R_q4, scales)
where:
  - L1 (out_f x R, fp16) and L2 (R x in_f, fp16) absorb weight outliers via top-R SVD
  - Residual R = W - L1 @ L2 is quantized per group of 64 to exact NormalFloat4 quantiles
  - Also logs exact relative reconstruction error vs. Plain INT4 and INT4+SVD(R)

Binary format ("NF4\x01", mirrors "SQ4\x01" so iris_sq4_compiled.c loads it directly):
  Header: magic[4] = "NF4\x01", num_layers: uint32
  Per layer:
    name_len, name, out_f, in_f, rank, group_size, has_bias
    qweight:    uint8[out_f * (in_f // 2)]   (low nibble = even col, high nibble = odd col)
    scales:     fp16[out_f * (in_f // group_size)]
    inv_smooth: fp16[in_f] (1.0)
    l1:         fp16[out_f * rank]
    l2:         fp16[rank * in_f]
"""
import argparse
import json
import os
import struct
import time
import numpy as np
import torch

SRC_DEFAULT = os.environ.get("FLUX2_SAFETENSORS", "./flux-klein-4b/transformer/diffusion_pytorch_model.safetensors")
OUT_DEFAULT = os.environ.get("FLUX2_NF4_OUT", "./flux_klein_4b_dit.nf4")
GROUP_SIZE = 64
SKIP_SUBSTR = ("embedder", "modulation", "norm_out", "proj_out", "time_text_embed", "norm_q", "norm_k", "norm_added")

# Exact NormalFloat4 quantiles in [-1, 1] (Dettmers et al., QLoRA / SVDQuant NF4)
NF4_LEVELS = np.array([
    -1.0000000, -0.6961928, -0.5250731, -0.3949175,
    -0.2844414, -0.1847734, -0.0910500,  0.0000000,
     0.0795803,  0.1609302,  0.2461123,  0.3379152,
     0.4407098,  0.5626170,  0.7229568,  1.0000000,
], dtype=np.float32)

# Decision boundaries = midpoints between consecutive NF4 levels (15 thresholds -> bucketize gives 0..15)
NF4_BOUNDS = 0.5 * (NF4_LEVELS[:-1] + NF4_LEVELS[1:])


def quantize_nf4_torch(R_t: torch.Tensor, group_size: int = 64):
    """Vectorized NF4 quantization on MPS/CPU. Returns packed uint8, fp16 scales, and reconstructed float32."""
    out_f, in_f = R_t.shape
    ng = in_f // group_size
    Rg = R_t.view(out_f, ng, group_size)
    amax = Rg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    scales_f16 = amax.to(torch.float16)
    scales_f32 = scales_f16.to(torch.float32)
    Rn = (Rg / scales_f32).clamp(-1.0, 1.0)

    bounds = torch.tensor(NF4_BOUNDS, device=R_t.device, dtype=torch.float32)
    levels = torch.tensor(NF4_LEVELS, device=R_t.device, dtype=torch.float32)
    idx = torch.bucketize(Rn, bounds).to(torch.uint8)  # [out_f, ng, gs] in 0..15

    # Reconstruct for exact error measurement
    R_rec = levels[idx.to(torch.int64)] * scales_f32

    # Pack two 4-bit nibbles per byte (low nibble = even col, high nibble = odd col)
    idx_flat = idx.view(out_f, in_f // 2, 2)
    packed = (idx_flat[:, :, 0] | (idx_flat[:, :, 1] << 4)).contiguous()
    return packed.cpu().numpy(), scales_f16.squeeze(-1).contiguous().cpu().numpy(), R_rec.view(out_f, in_f)


def int4_rel_err(R_t: torch.Tensor, group_size: int = 64) -> float:
    out_f, in_f = R_t.shape
    ng = in_f // group_size
    Rg = R_t.view(out_f, ng, group_size)
    amax = Rg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    s = (amax / 7.0).to(torch.float16).to(torch.float32)
    q = torch.round(Rg / s).clamp(-8, 7)
    R_rec = q * s
    return float(torch.linalg.norm(Rg - R_rec) / (torch.linalg.norm(Rg) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--svd-iters", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Nunchaku-Metal NF4+SVD Compiler | device={device} | rank={args.rank} | gs={GROUP_SIZE}", flush=True)
    t0 = time.time()

    with open(args.src, "rb") as f:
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
        print(f"Compiling {len(eligible)} layers -> {args.out}", flush=True)

        errs_plain_int4, errs_svd_int4, errs_svd_nf4 = [], [], []
        with open(args.out, "wb") as out:
            out.write(b"NF4\x01")
            out.write(struct.pack("<I", len(eligible)))

            for idx, (name, info) in enumerate(eligible):
                out_f, in_f = info["shape"]
                off0, off1 = info["data_offsets"]
                f.seek(data_base + off0)
                raw = f.read(off1 - off0)
                if info["dtype"] == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    W_np = (u16.astype(np.uint32) << 16).view(np.float32).reshape(out_f, in_f)
                else:
                    W_np = np.frombuffer(raw, dtype=np.float32).reshape(out_f, in_f).copy()

                W = torch.from_numpy(W_np).to(device)
                w_norm = float(torch.linalg.norm(W)) + 1e-12

                # Reference error: plain INT4 (no SVD)
                e_plain = int4_rel_err(W, GROUP_SIZE)
                errs_plain_int4.append(e_plain)

                # Randomized top-R SVD on MPS (fast & accurate)
                r = args.rank
                U, S, V = torch.svd_lowrank(W, q=min(r + 16, min(out_f, in_f)), niter=args.svd_iters)
                U_r = U[:, :r]
                S_r = S[:r]
                V_r = V[:, :r]  # [in_f, r]
                sqrt_S = torch.sqrt(S_r)
                L1_f16 = (U_r * sqrt_S.unsqueeze(0)).to(torch.float16)        # [out_f, r]
                L2_f16 = (sqrt_S.unsqueeze(1) * V_r.T).to(torch.float16)      # [r, in_f]

                # Exact residual after FP16 low-rank branch
                LR_rec = L1_f16.to(torch.float32) @ L2_f16.to(torch.float32)
                R = W - LR_rec

                # Compare INT4 vs NF4 on the exact same residual
                e_svd_i4 = int4_rel_err(R, GROUP_SIZE) * (float(torch.linalg.norm(R)) / w_norm)
                errs_svd_int4.append(e_svd_i4)

                packed, scales, R_rec_nf4 = quantize_nf4_torch(R, GROUP_SIZE)
                e_svd_nf4 = float(torch.linalg.norm(W - (LR_rec + R_rec_nf4)) / w_norm)
                errs_svd_nf4.append(e_svd_nf4)

                nb = name.encode("utf-8")
                out.write(struct.pack("<I", len(nb)))
                out.write(nb)
                out.write(struct.pack("<IIIII", out_f, in_f, r, GROUP_SIZE, 0))
                out.write(np.ascontiguousarray(packed).tobytes())
                out.write(np.ascontiguousarray(scales).tobytes())
                out.write(np.ones(in_f, dtype=np.float16).tobytes())
                out.write(np.ascontiguousarray(L1_f16.cpu().numpy()).tobytes())
                out.write(np.ascontiguousarray(L2_f16.cpu().numpy()).tobytes())

                if (idx + 1) % 20 == 0 or idx == len(eligible) - 1:
                    print(f"  [{idx+1:3d}/{len(eligible)}] {name:<54} plainINT4={e_plain*100:.2f}% | INT4+r{r}={e_svd_i4*100:.2f}% | NF4+r{r}={e_svd_nf4*100:.2f}%", flush=True)

    sz = os.path.getsize(args.out) / 1e9
    print(f"\nDone! {args.out} ({sz:.2f} GB) in {time.time()-t0:.1f}s")
    print(f"  Mean Rel Error: Plain INT4 = {np.mean(errs_plain_int4)*100:.3f}% | INT4+r{args.rank} = {np.mean(errs_svd_int4)*100:.3f}% | NF4+r{args.rank} = {np.mean(errs_svd_nf4)*100:.3f}%", flush=True)
    summary = {
        "out_path": args.out,
        "size_gb": round(sz, 3),
        "rank": args.rank,
        "group_size": GROUP_SIZE,
        "n_layers": len(eligible),
        "mean_rel_err_plain_int4": round(float(np.mean(errs_plain_int4)), 5),
        "mean_rel_err_svd_int4": round(float(np.mean(errs_svd_int4)), 5),
        "mean_rel_err_svd_nf4": round(float(np.mean(errs_svd_nf4)), 5),
        "error_reduction_vs_svd_int4_pct": round((1.0 - float(np.mean(errs_svd_nf4)) / float(np.mean(errs_svd_int4))) * 100.0, 2),
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nf4_quant_stats.json"), "w") as sf:
        json.dump(summary, sf, indent=2)


if __name__ == "__main__":
    main()
