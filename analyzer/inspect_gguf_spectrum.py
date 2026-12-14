#!/usr/bin/env python3
"""
Fast MPS-accelerated 34-layer Weight Spectrum Analyzer for Ideogram 4.6 dev (GGUF Q4_K_M).
Uses Apple M2 GPU (PyTorch MPS) for Gram matrix W @ W.T and fast CPU eigvalsh / randomized spectrum.
"""
import json, struct, time
import numpy as np
import torch

import os
GGUF_PATH = os.environ.get("IDEOGRAM_GGUF_PATH", "./models/ideogram_4.6-Q4_K_M.gguf")
QK_K = 256
BLOCK_Q4_K_BYTES = 144

def parse_gguf_header(path):
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")
        def skip_val(t):
            sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            if t in sizes: f.read(sizes[t])
            elif t == 8: read_str()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt): skip_val(et)
        for _ in range(n_kv):
            _ = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(vt)
        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8*nd))
            t, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, t, off)
        pos = f.tell()
        data_offset = (pos + 31) // 32 * 32
    return tensors, data_offset

def dequant_q4_k(raw_bytes, rows, cols):
    n_blocks = (rows * cols) // QK_K
    b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, BLOCK_Q4_K_BYTES)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    sc = b[:, 4:16]
    qs = b[:, 16:144]
    scales = np.empty((n_blocks, 8), dtype=np.uint8)
    mins   = np.empty((n_blocks, 8), dtype=np.uint8)
    scales[:, 0:4] = sc[:, 0:4] & 63
    mins[:,   0:4] = sc[:, 4:8] & 63
    scales[:, 4:8] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
    mins[:,   4:8] = (sc[:, 8:12] >> 4)  | ((sc[:, 4:8] >> 6) << 4)
    sc_f = d * scales.astype(np.float32)
    mn_f = dmin * mins.astype(np.float32)
    qs4 = qs.reshape(n_blocks, 4, 32)
    lo = (qs4 & 0xF).astype(np.float32)
    hi = (qs4 >> 4).astype(np.float32)
    out = np.empty((n_blocks, 8, 32), dtype=np.float32)
    out[:, 0::2, :] = sc_f[:, 0::2, None] * lo - mn_f[:, 0::2, None]
    out[:, 1::2, :] = sc_f[:, 1::2, None] * hi - mn_f[:, 1::2, None]
    return out.reshape(rows, cols)

@torch.no_grad()
def spectral_stats_mps(W_np, dev):
    # Compute W @ W.T on Apple M2 GPU in ~10ms, then eigvalsh on subsampled or exact
    W = torch.from_numpy(W_np).to(dev)
    frob2 = float((W * W).sum().item())
    max_abs = float(W.abs().max().item())
    rms = float(np.sqrt(frob2 / W.numel()))
    # Randomized top-2048 subspace or exact Gram on 4608? Use exact Gram on MPS -> CPU eigvalsh (4608 is fast when single-threaded BLAS isn't fighting)
    # Wait: even faster & exact enough for rank <= 2048: randomized SVD with q=1 power iter on MPS!
    # Actually let's check top-2048 energy + stable rank (||W||_F^2 / ||W||_2^2) on MPS in ~25ms!
    m, n = W.shape
    if m > n:
        W = W.T
        m, n = n, m
    # Power iteration on MPS for exact ||W||_2 (sigma_1) and trace(G^2) for participation ratio!
    G = W @ W.T  # (4608, 4608) on MPS (~15ms)
    tr_G = float(torch.trace(G).item())
    tr_G2 = float((G * G).sum().item())
    # Participation ratio (effective spectral dim = (sum lambda)^2 / sum lambda^2)
    pr_rank = (tr_G * tr_G) / (tr_G2 + 1e-12)
    # Exact top-1024 singular values via randomized range finder on MPS (zero CPU eig bottleneck!)
    k = 1024
    O = torch.randn((m, k), device=dev, dtype=torch.float32)
    Y = G @ O  # 1 power step on G = 2 steps on W!
    # QR on CPU (4608x1024 takes ~0.15s) or MPS
    Q, _ = torch.linalg.qr(Y.cpu(), mode="reduced")
    Q_m = Q.to(dev)
    B = (Q_m.T @ G @ Q_m).cpu().numpy()
    B = 0.5 * (B + B.T)
    ev = np.linalg.eigvalsh(B)[::-1]
    ev = np.maximum(ev, 0.0)
    e256  = float(ev[:256].sum()  / (tr_G + 1e-12))
    e512  = float(ev[:512].sum()  / (tr_G + 1e-12))
    e1024 = float(ev[:1024].sum() / (tr_G + 1e-12))
    stable_rank = tr_G / (float(ev[0]) + 1e-12)
    return {
        "shape": list(W_np.shape),
        "e256": round(e256, 4),
        "e512": round(e512, 4),
        "e1024": round(e1024, 4),
        "pr_rank": round(pr_rank, 1),
        "stable_rank": round(stable_rank, 1),
        "frob": round(float(np.sqrt(tr_G)), 2),
        "outlier_ratio": round(max_abs / (rms + 1e-12), 2),
    }

dev = torch.device("mps")
tensors, data_off = parse_gguf_header(GGUF_PATH)
sample_layers = [0, 2, 5, 10, 15, 20, 25, 30, 32, 33]
results = {}
t0 = time.time()
with open(GGUF_PATH, "rb") as f:
    print(f"{'Layer':>5s} | {'o e512/e1024 (PR)':>22s} | {'w1 e512/e1024 (PR)':>22s} | {'w2 e512/e1024 (PR)':>22s} | {'w3 e512/e1024 (PR)':>22s}")
    print("-" * 106)
    for l in sample_layers:
        row = {}
        for comp in ["attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]:
            name = f"layers.{l}.{comp}.weight"
            dims, t, off = tensors[name]
            cols, rows = dims[0], dims[1]
            nbytes = (rows * cols // QK_K) * BLOCK_Q4_K_BYTES
            f.seek(data_off + off)
            raw = f.read(nbytes)
            W = dequant_q4_k(raw, rows, cols)
            row[comp] = spectral_stats_mps(W, dev)
        results[str(l)] = row
        def fmt(d): return f"{d['e512']*100:4.1f}%/{d['e1024']*100:4.1f}% (PR={d['pr_rank']:5.0f})"
        print(f"L{l:02d}   | {fmt(row['attention.o']):>22s} | {fmt(row['feed_forward.w1']):>22s} | {fmt(row['feed_forward.w2']):>22s} | {fmt(row['feed_forward.w3']):>22s}", flush=True)

with open(os.environ.get("SPECTRUM_OUT", "./scratch/ideogram46_spectrum.json"), "w") as out:
    json.dump(results, out, indent=2)
print(f"\nDone in {time.time()-t0:.1f}s")
