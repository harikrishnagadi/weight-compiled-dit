#!/usr/bin/env python3
"""
Offline Model-Specific Weight Compiler for FLUX.2-klein-4B.
Produces /Volumes/SSD/cpugen/webui/flux_klein_4b_compiled_lr.bin:
  - Depth-adaptive low-rank factorization of W_in [27648, 3072] for all 20 single blocks:
      * Anchor blocks (0..5, 11..18): rank = 1536
      * Trough + tail blocks (6..10, 19): rank = 1024
    Stored in BF16 as V [r, 3072] and U [27648, r] (exact row-major layout for iris_dev_linear_bf16!).
  - Exact whitened low-rank factorization of sgl.19 W_out [3072, 12288] at rank = 512:
    Stored in BF16 as B [512, 12288] and A [3072, 512].
  - Also writes wdown_norms_20x9216.f32 for gate-only SwiGLU routing.

Binary format (little-endian):
  Header: magic[4] = "FLR1", num_single: uint32 (20), sgl19_out_rank: uint32 (512)
  For each single block b in 0..19:
    rank: uint32
    V: uint16[rank * 3072]       (BF16)
    U: uint16[27648 * rank]      (BF16)
  Tail sgl.19 W_out:
    B: uint16[512 * 12288]       (BF16)
    A: uint16[3072 * 512]        (BF16)
"""
import os, struct, json, time
import numpy as np

WEIGHTS = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b/transformer/diffusion_pytorch_model.safetensors"
OUT_DIR = "/Volumes/SSD/cpugen/webui"
OUT_BIN = os.path.join(OUT_DIR, "flux_klein_4b_compiled_lr.bin")
OUT_NORMS = os.path.join(OUT_DIR, "wdown_norms_20x9216.f32")
U512_PATH = "/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/scratch/u512_sgl19.f32"


def f32_to_bf16_u16(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # round-to-nearest-even
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16).astype(np.uint16)


class SafeTensorsReader:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header_end = 8 + n
        self.hdr = json.loads(self.f.read(n))

    def load_f32(self, key):
        info = self.hdr[key]
        off0, off1 = info["data_offsets"]
        shape = info["shape"]
        dtype = info["dtype"]
        self.f.seek(self.header_end + off0)
        raw = self.f.read(off1 - off0)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(dtype)

    def close(self):
        self.f.close()


def fast_rsvd_right(W, r, oversample=48, n_iter=2, seed=0):
    """
    Fast randomized SVD for tall W [M, N] (M=27648, N=3072) returning U_s [M, r], V_t [r, N]
    such that W ≈ U_s @ V_t, where V_t has orthonormal rows and U_s = W @ V_t.T.
    Uses range finder on W^T (small N=3072 side!) so QR is only [3072, r+oversample]!
    """
    M, N = W.shape
    k = min(N, r + oversample)
    rng = np.random.default_rng(seed)
    # Sketch on the tall side: Y = W^T @ Omega, where Omega is [M, k] -> actually faster to do G = W^T @ W (3072x3072) once!
    # Wait: G = W^T @ W takes only 1 BLAS SGEMM (~0.3s)! Then randomized subspace iteration on 3072x3072 G is ~0.05s!
    G = W.T @ W  # [3072, 3072] symmetric PSD
    Om = rng.standard_normal((N, k), dtype=np.float32)
    Y = G @ Om
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Y = G @ Q
    Q, _ = np.linalg.qr(Y, mode="reduced")  # [N, k]
    # Small projected symmetric matrix B = Q^T G Q [k, k]
    B = Q.T @ (G @ Q)
    B = 0.5 * (B + B.T)
    evals, evecs = np.linalg.eigh(B)
    V_top = (Q @ evecs[:, ::-1][:, :r])  # [N, r] orthonormal columns
    V_t = np.ascontiguousarray(V_top.T)  # [r, N]
    U_s = np.ascontiguousarray(W @ V_top)  # [M, r]
    tot_e = float(np.trace(G)) + 1e-30
    kept_e = float(np.maximum(evals[::-1][:r], 0.0).sum())
    return U_s, V_t, kept_e / tot_e


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    st = SafeTensorsReader(WEIGHTS)

    # Precompute W_down column norms too
    norms = np.zeros((20, 9216), dtype=np.float32)
    sgl19_rank = 512

    with open(OUT_BIN, "wb") as out:
        out.write(b"FLR1")
        out.write(struct.pack("<II", 20, sgl19_rank))

        for b in range(20):
            tb = time.time()
            # Depth-adaptive compiled rank schedule from our weight+activation analysis
            r = 1024 if (6 <= b <= 10 or b == 19) else 1536
            W_in = st.load_f32(f"single_transformer_blocks.{b}.attn.to_qkv_mlp_proj.weight")  # [27648, 3072]
            U_s, V_t, energy = fast_rsvd_right(W_in, r, oversample=48, n_iter=2, seed=100 + b)

            out.write(struct.pack("<I", r))
            out.write(f32_to_bf16_u16(V_t).tobytes())
            out.write(f32_to_bf16_u16(U_s).tobytes())

            # Also record W_down column norms
            W_out = st.load_f32(f"single_transformer_blocks.{b}.attn.to_out.weight")  # [3072, 12288]
            norms[b] = np.linalg.norm(W_out[:, 3072:12288], axis=0)

            print(f"  sgl.{b:02d} W_in -> rank={r:4d} | energy={energy*100:5.2f}% | {time.time()-tb:.2f}s", flush=True)

        # sgl.19 W_out [3072, 12288] -> A [3072, 512], B [512, 12288] using whitened U512 if available
        W19 = st.load_f32("single_transformer_blocks.19.attn.to_out.weight")  # [3072, 12288]
        if os.path.exists(U512_PATH):
            U512 = np.fromfile(U512_PATH, dtype=np.float32).reshape(3072, 512)
            print("  sgl.19 W_out -> using activation-whitened U512 basis", flush=True)
        else:
            G19 = W19 @ W19.T
            _, evecs = np.linalg.eigh(G19)
            U512 = np.ascontiguousarray(evecs[:, ::-1][:, :512].astype(np.float32))
        B19 = np.ascontiguousarray(U512.T @ W19)  # [512, 12288]
        A19 = np.ascontiguousarray(U512)          # [3072, 512]
        out.write(f32_to_bf16_u16(B19).tobytes())
        out.write(f32_to_bf16_u16(A19).tobytes())

    norms.tofile(OUT_NORMS)
    st.close()
    sz_gb = os.path.getsize(OUT_BIN) / 1e9
    print(f"\nCompiled {OUT_BIN} ({sz_gb:.2f} GB) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
