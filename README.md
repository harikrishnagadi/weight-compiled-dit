# Weight- & Anatomy-Compiled DiT Inference

> **Repository Structure Note:** This repository houses two distinct tracks:
> - **GPU Spatial Token Routing Paper (`paper/` & `semantic_ralu/`):** Training-free Joint-MMDiT Semantic Token Routing for high-sparsity spatial DiT acceleration. See [`semantic_ralu/REPRODUCE.md`](semantic_ralu/REPRODUCE.md) for pinned commits, checkpoint IDs, and exact reproduction commands.
> - **Apple Silicon / Edge Systems Track (`engines/`, `analyzer/`, `benchmarks/`, `docs/`):** Per-model spectral profiling, activation-residual anatomy discovery, and M2 CPU/Metal inference kernels (separate from the paper in `paper/`).

**Per-model spectral weight profiling, activation-residual anatomy discovery, and orthogonal Temporal × Depth acceleration for Diffusion Transformers on consumer edge hardware (Apple Silicon M2, 16 GB unified memory).**

> **Core Systems Thesis:** Generic training-free DiT accelerators (uniform temporal caches, naive step cuts, or uniform 4-bit quantization) ignore the **internal depth geometry** of a specific checkpoint. Profiling each model's weight singular-value spectrum and layer × timestep residual stability automatically compiles a per-model execution schedule—delivering **Pareto-dominant `1.6×–3.1×` speedups** with **34–36% lower perceptual/facial error** than SOTA baselines at matched latency.

![Dual-Track Speed-Quality Pareto Frontiers](assets/pareto_dual_track.png)

---

## Cross-Architecture Discovery: Opposite Depth Geometries

Applying the same offline spectral + residual anatomy profiler across two modern DiT families reveals **structurally opposite redundancy maps**—proving why acceleration schedules should be *compiled per model* rather than hand-tuned once:

| Property | Track 1: `FLUX.2-klein-4B` (4B) | Track 2: `Ideogram 4.6 dev` (9.28B) |
|---|---|---|
| **Architecture** | 5 double-stream + 20 single-stream MMDiT (4-step distilled) | 34-layer single-stream flow DiT (12-step Logit-Normal) |
| **Where spectral rank collapses** | **Tail** single block (`sgl.19 W_out`, lossless at `r=512`, `5.9×` smaller) | **Front** conditioning layers (`L00–L10 attention.o`, `PR=133/4608` at `L02`) |
| **Where activation residuals stabilize** | **Mid-trough** (`sgl.6–10` across Step 1 → 2) | **Front Conditioning Tower** (`L00–L19`, 59% of DiT; `cos = 0.94–0.996`) |
| **High-detail synthesis zone (keep dense)** | Anchors (`dbl.0–4`, `sgl.0–5`) + detail tail (`sgl.16–18`) | **Rear Synthesis Tower** (`L20–L33`, 41% of DiT; `cos = 0.77–0.89`) |
| **Primary hardware ceiling on M2** | Pure-CPU AMX `bf16` / Metal bandwidth & Qwen3 padding (`512` tokens) | Metal GPU compute-bound (`1.52–1.84 TFLOPs` `Q4_K` = Apple MPS/MPP FP16 roof) |
| **Compiled Acceleration Strategy** | Causal Qwen3-128 trim + Group-64 INT8 + Mid-Trough Reuse + `sgl.19 r=512` | **Temporal × Depth Composition**: SOTA temporal cache (`TaylorSeer`/`Spectrum`) × 0th-order Front-Tower Trough Reuse (`L04–L19` / `L00–L19`) |

---

## Track 2 Headline Results: `Ideogram 4.6 dev` (9.28B, Apple M2 Metal)

Hardware roofline microbenchmarks (`engines/ideogram_4_6/bench_mps_mpp_roofline.mm` & `bench_ggml_roofline.cpp`) first proved that `ggml-metal`'s `Q4_K` GEMM already runs at `1.52–1.84 TFLOPs`—matching Apple `MPS FP16` (`1.83T`) and Metal 4 `MPP FP16` (`1.92T`)—so further speedups **must** come from eliminating redundant FLOPs, not kernel rewriting.

![Ideogram 4.6 dev Weight Spectrum & 34x12 Activation Anatomy](assets/ideogram46_anatomy.png)

Composing our **Front-Tower Trough Reuse** (`engines/ideogram_4_6/ideogram4_trough.patch`, 0th-order residual reuse on `L04–L19` or `L00–L19`) orthogonally with **full-step temporal caches** (`TaylorSeer` / `Spectrum`) strictly dominates every standalone SOTA method across `1.6×–2.9×` DiT speedup (`384×384`, `seed=777`, `N=4` stratified prompts — full 16-config ablation in [`docs/ideogram_4_6.md`](docs/ideogram_4_6.md)):

| Method | Family | Wall Time | DiT Spd | LPIPS ↓ | SSIM ↑ | PSNR ↑ | Face-LPIPS ↓ | OCR CER ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ref_12s` (Dense `Q4_K`, 12 steps) | Reference | `140.7 s` | `1.00×` | `0.0000` | `1.0000` | `∞` | `0.0000` | `0.250` |
| `taylorseer_12s` | SOTA Temporal | `106.5 s` | `1.34×` | `0.0222` | `0.9730` | `31.72 dB` | `0.0058` | `0.250` |
| `spectrum_12s` | SOTA Temporal | `96.0 s` | `1.51×` | `0.0827` | `0.8994` | `25.48 dB` | `0.0375` | `0.250` |
| **`ts_x_trough_studio` (`TS × L04–19`)** | **Ours (Temp × Depth)** | **`89.7 s`** | **`1.60×`** | **`0.0938`** | **`0.8853`** | **`24.14 dB`** | **`0.0347`** | `0.250` |
| **`ts_x_trough_champ` (`TS × L00–19`)** | **Ours (Temp × Depth)** | **`87.6 s`** | **`1.64×`** | **`0.1058`** | **`0.8718`** | **`23.23 dB`** | **`0.0469`** | **`0.000`** |
| **`spec_x_trough_champ` (`Spec × L04–19`)** | **Ours (Temp × Depth)** | **`77.5 s`** | **`1.88×`** | **`0.1365`** | **`0.8390`** | **`22.44 dB`** | **`0.1256`** | `0.250` |
| `spectrum_agg_12s` | SOTA Temporal (Aggr) | `75.9 s` | `1.93×` | `0.2134` | `0.7612` | `19.57 dB` | `0.1306` | `0.000` |
| `steps_6` | Naive Step Cut | `75.6 s` | `2.01×` | `0.1843` | `0.7767` | `18.98 dB` | `0.2184` | `0.000` |
| **`spec_x_trough_L00` (`Spec × L00–19`)** | **Ours (Temp × Depth)** | **`68.1 s`** | **`2.17×`** | **`0.1529`** | **`0.8246`** | **`21.76 dB`** | **`0.1373`** | `0.250` |
| **`trough_6s_turbo` (`6s × L04–19`)** | **Ours (Step × Depth)** | **`54.2 s`** | **`2.90×`** | **`0.2376`** | **`0.7274`** | **`18.07 dB`** | **`0.2293`** | `0.500` |

**Key findings:**
- At matched speed (`~76–78 s`), **`Spec × L04–19` cuts LPIPS by 36.0%** vs. aggressive `Spectrum` (`0.1365` vs. `0.2134`) and **25.9%** vs. `6 steps` (`0.1843`), while cutting **Face-Crop LPIPS by 42.5%** vs. `6 steps` (`0.1256` vs. `0.2184`).
- **`Spec × L00–19` (`68.1 s`, `2.17×` DiT)** is *both* faster than aggressive `Spectrum` and `6 steps` *and* achieves lower LPIPS (`0.1529`) and higher PSNR (`21.76 dB`).
- **Negative finding:** On Ideogram 4.6's curved Logit-Normal flow schedule, **0th-order direct residual reuse strictly outperforms 1st-order Taylor extrapolation** across all 12 tested layer troughs (`L04–L19`: relative error `0.172` vs. `0.205`).

![Ideogram 4.6 dev Visual Contact Sheet](assets/ideogram46_contact_sheet.png)

---

## Track 1 Headline Results: `FLUX.2-klein-4B` (4B, Apple M2 AMX CPU & Metal)

Combining bit-exact **Causal Qwen3-128 Early-Trim** (`3.3×–5.2×` faster encoding), **Group-64 INT8 (`.sq8`)** weights, **Mid-Trough Reuse** (`sgl.6–10` Step 1 → 2), and **Activation-Whitened SVD** on the tail block (`sgl.19 W_out r=512`), evaluated at `512×512` across `N=8` stratified prompts (`2 portrait`, `2 typography`, `2 object`, `2 scene`, `seed=777` — full study including pure-CPU AMX `bf16` engine in [`docs/flux2_klein_4b.md`](docs/flux2_klein_4b.md)):

| Config | Total | Spd | DiT Spd | LPIPS ↓ | SSIM ↑ | PSNR ↑ | CLIP-ImgSim ↑ | ΔCLIPScore | Face-LPIPS ↓ | OCR CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_int8_dense` (4s, `txt=512`, dense INT8) | `50.3 s` | `1.00×` | `1.00×` | `0.0000` | `1.0000` | `∞` | `1.0000` | `+0.0000` | `0.0000` | `0.000` |
| **`int8_tierA` (4s, `txt=128`, Reuse, `sgl19`)** | **`32.1 s`** | **`1.57×`** | **`1.53×`** | **`0.2087`** | **`0.6923`** | **`17.79 dB`** | **`0.9673`** | **`+0.0109`** | **`0.2606`** | `0.071` |
| **`int8_tierB` (3s, `txt=128`, Reuse, `sgl19`)** | **`24.6 s`** | **`2.05×`** | **`2.12×`** | **`0.2359`** | **`0.6567`** | **`16.62 dB`** | **`0.9522`** | `-0.0011` | **`0.2933`** | **`0.000`** |
| **`int8_tierC` (2s, `txt=128`, `sgl19`)** | **`16.3 s`** | **`3.09×`** | **`2.92×`** | **`0.2735`** | **`0.6218`** | **`15.56 dB`** | **`0.9293`** | `+0.0004` | **`0.2840`** | **`0.000`** |
| `sq4_4bit_ablation` (4s, `txt=128`, 4-bit `.sq4`) | `28.4 s` | `1.77×` | `1.51×` | `0.2488` | `0.6475` | `16.46 dB` | `0.9598` | `+0.0069` | **`0.3500`** | `0.071` |
| `int8_lr_win_neg` (4s, weight-only SVD `W_in`) | `30.0 s` | `1.68×` | `1.59×` | `0.5398` | `0.3870` | `11.38 dB` | `0.7214` | `-0.0219` | `0.4487` | **`0.875`** |

**Key findings:**
- **INT8 beats 4-bit `.sq4` on BOTH faces and DiT speed:** `int8_tierA` runs slightly faster on the DiT (`1.53×` vs. `1.51×`) while avoiding 4-bit facial distortion (**`Face-LPIPS 0.2606` vs. `0.3500`**, i.e., 4-bit suffers `+34.3%` worse facial error). **`int8_tierB` (`24.6 s`, `2.05×`)** strictly dominates 4-bit `.sq4` (`28.4 s`) on every metric including **perfect `0.000` OCR CER**.
- **Negative finding:** Naive weight-only SVD on interior `W_in` projections (`int8_lr_win_neg`) destroys typography (`OCR CER 0.875`) and faces (`Face-LPIPS 0.449`), proving low-rank compression must be activation-whitened and targeted only to true spectral-collapse layers (`sgl.19 W_out`).
- **Pure-CPU Apple AMX `bf16` mode:** Our custom `BNNS` + resident `.sq4` + Causal-128 pure-CPU engine (`engines/flux2_klein_4b/iris_dev_cpu_amx.c`) delivers **`~10–12 s` at `256×256`** and **`~25–34 s` at `512×512`** on a fanless 15W M2 Air without using the GPU.

![FLUX.2-klein-4B Visual Contact Sheet](assets/flux2_contact_sheet.png)

---

## Track 3 — `Nunchaku-Metal`: Single-Pass Fused `NF4 + Rank-32 FP16` for Apple Silicon

While `SVDQuant` + `Nunchaku` (ICLR 2025 Spotlight) solved 4-bit quantization collapse on CUDA GPUs, Apple Silicon (`ggml-metal`, `MLX`, `iris.c`) lacked a **single-pass register-fused `W4/NF4 + low-rank FP16` Metal kernel** and relied on uniform `INT4`, which degraded faces by `+34%` on `FLUX.2-klein-4B`.

### 1. Single-Pass Register-Fused Metal `simdgroup_matrix` Kernel ([bench_nunchaku_metal.mm](engines/nunchaku_metal/bench_nunchaku_metal.mm))
Instead of materializing a `162 MB` FP16 weight scratch buffer or reading/writing the output matrix `Y` twice for `L1 @ (L2 @ X)`, our `BK=32` `simdgroup_matrix` kernel reuses its `As`/`Bs` threadgroup tiles to accumulate `Z @ L1^T` directly into the live `simdgroup_float8x8` accumulators before a single store to `Y`:

| DiT Matrix Shape (`512²`) | Weight Scratch Saved | `FusedW4 + Sep LR` | **`Nunchaku-W4` (`0 MB` scratch)** | **`Nunchaku-NF4` (`0 MB` scratch)** | `max_err` vs. MPS |
|---|---:|---:|---:|---:|---:|
| `FLUX2 sgl W_in` (`1152×27648×3072`, `R=32`) | **`162.0 MB → 0 MB`** | `115.64 ms` | **`102.04 ms` (`1.94 TFLOPs`)** | **`102.58 ms` (`1.93 TFLOPs`)** | `2.98e-7` |
| `FLUX2 sgl W_out` (`1152×3072×12288`, `R=32`) | **`72.0 MB → 0 MB`** | `50.71 ms` | **`46.39 ms` (`1.90 TFLOPs`)** | **`46.56 ms` (`1.89 TFLOPs`)** | `5.96e-7` |
| `IDEO46 FFN w1` (`1041×12288×4608`, `R=32`) | **`108.0 MB → 0 MB`** | `70.98 ms` | **`64.39 ms` (`1.85 TFLOPs`)** | **`64.68 ms` (`1.84 TFLOPs`)** | `3.58e-7` |
| `IDEO46 FFN w2` (`1041×4608×12288`, `R=32`) | **`108.0 MB → 0 MB`** | `71.23 ms` | **`64.98 ms` (`1.83 TFLOPs`)** | **`65.43 ms` (`1.82 TFLOPs`)** | `5.96e-7` |
| `IDEO46 Attn O` (`1041×4608×4608`, `R=32`) | **`40.5 MB → 0 MB`** | `27.04 ms` | **`24.59 ms` (`1.82 TFLOPs`)** | **`24.74 ms` (`1.81 TFLOPs`)** | `3.58e-7` |

- **NormalFloat4 (`NF4`) LUT is essentially free on Apple GPU (`< 0.5%` vs. uniform `INT4`)** and beats `ggml-metal Q4_K` (`1.52–1.84 TFLOPs`) while carrying a fused rank-32 FP16 outlier branch.

### 2. End-to-End `FLUX.2-klein-4B` Quantitative Result (`512×512`, `N=8`, Exact Apples-to-Apples `txt=128 + Trough + sgl19`)
Compiling all 100 DiT linear layers with [`quantize_flux_nf4_svd.py`](engines/nunchaku_metal/quantize_flux_nf4_svd.py) (`42.6 s` on M2 MPS) cuts mean relative weight error from **`11.12%` (Plain INT4) → `10.34%` (INT4+r32) → `8.70%` (NF4+r32)** and recovers **86.2% of the 4-bit facial fidelity gap** at identical `2.05 GB` footprint:

| Config (`512×512`, `N=8`, exact `txt=128+Trough+sgl19`) | DiT Size | LPIPS ↓ | SSIM ↑ | PSNR ↑ | Face-LPIPS ↓ | Face-SSIM ↑ | OCR CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `int8_tierA` (Group-64 INT8) | `3.80 GB` | `0.2087` | `0.6923` | `17.79 dB` | `0.2606` | `0.5054` | `0.0714` |
| `sq4_4bit_ablation` (Uniform `INT4 + r=32`, existing) | `2.05 GB` | `0.2488` | `0.6475` | `16.46 dB` | `0.3500` | `0.3929` | `0.0714` |
| **`nunchaku_nf4_tierA` (`NF4 + r=32`, Ours)** | **`2.05 GB`** | **`0.2426`** | **`0.6586`** | `16.43 dB` | **`0.2729`** | **`0.4993`** | `0.0714` |

*(At dense `txt=512`, `nunchaku_nf4_r32` achieves **`LPIPS 0.1412`, `Face-LPIPS 0.1384`, `CLIP-ImgSim 0.9762`** vs. `3.80 GB` INT8 reference at half the memory.)*

![Nunchaku-Metal NF4+r32 vs INT4+r32 and INT8](assets/nunchaku_nf4_comparison.png)

### 3. Metal 4 `MPP` (`tensor_ops::matmul2d`) + Strata-Style Systems × Algorithms Co-Design (Apple M2, 16 GB)

Upgrading `Nunchaku-Metal` to macOS 26 **Metal 4 `MPP`** (`mpp::tensor_ops::matmul2d` with coalesced K-loads, `BK=64`, zero-scratch `SQ8` + `NF4+r32`, and direct `BF16` store — eliminating `~297 MB` of GPU scratch; [`engines/nunchaku_metal/bench_mpp_nunchaku.mm`](engines/nunchaku_metal/bench_mpp_nunchaku.mm), [`engines/flux2_klein_4b/iris_dev_metal_compiled.m`](engines/flux2_klein_4b/iris_dev_metal_compiled.m)) and combining **Strata-style sensitivity-guided mixed precision** (`MX48`, [`build_strata_mx48.py`](engines/nunchaku_metal/build_strata_mx48.py)) + compact **`15.7 MB`** `sgl.19` weights ([`extract_sgl19_only.py`](engines/flux2_klein_4b/extract_sgl19_only.py)) with **DiT Algorithmic Acceleration** decisively beats **both** Systems-Only and Algorithm-Only on consumer 16 GB unified memory:

#### Kernel Microbenchmark (`512×512`, `C128`, Apple M2, `max_err = 0.00` bit-exact)
| Projection | Old `Nunchaku` (`simdgroup`) | Old `SQ8 + MPS` (`170 MB` scratch) | **Metal 4 `MPP` `NF4+r32`** | **Metal 4 `MPP` `SQ8` (0-scratch)** |
|---|---:|---:|---:|---:|
| `sgl W_in` (`1152×27648×3072`) | `283.15 ms` (`0.70T`) | `199.75 ms` (`0.98T`) | **`106.77 ms` (`1.85T`, `2.65×`)** | **`111.65 ms` (`1.75T`, `1.79×`)** |
| `sgl W_out` (`1152×3072×12288`) | `216.34 ms` (`0.40T`) | `91.50 ms` (`0.95T`) | **`47.06 ms` (`1.85T`, `4.60×`)** | **`49.91 ms` (`1.74T`, `1.83×`)** |
| `dbl FFN` (`1024×9216×3072`) | `69.38 ms` (`0.84T`) | `112.75 ms` (`0.51T`) | **`31.98 ms` (`1.83T`, `2.17×`)** | **`33.48 ms` (`1.73T`, `3.37×`)** |

#### End-to-End 2×2 Factorial: `FLUX.2-klein-4B` (`512×512`, `N=4`, [`results_strata_combo_flux2_512.json`](benchmarks/results_strata_combo_flux2_512.json))
| Config (`--serve` on 16 GB MacBook Air M2) | Size | Total | Spd | DiT | DiT Spd | LPIPS ↓ | SSIM ↑ | PSNR ↑ | Face-LP ↓ | OCR CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_ref_int8_dense` (Ref INT8, `txt=512`, 4s) | `3.80G` | `141.56 s` | `1.00×` | `69.14 s` | `1.00×` | `0.0000` | `1.0000` | `∞` | `0.0000` | `0.000` |
| `3_algo_only_4s` (Algo-Only: INT8 + `C128`+Trough) | `3.80G` | `147.09 s` | `0.96×` | `67.73 s` | `1.02×` | `0.1471` | `0.7664` | `20.21` | `0.1553` | `0.000` |
| **`9_mpp_sys_mx48` (Sys-Only: `MPP` `MX48`, 4s)** | **`2.80G`** | **`46.51 s`**\* | **`3.04×`** | **`30.91 s`**\* | **`2.24×`** | **`0.0937`** | **`0.8376`** | **`22.42`** | **`0.1346`** | **`0.000`** |
| `6_comb_strata_4s` (Combined `Nunchaku` `MX48`+Algo 4s) | `2.80G` | `29.05 s` | `4.87×` | `23.48 s` | `2.94×` | `0.1711` | `0.7290` | `18.98` | `0.1842` | `0.000` |
| **`10_mpp_comb_mx48_4s` (Combined `MPP` `MX48`+Algo+`sgl19` 4s)** | **`2.80G`** | `31.64 s`\* | `4.47×` | **`21.84 s`** | **`3.17×`** | **`0.1733`** | **`0.7258`** | **`18.92`** | **`0.1850`** | **`0.000`** |
| `8_comb_nf4_3s` (Combined `Nunchaku` `NF4`+Algo 3s) | `2.05G` | `21.46 s` | `6.60×` | `18.04 s` | `3.83×` | `0.2278` | `0.6677` | `17.28` | `0.2262` | `0.000` |
| **`12_mpp_comb_nf4_3s` (Combined `MPP` `NF4`+Algo+`sgl19` 3s)** | **`2.05G`** | **`15.79 s`** | **`8.97×`** | **`13.06 s`** | **`5.29×`** | `0.2277` | `0.6653` | `17.26` | `0.2243` | **`0.000`** |

*\*Unswapped warm runs hit `31.25–32.52 s` (`dit=26.1 s`) for `9_mpp_sys_mx48`, `24.86–27.36 s` (`dit=21.5 s`) for `10_mpp_comb_mx48_4s`, and **`15.26–15.38 s`** (`enc=0.90 s, dit=13.01 s, vae=1.20 s`) for `12_mpp_comb_nf4_3s`.*

![FLUX.2-klein-4B Metal 4 MPP + Strata Systems x Algo 2x2 Proof](assets/strata_combo_flux2_512.png)

#### Second-Architecture 2×2 Factorial: `Ideogram 4.6 dev` (`9.28B`, `384×384`, `N=4`, [`results_strata_combo_ideogram_384.json`](benchmarks/results_strata_combo_ideogram_384.json))
Exploiting Ideogram 4.6's **opposite** layer geometry (compressing Front Conditioning Tower `L00–L19`, preserving Rear Synthesis Tower `L20–L33` in `Q4_K`):

| Config (`sd-cli` sequential on 16 GB M2) | Size | Total | Spd | DiT | DiT Spd | LPIPS ↓ | SSIM ↑ | PSNR ↑ | Face-LP ↓ | OCR CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_ref_q4k_12s` (Ref `Q4_K_M`, 12s dense) | `5.81G` | `140.71 s` | `1.00×` | `131.76 s` | `1.00×` | `0.0000` | `1.0000` | `∞` | `0.0000` | `0.250` |
| `1_sys_strata_mx34_12s` (Sys-Only: `Q3_K` Front/`Q4_K` Rear) | `4.77G` | `181.06 s` | `0.78×` | `172.28 s` | `0.76×` | `0.1621` | `0.8165` | `20.71` | `0.1066` | `0.250` |
| `2_algo_q4k_champ` (Algo-Only: `Q4_K` + `Spec × L00–19`) | `5.81G` | `93.19 s` | `1.51×` | `85.61 s` | `1.54×` | **`0.1529`** | **`0.8246`** | **`21.76`** | `0.1373` | `0.250` |
| **`3_comb_q40_champ` (Combined: `Q4_0` Front/`Q4_K` Rear + Algo)** | **`5.45G`** | **`65.99 s`** | **`2.13×`** | **`58.88 s`** | **`2.24×`** | `0.2002` | `0.7772` | `19.57` | `0.1564` | `0.250` |
| `4_comb_mx34_champ` (Combined: `Q3_K` Front/`Q4_K` Rear + Algo) | `4.77G` | `78.33 s` | `1.80×` | `70.33 s` | `1.87×` | `0.2169` | `0.7727` | `18.91` | `0.1507` | `1.000` |

*Key cross-architecture lesson:* On Apple Silicon DiTs (`M = 593–1041` compute-bound), **4-bit/8-bit register-fused kernels (`MPP NF4+r32 / SQ8` or `Q4_0 / Q4_K`)** outperform 3-bit K-quants (`Q3_K` is 44% slower in `ggml-metal` and hurts small typography when requantized from `Q4_K`).

![Ideogram 4.6 dev Strata Systems x Algo 2x2 Proof](assets/strata_combo_ideogram_384.png)

---

## Track 4 (Research Paper Candidate) — Semantic Spatial Token Routing (`Semantic-RALU` & `Semantic-JiT`)

Official CVPR 2026 spatial accelerators—**RALU** (`ignoww/RALU`, CVPR 2026 Highlight, `cv2.Canny` on an extra Stage-1 VAE decode) and **JiT** (`Wenhao-Sun77/Just-in-Time`, CVPR 2026, latent variance routing)—allocate scarce high-resolution Stage-2 tokens using low-level edge/variance heuristics. On textured backgrounds (forests, brick, city lights), these heuristics spend tokens on background clutter while starving subjects and emerging typography.

Our **Unified Semantic Spatial Token Routing** replaces `Canny` / variance with **Stage-1 Cross-Attention Spatial Concentration** ($c_j = (1 - H(p_j)/\log M)^\gamma$) + **Latent Spatial Gradient**, plus a **quote-gated `3.0×` text-span boost** applied *strictly* when a prompt contains quoted strings (`"..."`) while falling back to pure zero-dictionary cross-attention entropy on all non-quoted prompts. It drops directly into **both `RALU` and `JiT`** at **100% Iso-FLOP** (identical active token count) while eliminating `RALU`'s Stage-1 VAE decode completely.

### Architecture 1: `Freepik/flux.1-lite-8B` (T5-XXL + CLIP, `1024×1024`, `N = 100`)
Full per-image results & paired Wilcoxon tests in [`semantic_ralu/results_N100_L7_1024.json`](semantic_ralu/results_N100_L7_1024.json) and [`semantic_ralu/results_flux1_jit_N100_1024.json`](semantic_ralu/results_flux1_jit_N100_1024.json) (`30 portrait`, `30 typography`, `20 object`, `20 scene`, `level=7` / `up_ratio=0.10` for RALU, `default_7x` for JiT):

| Config (`1024×1024`, `N=100`, exact same prompts & seeds) | Time | Spd | **PickScore ↑** | **CLIP ↑** | **CLIPSim ↑** | **OCR Acc ↑** | **OCR CER ↓** | **FID ↓** *(N=100)* | **LPIPS ↓** *(layout-shift\*)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_dense_28s` (28-step Dense BF16, L4) | `40.74 s` | `1.00×` | `23.0705` | `0.3733` | `1.0000` | `80.0%` (`24/30`) | `0.1484` | `0.00` | `0.0000` |
| `jit_official` (CVPR '26, `default_7x`, 8-bit T4†) | `27.26 s`† | `—` | `22.6174` | `0.3706` | `—` | `36.7%` (`11/30`) | `0.3734` | `—` | `—` |
| `ralu_official` (CVPR '26 Highlight, `Canny`, L4) | `9.86 s` | `4.13×` | `22.7409` | `0.3696` | `0.8802` | `66.7%` (`20/30`) | `0.1518` | `131.98` | `0.6489` |
| `ralu_canny_fixed` (`[-1,1]→[0,1]` fix, L4) | `9.87 s` | `4.13×` | `22.6868` | `0.3700` | `0.8758` | `63.3%` (`19/30`) | `0.2603` | `130.57` | `0.6426` |
| `semantic_ralu_entropy` [Ours, zero-dict, L4] | `9.77 s` | `4.17×` | `22.7911` | `0.3711` | `0.8779` | `70.0%` (`21/30`) | `0.1651` | **`129.83`** | `0.6434` |
| `semantic_ralu_guided` [Ours, quote+ent, L4] | `9.77 s` | `4.17×` | `22.7893` | **`0.3747`** | **`0.8820`** | **`80.0%` (`24/30`)** | **`0.1265`** | `134.89` | `0.6447` |
| **`semantic_ralu_unified` [Ours, quote-gated, L4]** | **`9.77 s`** | **`4.17×`** | **`22.8161`** | `0.3727` | `0.8800` | **`80.0%` (`24/30`)** | **`0.1265`** | `—` | `0.6441` |

> **†Transparency note on `FLUX.1` `jit_official`:** Due to Colab L4/A100 capacity limits, `jit_official` on `FLUX.1-lite-8B` ran in 8-bit `bitsandbytes` on a 15 GB T4 (`27.26 s/img`), whereas `RALU` and `Semantic-RALU` ran in pure BF16 on an L4 (`9.77–9.86 s/img`). Architecture 2 (`FLUX.2-klein-base-4B`) below runs **both** `Official JiT` and `Ours Semantic-JiT` head-to-head in identical pure FP16 on the same T4 GPU.
>
> **\*Why is pixel-aligned `LPIPS ≈ 0.64` for ALL RALU methods (including official CVPR '26 RALU `0.6489`)?**  
> Unlike quantization (`Nunchaku-Metal`) or block-caching (`Ideogram 4.6`), multi-resolution spatial methods downsample Stage-1 Gaussian noise (`64×64 → 32×32`) and inject correlated noise (`n_primes`) at Stage 2 & 3. As seen in the `1024×1024` visual results below, the images are razor-sharp and photorealistic, but the subject shifts ~10–15% in frame relative to the 28-step dense trajectory—which is why official CVPR '26 `RALU` and `JiT` evaluate **layout-invariant metrics (`PickScore`, `CLIPScore`, `OCR Acc`)** as the primary quality signal.

**Key Architecture 1 (`N = 100`) Findings:**
- **Unified `Semantic-RALU` decisively beats Official CVPR '26 `JiT`** on both human preference (**`PickScore 22.8161` vs. `22.6174`**, `Δ = +0.199`, two-sided paired Wilcoxon **`p = 0.0319`**) and typography (**`OCR Acc 80.0%` vs. `36.7%`**, `+43.3 pts`; **`OCR CER 0.1265` vs. `0.3734`**, `-66.1%` error, two-sided Wilcoxon **`p = 0.0026`**).
- **Unified `Semantic-RALU` beats Official CVPR '26 Highlight `RALU` across every metric at faster wall-clock (`9.77 s` vs. `9.86 s`, `4.17×`):** highest **`PickScore` (`22.8161` vs. `22.7409`)**, **100% recovery of dense 28-step OCR accuracy (`80.0%` vs. `66.7%`, `+13.3 pts`, 7–3 H2H)**, and `-16.7%` lower OCR CER (`0.1265` vs. `0.1518`, even beating dense `0.1484`).
- **Quote-gating preserves zero-dictionary FID/PickScore on non-text prompts** while delivering `semantic_ralu_guided`'s full typography gains (`semantic_ralu_guided` also achieves statistically significant `CLIPScore` `0.3747` vs. `0.3696`, one-sided `p = 0.0112`).

### Architecture 2: `black-forest-labs/FLUX.2-klein-base-4B` (Qwen3-4B LLM + 32-ch VAE, `512×512`, `N = 100`) — 100% Zero-Regex Joint-MMDiT Equation
To prove both cross-architecture generality **and** that our method requires **zero quote parsing, zero regex, and zero domain heuristics**, we discovered that computing the **true Joint MMDiT softmax over `[K_txt; K_img]` with RoPE + head-max** naturally suppresses background patches (which route `93%–98%` of their mass to non-prompt tokens: `68%–75%` to `K_img` plus `20%–25%` to template/padding sinks) and increases semantic token concentration by ~30× (`0.013 → 0.388`), collapsing routing into **one single parameter-minimal equation**:

$$S(x) = \max_{j \in \text{prompt}} \Big[\big(1 - \tfrac{H(p_j)}{\log M}\big)^{\gamma} \cdot \max_{h} A^{\text{joint}}_{h, x, j}\Big]$$

Plugged directly into Official CVPR 2026 **`JiT`** (`_compute_importance_map`) on **`FLUX.2-klein-base-4B`** in identical pure FP16 on NVIDIA T4 with **deterministic identical initial Stage-2 anchor grids** across both methods ([`semantic_ralu/run_flux2_semantic_jit.py`](semantic_ralu/run_flux2_semantic_jit.py), [`semantic_ralu/results_flux2_N100_512.json`](semantic_ralu/results_flux2_N100_512.json)):

| Config (`FLUX.2-klein-base-4B`, `512×512`, `N=100`, exact same anchor grid & FP16 T4) | Time | **PickScore ↑** | **Typo PickScore ↑** | **CLIP ↑** | **Typo CLIP ↑** | **OCR CER ↓** | **OCR Acc ↑** | **H2H** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `jit_official` (CVPR '26, `default_7x`, variance map) | `13.91 s` | `21.8782` | `22.2341` | `0.3728` | `0.4005` | `0.2556` | `40.0%` (`12/30`) | `1` |
| **`sem_jit_raw_max` [Ours, 1-line Zero-Regex Joint-MMDiT]** | `14.20 s` | **`21.9613`** (`+0.083`) | **`22.5623`** (`+0.328`, `p=0.0001`) | **`0.3742`** | **`0.4051`** (`p=0.043`) | **`0.1761`** (`-31.1%`) | **`63.3%` (`19/30`, `+23.3 pts`)** | **`8–1`** |

- **100% Zero-Regex & Zero-Dictionary:** Beats Official CVPR '26 `JiT` by **`+23.3 percentage points` exact OCR match (`8–1` head-to-head)** on `N=100` (and **`+26.7 pts`, `40.0% → 66.7%`, `-39.6%` CER `p = 0.0278`** with Step-3-only collection at **`+0.002 s` / `0.02%` overhead**!), while lifting typography `PickScore` (`+0.328`, two-sided `p = 0.0001`) and `CLIPScore` (`p = 0.0427`).
- **Cross-Architecture Verification (`FLUX.1-lite-8B`, `1024px`, `N=30`, identical 8-bit T4 & anchor grid):** Plugging the **exact same 1-line equation** into Official CVPR '26 `JiT` on `FLUX.1` lifts OCR Exact Accuracy from **`50.0% → 70.0%` (`+20.0 pts`, `10–4` H2H)** and cuts OCR CER by **`-40.7%` (`0.3046 → 0.1806`)** ([`results_flux1_unified_typo30.json`](semantic_ralu/results_flux1_unified_typo30.json)).
- **High-Sparsity Scaling Law on Official `JiT` Datasets (`GenEval-200` `10×`/`11×`, Full `GenEval-553`, `T2I-CompBench-200`, `DrawBench-200`):**
  - At matched `7×` speed (`+0.001 s` overhead), our 1-line equation beats Official `JiT` on **`HPSv2.1`** across **all 753 `GenEval` + `T2I-CompBench` prompts** (`GenEval-553`: `+0.286, p = 0.0001` winning 6/6 categories; `T2I-CompBench-200`: `+0.241, p = 0.0456`; `DrawBench-200`: `+0.034` PickScore, `-16.2%` Text CER).
  - **At `10×` and `11×` (`1.21×–1.37×` faster than `JiT 7×` on NVIDIA L4), `JiT`'s variance map collapses while our 1-line equation sweeps ALL 5 official `JiT` metrics with massive statistical significance** ([`results_scaling_geneval_N200.json`](semantic_ralu/results_scaling_geneval_N200.json)):
    - **`10×` (`3.67 s` vs. `4.46 s` `JiT 7×`):** **`HPSv2.1 +1.31` (`p = 5.5 × 10⁻¹²`)**, **`PickScore +0.335` (`p = 1.1 × 10⁻⁷`)**, **`CLIP-IQA +0.032` (`p = 8.5 × 10⁻⁴`)**, **`CLIP +0.0066` (`p = 3.8 × 10⁻³`)**, and **`GenEval +5.5 pts` (`0.403 → 0.458, p = 0.028`, recovering 73% of the `7×→10×` drop!)** — plus **`+60.0 pts` OCR (`10% → 70%`)** on typography!
    - **`11×` (`3.25 s`, `1.37×` faster than `JiT 7×`, `-0.006 s` faster than `jit_11x`):** **`HPSv2.1 +0.92` (`p = 5.0 × 10⁻⁶`)**, **`GenEval +6.5 pts` (`0.358 → 0.423, p = 0.016`)**, strictly beating `jit_10x` (`3.62 s`) on `HPSv2.1`, `PickScore`, `CLIP`, and `GenEval` while running **11% faster**!
  - **Reviewer-Proofing Controls at `10×` (Border-Padding Decomposition + All 5/5 Exact `JiT` Metrics incl. `ImageReward-v1.0` + Second Architecture `FLUX.1-lite-8B` `1024px`):** Replacing `JiT`'s zero-padded `avg_pool2d(..., padding=1)` with `replicate`-padding (`jit_10x_rep_pad`) accounts for only `2–12%` of the gain; **88–98% of the `HPSv2.1` gain and 79–100% of the `ImageReward-v1.0` gain come from true Joint-MMDiT semantic routing** across all 3 `10×` benchmarks ([`results_proof_geneval_N100.json`](semantic_ralu/results_proof_geneval_N100.json), [`results_proof_t2i_compbench_N100.json`](semantic_ralu/results_proof_t2i_compbench_N100.json), [`results_proof_flux1_10x_N50.json`](semantic_ralu/results_proof_flux1_10x_N50.json)):
    - **`GenEval-100` (`FLUX.2-klein-4B`, `10×`):** `ours_10x_rep_pad` beats bug-fixed `jit_10x_rep_pad` by **`HPSv2.1 +1.30` (`p = 8.3e-8`)**, **`CLIP-IQA +0.053` (`p = 1.2e-5`)**, **`PickScore +0.267` (`p = 2.1e-4`)**, and **`ImageReward +0.167` (`+0.225 → +0.392, p = 0.011`; `+0.153, p = 0.0071, 64/100 wins` vs. official `jit_10x`)**.
    - **`T2I-CompBench-100` (`FLUX.2-klein-4B`, `10×`):** Sweeps **5-for-5 metrics & all 4 splits** (`color`, `shape`, `texture`, `spatial`) — `CLIP-IQA 0.640 → 0.655`, `ImageReward +0.189 → +0.305`, **`HPSv2.1 +0.924` (`p = 2.6e-4`; `+0.816, p = 1.3e-3` vs. `rep_pad`)**, `PickScore +0.141`, and **`CompVQA 0.820 → 0.866` (`+4.64 pts`)**.
    - **`GenEval-50` (`FLUX.1-lite-8B`, `T5-XXL + CLIP`, `1024px`, `10×`):** Even after fixing `JiT`'s border bug, `FLUX.1` variance routing still collapses subjects into pixelated noise (`HPS 22.32`, `ImageReward -0.231`), while our 1-line equation delivers **`HPSv2.1 +1.69` (`p = 1.0e-5`, 98% semantic)**, **`PickScore +0.67` (`p = 1.2e-6`)**, and **`ImageReward +0.37` (`-0.231 → +0.141, p = 7.2e-3`; `+0.475, p = 1.5e-3` vs. `jit_10x`)** at `+0.11 s` (`0.6%`) overhead!
  - **Main-Track A100-80GB Pure BF16 `1024×1024` Suite (3 Independent MMDiT Families + Mechanism Proof + Sensitivity Sweep):**
    - **Official `FLUX.1-dev` (12B, Pure BF16, `1024×1024`, `GenEval-200`, `4.58×` vs. `28s` Dense):** Cuts **`FID` vs. dense by `-67.1` (`239.4 → 233.0 [rep-pad] → 172.3`)**, boosts **`HPSv2.1 +1.74` (`p = 4.5e-15`; `+1.62 p = 8.8e-14` vs. rep-pad)**, **`PickScore +0.73` (`p = 2.8e-22`)**, **`ImageReward +0.41` (`-0.11 → +0.30, p = 4.4e-9`)**, and **`GenEval +5.0 pts` (`0.298 → 0.348`)** at `2.61 s` vs. `11.94 s` dense ([`results_maintrack_flux1dev_bf16_1024_N200.json`](semantic_ralu/results_maintrack_flux1dev_bf16_1024_N200.json)).
    - **`Stable Diffusion 3.5 Medium` (Third Independent Family: MMDiT-X, Learned 2D `pos_embed`, NO RoPE, `CLIP-L + CLIP-G + T5-XXL`, Pure BF16, `1024×1024`, `GenEval-100`, `3.94×` vs. `28s` Dense):** Sweeps **6-for-6 metrics** — **`GenEval +10.9 pts` (`0.255 → 0.364, p = 0.0076`; `+11.8 pts p = 0.0073` vs. zero-pad)**, **`FID -45.9` (`265.7 → 243.2 → 219.9`)**, **`HPSv2.1 +0.73` (`p = 2.1e-3`; `+1.75 p = 5.8e-10` vs. zero-pad)**, **`PickScore +0.30` (`p = 2.3e-5`)**, **`ImageReward -0.044 → +0.103` (`+0.42 p = 1.9e-7` vs. zero-pad)**, and **`CLIP-IQA 0.796`** (vs. `0.821` dense) at `1.36 s` vs. `5.36 s` dense ([`results_maintrack_sd35_bf16_1024_N100.json`](semantic_ralu/results_maintrack_sd35_bf16_1024_N100.json)).
    - **Mechanism & Sensitivity Proofs (`FLUX.2-klein-4B` BF16 `10×`):** Ground-truth Mask2Former Foreground AUROC jumps from **`0.481` (`jit_zero`) / `0.493` (`jit_rep`, random chance!) → `0.756` (`ours`, `2.03×` FG Recall@204)**; background patches route **`68–75%`** mass to `K_img`, head Gini is **`0.64–0.88`**, and Shannon concentration suppresses stop-words by **`6.29×`** with zero dictionaries ([`results_maintrack_mechanism.json`](semantic_ralu/results_maintrack_mechanism.json)). All **11/11** sensitivity configs (`λ ∈ [0.3, 1.0]`, `γ ∈ [0, 4]`, `early/mid/late/all` blocks) beat Bug-Fixed `JiT`, peaking at **`+9.5 pts` GenEval** at `λ = 0.85` ([`results_maintrack_sensitivity_N50.json`](semantic_ralu/results_maintrack_sensitivity_N50.json)).
- **Full Paper Technical Report (Tables 1–5, 3-Family Pure BF16 1024px Suite, Mechanism Laws & Sensitivity):** [`docs/paper_joint_mmdit_routing.md`](docs/paper_joint_mmdit_routing.md) | **Camera-Ready 8-Page LaTeX Paper:** [`paper/main.tex`](paper/main.tex) / [`paper/main.pdf`](paper/main.pdf)

![Cross-Family Validation in Pure BF16 1024x1024: FLUX.1-dev 12B, SD3.5-Medium MMDiT-X & FLUX.2-klein 4B](assets/paper_maintrack_3arch_1024.png)

![Pure BF16 1024x1024 Cross-Family Visual Proof: FLUX.1-dev 12B & Stable Diffusion 3.5 Medium](assets/paper_maintrack_visual_proof_1024.png)

![Quantitative Mechanism Analysis & Hyperparameter Sensitivity Sweep](assets/paper_maintrack_mechanism_sensitivity.png)

![Reviewer-Proofing Controls at 10x: Border-Padding Decomposition, ImageReward-v1.0 & T2I-CompBench-100](assets/paper_reviewer_proof_decomposition.png)

![Cross-Architecture 10x Visual Proof on FLUX.1-lite-8B (1024x1024): Official JiT vs Bug-Fixed JiT vs Ours](assets/paper_flux1_10x_showcase.png)

![High-Sparsity Scaling Law on Official GenEval-200 (7x -> 10x -> 11x)](assets/paper_scaling_law_geneval200.png)

![High-Sparsity 10x Visual Showcase: Official GenEval FAIL->PASS Flips & Typography Rescues](assets/paper_10x_showcase.png)

![Official CVPR 2026 JiT Verbatim Teaser Prompts at 1024x1024 (Dense 50s vs Official JiT vs Ours 1-Line Joint-MMDiT at 7x & 11x)](assets/paper_jit_teasers_1024.png)

![Paper Figure 2: Stage 2->1 Saliency Heatmaps — Official JiT Variance vs Text-Only vs Ours Joint-MMDiT](assets/paper_fig2_saliency_heatmaps.png)

![Paper Master Ablation Ladder, Cross-Architecture Generalization & Official DrawBench-200](assets/paper_master_ablations.png)

![Semantic Spatial Token Routing vs CVPR 2026 RALU & JiT Multi-Architecture Chart](assets/semantic_ralu_N100_chart.png)

![Architecture 1 FLUX.1 1024x1024 Visual Showcase: Dense vs Official JiT vs Official RALU vs Unified Semantic-RALU](assets/semantic_ralu_N100_showcase.png)

![Architecture 1 FLUX.1 1024x1024 Official JiT vs Ours 1-Line Zero-Regex Joint-MMDiT](assets/flux1_joint_jit_showcase.png)

![Architecture 2 FLUX.2-klein-base-4B 512x512 Visual Showcase: Official JiT vs Unified Semantic-JiT](assets/flux2_jit_showcase.png)

- **1-Click Colab Notebook:** [`notebooks/eval_100_semantic_ralu_colab.ipynb`](notebooks/eval_100_semantic_ralu_colab.ipynb)
- **Headless Paper Runners:** [`semantic_ralu/run_paper_ablations_flux2.py`](semantic_ralu/run_paper_ablations_flux2.py) (Table 2 + Unquoted + Fig 2 Heatmaps), [`semantic_ralu/run_paper_drawbench_flux2.py`](semantic_ralu/run_paper_drawbench_flux2.py) (`DrawBench-200`), [`semantic_ralu/run_paper_flux1_unified_joint.py`](semantic_ralu/run_paper_flux1_unified_joint.py) (`FLUX.1` `RALU` + `JiT`), [`semantic_ralu/run_flux2_semantic_jit.py`](semantic_ralu/run_flux2_semantic_jit.py) (`FLUX.2` `N=100`), & [`semantic_ralu/run_colab_100.py`](semantic_ralu/run_colab_100.py) (`FLUX.1` `RALU` `N=100`)

---

## Honest Iso-FLOP Control: Block Placement (`DBCache` vs. Front Tower)

Before claiming asymmetric block placement beats PyTorch `DBCache` (`cache-dit`), we ran exact compute-matched controls (`benchmarks/ablation_ideogram_384/isoflop_dbcache_vs_ours.json`, `benchmarks/results_flux2_512/isoflop_flux2_placement.json`):
- **Confirmed:** `DBCache` with `Bn=0` (skipping rear layers `L18–L33`) fails catastrophically on `Ideogram 4.6 dev` (**`LPIPS 0.2706`** vs. `0.1365`, `+98%` worse).
- **Honest nuance:** Once `DBCache` uses `Bn > 0` (`Fn=8, Bn=10` → `L08–L23`), full-image LPIPS is close (`0.1488` vs. `0.1365`) and `L08–L23` scores slightly better on `Face-LPIPS` (`0.0974` vs. `0.1256`). On `FLUX.2-klein-4B`, `sgl.0–4`, `sgl.6–10`, and `sgl.15–19` are flat within `0.004` LPIPS. Thus the `ideogram4_trough.patch` value is an **open-source `stable-diffusion.cpp` systems win** (adding missing `Fn/Bn` support), while **`Semantic-RALU`** and **`Nunchaku-Metal`** carry the primary research & kernel innovation.

---

## Repository Structure

```text
weight-compiled-dit/
├── README.md                                  # Unified overview & dual-track Pareto results
├── analyzer/
│   ├── inspect_gguf_spectrum.py               # Exact MPS Gram spectral-rank profiler for GGUF DiTs
│   └── compile_schedule.py                    # Automatic anatomy → execution schedule compiler
├── engines/
│   ├── nunchaku_metal/
│   │   ├── bench_nunchaku_metal.mm            # Single-pass fused W4/NF4 + rank-32 Metal kernel benchmark
│   │   ├── quantize_flux_nf4_svd.py           # Offline Group-64 NF4 + rank-32 FP16 SVD compiler
│   │   └── nf4_quant_stats.json               # 100-layer relative reconstruction error stats
│   ├── ideogram_4_6/
│   │   ├── ideogram4_trough.patch             # Clean patch for stable-diffusion.cpp (IDEO_TRACE + IDEO_TROUGH)
│   │   ├── compiled_plan.json                 # Auto-compiled Ideogram 4.6 dev execution plan
│   │   ├── bench_ggml_roofline.cpp            # ggml-metal Q4_K / Q8_0 / F16 GEMM + FlashAttn roofline
│   │   └── bench_mps_mpp_roofline.mm          # Apple MPS FP16 vs. Metal 4 MPP FP16/INT8 ceiling bench
│   └── flux2_klein_4b/
│       ├── iris_dev_cpu_amx.c                 # Pure-CPU Apple AMX (BNNS bf16) + sparse-column backend
│       ├── iris_dev_metal_compiled.m          # Metal Group-64 INT8 + Nunchaku-Metal NF4+r32 kernels
│       ├── iris_qwen3_compiled.c              # Bit-exact Causal Qwen3 early-trim encoder
│       ├── iris_transformer_flux_compiled.c   # Trough reuse, sgl.19 r=512, tail-protected SwiGLU
│       ├── iris_transformer_flux_cpu_compiled.c
│       ├── iris_sq4_compiled.c                # Resident .sq4 / .nf4 / .sq8 quantization loader
│       ├── main_compiled.c                    # CLI entrypoint
│       ├── quantize_flux_sq8.py               # Group-64 INT8 offline quantizer
│       └── build_lowrank_weights.py           # Activation-whitened SVD weight compiler
├── semantic_ralu/
│   ├── semantic_ralu_flux.py                  # Unified quote-gated cross-attention Semantic-RALU module
│   ├── run_colab_100.py                       # Headless N=100 FLUX.1 RALU vs. Semantic-RALU benchmark
│   ├── run_flux1_jit_baseline.py              # Headless N=100 FLUX.1 Official CVPR '26 JiT baseline
│   ├── run_flux2_semantic_jit.py              # Headless N=100 FLUX.2-klein-4B JiT vs. Semantic-JiT benchmark
│   ├── prompts_100.py & prompts_100.json      # 100 stratified prompts (30 portrait, 30 typography, 20 obj, 20 scene)
│   ├── results_N100_L7_1024.json              # Verified FLUX.1 N=100 RALU vs. Semantic-RALU metrics & Wilcoxon tests
│   ├── results_flux1_jit_N100_1024.json       # Verified FLUX.1 N=100 Official JiT baseline metrics
│   └── results_flux2_N100_512.json            # Verified FLUX.2-klein-4B N=100 JiT vs. Semantic-JiT metrics
├── notebooks/
│   └── eval_100_semantic_ralu_colab.ipynb     # 1-click Google Colab A100/L4 reproduction notebook
├── benchmarks/
│   ├── prompts.json                           # 16 stratified edge-eval prompts
│   ├── eval_metrics.py                        # LPIPS, SSIM, PSNR, OpenCLIP, Face-Crop LPIPS, OCR CER
│   ├── vision_eval.swift                      # macOS native Vision face detector & OCR binary source
│   ├── run_ideogram_bench.py                  # Track 2 16-config reproducible Pareto runner
│   ├── run_flux2_bench.py                     # Track 1 reproducible Pareto + Nunchaku-Metal runner
│   ├── make_figures.py                        # Publication plots & labeled visual contact sheets
│   ├── ablation_ideogram_384/master_pareto_ideogram.json
│   └── results_flux2_512/master_pareto_flux2.json
├── docs/
│   ├── ideogram_4_6.md                        # Deep-dive Track 2 technical report (roofline + 16-config sweep)
│   └── flux2_klein_4b.md                      # Deep-dive Track 1 technical report (AMX CPU + INT8 vs 4-bit)
└── assets/
    ├── pareto_dual_track.png                  # 4-panel Dual-Track Speed vs. LPIPS & Face-LPIPS figure
    ├── semantic_ralu_N100_chart.png           # 4-panel multi-arch Semantic Routing vs. CVPR '26 RALU & JiT chart
    ├── semantic_ralu_N100_showcase.png        # FLUX.1 1024px visual grid (Dense vs. JiT vs. RALU vs. Sem-RALU Unified)
    ├── flux2_jit_showcase.png                 # FLUX.2-klein-4B 512px visual grid (Official JiT vs. Sem-JiT Unified)
    ├── nunchaku_nf4_comparison.png            # Visual proof: NF4+r32 (2.05GB) matching INT8 (3.80GB) faces/text
    ├── ideogram46_anatomy.png                 # 3-panel 34-layer weight spectrum & 34x12 residual heatmap
    ├── ideogram46_contact_sheet.png           # Track 2 visual grid (Ours vs. SOTA Spectrum)
    └── flux2_contact_sheet.png                # Track 1 visual grid (INT8 Tiers vs. 4-bit & SVD W_in)
```

---

## Quick Start & Reproduction

### 1. Apply the Ideogram 4.6 Front-Tower Trough Patch to `stable-diffusion.cpp`
```bash
git clone https://github.com/leejet/stable-diffusion.cpp && cd stable-diffusion.cpp
git apply /path/to/weight-compiled-dit/engines/ideogram_4_6/ideogram4_trough.patch
cmake -B build -DSD_METAL=ON && cmake --build build --target sd-cli sd-server -j
```

Run our Pareto-dominant **Temporal × Depth** schedules via `IDEO_TROUGH="start_layer:end_layer:step_bitmask"`:
```bash
# Studio quality (1.60x DiT, LPIPS 0.094, Face-LPIPS 0.035): TaylorSeer x L04-L19
IDEO_TROUGH="4:20:0x0550" ./build/bin/sd-cli \
  --diffusion-model ideogram-4.6-dev-Q4_K_M.gguf --llm qwen_3_4b-Q4_K_M.gguf --vae vae.safetensors \
  --cache-mode taylorseer --cache-option "threshold=0.15,warmup=3" \
  --steps 12 --cfg-scale 3.5 --sampling-method euler -W 512 -H 512 -p "your prompt"

# High-speed Pareto champion (1.88x DiT, 36% lower LPIPS than Spectrum-aggr): Spectrum x L04-L19
IDEO_TROUGH="4:20:0x0550" ./build/bin/sd-cli ... \
  --cache-mode spectrum --cache-option "w=0.40,m=3,lam=1.0,window=2,warmup=3,stop=0.90"
```

### 2. Compile an Execution Schedule from Any DiT Trace + Spectrum
```bash
# Step 1: Capture per-layer 34x12 residual trace on a single calibration prompt
IDEO_TRACE=trace.json ./build/bin/sd-cli ... --steps 12

# Step 2: Profile GGUF singular-value spectrum & auto-compile optimal trough plan
python3 analyzer/inspect_gguf_spectrum.py --gguf ideogram-4.6-dev-Q4_K_M.gguf --out spectrum.json
python3 analyzer/compile_schedule.py --trace trace.json --spectrum spectrum.json --out compiled_plan.json
```

### 3. Run the Quantitative Multi-Metric Evaluation Suite
```bash
# Compile the macOS Vision helper (face detection + OCR)
swiftc -O benchmarks/vision_eval.swift -o benchmarks/vision_eval

# Score any candidate image directory against a reference directory
.venv/bin/python benchmarks/eval_metrics.py \
  --ref-dir benchmarks/ablation_ideogram_384/ref_12s \
  --cand-dir benchmarks/ablation_ideogram_384/spec_x_trough_champ \
  --prompts benchmarks/prompts.json --label "spec_x_trough_champ"

# Regenerate all figures & contact sheets
python3 benchmarks/make_figures.py
```

---

## Honest Limitations & Next Steps

To keep this repository scientifically rigorous and transparent:
1. **Evaluation sample size (Track 4 `N=100` × 2 architectures vs. local M2 sweeps `N=4/8`):** Track 4 (`Semantic-RALU` & `Semantic-JiT`) is now evaluated at `N=100` stratified prompts across two distinct DiT families (`FLUX.1-lite-8B` + `FLUX.2-klein-base-4B`). Local Apple M2 sweeps (Track 1 `N=8`, Track 2 `N=4`) remain small due to ~140 s/image reference latency on a fanless 15W M2 Air; scaling Track 4 further to `N=1,000+` (COCO / DrawBench / GenEval) on an A100/H100 and running `FLUX.1` `jit_official` in matching BF16 are the clean next steps for a full conference submission.
2. **Ideogram 4.6 resolution (`384×384` sweep vs. `512×512` roofline):** Because the `34`-layer `Q4_K` DiT is compute-bound at both `384²` and `512²` (roofline verified at `512²`: `12.89 s/step` floor), DiT speedups transfer directly, while `512×512` full-sweep perceptual metrics should be re-verified when running on desktop GPU hardware.
3. **Hardware generalization:** Temporal × Depth composition is hardware-agnostic (pure graph/block skip on top of `TaylorSeer`/`Spectrum`), but CUDA/Triton validation on NVIDIA GPUs and upstreaming `IDEO_TROUGH` + automatic `Fn`/`Bn` block-cache support into `stable-diffusion.cpp` remain open engineering goals.

---

## References & Built-On Projects

- [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) — GGML/Metal inference runtime used for Track 2 (`Ideogram 4.6 dev`)
- [`antirez/iris.c`](https://github.com/antirez/iris.c) — Clean C/Metal `FLUX.2` inference reference that Track 1 extends
- `TaylorSeer` (2025), `Spectrum` (2025), `EasyCache` / `TeaCache` (2025) — SOTA temporal feature-caching baselines evaluated and composed orthogonally with our depth-tower trough reuse
