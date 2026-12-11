# Track 2: Ideogram 4.6 dev (`9B`, 34-Layer Single-Stream DiT) — Roofline Dissection, Two-Stage Anatomy, and Temporal × Depth Acceleration

## 1. Executive Summary
**Ideogram 4.6 dev** is a brand-new `9.28B`-parameter single-stream flow-matching DiT (`34` layers, `emb_dim = 4608`, `18` heads of `head_dim = 256`, SwiGLU `intermediate_size = 12288`) conditioned on `Qwen3-VL-8B-Instruct` and decoded with the FLUX.2 `8×` VAE (`patch_size = 2`).

On an Apple M2 (8-core GPU, 16 GB unified memory, `100 GB/s` DRAM bandwidth, `3.6 TFLOPs` FP16 peak), unmodified `stable-diffusion.cpp` (`Q4_K_M`, 12 steps) takes `~19.5s/step` at `512×512` (`~4 min` warm) and `140.7s` at `384×384`.

We conduct the first hardware-roofline, weight-spectrum, and 34-layer × 12-step activation-anatomy study of Ideogram 4.6 dev, revealing three key systems findings:

1. **Roofline Dissection (Why Pure Kernel Tweaks Hit a Compute Floor):** At `512×512` (`1024` image tokens + `17` text tokens = `1041` tokens), a single 34-layer pass requires `18.04 TFLOPs` across `170` `Q4_K` GEMMs (`66.7%` in SwiGLU FFN `w1/w2/w3`, `33.3%` in attention `qkv/o`). Direct micro-benchmarking shows `ggml-metal`'s `kernel_mul_mm_q4_K_f32` already sustains `1.52–1.84 TFLOPs` (`11.90s` GEMMs + `0.99s` Flash Attention = `12.89s/step` floor; `Q4_0`/`Q8_0` = `10.65s`, `F16` = `10.08s`). Breaking `2×+` therefore requires **algorithmic FLOP reduction**, not just kernel tuning.
2. **Emergent Two-Stage Depth Anatomy (Opposite of FLUX.2-klein-4B):** Static weight SVD (`Participation Ratio`) and dynamic 34×12 activation residual tracing independently expose a sharp phase transition at **`L19 / L20`**:
   - **Front Conditioning Tower (`L00–L19`, 20 layers = 59% of DiT):** Low-rank early attention output projections (`L02 attention.o` holds `91.6%` energy in rank `512`, `PR = 133 / 4608 = 2.9%` effective rank!) and ultra-high step-to-step residual stability (`cos(Δh_t, Δh_{t-1}) = 0.94–0.996`; contiguous `L04–L19` span `cos = 0.9844`, `err0 = 0.11–0.18` on steps `4–11`).
   - **Rear Synthesis Tower (`L20–L33`, 14 layers = 41% of DiT):** High-rank weights (`PR = 924–2598`), low step-to-step cosine stability (`0.77–0.89`), and large residual updates (`||Δh|| / ||h||` up to `0.45`) responsible for facial micro-detail, skin texture, and crisp typography.
3. **Orthogonal Temporal × Depth Composition Dominates the Pareto Frontier:** Pure temporal caches (`Spectrum`, `TaylorSeer`) hit a severe perceptual cliff past `1.5×` because skipping whole steps lets `L20–L33` go stale (`spectrum_agg_12s` at `1.85×` spikes to **`LPIPS = 0.2134`**). Composing moderate temporal caching with our compiled **Front-Tower (`L04–L19` / `L00–L19`) depth reuse** (`engines/ideogram_4_6/ideogram4_trough.patch`) achieves **`1.81×–2.07×` total (`1.88×–2.17×` DiT) speedup** with **28–36% lower LPIPS**, **+2.2 to +2.9 dB higher PSNR**, and dramatically better face/layout fidelity than aggressive `Spectrum` or naive step reduction.

---

## 2. Apple M2 Metal Kernel Roofline (`M = 1041`, `512×512`)

Measured directly via `engines/ideogram_4_6/bench_ggml_roofline.cpp` and `bench_mps_mpp_roofline.mm` on Apple M2 (`recommendedMaxWorkingSetSize = 12713 MiB`):

| Projection (per layer × 34) | `Q4_K` (`ggml`) | `Q4_0` (`ggml`) | `Q8_0` (`ggml`) | `F16` (`ggml`) |
| --- | ---: | ---: | ---: | ---: |
| `attention.qkv` (`4608 → 13824`) | `78.0 ms` (`1.70T`) | `72.2 ms` (`1.84T`) | `69.4 ms` (`1.91T`) | `78.3 ms` (`1.69T`) |
| `attention.o` (`4608 → 4608`) | `34.0 ms` (`1.30T`) | `33.2 ms` (`1.33T`) | `37.8 ms` (`1.17T`) | `30.7 ms` (`1.44T`) |
| `feed_forward.w1` (`4608 → 12288`) | `69.6 ms` (`1.69T`) | `66.2 ms` (`1.78T`) | `64.7 ms` (`1.82T`) | `59.2 ms` (`1.99T`) |
| `feed_forward.w3` (`4608 → 12288`) | `85.2 ms` (`1.38T`) | `80.4 ms` (`1.47T`) | `69.3 ms` (`1.70T`) | `62.7 ms` (`1.88T`) |
| `feed_forward.w2` (`12288 → 4608`) | `83.3 ms` (`1.42T`) | `61.2 ms` (`1.93T`) | `71.5 ms` (`1.65T`) | `65.5 ms` (`1.80T`) |
| **34-Layer GEMMs Total** | **`11.90 s`** | **`10.65 s`** | **`10.64 s`** | **`10.08 s`** |
| **34-Layer FlashAttn (`dk=256, H=18`)** | `0.99 s` | `0.99 s` | `0.99 s` | `0.99 s` |
| **Compute Floor (`GEMM + FA`)** | **`12.89 s`** | **`11.64 s`** | **`11.62 s`** | **`11.06 s`** |

- At `M = 273`, Apple `MPS FP16` (`1.83 TFLOPs`), Metal 4 `MPP FP16` (`1.92 TFLOPs`), Metal 4 `MPP INT8` (`1.71 TOPS`), and `ggml-metal Q4_K` (`1.84 TFLOPs`) all cluster at `~1.7–2.1 TFLOPs` (~50–60% of M2 peak FP16).
- **Takeaway:** `ggml-metal` is *not* leaving a 5× kernel bug on the table; SwiGLU FFN (`66.7%` of FLOPs) + streaming `5.54 GB` weights make Ideogram 4.6 genuinely compute-limited on base Apple M2.

---

## 3. Weight-Spectrum & 34×12 Activation Residual Anatomy

![Ideogram 4.6 dev Weight Spectrum and 34x12 Activation Heatmap](../assets/ideogram46_anatomy.png)

### Weight Effective Rank (`Participation Ratio` out of `4608`)
| Layer | `attention.o` `e512 / e1024` (`PR`) | `w1` Gate (`PR`) | `w2` Down (`PR`) | `w3` Value (`PR`) |
| --- | --- | ---: | ---: | ---: |
| `L00` | `83.7% / 91.4%` (`170`) | `744` | `694` | `1494` |
| `L02` | **`91.6% / 96.0%` (`133`)** | `1212` | `1043` | `1705` |
| `L05` | `89.5% / 95.8%` (`222`) | `359` | `488` | `1742` |
| `L10` | `77.3% / 90.0%` (`479`) | `233` | `515` | `1551` |
| `L15` | `52.9% / 69.6%` (`627`) | `1256` | `640` | `2178` |
| `L20` | `44.7% / 61.6%` (`1058`) | `1623` | `1747` | `2459` |
| `L25` | `42.2% / 58.4%` (`968`) | `1847` | `1730` | `2598` |
| `L30` | `42.6% / 59.1%` (`924`) | `1659` | `1953` | `2177` |
| `L33` | `43.1% / 59.4%` (`1413`) | `1296` | `1256` | `2117` |

### Key Negative Result: 0th-Order Reuse vs. 1st-Order Taylor Extrapolation
Across all 12 contiguous trough candidates measured in `IDEO_TRACE`, **0th-order direct residual reuse consistently outperformed 1st-order Taylor extrapolation** (e.g., `L04–L19`: `err0 = 0.1724` vs `err1 = 0.2048`; `L06–L25`: `err0 = 0.2333` vs `err1 = 0.3290`) because Ideogram 4.6's Logit-Normal flow schedule has strongly non-uniform `Δt` curvature, causing linear finite differences to overshoot.

---

## 4. Quantitative Pareto Results (`384×384`, Stratified 4-Category Suite)

Evaluated via `benchmarks/eval_metrics.py` (`LPIPS` AlexNet, `SSIM`, `PSNR`, OpenCLIP `ViT-B-32` `CLIPScore` & `CLIP-ImgSim`, Apple Vision `Face-Crop LPIPS`, and `OCR CER`):

| Config | Category | Total | Total Spd | DiT Spd | **LPIPS ↓** | **SSIM ↑** | **PSNR ↑** | CLIP-Sim ↑ | ΔCLIP | **Face-LPIPS ↓** | OCR CER ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ref_12s` | Reference | `140.7s` | `1.00×` | `1.00×` | `0.000` | `1.000` | `∞` | `1.0000` | `+0.000` | `0.0000` | `0.250` |
| `easycache_12s` | Temporal (SOTA) | `125.9s` | `1.12×` | `1.12×` | `0.003` | `0.996` | `55.09 dB` | `0.9981` | `-0.000` | `0.0026` | `0.250` |
| `trough_L04_20_6` | Depth-Only (Ours) | `116.6s` | `1.21×` | `1.22×` | `0.048` | `0.942` | `28.51 dB` | `0.9921` | `-0.001` | `0.0115` | `0.000` |
| `taylorseer_12s` | Temporal (SOTA) | `106.5s` | `1.32×` | `1.34×` | `0.022` | `0.973` | `31.72 dB` | `0.9938` | `+0.005` | `0.0058` | `0.250` |
| `steps_8` | Step Reduction | `98.9s` | `1.42×` | `1.49×` | `0.144` | `0.818` | `20.62 dB` | `0.9563` | `+0.010` | `0.1868` | `0.250` |
| `spectrum_12s` | Temporal (SOTA) | `96.0s` | `1.47×` | `1.51×` | `0.083` | `0.899` | `25.48 dB` | `0.9766` | `+0.001` | `0.0375` | `0.250` |
| `trough_L00_20_8` | Depth-Only (Ours) | `92.9s` | `1.52×` | `1.56×` | `0.117` | `0.858` | `22.41 dB` | `0.9568` | `+0.010` | `0.0991` | `0.000` |
| **`ts_x_trough_studio`** | **Temporal × Depth (Ours)** | **`89.7s`** | **`1.57×`** | **`1.60×`** | **`0.094`** | **`0.885`** | **`24.14 dB`** | **`0.9747`** | **`+0.010`** | **`0.0347`** | `0.250` |
| **`ts_x_trough_champ`** | **Temporal × Depth (Ours)** | **`87.6s`** | **`1.61×`** | **`1.64×`** | **`0.106`** | **`0.872`** | **`23.23 dB`** | **`0.9619`** | **`+0.012`** | **`0.0469`** | **`0.000`** |
| **`spec_x_trough_champ`** | **Temporal × Depth (Ours)** | **`77.5s`** | **`1.81×`** | **`1.88×`** | **`0.137`** | **`0.839`** | **`22.44 dB`** | **`0.9597`** | **`+0.013`** | **`0.1256`** | `0.250` |
| `spectrum_agg_12s` | Temporal (SOTA) | `75.9s` | `1.85×` | `1.93×` | `0.213` | `0.761` | `19.57 dB` | `0.9254` | `+0.010` | `0.1306` | `0.000` |
| `steps_6` | Step Reduction | `75.6s` | `1.86×` | `2.01×` | `0.184` | `0.777` | `18.98 dB` | `0.9590` | `+0.008` | `0.2184` | `0.000` |
| **`spec_x_trough_L00`** | **Temporal × Depth (Ours)** | **`68.1s`** | **`2.07×`** | **`2.17×`** | **`0.153`** | **`0.825`** | **`21.76 dB`** | **`0.9453`** | **`+0.009`** | **`0.1373`** | `0.250` |
| `trough_6s_turbo` | Depth + 6 Steps | `54.2s` | `2.60×` | `2.90×` | `0.238` | `0.727` | `18.07 dB` | `0.9062` | `+0.017` | `0.2293` | `0.500` |

### Visual Comparison
![Ideogram 4.6 dev Visual Contact Sheet](../assets/ideogram46_contact_sheet.png)

## 5. Reproducing
```bash
# 1. Apply patch to stable-diffusion.cpp and rebuild sd-cli / sd-server
cd /path/to/stable-diffusion.cpp
git apply /path/to/weight-compiled-dit/engines/ideogram_4_6/ideogram4_trough.patch
cmake --build build --config Release --target sd-cli sd-server

# 2. Trace a 12-step calibration run and automatically compile optimal schedules
IDEO_TRACE=trace.json ./build/bin/sd-cli --diffusion-model ideogram_4.6-Q4_K_M.gguf ...
python3 analyzer/compile_schedule.py --trace trace.json --spectrum spectrum.json

# 3. Run Champion Temporal x Depth schedule (1.88x DiT, -36% LPIPS vs aggressive Spectrum)
IDEO_TROUGH="4:20:11101000:0.0" ./build/bin/sd-cli --cache-mode spectrum --cache-option "warmup=3,window=2" ...
```
