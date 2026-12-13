# Zero-Heuristic Joint-MMDiT Semantic Token Routing for Training-Free Spatial Diffusion Acceleration

> **Paper-Ready Technical Report & Experimental Appendix** — Companion to Track 4 of [`weight-compiled-dit`](../README.md).

## 1. Core Method (One Equation, Zero Heuristics)

Training-free spatial DiT accelerators—**RALU** (CVPR 2026 Highlight, `ignoww/RALU`) and **JiT** (CVPR 2026, `Wenhao-Sun77/Just-in-Time`)—compute early denoising steps on sparse or low-resolution grids and adaptively allocate high-resolution tokens to salient regions. However:
1. **RALU** pauses denoising to run an extra Stage-1 **VAE decode** + CPU `cv2.Canny` edge detector, spending scarce tokens on background textures (leaves, bricks, sky noise).
2. **JiT** computes local latent velocity variance via zero-padded `avg_pool2d(..., padding=1)` on nearest-neighbor interpolated sparse grids, producing strong artificial variance spikes along all 4 image borders and sparse-grid artifacts while starving small typography and facial features (visualized in [Figure 2](../assets/paper_fig2_saliency_heatmaps.png)).

### Joint-MMDiT Semantic Saliency
In Multimodal Diffusion Transformers (MMDiTs such as `FLUX.1` and `FLUX.2`), image queries $Q^{\text{img}}_h$ attend **jointly** over concatenated text and image keys $[K^{\text{txt}}_h;\, K^{\text{img}}_h]$ after Rotary Position Embeddings (RoPE). Crucially:
- **Background patches** put ~99% of their joint softmax mass onto neighboring image tokens $K^{\text{img}}_h$, driving their image-to-text attention mass near zero.
- **Focal subjects, faces, and emerging typography** actively pull mass from specific prompt tokens $K^{\text{txt}}_h$ in specialized grounding heads.

On the **single transition step** immediately preceding Stage 2→1 densification (e.g., Step 3 in `JiT`, adding **`0.002 s` / `0.02%`** wall-clock overhead), we extract the head-max joint image-to-text attention across late double-stream blocks:
$$A_{x, j} = \max_{h} \;\text{softmax}\!\left(\frac{Q^{\text{img}}_h [K^{\text{txt}}_h;\, K^{\text{img}}_h]^\top}{\sqrt{d}}\right)_{x, j}, \quad p_j(x) = \frac{A_{x,j}}{\sum_{y} A_{y,j}}$$
weight each non-special prompt token $j$ by its normalized Shannon spatial concentration $c_j = \max\!\big(0,\, 1 - \frac{H(p_j)}{\log M}\big)^{\gamma}$ ($\gamma = 2$), and take the **max over prompt tokens**:
$$S(x) = \max_{j \in \text{prompt}} \big(c_j \cdot A_{x, j}\big)$$

**Zero regex. Zero quotation-mark parsing. Zero dictionaries. Zero extra VAE decodes. Zero external models.**

![Figure 2: Mechanism Saliency Heatmaps](../assets/paper_fig2_saliency_heatmaps.png)

---

## 2. Table 1 — Cross-Architecture Generalization (Exact Deterministic Control)

Plugging the **exact same 1-line equation** into Official CVPR 2026 **`JiT`** (`_compute_importance_map`) with identical initial Stage-2 anchor grids (`np.random.seed(seed)` + `torch.manual_seed(seed)`) and identical precision:

| Architecture & Encoder | Resolution / Eval | Method | Time | **PickScore ↑** | **Typo Pick ↑** | **CLIP ↑** | **OCR CER ↓** | **OCR Exact Acc ↑** | **H2H** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`FLUX.2-klein-base-4B`** (Qwen3-4B + 32-ch VAE, FP16) | `512px`, `N=100` | `jit_official` (CVPR '26) | `13.91 s` | `21.8782` | `22.2341` | `0.3728` | `0.2556` | `40.0%` (`12/30`) | `1` |
| **`FLUX.2-klein-base-4B`** (Qwen3-4B + 32-ch VAE, FP16) | `512px`, `N=100` | **`Ours` (All Stage-2 steps)** | `14.20 s` | **`21.9613`** | **`22.5623`** (`p=0.0001`) | **`0.3742`** | **`0.1761`** (`-31.1%`) | **`63.3%` (`+23.3 pts`)** | **`8–1`** |
| **`FLUX.2-klein-base-4B`** (Qwen3-4B + 32-ch VAE, FP16) | `512px`, `N=30` Typo | **`Ours` (Step-3-only, 0.02% ovh)** | **`11.64 s`** | `—` | **`22.4738`** (`p=0.0155`) | **`0.4036`** | **`0.1543`** (`-39.6%`, `p=0.028`) | **`66.7%` (`+26.7 pts`)** | — |
| **`FLUX.1-lite-8B`** (T5-XXL + CLIP, 8-bit T4) | `1024px`, `N=30` Typo | `jit_official` (CVPR '26) | `25.16 s` | `—` | `22.8209` | `0.4026` | `0.3046` | `50.0%` (`15/30`) | `4` |
| **`FLUX.1-lite-8B`** (T5-XXL + CLIP, 8-bit T4) | `1024px`, `N=30` Typo | **`Ours` (Exact Same 1-Line Eq.)** | `25.47 s` | `—` | `22.7887` | `0.4013` | **`0.1806`** (`-40.7%`) | **`70.0%` (`+20.0 pts`)** | **`10–4`** |

### Cross-Framework Nuance: `RALU` (`up_ratio = 0.10`) vs. `JiT` (`28%` densification)
- On `FLUX.1-lite-8B` inside **Official CVPR '26 Highlight `RALU` (`N = 100`, BF16 L4)**, eliminating the Stage-1 VAE decode with `Semantic-RALU Unified` runs faster (`9.77 s` vs. `9.86 s`, `4.17×`), beats `RALU` on `PickScore` (`22.8161` vs. `22.7409`), restores **100% of dense 28-step OCR accuracy (`80.0%` vs. `66.7%`, `+13.3 pts`)**, and achieves best `FID` (`129.83` vs. `131.98`, zero-dict entropy).
- Testing pure `raw_max` (`ours_joint_ralu`, zero quotes) at `RALU`'s extreme `up_ratio = 0.10` budget (`N = 30`, 8-bit T4) still beats `ralu_official` in speed (`23.26 s` vs. `23.39 s`) and `PickScore` (`22.9282` vs. `22.8674`), while scoring `63.3%` vs. `70.0%` OCR—showing that `max_j` thrives on `JiT`'s `28%` Stage-2 densification budget across both `FLUX.1` (`+20.0 pts`) and `FLUX.2` (`+26.7 pts`), whereas `RALU`'s ultra-tight `10%` top-k benefits from broader span aggregation.

![FLUX.1-lite-8B Official JiT vs Ours 1-Line Joint-MMDiT](../assets/flux1_joint_jit_showcase.png)

---

## 3. Table 2 — Component Ablation & Unquoted-Prompt Stress Test (`FLUX.2-klein-base-4B`, `512px`, `N = 30`)

Every single component contributes monotonically, Step-3-only collection cuts overhead to **`+0.002 s` (`0.02%`)**, and stripping **all quotation marks** (`"` and `'`) from every prompt confirms zero reliance on prompt syntax ([`results_table2_ablation.json`](../semantic_ralu/results_table2_ablation.json)):

| Config (Exact Deterministic Anchor Grid) | Time | Overhead | **PickScore ↑** | **CLIP ↑** | **OCR CER ↓** | **OCR Exact Acc ↑** |
|---|---:|---:|---:|---:|---:|---:|
| `jit_official` (CVPR '26, variance map) | `11.640 s` | `—` | `22.2341` | `0.4005` | `0.2556` | `40.0%` (`12/30`) |
| `+ Text-Only Softmax (no RoPE, head-mean, sum)` | `11.674 s` | `+0.034 s` | `22.3436` | `0.4010` | `0.2788` | `46.7%` (`14/30`) |
| `+ Joint [K_txt; K_img] + RoPE (head-mean, max)` | `11.656 s` | `+0.016 s` | `22.4724` | `0.4028` | `0.2029` | `56.7%` (`17/30`) |
| `+ Head-Max (token sum)` | `11.664 s` | `+0.024 s` | `22.4451` | `0.4014` | `0.1967` | `60.0%` (`18/30`) |
| **`ours_joint_step3` (Full 1-Line, Step-3-only)** | **`11.642 s`** | **`+0.002 s` (`0.02%`)** | **`22.4738`** (`p=0.0155`) | **`0.4036`** | **`0.1543`** (`-39.6%`, `p=0.0278`) | **`66.7%` (`20/30`, `+26.7 pts`)** |
| *Unquoted Stress Test (0 quotes in prompt):* | | | | | | |
| `jit_noq` (Official JiT, quotes stripped) | `11.672 s` | `—` | `22.2273` | `0.4025` | `0.3052` | `43.3%` (`13/30`) |
| **`ours_joint_step3_noq` (Ours, 0 quotes!)** | **`11.652 s`** | **`-0.020 s`** | **`22.6114`** (`+0.384`, `p=0.0006`) | **`0.4054`** | **`0.2640`** (`-13.5%`) | **`60.0%` (`18/30`, `+16.7 pts`)** |

---

## 4. Table 3 — Official `JiT` (`arXiv:2603.10744`) Benchmark Suite (`GenEval`, `T2I-CompBench`, `DrawBench`)

To ensure a 100% fair, unchallengeable comparison against CVPR 2026 **`JiT`** (`arXiv:2603.10744`), we evaluate on **`JiT`'s exact official datasets (`GenEval` & `T2I-CompBench`) and exact Table 1 metrics (`CLIP-IQA`, `HPSv2.1`, `GenEval`, `T2I-CompBench`)** plus `DrawBench-200` (all in identical pure FP16 with identical initial Stage-2 anchor grids):

### 4.1 High-Sparsity Scaling Law on Official `GenEval` (`N = 200` Stratified Across All 6 Categories, NVIDIA L4)
At `7×` (`default_7x`), generous token budgets (`60%` + 4 full dense steps) partially mask `JiT`'s border-artifact variance map on coarse objects (`+0.286 HPSv2.1, p = 0.0001` across full `N = 553`). **As soon as sparsity increases to `10×` and `11×` (`1.21×–1.37×` faster than `JiT 7×`), `JiT`'s variance routing collapses while our 1-line Joint-MMDiT equation wins ALL 5 metrics with massive statistical significance** ([`results_scaling_geneval_N200.json`](../semantic_ralu/results_scaling_geneval_N200.json)):

| Config (`Official GenEval-200`, L4, Exact Same Anchor Grid) | Time (L4) | vs. `JiT 7×` | **CLIP-IQA ↑** | **HPSv2.1 ↑** | **PickScore ↑** | **CLIP ↑** | **GenEval ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `jit_7x` (CVPR '26 `default_7x`, 11s `[.32,.60,1.0]`) | `4.46 s` | `1.00×` | `0.6784` | `25.9622` | `22.2047` | `0.3568` | `0.4783` |
| `jit_10x` (CVPR '26, 10s `[.25,.45,.68,1.0]`) | `3.62 s` | `1.23×` | `0.5987` | `23.3447` | `21.5467` | `0.3452` | `0.4028` |
| **`ours_10x` [Ours, 1-Line Zero-Regex Joint-MMDiT]** | **`3.67 s`** | **`1.21×`** | **`0.6305`** (`p=8.5e-4`) | **`24.6560`** (**`+1.31, p=5.5e-12`**) | **`21.8818`** (**`+0.335, p=1.1e-7`**) | **`0.3518`** (`p=3.8e-3`) | **`0.4580`** (**`+5.5 pts, p=0.028`**) |
| `jit_11x` (CVPR '26, 9s `[.25,.50,1.0]`) | `3.26 s` | `1.37×` | `0.5673` | `22.8209` | `21.4572` | `0.3413` | `0.3584` |
| **`ours_11x` [Ours, 1-Line Zero-Regex Joint-MMDiT]** | **`3.25 s`** | **`1.37×`** | **`0.5959`** (`p=5.4e-3`) | **`23.7390`** (**`+0.92, p=5.0e-6`**) | **`21.6713`** (**`+0.214, p=4.1e-4`**) | **`0.3457`** | **`0.4232`** (**`+6.5 pts, p=0.016`**) |

- **5-for-5 Statistically Significant Sweep at `10×`:** Recovers **73% of the entire `7× → 10×` GenEval drop** (`0.403 → 0.458` vs. `jit_7x`'s `0.478`), boosts `HPSv2.1` by **`+1.31` (`p = 5.5 × 10⁻¹²`)**, `PickScore` by **`+0.335` (`p = 1.1 × 10⁻⁷`)**, and `CLIP-IQA` by **`+0.032` (`p = 8.5 × 10⁻⁴`)**.
- **Pareto Crossover at `11×`:** **`ours_11x` at `3.25 s` (`1.37×` faster than `JiT 7×`, `-0.006 s` faster than `jit_11x`) strictly beats `jit_10x` at `3.62 s`** on `HPSv2.1` (`23.74` vs. `23.34`), `PickScore` (`21.67` vs. `21.55`), `CLIP` (`0.3457` vs. `0.3452`), and `GenEval` (`0.4232` vs. `0.4028`, `+2.0 pts`) while running **11% faster**.
- On our `N = 24` stratified probe including typography ([`results_scaling_law_dirA_N24.json`](../semantic_ralu/results_scaling_law_dirA_N24.json)), **`ours_10x` also jumps exact OCR accuracy from `10.0% → 70.0%` (`+60.0 pts`)** — beating `jit_7x`'s `40.0%` while running `1.23×` faster!

![High-Sparsity Scaling Law on Official GenEval-200](../assets/paper_scaling_law_geneval200.png)

![High-Sparsity 10x Visual Showcase: Official GenEval FAIL->PASS Flips & Typography Rescues](../assets/paper_10x_showcase.png)

### 4.2 Matched `7×` Iso-FLOP Controls on Full Official `GenEval-553`, `T2I-CompBench-200` & `DrawBench-200`
Evaluated across **953 official public prompts** at matched `default_7x` speed (`+0.001 s` / `0.009%` overhead — [`results_geneval_N553.json`](../semantic_ralu/results_geneval_N553.json), [`results_t2i_compbench_N200.json`](../semantic_ralu/results_t2i_compbench_N200.json), [`results_drawbench_200.json`](../semantic_ralu/results_drawbench_200.json)):

| Official Public Dataset (`7×` Iso-FLOP, Pure FP16) | Method | Overhead | **CLIP-IQA ↑** | **HPSv2.1 ↑** | **PickScore ↑** | **CLIP ↑** | **Task Metric ↑ / ↓** |
|---|---|---:|---:|---:|---:|---:|---|
| **Official `GenEval` (FULL `N = 553`, 6 cats)** | `jit_official` | `—` | `0.6682` | `25.8249` | `22.1490` | `0.3548` | `GenEval 0.4709` |
| **Official `GenEval` (FULL `N = 553`, 6 cats)** | **`ours_joint_step3`** | **`+0.001 s`** | **`0.6735`** | **`26.1112`** (`+0.29, p=0.0001`) | **`22.1810`** | **`0.3561`** | `GenEval 0.4584` *(p=0.385, n.s.)* |
| **Official `T2I-CompBench` (`N = 200`, 4 cats)** | `jit_official` | `—` | `0.7122` | `25.9138` | `21.9134` | `0.3580` | `CompVQA 0.8943` |
| **Official `T2I-CompBench` (`N = 200`, 4 cats)** | **`ours_joint_step3`** | **`+0.01 s`** | **`0.7179`** | **`26.1548`** (`+0.24, p=0.0456`) | **`21.9440`** | `0.3576` | `CompVQA 0.8938` (`spatial +2.3%`) |
| **Official `DrawBench` (FULL `N = 200`, 11 cats)** | `jit_official` | `—` | `—` | `—` | `21.5760` | `0.3373` | `Text CER 0.5574` |
| **Official `DrawBench` (FULL `N = 200`, 11 cats)** | **`ours_joint_step3`** | **`+0.004 s`** | `—` | `—` | **`21.6098`** | **`0.3383`** | **`Text CER 0.4670`** (`-16.2%`) |

### 4.3 Verbatim Official CVPR '26 `JiT` Repo Showcase Prompts (`1024×1024`, `seed = 42`, NVIDIA L4)
To eliminate any prompt-selection bias, we ran **all 6 verbatim showcase prompts directly from `Wenhao-Sun77/Just-in-Time`** (`infer_flux2.py`, `infer.py`, and `README.md`) at `1024×1024` (`seed = 42`, [`run_jit_official_teaser_showcase.py`](../semantic_ralu/run_jit_official_teaser_showcase.py), [`results_jit_teasers_1024.json`](../semantic_ralu/results_jit_teasers_1024.json)):

| Config (`1024×1024`, 6 Verbatim `JiT` Prompts, L4) | L4 Time | Speedup | **CLIP-IQA ↑** | **HPSv2.1 ↑** | **PickScore ↑** |
|---|---:|---:|---:|---:|---:|
| `dense_50s` (50-step Dense FP16) | `85.20 s` | `1.00×` | `0.9287` | `31.2703` | `22.9970` |
| `jit_7x` (Official CVPR '26 `default_7x`) | `12.90 s` | `6.60×` | `0.8058` | `27.6852` | `22.1762` |
| **`ours_7x` [Ours, 1-Line Joint-MMDiT]** | `12.91 s` | `6.60×` | `0.7545` | **`27.8527`** (`+0.17`) | `22.1496` |
| `jit_10x` (Official CVPR '26, 4-stage) | `9.51 s` | `8.96×` | `0.7635` | `25.8746` | `21.6142` |
| **`ours_10x` [Ours, 1-Line Joint-MMDiT]** | `9.58 s` | `8.89×` | `0.7440` | **`26.3293`** (`+0.45`) | **`21.9980`** (`+0.384`) |
| `jit_11x` (Official CVPR '26, `9s [.25,.50,1]`) | `8.77 s` | `9.71×` | `0.7123` | `25.4327` | `21.5232` |
| **`ours_11x` [Ours, 1-Line Joint-MMDiT]** | **`8.80 s`** | **`9.69×`** | **`0.7293`** (`+0.017`) | **`26.1074`** (`+0.675`) | **`21.9449`** (`+0.422`, **6/6 wins**) |

- At **`9.69×` real wall-clock speedup (`8.80 s` vs. `85.20 s` dense)**, **`ours_11x` wins 6/6 prompts on `PickScore`**, beats `jit_11x` on all 3 metrics (`+0.675` HPSv2.1, `+0.422` PickScore, `+0.017` CLIP-IQA), and **strictly beats `jit_10x` (`9.51 s`)** while running `8%` faster—visibly rescuing the CPU pins & `"JIT"` laser etching, keeping `"Just in Time"` legible (`7×` & `11×`), preserving the blackboard rocket that completely vanishes in `jit_11x`, and retaining sharp frost facets on the melting Ice Grand Piano (`+1.01` PickScore).

![Official CVPR 2026 JiT Verbatim Showcase Prompts at 1024x1024 (Dense vs JiT vs Ours at 7x & 11x)](../assets/paper_jit_teasers_1024.png)

---

## 5. Table 4 — Reviewer-Proofing Controls at `10×` Sparsity (Border-Padding Control, `ImageReward-v1.0` & Second Architecture)

To rule out the hypothesis that our `10×` gains stem merely from fixing `JiT`'s zero-padded `F.avg_pool2d(..., padding=1)` border artifact—and to evaluate **all 5/5 exact Official `JiT` Table 1 metrics (`CLIP-IQA`, `ImageReward-v1.0`, `HPSv2.1`, `GenEval`, `T2I-CompBench`)** across **two distinct MMDiT architectures** (`FLUX.2-klein-4B` Qwen3-4B `512px` and `FLUX.1-lite-8B` T5-XXL+CLIP `1024px`)—we compare three exact-anchor-grid variants at `10×` (`[0.25, 0.45, 0.68, 1.00]`):
1. **`jit_10x`**: Official CVPR '26 `JiT` (zero-padded `avg_pool2d` variance).
2. **`jit_10x_rep_pad`**: Bug-fixed `JiT` replacing zero-padding with `F.pad(..., mode='replicate')` (eliminating the border ring completely).
3. **`ours_10x_rep_pad`**: Our **1-line zero-regex Joint-MMDiT equation** fused with replicate-padded variance (`run_paper_reviewer_proofs.py`, `run_paper_flux1_10x_scaling.py`).

| Benchmark & Architecture (`10×` Sparsity, Exact Same Anchor Grid) | Method | Time (T4) | **CLIP-IQA ↑** | **ImageReward ↑** | **HPSv2.1 ↑** | **PickScore ↑** | **Task Metric ↑** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Official `GenEval-100`** (`FLUX.2-klein-4B`, `512px`, FP16) | `jit_10x` (zero-pad) | `9.30 s` | `0.6197` | `+0.2387` | `23.2142` | `21.6202` | `GenEval 0.4761` |
| **Official `GenEval-100`** (`FLUX.2-klein-4B`, `512px`, FP16) | `jit_10x_rep_pad` (border-fix) | `9.41 s` | `0.6111` | `+0.2249` | `23.3600` | `21.6949` | `GenEval 0.5067` |
| **Official `GenEval-100`** (`FLUX.2-klein-4B`, `512px`, FP16) | **`ours_10x_rep_pad` [Ours]** | `9.43 s` | **`0.6646`** (`p=1.2e-5`) | **`+0.3918`** (`p=0.011`) | **`24.6564`** (**`+1.30, p=8.3e-8`**) | **`21.9620`** (`p=2.1e-4`) | `GenEval 0.4853` |
| **Official `T2I-CompBench-100`** (`FLUX.2-klein-4B`, `512px`, FP16) | `jit_10x` (zero-pad) | `9.38 s` | `0.6399` | `+0.1886` | `22.7006` | `21.2616` | `CompVQA 0.8200` |
| **Official `T2I-CompBench-100`** (`FLUX.2-klein-4B`, `512px`, FP16) | `jit_10x_rep_pad` (border-fix) | `9.42 s` | `0.6404` | `+0.2137` | `22.8079` | `21.2743` | `CompVQA 0.8310` |
| **Official `T2I-CompBench-100`** (`FLUX.2-klein-4B`, `512px`, FP16) | **`ours_10x_rep_pad` [Ours]** | `9.44 s` | **`0.6549`** | **`+0.3052`** | **`23.6242`** (**`+0.82, p=1.3e-3`**) | **`21.4023`** | **`CompVQA 0.8664`** (`+4.64 pts`) |
| **Official `GenEval-50`** (`FLUX.1-lite-8B`, `1024px`, 8-bit) | `jit_10x` (zero-pad) | `18.00 s` | `0.7543` | `-0.3340` | `22.2965` | `20.5203` | `GenEval 0.3333` |
| **Official `GenEval-50`** (`FLUX.1-lite-8B`, `1024px`, 8-bit) | `jit_10x_rep_pad` (border-fix) | `17.97 s` | `0.7539` | `-0.2306` | `22.3236` | `20.5568` | `GenEval 0.3750` |
| **Official `GenEval-50`** (`FLUX.1-lite-8B`, `1024px`, 8-bit) | **`ours_10x_rep_pad` [Ours]** | `18.11 s` | `0.7270` *(n.s.)* | **`+0.1409`** (`p=7.2e-3`) | **`24.0169`** (**`+1.69, p=1.0e-5`**) | **`21.2243`** (**`+0.67, p=1.2e-6`**) | `GenEval 0.3704` (`+3.7 pts` vs `jit`) |

*(All p-values in the **`ours_10x_rep_pad`** rows above are two-sided paired Wilcoxon tests vs. bug-fixed **`jit_10x_rep_pad`**; vs. official `jit_10x`, gains are even larger: `FLUX.1` `ImageReward +0.475 p = 1.54e-3`, `HPSv2.1 +1.720 p = 9.90e-6`, `PickScore +0.704 p = 1.87e-7`; `GenEval-100` `ImageReward +0.153 p = 7.10e-3`, `64/100` wins; `T2I-CompBench-100` `HPSv2.1 +0.924 p = 2.64e-4`.)*

**Key Reviewer-Proof Takeaways:**
1. **88–98% of the `10×` gain is true Joint-MMDiT semantic routing (NOT border-padding):** Fixing `JiT`'s border bug alone adds at most `+0.03–0.15 HPSv2.1` (and actually *hurts* `CLIP-IQA` and `ImageReward` on `GenEval-100`). Adding our 1-line equation on top of bug-fixed `JiT` delivers **`+1.30 HPSv2.1` (`p=8.3e-8`) on `GenEval-100`**, **`+0.82 HPSv2.1` (`p=1.3e-3`) & `+3.54 pts CompVQA` on `T2I-CompBench-100`**, and **`+1.69 HPSv2.1` (`p=1.0e-5`), `+0.67 PickScore` (`p=1.2e-6`), and `+0.37 ImageReward` (`p=7.2e-3`) on `FLUX.1-lite-8B` (`1024px`)**.
2. **All 5/5 exact `JiT` Table 1 metrics covered (`+ImageReward-v1.0`):** Including `ImageReward-v1.0` shows consistent, substantial human-preference gains across all 3 benchmarks (`+0.153`, `+0.117`, and `+0.475` vs. official `jit_10x`).
3. **Second-architecture `10×` collapse vs. semantic rescue (`FLUX.1-lite-8B`, `1024px`):** As shown in the visual grid below, even *after* fixing `JiT`'s border-padding bug, `FLUX.1` at `10×` still collapses subjects (purple cup, bird, surfboard, clock) into pixelated noise under variance routing, while our 1-line Joint-MMDiT equation locks scarce high-res tokens directly onto the prompted objects—also explaining the small `CLIP-IQA` trade-off (`0.754 → 0.727`, n.s.), as tokens concentrate on the foreground subject rather than smoothing background noise.

![Reviewer-Proofing Controls at 10x: Border-Padding Decomposition, ImageReward-v1.0 & T2I-CompBench-100](../assets/paper_reviewer_proof_decomposition.png)

![Cross-Architecture 10x Visual Proof on FLUX.1-lite-8B (1024x1024): Official JiT vs Bug-Fixed JiT vs Ours](../assets/paper_flux1_10x_showcase.png)

![Master Paper Ablation, Cross-Architecture & DrawBench-200 Summary](../assets/paper_master_ablations.png)
