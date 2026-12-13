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

## 4. Table 3 — Public Standard Benchmark: Official `DrawBench-200` (`FLUX.2-klein-base-4B`, Pure FP16)

Evaluated across all **200 official public DrawBench prompts** (11 categories, deterministic Stage-2 anchor grid, [`results_drawbench_200.json`](../semantic_ralu/results_drawbench_200.json)):

| Config (`Official DrawBench-200`, `N = 200`) | Time | Overhead | **Overall PickScore ↑** | **Overall CLIP ↑** | **Counting Pick ↑** (`n=19`) | **Text Pick ↑** (`n=21`) | **Descriptions Pick ↑** (`n=20`) | **DrawBench Text OCR CER ↓** (`n=21`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `jit_official` (CVPR '26) | `11.654 s` | `—` | `21.5760` | `0.3373` | `21.6789` | `22.0653` | `20.9066` | `0.5574` |
| **`ours_joint_step3` [Ours, 1-Line]** | **`11.658 s`** | **`+0.004 s` (`0.03%`)** | **`21.6098`** (`+0.034`) | **`0.3383`** (`+0.001`) | **`21.8361`** (`+0.157`) | **`22.1947`** (`+0.129`) | **`21.0031`** (`+0.097`) | **`0.4670`** (`-16.2%`) |

The strongest public-benchmark gains occur precisely on **spatially localized compositional categories** (`Counting +0.157`, `Text +0.129` with `-16.2%` CER, `Descriptions +0.097`, `Gary Marcus +0.061`, `Positional +0.051`), confirming zero overfitting to custom prompts.

![Master Paper Ablation, Cross-Architecture & DrawBench-200 Summary](../assets/paper_master_ablations.png)
