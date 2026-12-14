# Reproducibility Guide — Joint-MMDiT Semantic Token Routing (`paper/` & `semantic_ralu/`)

> **Scope note:** This repository contains two distinct projects:
> 1. **Research Paper (`paper/` + `semantic_ralu/`):** Training-free Joint-MMDiT Semantic Token Routing for high-sparsity spatial DiT acceleration on CUDA GPUs.
> 2. **Edge Systems Track (`engines/` + `analyzer/` + `benchmarks/` + `docs/`):** Apple Silicon M2 weight-compiled inference kernels (`FLUX.2-klein-4B` C/AMX/NF4-Metal, `Ideogram 4.6 dev` trough reuse). These are **not** part of the paper in `paper/main.tex`.

## 1. Environment & Upstream Pins
```bash
pip install -r requirements.txt

# Upstream JiT repository (pinned commit)
git clone https://github.com/Wenhao-Sun77/Just-in-Time.git /content/Just-in-Time
git -C /content/Just-in-Time checkout 818ed8de7333f0c83e3f88a006576036c0f931e8
```

## 2. Checkpoints Used (Exact HuggingFace IDs)
To ensure full transparency, note where ungated community mirrors of gated checkpoints were used:
- **FLUX.2-klein-base-4B:** `black-forest-labs/FLUX.2-klein-base-4B` (official Black Forest Labs repo)
- **FLUX.1-dev (12B, BF16):** `camenduru/FLUX.1-dev-diffusers` (ungated diffusers mirror of `black-forest-labs/FLUX.1-dev`)
- **SD3.5-Medium (MMDiT-X, BF16):** `adamo1139/stable-diffusion-3.5-medium-ungated` (ungated diffusers mirror of `stabilityai/stable-diffusion-3.5-medium`)
- **FLUX.1-lite-8B:** `Freepik/flux.1-lite-8B` (official Freepik repo)

## 3. Dataset Fetch
```bash
mkdir -p /content/jit_datasets
curl -sL https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl \
  -o /content/jit_datasets/geneval_553.jsonl
```

## 4. Exact Reproduction Commands
- **Gate 2a — Non-Circular Mechanism Probe (dense 28-step Mask2Former ground truth, disjoint GenEval validation split, including plain native prompt-attention & ConceptAttention):**
  ```bash
  python3 semantic_ralu/run_gate2a_mechanism_noncircular.py --n-prompts 50
  ```
- **Gate 2b — FLUX.1-dev (12B) Pure BF16 1024×1024 Matched-Wall-Clock & Matched-Quality Pareto Suite (`dense_8s`, `dense_6s`, `jit_7x`, `ours_7x`, `ours_8x`, `ours_7x_teacache`, `jit_10x_rep_pad`, `ours_10x`):**
  ```bash
  python3 semantic_ralu/run_gate2b_flux1dev_pareto.py --n-prompts 50
  ```
- **Unified Evaluator (native-resolution CLIP-IQA, key-checked HPSv2.1, PickScore v1, ImageReward-v1.0, Mask2Former GenEval proxy, exact McNemar + Wilcoxon + 10k bootstrap 95% CIs, FID + unbiased KID):**
  ```bash
  python3 semantic_ralu/score_maintrack_fast.py --out-root <DIR> --n-prompts <N> --configs ... --dense-name dense_28s --out-json <OUT>
  ```
- **FLUX.1-dev 1024×1024 BF16 (`N=200`):**
  ```bash
  python3 semantic_ralu/run_maintrack_flux1dev_1024.py --n-prompts 200
  ```
- **SD3.5-Medium 1024×1024 BF16 (`N=100`, unified `λ=0.70`):**
  ```bash
  python3 semantic_ralu/run_maintrack_sd35_1024.py --n-prompts 100
  ```
