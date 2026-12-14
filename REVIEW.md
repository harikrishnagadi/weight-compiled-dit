# Internal review: paper and repo (commit 1402a2d)

Three independent reviewers read `paper/main.tex` and the repo on 2026-12-14, each with a different lens:

| Reviewer | Lens | Score |
|---|---|---|
| R1 | Method soundness, novelty, positioning | 3/10 |
| R2 | Experiments, statistics, paper numbers vs result JSONs | 3/10 |
| R3 | Code vs paper, correctness, reproducibility | 3/10 |

Items marked **[checked]** were re-verified against the source by a second pass. The rest are single-reviewer findings.

Scope limits: no repo code was executed, upstream JiT/RALU code was not inspected, figures were not compared to data, and most bibliography entries other than the two listed below were checked from memory only.

## What holds up

- About 160 table cells were recomputed from the per-image JSONs and all match (Tables 1-5, stored means and Wilcoxon p-values).
- HPSv2.1, PickScore and ImageReward gains over JiT at matched high sparsity are real and reproduce from the data.
- Timing uses `cuda.synchronize` and warmup, with the same path for baseline and method. Seeds match between baseline and method.
- The border-padding control (`rep_pad`) is the right ablation and is reported even where it hurts.

## Blocking issues

- [ ] **1. Mechanism ground truth is circular. [checked]**
  `semantic_ralu/run_maintrack_mechanism.py` generates each image with the fused "ours" routing map (l.264-267, 293), then runs Mask2Former on that same image to define foreground (l.318-327). Regions that received tokens become sharp, detectable objects, so AUROC favours ours by construction.
  Fix: take masks from the dense 28-step image for the same prompt and seed.

- [ ] **2. Wrong AUROC reported; head-mean beats head-max. [checked]**
  `semantic_ralu/results_maintrack_mechanism.json`: `joint_hmean` 0.7672, `ours_pure_sem` 0.7561 (the paper's number), `ours_fused` 0.7359 (the map actually used for routing). This contradicts Law 3 (main.tex l.133) and the abstract. Foreground tokens also send about as much mass to K_img as background tokens (71.0 vs 68.1 at L0), so the "background sink" does not discriminate. "N=46" is counted before two later `continue` filters.

- [ ] **3. "Zero-heuristic, zero regex" is contradicted for the RALU result. [checked]**
  main.tex l.86 claims zero regex and zero quote detection. `semantic_ralu/semantic_ralu_flux.py` l.53 finds quoted spans by regex and l.289-293 applies a 3x boost in the default `semantic_unified` mode. The collector there also computes a text-only softmax with head-mean (l.211-212), not Eq. 1.
  The RALU sentence (main.tex l.235) takes OCR 80.0% from `semantic_ralu_guided` (FID 134.89, worse than RALU's 131.98) and FID 129.83 from `semantic_ralu_entropy` (OCR 70%). PickScore 22.816 is in no committed JSON. The regex-free joint equation inside RALU scores 63.3% OCR against RALU's 70.0%, admitted only in Limitations (l.328).

- [ ] **4. "10x" is a schedule label, not a speedup. [checked]**
  Table 2 (main.tex l.165-175): measured speedup is 4.58x on FLUX.1-dev and 3.94x on SD3.5 against 28-step dense. Title and abstract say "High-Sparsity 10x-11x".
  Overhead "<0.1%" (l.64, l.333) is 4.2% on FLUX.1-dev (2.61 s vs 2.50 s) and 2.8% on SD3.5. Table 4 overheads are differences of N=30 mean wall-clock, including a negative one.

- [ ] **5. Text claims contradicted by the repo's own result files.**
  - "All 11/11 non-zero configurations beat bug-fixed JiT on every metric" (l.323): in `results_maintrack_sensitivity_N50.json`, `lam030_g2_late` has ImageReward 0.1056 against the baseline's 0.1629. **[checked]** Its `wilcoxon` block is empty, and the "+9.5 pts GenEval peak" is 7 vs 2 discordant prompts (exact p=0.18).
  - "Strictly Pareto-dominates" (Table caption l.197, l.191): `ours_11x` loses to `jit_10x` on CLIP-IQA (0.5959 vs 0.5987) in `results_scaling_geneval_N200.json`. Paired tests: GenEval +2.0 pts p=0.47, HPS p=0.048, Pick p=0.043, uncorrected.
  - "Sweeping all 4 splits" of T2I-CompBench (l.233): baselines quoted are zero-pad `jit_10x`; against `jit_10x_rep_pad` the colour split loses (0.865 vs 0.876). Overall p=0.84 vs rep_pad.
  - "N=24 ... 10.0% to 70.0%" typography (l.191): only 10 of the 24 prompts are typography (`probe_dirA_sparse_stage0.py` l.141-145), so this is 1/10 to 7/10. `results_scaling_law_dirA_N24.json` holds three unreported schedules; in `10s_25_52` ours has worse CER.
  - "5/5 official JiT benchmarks" (l.27) then lists seven items. GenEval is below rep_pad on FLUX.2 (0.4853 vs 0.5067).
  - Table 5 is described as monotonic (l.320) but PickScore drops 22.472 to 22.445 at head-max, and gamma=0 gives better HPS and ImageReward.

- [ ] **6. "Official" benchmarks are undisclosed re-implementations.**
  GenEval is `OfficialGenEvalScorer` in `run_paper_jit_official_benchmarks.py` l.115-217: HF Mask2Former, own counting and colour logic, one image per prompt, first-k-per-category subsets. T2I-CompBench is a single BLIP "Does this image show {prompt}?" yes-probability (l.223-240), applied to the spatial split too. Dense FLUX.1-dev scores 0.488, so numbers are not comparable to published GenEval. FID is torch-fidelity on 100-200 images against dense outputs, where the 2048-d covariance is rank-deficient.

- [ ] **7. One seed everywhere; reruns disagree as much as the effect.**
  For the 100 prompts shared by `results_proof_geneval_N100.json` and `results_scaling_geneval_N200.json` (same seeds, different GPU/precision), per-image GenEval verdicts agree on 84/100 and ours-vs-JiT is +1 pt in one run and +10 pts in the other. FLUX.1-dev GenEval +5.0 vs rep_pad is p=0.068. Wilcoxon is used on binary outcomes; exact McNemar gives 0.013 where the paper reports 0.0076. No CIs anywhere.

- [ ] **8. Lambda is not a single default of 0.70.**
  SD3.5 hard-codes `0.75 * sn + 0.25 * vn` (`run_maintrack_sd35_1024.py` l.348) **[checked]**; the lambda=0.70 function at l.219 is dead code. All 7x results use 0.65 (`run_paper_jit_official_benchmarks.py` l.468, `run_flux2_semantic_jit.py` l.342). The sensitivity sweep (GenEval-50) is a subset of the GenEval-100/200 test prompts with identical seeds (`run_paper_scaling_law_geneval.py` l.43-56).

- [ ] **9. Baselines are outside JiT's published operating range.**
  JiT (arXiv 2603.10744) reports about 4x and 7x. `jit_10x` and `jit_11x` are author-built schedules, and `sd35_jit_10x` is a 12-step multi-resolution sampler containing no JiT code. In `rep_pad` experiments the baseline variance map is a re-implementation (`run_paper_flux1_10x_scaling.py` l.190-202). On FLUX.1-dev, `jit_7x` beats ours-10x by 3.4 HPS and 55 FID for 0.7 s more, and there is no ours-7x row. No comparison to caching or fewer-step baselines at the same wall-clock. Border-fix attribution is selective: on SD3.5, rep_pad alone gives 58% of the HPS gain and 93% of the CLIP-IQA gain; the abstract's -45.9 FID is against zero-pad (-23.4 against rep_pad).

- [ ] **10. "Ours" can silently fall back to the baseline. [checked]**
  `probe_dirA_sparse_stage0.py` l.87-89 and `run_paper_reviewer_proofs.py` l.81-82 return the variance map with no error if the attention hook misses or shapes mismatch. This path feeds Tables 3-4 and the sensitivity sweep. Whether it triggered in any run is unknown. Fix: raise, or count and log fallbacks.
  Related: HPSv2.1 loads with `strict=False` and no key check; ImageReward and FID are wrapped in `except Exception` and silently skipped. Table 2 timings come from an `uncontended_timings.json` that no script in the repo produces, and `score_maintrack_fast.py` l.114 computes CLIP-IQA on 512-resized images while other tables use native resolution.

## Cheap fixes

- [ ] **Citations. [checked for what the bib says]** `sun2026jit`: real title is "Just-in-Time: Training-Free Spatial Acceleration for Diffusion Transformers". `jeong2026ralu`: real paper is Wongi Jeong et al., "Training-free Mixed-Resolution Latent Upsampling for Spatially Accelerated Diffusion Transformers" (arXiv 2507.08422); "Highlight" unconfirmed. `peebles2023dit` and `saharia2022imagen` are never cited.
- [ ] **Anonymity. [checked]** main.tex l.19 says "Anonymous Submission" next to a GitHub URL containing the author's username.
- [ ] **Related work** is one paragraph (l.58). Missing: ConceptAttention (MMDiT saliency on FLUX), RAS (arXiv 2502.10389), Bottleneck Sampling, attention-guided token pruning (AT-EDM, DaTo, ToMA), DAAM / Attend-and-Excite. "Orthogonal to temporal caching" has no composition experiment.
- [ ] **"Law" language.** Laws 1-4 are statistics from one model and at most 46 scenes; the "scaling law" is three schedules with no functional form. "Three independent families" counts two FLUX variants.
- [ ] **Method description gaps.** "Interp" is undefined; d, K and which transition steps apply are unspecified (l.101).
- [ ] **Paper and repo describe different projects.** README, `analyzer/`, `engines/` and `benchmarks/` cover weight-compiled schedules and NF4/INT8 engines that the paper never mentions. `benchmarks/**` JSONs (n_images=4) back nothing in the paper.
- [ ] **Engines do not build.** `engines/flux2_klein_4b/*.c` are modified copies of antirez/iris.c with no licence or copyright notice and without `iris.h`, `iris_dev.h`, `iris_kernels.h` or a Makefile. `ideogram4_trough.patch` names no upstream commit. `analyzer/compile_schedule.py` l.100-102 hard-codes step masks.
- [ ] **Hygiene.** Personal absolute paths in `docs/flux2_klein_4b.md`, `engines/**`, `benchmarks/*.py`, `analyzer/inspect_gguf_spectrum.py`. Models are third-party mirrors, not the official checkpoints the paper names. No secrets found.

## Reproducibility checklist

| Item | Status |
|---|---|
| Dependency file / version pins | No |
| Model checkpoints named | Partly (mirrors, no revisions) |
| Upstream JiT/RALU commit pinned or vendored | No |
| Dataset files or fetch script | No |
| Exact commands per paper table | No |
| Hardware stated | Yes |
| Seeds identical across baseline and method | Yes |
| GPU sync and warmup | Yes |
| Per-image result JSONs committed | Yes |
| Generated images / timing files | No |
| Engines buildable | No |
| LICENSE / attribution | No |
| Every paper number backed by an artifact | No (PickScore 22.816) |

## Questions the paper should answer

1. What do ours and JiT score at matched quality, e.g. the budget where ours equals `jit_7x` HPS?
2. What are the results with at least 3 seeds and the official GenEval (4 images per prompt) and T2I-CompBench pipelines?
3. What is the AUROC of plain native attention summed over prompt tokens, and of ConceptAttention maps, with masks taken from the dense image?
4. Which RALU variant is "ours", and what is the regex-free result at N=100?
5. Is there any composition result with TeaCache or TaylorSeer?
