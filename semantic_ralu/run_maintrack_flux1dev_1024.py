#!/usr/bin/env python3
"""
Main-Track Experiment 3: Official FLUX.1-dev (12B) Pure BF16 1024x1024 Main Table (A100-80GB)
Exact Official CVPR '26 JiT Table 1 Backbone & Resolution!

Configs evaluated in 100% PURE BF16 (ZERO quantization!) with exact identical Stage-3 anchor grids:
  1. dense_28s        — 28-step Dense BF16 Reference (wall-clock 1.00x + FID reference anchor)
  2. jit_7x           — Official CVPR '26 JiT (default_7x: 11s, [0.32, 0.60, 1.00])
  3. jit_10x          — Official CVPR '26 JiT (10x: 10s, [0.25, 0.45, 0.68, 1.00], zero-pad)
  4. jit_10x_rep_pad  — Bug-Fixed JiT (10x: replicate-padded variance, zero border artifact)
  5. ours_10x_rep_pad — Ours: 1-Line Zero-Regex Joint-MMDiT Equation (10x, transition steps only!)

All 5/5 Exact Official JiT Table 1 Metrics + PickScore + FID (vs dense_28s):
  CLIP-IQA ↑, ImageReward-v1.0 ↑, HPSv2.1 ↑, PickScore ↑, GenEval ↑, FID ↓
"""
import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/content/Just-in-Time/flux")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from run_paper_flux1_10x_scaling import (
    Flux1MultiStepJointCollector,
    Flux1ProofJiTPipe,
    evaluate_flux1_5metrics,
    find_t5_content_token_indices,
)
from run_paper_scaling_law_geneval import get_stratified_geneval
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="camenduru/FLUX.1-dev-diffusers")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument(
        "--configs",
        nargs="+",
        default=["jit_7x", "jit_10x", "jit_10x_rep_pad", "ours_10x_rep_pad", "dense_28s"],
    )
    ap.add_argument("--out-root", default="/content/maintrack_flux1dev_bf16_1024_N200")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_stratified_geneval(args.n_prompts)
    shard_prompts = [p for idx, p in enumerate(prompts) if idx % args.num_shards == args.shard_id]
    dtype = torch.bfloat16
    print(f"Main-Track FLUX.1-dev (12B) PURE BF16 1024px [GenEval N={len(prompts)}, shard {args.shard_id}/{args.num_shards} -> {len(shard_prompts)}]", flush=True)

    tok1 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    tok2 = T5TokenizerFast.from_pretrained(args.model, subfolder="tokenizer_2")
    cache_path = out_root / f"flux1dev_bf16_geneval_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        print(f"Phase A: Pre-encoding {len(prompts)} prompts with pure BF16 CLIP + T5-XXL...", flush=True)
        te1 = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
        te2 = T5EncoderModel.from_pretrained(args.model, subfolder="text_encoder_2", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
        tmp = FluxPipeline(vae=None, text_encoder=te1, text_encoder_2=te2, tokenizer=tok1, tokenizer_2=tok2, transformer=None, scheduler=None)
        cached = {}
        with torch.no_grad():
            for idx, item in enumerate(prompts):
                pe, ppe, _ = tmp.encode_prompt(
                    prompt=item["prompt"], prompt_2=item["prompt"], device="cuda",
                    num_images_per_prompt=1, max_sequence_length=256,
                )
                v_idx = find_t5_content_token_indices(item["prompt"], tok2, 256)
                cached[item["id"]] = (pe.cpu().to(dtype), ppe.cpu().to(dtype), v_idx)
                if (idx + 1) % 50 == 0 or idx == len(prompts) - 1:
                    print(f"  Encoded {idx+1}/{len(prompts)}", flush=True)
        del tmp, te1, te2
        gc.collect(); torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    if args.encode_only:
        print("Encode-only complete!", flush=True)
        return

    # Phase B: Load 12B FluxTransformer2DModel + VAE in 100% PURE BF16 on A100-80GB!
    print("Phase B: Loading 12B FLUX.1-dev Transformer + VAE in pure BF16...", flush=True)
    tf = FluxTransformer2DModel.from_pretrained(
        args.model, subfolder="transformer", dtype=dtype, low_cpu_mem_usage=True
    ).to("cuda")
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", dtype=dtype, low_cpu_mem_usage=True
    ).to("cuda")
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    collector = Flux1MultiStepJointCollector(tf)  # hooks late double-stream blocks [9..18] / 19
    collector.install()

    pipe_jit = Flux1ProofJiTPipe(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=tok1, tokenizer_2=tok2, transformer=tf, scheduler=sched)
    pipe_jit.set_progress_bar_config(disable=True)
    pipe_jit.setup_proof(collector, semantic_weight=0.70, entropy_gamma=2.0)

    pipe_dense = FluxPipeline(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=tok1, tokenizer_2=tok2, transformer=tf, scheduler=sched)
    pipe_dense.set_progress_bar_config(disable=True)

    # Warmup
    w_pe, w_ppe, _ = cached[prompts[0]["id"]]
    pipe_jit.set_params(preset="default_7x")
    pipe_jit.use_semantic_jit = False
    pipe_jit.variance_pad_mode = "zero"
    collector.enabled = False
    _ = pipe_jit(
        prompt_embeds=w_pe.to("cuda"), pooled_prompt_embeds=w_ppe.to("cuda"),
        height=args.res, width=args.res, num_inference_steps=11, guidance_scale=3.5,
        generator=torch.Generator("cuda").manual_seed(42),
    )

    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / f"timings_s{args.shard_id}.json" if args.num_shards > 1 else cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}

        if cname == "dense_28s":
            collector.enabled = False
            print(f"\n>>> [{cname}] 28-step Dense BF16 1024px shard={args.shard_id}/{args.num_shards} ({len(shard_prompts)} imgs)", flush=True)
            for i, item in enumerate(shard_prompts):
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and pid in times:
                    continue
                pe, ppe, _ = cached[pid]
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe_dense(
                    prompt_embeds=pe.to("cuda"), pooled_prompt_embeds=ppe.to("cuda"),
                    height=args.res, width=args.res, num_inference_steps=28, guidance_scale=3.5,
                    generator=torch.Generator("cuda").manual_seed(item["seed"]),
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                im.save(out_p)
                times[pid] = round(dt, 4)
                if (i + 1) % 20 == 0 or i == len(shard_prompts) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    print(f"  [{cname}|s{args.shard_id}] {i+1:3d}/{len(shard_prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
            t_path.write_text(json.dumps(times, indent=2))
            continue

        if cname == "jit_7x":
            pipe_jit.set_params(preset="default_7x")
            steps = 11
            use_sem, pad_mode = False, "zero"
        elif cname == "ours_7x_rep_pad":
            pipe_jit.set_params(preset="default_7x")
            steps = 11
            use_sem, pad_mode = True, "replicate"
        elif cname in ("jit_10x", "jit_10x_rep_pad", "ours_10x_rep_pad"):
            pipe_jit.set_params(
                preset=None, total_steps=10,
                stage_ratios=[0.35, 0.65, 0.90, 1.00],
                sparsity_ratios=[0.25, 0.45, 0.68, 1.00],
                use_checkerboard_init=True, use_adaptive=True, use_beta_sigmas=True,
                alpha=1.4, beta=0.425, microflow_relax_steps=3,
            )
            steps = 10
            use_sem = (cname == "ours_10x_rep_pad")
            pad_mode = "zero" if cname == "jit_10x" else "replicate"
        else:
            raise ValueError(f"Unknown config: {cname}")

        stage_steps = pipe_jit.params["stage_steps"]
        collect_steps = {s - 1 for s, dens in zip(stage_steps[:-1], pipe_jit.params["sparsity_ratios"][1:]) if dens < 0.999}
        pipe_jit.use_semantic_jit = use_sem
        pipe_jit.variance_pad_mode = pad_mode
        print(f"\n>>> [{cname}|s{args.shard_id}] steps={steps} pad={pad_mode} sem={use_sem} collect_steps={sorted(collect_steps)}", flush=True)

        for i, item in enumerate(shard_prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, ppe, v_idx = cached[pid]
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            collector.reset(valid_txt_idx=v_idx, collect_steps=collect_steps)
            collector.enabled = use_sem
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = pipe_jit(
                prompt_embeds=pe.to("cuda"), pooled_prompt_embeds=ppe.to("cuda"),
                height=args.res, width=args.res, num_inference_steps=steps, guidance_scale=3.5,
                generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            collector.enabled = False
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 20 == 0 or i == len(shard_prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}|s{args.shard_id}] {i+1:3d}/{len(shard_prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe_jit, pipe_dense, collector, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    if not args.skip_eval:
        res = evaluate_flux1_5metrics(out_root, prompts, args.configs)
        res["model"] = args.model
        res["precision"] = "pure_bf16"
        # Compute FID vs dense_28s if present!
        if (out_root / "dense_28s").exists():
            try:
                import torch_fidelity
                for cname in args.configs:
                    if cname == "dense_28s":
                        res["summary"][cname]["fid_vs_dense"] = 0.0
                        continue
                    m = torch_fidelity.calculate_metrics(
                        input1=str(out_root / cname),
                        input2=str(out_root / "dense_28s"),
                        cuda=True, fid=True, verbose=False,
                    )
                    res["summary"][cname]["fid_vs_dense"] = round(float(m["frechet_inception_distance"]), 2)
                    print(f"  FID vs dense_28s [{cname:18s}]: {res['summary'][cname]['fid_vs_dense']:.2f}", flush=True)
            except Exception as e:
                print(f"FID calculation skipped ({e})", flush=True)

        out_json = out_root / f"results_maintrack_flux1dev_bf16_1024_N{len(prompts)}.json"
        out_json.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
