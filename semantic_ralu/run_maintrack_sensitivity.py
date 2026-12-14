#!/usr/bin/env python3
"""
Main-Track Experiment 1: Hyperparameter & Block-Depth Sensitivity Sweep
Backbone: black-forest-labs/FLUX.2-klein-base-4B (pure BF16, 512px, 10x sparsity)
Dataset:  Official GenEval (N = 50 stratified across all 6 categories, exact deterministic anchor grid)

Sweeps (all with replicate-padded variance so λ=0.0 is Bug-Fixed JiT 10x):
  1. Semantic fusion weight λ ∈ {0.0, 0.30, 0.50, 0.70, 0.85, 1.00 (pure semantic)}
  2. Entropy concentration exponent γ ∈ {0.0, 1.0, 2.0, 4.0}
  3. Hooked double-stream block depth ∈ {early [0,1], mid [1,2,3], late [2,3,4], all [0..4]}

Evaluates ALL 5/5 exact Official JiT Table 1 metrics + PickScore:
  CLIP-IQA ↑, ImageReward-v1.0 ↑, HPSv2.1 ↑, PickScore ↑, GenEval ↑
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

sys.path.insert(0, "/content/Just-in-Time/flux2-klein-base-9B")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from probe_dirA_sparse_stage0 import patch_collector_multistep
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from run_paper_ablations_flux2 import ConfigurableFlux2AttnCollector
from run_paper_reviewer_proofs import Flux2ReviewerProofPipe, evaluate_5_metrics
from run_paper_scaling_law_geneval import get_stratified_geneval
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_collector_blocks(pipe, block_indices):
    """Hot-swap which double-stream blocks the Joint-MMDiT collector hooks."""
    old = pipe._attn_collector
    if getattr(old, "_pre_hook_handle", None) is not None:
        old._pre_hook_handle.remove()
        old._pre_hook_handle = None
    for idx, orig_p in getattr(old, "_orig_procs", {}).items():
        pipe.transformer.transformer_blocks[idx].attn.set_processor(orig_p)
    pipe._attn_collector = ConfigurableFlux2AttnCollector(pipe.transformer, block_indices=tuple(block_indices))
    pipe._attn_collector.install()
    patch_collector_multistep(pipe._attn_collector, pipe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--out-root", default="/content/maintrack_sensitivity_N50")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_stratified_geneval(args.n_prompts)
    print(f"Main-Track Sensitivity Sweep [GenEval N={len(prompts)}] | {Counter(p['category'] for p in prompts)}", flush=True)

    # 12 clean configs covering λ, γ, and block depth (reusing default lam070_g2_late)
    # name -> (use_sem, lam, gamma, blocks)
    sweep_specs = [
        ("lam000_jit_rep",  False, 0.00, 2.0, (2, 3, 4)),
        ("lam030_g2_late",  True,  0.30, 2.0, (2, 3, 4)),
        ("lam050_g2_late",  True,  0.50, 2.0, (2, 3, 4)),
        ("lam070_g2_late",  True,  0.70, 2.0, (2, 3, 4)),  # default
        ("lam085_g2_late",  True,  0.85, 2.0, (2, 3, 4)),
        ("lam100_pure_sem", True,  1.00, 2.0, (2, 3, 4)),
        ("lam070_g0_late",  True,  0.70, 0.0, (2, 3, 4)),
        ("lam070_g1_late",  True,  0.70, 1.0, (2, 3, 4)),
        ("lam070_g4_late",  True,  0.70, 4.0, (2, 3, 4)),
        ("lam070_g2_early", True,  0.70, 2.0, (0, 1)),
        ("lam070_g2_mid",   True,  0.70, 2.0, (1, 2, 3)),
        ("lam070_g2_all",   True,  0.70, 2.0, (0, 1, 2, 3, 4)),
    ]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    cache_path = out_root / f"qwen3_geneval_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        te = AutoModelForCausalLM.from_pretrained(
            args.model, subfolder="text_encoder", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
        )
        tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
        cached = {"prompts": {}}
        with torch.no_grad():
            npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
            cached["neg"] = npe.cpu()
            for item in prompts:
                pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, 512)
                cached["prompts"][item["id"]] = (pe.cpu(), v_idx)
        del tmp, te
        gc.collect(); torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    tf = Flux2Transformer2DModel.from_pretrained(
        args.model, subfolder="transformer", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        args.model, subfolder="vae", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = Flux2ReviewerProofPipe(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.setup_proof(semantic_weight=0.70, entropy_gamma=2.0)
    patch_collector_multistep(pipe._attn_collector, pipe)
    pipe.set_custom_schedule(10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00])
    pipe.variance_pad_mode = "replicate"
    npe_g = cached["neg"].to("cuda")

    # Warmup
    w_pe, _ = cached["prompts"][prompts[0]["id"]]
    pipe.use_semantic_jit = False
    _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=512, width=512,
             num_inference_steps=10, guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(42))

    cur_blocks = (2, 3, 4)
    for cname, use_sem, lam, gamma, blocks in sweep_specs:
        if blocks != cur_blocks:
            set_collector_blocks(pipe, blocks)
            cur_blocks = blocks
        pipe.use_semantic_jit = use_sem
        pipe.semantic_weight = lam
        pipe.entropy_gamma = gamma

        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        print(f"\n>>> [{cname}] sem={use_sem} lam={lam} gamma={gamma} blocks={blocks}", flush=True)

        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe_cpu, v_idx = cached["prompts"][pid]
            pe_g = pe_cpu.to("cuda")
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
            pipe._attn_collector.active = use_sem
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = pipe(
                prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                height=512, width=512, num_inference_steps=10,
                guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            pipe._attn_collector.active = False
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 25 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    cfg_names = [s[0] for s in sweep_specs]
    res = evaluate_5_metrics(out_root, prompts, cfg_names, "geneval")
    res["sweep_specs"] = {s[0]: {"use_sem": s[1], "lam": s[2], "gamma": s[3], "blocks": list(s[4])} for s in sweep_specs}
    out_json = out_root / f"results_maintrack_sensitivity_N{len(prompts)}.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
