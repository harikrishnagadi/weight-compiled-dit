#!/usr/bin/env python3
"""
Gate 2b (FLUX.2-klein-base-4B Pure BF16 512px) — Matched-Wall-Clock & Matched-Quality Pareto Suite
Runs natively in pure BF16 on L4/A100/H100 on the STRICTLY DISJOINT GenEval validation split (tail N=50):
  1. dense_28s        : 28-step Dense BF16 Reference (FID/KID reference)
  2. dense_8s         :  8-step Dense BF16 (matched wall-clock to jit_7x / ours_7x!)
  3. dense_6s         :  6-step Dense BF16 (matched wall-clock to jit_10x / ours_10x!)
  4. jit_7x           : Official CVPR '26 JiT default_7x (11s, [0.32, 0.60, 1.00])
  5. ours_7x_hmax     : Ours (lam=0.70, head-max, rep_pad) on default_7x
  6. ours_7x_hmean    : Ours (lam=0.70, head-mean, rep_pad) on default_7x
  7. ours_8x_rep_pad  : Ours intermediate budget (10s, [0.30, 0.60, 0.85, 1.00], [0.32, 0.55, 0.78, 1.00])
  8. ours_7x_teacache : Ours 7x + temporal residual reuse on 2 of 4 dense finishing steps (Reviewer Q5)
  9. jit_10x_rep_pad  : Bug-Fixed JiT 10x (10s, [0.25, 0.45, 0.68, 1.00])
 10. ours_10x_hmax    : Ours (lam=0.70, head-max, rep_pad) 10x
 11. ours_10x_hmean   : Ours (lam=0.70, head-mean, rep_pad) 10x
"""
import argparse
import gc
import json
import os
import sys
import time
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
from run_gate2a_mechanism_noncircular import get_disjoint_geneval_val
from run_gate2b_flux1dev_pareto import StageResidualCacheController
from run_paper_reviewer_proofs import Flux2ReviewerProofPipe
from score_maintrack_fast import evaluate_dir_batched
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[
            "dense_28s", "dense_8s", "dense_6s",
            "jit_7x", "ours_7x_hmax", "ours_7x_hmean",
            "ours_8x_rep_pad", "ours_7x_teacache",
            "jit_10x_rep_pad", "ours_10x_hmax", "ours_10x_hmean", "ours_10x_native_sum_hmax",
        ],
    )
    ap.add_argument("--out-root", default="/content/gate2b_flux2_pareto_N50")
    ap.add_argument("--reuse-dense-dir", default="/content/gate2a_mechanism_noncircular/dense_28s")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    # Reuse identical dense_28s reference images from Gate 2a if present (same disjoint val split & seeds!)
    if args.reuse_dense_dir and Path(args.reuse_dense_dir).exists():
        import shutil
        d_dst = out_root / "dense_28s"
        d_dst.mkdir(parents=True, exist_ok=True)
        copied = 0
        for p in Path(args.reuse_dense_dir).glob("*.png"):
            if not (d_dst / p.name).exists():
                shutil.copy2(p, d_dst / p.name)
                copied += 1
        if copied:
            print(f"Reused {copied} identical dense_28s images from {args.reuse_dense_dir}", flush=True)
    prompts = get_disjoint_geneval_val(args.n_prompts)
    dtype = torch.bfloat16
    print(f"Gate 2b FLUX.2-klein-4B Pure BF16 512px Pareto Check [Disjoint GenEval Val N={len(prompts)}]", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    cache_path = out_root / f"flux2_val_N{len(prompts)}.pt"
    if cache_path.exists():
        cached, neg_cpu = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        te = AutoModelForCausalLM.from_pretrained(
            args.model, subfolder="text_encoder", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
        )
        tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
        cached = {}
        with torch.no_grad():
            npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
            neg_cpu = npe.cpu()
            for item in prompts:
                pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, 512)
                cached[item["id"]] = (pe.cpu(), v_idx)
        del tmp, te
        gc.collect(); torch.cuda.empty_cache()
        torch.save((cached, neg_cpu), cache_path)

    tf = Flux2Transformer2DModel.from_pretrained(
        args.model, subfolder="transformer", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        args.model, subfolder="vae", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched_dense = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    sched_jit = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")

    pipe_jit = Flux2ReviewerProofPipe(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched_jit)
    pipe_jit.set_progress_bar_config(disable=True)
    pipe_jit.setup_proof(semantic_weight=0.70, entropy_gamma=2.0)
    patch_collector_multistep(pipe_jit._attn_collector, pipe_jit)

    tcache = StageResidualCacheController(tf)
    tcache.install()

    pipe_dense = Flux2KleinPipeline(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched_dense)
    pipe_dense.set_progress_bar_config(disable=True)
    npe_g = neg_cpu.to("cuda")

    # Warmup
    w_pe, _ = cached[prompts[0]["id"]]
    pipe_jit.set_custom_schedule(11, [0.35, 0.65, 1.00], [0.32, 0.60, 1.00])
    pipe_jit.use_semantic_jit = False
    pipe_jit._attn_collector.active = False
    tcache.reset(enabled=False)
    _ = pipe_jit(
        prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g,
        height=512, width=512, num_inference_steps=11, guidance_scale=4.0,
        generator=torch.Generator("cuda").manual_seed(42),
    )

    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}

        if cname.startswith("dense_"):
            n_steps = int(cname.split("_")[1].rstrip("s"))
            pipe_jit._attn_collector.active = False
            tcache.reset(enabled=False)
            print(f"\n>>> [{cname}] {n_steps}-step Dense BF16 512px ({len(prompts)} imgs)", flush=True)
            for i, item in enumerate(prompts):
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and (pid in times or (cname == "dense_28s" and len(times) >= 5)):
                    continue
                pe, _ = cached[pid]
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe_dense(
                    prompt_embeds=pe.to("cuda"), negative_prompt_embeds=npe_g,
                    height=512, width=512, num_inference_steps=n_steps, guidance_scale=4.0,
                    generator=torch.Generator("cuda").manual_seed(item["seed"]),
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                im.save(out_p)
                times[pid] = round(dt, 4)
                if (i + 1) % 10 == 0 or i == len(prompts) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={np.mean(list(times.values())):.3f}s/img", flush=True)
            continue

        head_agg = "mean" if "hmean" in cname else "max"
        use_tcache = (cname == "ours_7x_teacache")
        # In CFG (2 forward passes/step), steps 8 and 10 correspond to transformer calls 16,17 and 20,21
        # Simpler: skip both uncond+cond on step 9 (calls 18,19) and step 10 (calls 20,21) -> wait: step 8 & 10 in non-CFG;
        # For FLUX.2 CFG=4.0, each step makes 2 calls (cond then uncond or vice versa), so skip step 8 (calls 16,17) after step 7!
        # Wait: reusing previous call across uncond/cond would mismatch! So skip only when shape & CFG match -> keep tcache clean on FLUX.1 (guidance-embedded, 1 pass/step), and for FLUX.2 implement CFG-aware 2-slot cache below!
        if cname in ("jit_7x", "ours_7x_hmax", "ours_7x_hmean", "ours_7x_teacache"):
            pipe_jit.set_custom_schedule(11, [0.35, 0.65, 1.00], [0.32, 0.60, 1.00])
            steps = 11
            use_sem = (cname != "jit_7x")
            pad_mode = "zero" if cname == "jit_7x" else "replicate"
        elif cname == "ours_8x_rep_pad":
            pipe_jit.set_custom_schedule(10, [0.30, 0.60, 0.85, 1.00], [0.32, 0.55, 0.78, 1.00])
            steps = 10
            use_sem, pad_mode = True, "replicate"
        elif cname in ("jit_10x_rep_pad", "ours_10x_hmax", "ours_10x_hmean", "ours_10x_native_sum_hmax"):
            pipe_jit.set_custom_schedule(10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00])
            steps = 10
            use_sem = (cname != "jit_10x_rep_pad")
            pad_mode = "replicate"
        else:
            raise ValueError(f"Unknown config: {cname}")

        pipe_jit.use_semantic_jit = use_sem
        pipe_jit.variance_pad_mode = pad_mode
        pipe_jit._attn_collector.head_agg = head_agg
        # Support pure native_joint_sum_hmax (gamma=0, tok_agg='sum') via a clean toggle
        pipe_jit.entropy_gamma = 0.0 if "native_sum" in cname else 2.0
        pipe_jit._tok_agg_override = "sum" if "native_sum" in cname else "max"
        pipe_jit.semantic_hits = 0
        pipe_jit.semantic_fallbacks = 0
        print(f"\n>>> [{cname}] steps={steps} pad={pad_mode} sem={use_sem} agg={head_agg} t_steps={sorted(pipe_jit.transition_cond_steps)}", flush=True)

        # CFG-aware 2-slot temporal cache for FLUX.2 (reuses step 7 cond/uncond on step 8, step 9 on step 10)
        orig_tf_fwd = tf.forward
        if use_tcache:
            state = {"call": 0, "slots": {}}
            def _cfg_cache_fwd(*a, **kw):
                c = state["call"]
                state["call"] += 1
                step_i = c // 2
                slot = c % 2
                hs = kw.get("hidden_states", a[0] if len(a) > 0 else None)
                if step_i in (8, 10) and slot in state["slots"] and hs is not None and hs.shape == state["slots"][slot][0]:
                    out_t = state["slots"][slot][1]
                    if not kw.get("return_dict", True):
                        return (out_t,)
                    from diffusers.models.modeling_outputs import Transformer2DModelOutput
                    return Transformer2DModelOutput(sample=out_t)
                out = orig_tf_fwd(*a, **kw)
                samp = out[0] if isinstance(out, tuple) else out.sample
                if hs is not None:
                    state["slots"][slot] = (hs.shape, samp.detach())
                return out
            tf.forward = _cfg_cache_fwd

        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, v_idx = cached[pid]
            pe_g = pe.to("cuda")
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            pipe_jit._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
            pipe_jit._attn_collector.active = use_sem
            if use_tcache:
                state["call"] = 0
                state["slots"].clear()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = pipe_jit(
                prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                height=512, width=512, num_inference_steps=steps, guidance_scale=4.0,
                generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            pipe_jit._attn_collector.active = False
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 10 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={np.mean(list(times.values())):.3f}s/img | hits={pipe_jit.semantic_hits}", flush=True)

        if use_tcache:
            tf.forward = orig_tf_fwd

    del pipe_jit, pipe_dense, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    import score_maintrack_fast as smf
    smf.get_stratified_geneval = lambda n: prompts
    pairs = [
        ("jit_7x", "ours_7x_hmax"),
        ("jit_7x", "ours_7x_hmean"),
        ("dense_8s", "ours_7x_hmax"),
        ("dense_8s", "ours_7x_hmean"),
        ("jit_7x", "ours_8x_rep_pad"),
        ("jit_7x", "ours_7x_teacache"),
        ("jit_10x_rep_pad", "ours_10x_hmax"),
        ("jit_10x_rep_pad", "ours_10x_hmean"),
        ("dense_6s", "ours_10x_hmax"),
        ("dense_6s", "ours_10x_hmean"),
        ("ours_10x_hmax", "ours_10x_hmean"),
        ("ours_10x_hmax", "ours_10x_native_sum_hmax"),
        ("jit_10x_rep_pad", "ours_10x_native_sum_hmax"),
        ("ours_7x_hmax", "ours_7x_hmean"),
    ]
    evaluate_dir_batched(
        out_root=out_root,
        n_prompts=len(prompts),
        configs=args.configs,
        dense_name="dense_28s",
        pairs=pairs,
        out_json=out_root / f"results_gate2b_flux2_pareto_N{len(prompts)}.json",
        title="Gate 2b FLUX.2-klein-4B BF16 512px (Disjoint Val N=50)",
        batch_size=16,
    )


if __name__ == "__main__":
    main()
