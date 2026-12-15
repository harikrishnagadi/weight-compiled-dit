#!/usr/bin/env python3
"""
Gate 2b: Decisive Matched-Wall-Clock & Matched-Quality FLUX.1-dev (12B) BF16 1024x1024 Benchmark
Addresses Review Blocking Issues #8, #9, #10 and Reviewer Q1 & Q5 on a STRICTLY DISJOINT
GenEval validation split (tail N=50 across all 6 categories; zero overlap with GenEval-200 test):

  1. dense_28s        : 28-step Dense BF16 Reference (~11.9s, FID/KID reference)
  2. dense_8s         :  8-step Dense BF16 (~3.4s — matched wall-clock to jit_7x / ours_7x!)
  3. dense_6s         :  6-step Dense BF16 (~2.6s — matched wall-clock to jit_10x / ours_10x!)
  4. jit_7x           : Official CVPR '26 JiT default_7x (11s, [0.32, 0.60, 1.00], ~3.3s)
  5. ours_7x_hmax     : Ours (lam=0.70, head-max, rep_pad) on default_7x (~3.4s)
  6. ours_7x_hmean    : Ours (lam=0.70, head-mean, rep_pad) on default_7x (~3.4s)
  7. ours_8x_rep_pad  : Ours at ~2.9s intermediate budget (10s, [0.28, 0.52, 0.78, 1.00]) -> Reviewer Q1
  8. jit_10x_rep_pad  : Bug-Fixed JiT 10x (10s, [0.25, 0.45, 0.68, 1.00], ~2.5s)
  9. ours_10x_hmax    : Ours (lam=0.70, head-max, rep_pad) 10x (~2.6s)
 10. ours_10x_hmean   : Ours (lam=0.70, head-mean, rep_pad) 10x (~2.6s)
 11. ours_7x_teacache : Ours 7x composed with timestep-residual caching (TeaCache-style) -> Reviewer Q5

All metrics computed cleanly with zero silent fallbacks, native-resolution CLIP-IQA,
exact McNemar test for binary GenEval, 2-sided Wilcoxon + 95% bootstrap CIs, and unbiased KID + FID.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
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
from diffusers.models.embeddings import apply_rotary_emb
from run_gate2a_mechanism_noncircular import get_disjoint_geneval_val
from run_paper_flux1_10x_scaling import Flux1ProofJiTPipe, find_t5_content_token_indices
from score_maintrack_fast import evaluate_dir_batched
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast


class Flux1ConfigurableJointCollector:
    """Supports both head_agg='max' and head_agg='mean' on FLUX.1 late double-stream blocks."""

    def __init__(self, transformer, block_indices=None):
        self.transformer = transformer
        n_dbl = len(transformer.transformer_blocks)
        if block_indices is None:
            lo = max(1, n_dbl // 2)
            block_indices = tuple(range(lo, n_dbl))
        self.block_indices = set(block_indices)
        self.enabled = False
        self.head_agg = "max"
        self.collect_steps = set()
        self._step_counter = 0
        self._collect_this_step = False
        self.valid_txt_idx = None
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0
        self._orig_procs = {}
        self._pre_hook = None
        print(f"Flux1ConfigurableJointCollector hooked blocks: {sorted(self.block_indices)} / {n_dbl}", flush=True)

    def reset(self, valid_txt_idx: torch.Tensor, collect_steps: set, head_agg: str = "max"):
        self.valid_txt_idx = valid_txt_idx
        self.collect_steps = set(collect_steps)
        self.head_agg = head_agg
        self._step_counter = 0
        self._collect_this_step = False
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0

    def install(self):
        collector = self

        def _pre_hook(module, args, kwargs):
            if not collector.enabled:
                collector._collect_this_step = False
                return
            step_idx = collector._step_counter
            collector._step_counter += 1
            if step_idx in collector.collect_steps:
                collector._collect_this_step = True
                collector._step_accum = None
                collector._step_count = 0
            else:
                collector._collect_this_step = False

        self._pre_hook = self.transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)

        for idx, blk in enumerate(self.transformer.transformer_blocks):
            if idx not in self.block_indices:
                continue
            orig_proc = blk.attn.processor
            self._orig_procs[idx] = orig_proc

            class _Wrap:
                def __init__(self, base_proc):
                    self.base_proc = base_proc

                def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                    if (
                        collector.enabled
                        and collector._collect_this_step
                        and encoder_hidden_states is not None
                        and collector.valid_txt_idx is not None
                    ):
                        with torch.no_grad():
                            bsz = hidden_states.shape[0]
                            q_img = attn.to_q(hidden_states)
                            k_img = attn.to_k(hidden_states)
                            k_txt = attn.add_k_proj(encoder_hidden_states)
                            hd = q_img.shape[-1] // attn.heads
                            q_img = q_img.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                            k_img = k_img.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                            k_txt = k_txt.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                            if getattr(attn, "norm_q", None) is not None:
                                q_img = attn.norm_q(q_img)
                            if getattr(attn, "norm_k", None) is not None:
                                k_img = attn.norm_k(k_img)
                            if getattr(attn, "norm_added_k", None) is not None:
                                k_txt = attn.norm_added_k(k_txt)
                            if image_rotary_emb is not None:
                                L_txt = k_txt.shape[2]
                                cos, sin = image_rotary_emb
                                q_img = apply_rotary_emb(q_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                k_img = apply_rotary_emb(k_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                k_txt = apply_rotary_emb(k_txt, (cos[:L_txt], sin[:L_txt]), sequence_dim=2)
                            k_all = torch.cat([k_txt, k_img], dim=2)
                            logits = torch.matmul(q_img.float(), k_all.float().transpose(-2, -1)) / math.sqrt(hd)
                            t_idx = collector.valid_txt_idx.to(logits.device)
                            p_slice = torch.softmax(logits, dim=-1)[0, :, :, t_idx]  # [H, M, L_p]
                            probs = p_slice.amax(dim=0) if collector.head_agg == "max" else p_slice.mean(dim=0)
                            if collector._step_accum is None or collector._step_accum.shape != probs.shape:
                                collector._step_accum = probs.detach()
                                collector._step_count = 1
                            else:
                                collector._step_accum += probs.detach()
                                collector._step_count += 1
                            collector.last_attn = collector._step_accum / float(collector._step_count)
                    return self.base_proc(
                        attn, hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        image_rotary_emb=image_rotary_emb,
                    )

            blk.attn.set_processor(_Wrap(orig_proc))


class StageResidualCacheController:
    """
    Lightweight TeaCache-style temporal residual reuse strictly inside same-shape stages
    (skips transformer blocks on selected final dense polishing steps, reusing the residual
    from the immediately preceding full-resolution step — Reviewer Q5 orthogonality test).
    """

    def __init__(self, transformer):
        self.transformer = transformer
        self._orig_forward = transformer.forward
        self.enabled = False
        self.skip_steps = set()
        self._step = 0
        self._prev_residual = None
        self._prev_shape = None
        self.cache_hits = 0

    def reset(self, enabled: bool = False, skip_steps: set = None):
        self.enabled = enabled
        self.skip_steps = set(skip_steps or [])
        self._step = 0
        self._prev_residual = None
        self._prev_shape = None

    def install(self):
        ctrl = self
        orig_fwd = self._orig_forward
        tf = self.transformer

        def _wrapped_forward(*args, **kwargs):
            if not ctrl.enabled:
                return orig_fwd(*args, **kwargs)
            step = ctrl._step
            ctrl._step += 1
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            if (
                step in ctrl.skip_steps
                and ctrl._prev_residual is not None
                and hs is not None
                and hs.shape == ctrl._prev_shape
            ):
                ctrl.cache_hits += 1
                # Reuse cached velocity prediction (0th-order temporal residual cache)
                out_tensor = ctrl._prev_residual
                return_dict = kwargs.get("return_dict", True)
                if not return_dict:
                    return (out_tensor,)
                from diffusers.models.modeling_outputs import Transformer2DModelOutput
                return Transformer2DModelOutput(sample=out_tensor)
            out = orig_fwd(*args, **kwargs)
            sample = out[0] if isinstance(out, tuple) else out.sample
            if hs is not None:
                ctrl._prev_shape = hs.shape
                ctrl._prev_residual = sample.detach()
            return out

        tf.forward = _wrapped_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="camenduru/FLUX.1-dev-diffusers")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[
            "dense_28s", "dense_8s", "dense_6s",
            "jit_7x", "ours_7x_hmax", "ours_7x_native_sum_hmax",
            "ours_8x_native_sum", "ours_7x_native_teacache",
            "jit_10x_rep_pad", "ours_10x_hmax", "ours_10x_native_sum_hmax",
        ],
    )
    ap.add_argument("--out-root", default="/content/gate2b_flux1dev_pareto_N50")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_disjoint_geneval_val(args.n_prompts)
    dtype = torch.bfloat16
    print(f"Gate 2b FLUX.1-dev BF16 1024px Pareto Check [Disjoint GenEval Val N={len(prompts)}]", flush=True)

    tok1 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    tok2 = T5TokenizerFast.from_pretrained(args.model, subfolder="tokenizer_2")
    cache_path = out_root / f"flux1dev_val_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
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
        del tmp, te1, te2
        gc.collect(); torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    tf = FluxTransformer2DModel.from_pretrained(args.model, subfolder="transformer", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")

    collector = Flux1ConfigurableJointCollector(tf)
    collector.install()
    tcache = StageResidualCacheController(tf)
    tcache.install()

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
    tcache.reset(enabled=False)
    _ = pipe_jit(
        prompt_embeds=w_pe.to("cuda"), pooled_prompt_embeds=w_ppe.to("cuda"),
        height=args.res, width=args.res, num_inference_steps=11, guidance_scale=3.5,
        generator=torch.Generator("cuda").manual_seed(42),
    )

    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}

        if cname.startswith("dense_"):
            n_steps = int(cname.split("_")[1].rstrip("s"))
            collector.enabled = False
            tcache.reset(enabled=False)
            print(f"\n>>> [{cname}] {n_steps}-step Dense BF16 1024px ({len(prompts)} imgs)", flush=True)
            for i, item in enumerate(prompts):
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and pid in times:
                    continue
                pe, ppe, _ = cached[pid]
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe_dense(
                    prompt_embeds=pe.to("cuda"), pooled_prompt_embeds=ppe.to("cuda"),
                    height=args.res, width=args.res, num_inference_steps=n_steps, guidance_scale=3.5,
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
        use_tcache = ("teacache" in cname)
        cache_skips = {8, 10} if use_tcache else set()  # skip 2 of 4 dense finishing steps on default_7x (steps 7..10)!
        use_native_sum = ("native_sum" in cname or "native_teacache" in cname)

        if cname in ("jit_7x", "ours_7x_hmax", "ours_7x_hmean", "ours_7x_native_sum_hmax", "ours_7x_teacache", "ours_7x_native_teacache"):
            pipe_jit.set_params(preset="default_7x")
            steps = 11
            use_sem = (cname != "jit_7x")
            pad_mode = "zero" if cname == "jit_7x" else "replicate"
        elif cname in ("ours_8x_rep_pad", "ours_8x_native_sum"):
            pipe_jit.set_params(
                preset=None, total_steps=10,
                stage_ratios=[0.30, 0.60, 0.85, 1.00],
                sparsity_ratios=[0.32, 0.55, 0.78, 1.00],
                use_checkerboard_init=True, use_adaptive=True, use_beta_sigmas=True,
                alpha=1.4, beta=0.425, microflow_relax_steps=3,
            )
            steps = 10
            use_sem, pad_mode = True, "replicate"
        elif cname in ("jit_10x_rep_pad", "ours_10x_hmax", "ours_10x_hmean", "ours_10x_native_sum_hmax"):
            pipe_jit.set_params(
                preset=None, total_steps=10,
                stage_ratios=[0.35, 0.65, 0.90, 1.00],
                sparsity_ratios=[0.25, 0.45, 0.68, 1.00],
                use_checkerboard_init=True, use_adaptive=True, use_beta_sigmas=True,
                alpha=1.4, beta=0.425, microflow_relax_steps=3,
            )
            steps = 10
            use_sem = (cname != "jit_10x_rep_pad")
            pad_mode = "replicate"
        else:
            raise ValueError(f"Unknown config: {cname}")

        stage_steps = pipe_jit.params["stage_steps"]
        collect_steps = {s - 1 for s, dens in zip(stage_steps[:-1], pipe_jit.params["sparsity_ratios"][1:]) if dens < 0.999}
        pipe_jit.use_semantic_jit = use_sem
        pipe_jit.variance_pad_mode = pad_mode
        pipe_jit.entropy_gamma = 0.0 if use_native_sum else 2.0
        pipe_jit._tok_agg_override = "sum" if use_native_sum else "max"
        print(f"\n>>> [{cname}] steps={steps} pad={pad_mode} sem={use_sem} agg={head_agg} native_sum={use_native_sum} collect={sorted(collect_steps)} tcache={sorted(cache_skips)}", flush=True)

        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, ppe, v_idx = cached[pid]
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            collector.reset(valid_txt_idx=v_idx, collect_steps=collect_steps, head_agg=head_agg)
            collector.enabled = use_sem
            tcache.reset(enabled=use_tcache, skip_steps=cache_skips)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = pipe_jit(
                prompt_embeds=pe.to("cuda"), pooled_prompt_embeds=ppe.to("cuda"),
                height=args.res, width=args.res, num_inference_steps=steps, guidance_scale=3.5,
                generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            collector.enabled = False
            tcache.reset(enabled=False)
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 10 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={np.mean(list(times.values())):.3f}s/img", flush=True)

    del pipe_jit, pipe_dense, collector, tcache, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    # Evaluate using the fixed native-res CLIP-IQA + exact McNemar + bootstrap CI + KID/FID evaluator
    # Note: pass our disjoint validation prompt list directly!
    import score_maintrack_fast as smf
    smf.get_stratified_geneval = lambda n: prompts
    pairs = [
        ("jit_7x", "ours_7x_hmax"),
        ("jit_7x", "ours_7x_native_sum_hmax"),
        ("dense_8s", "ours_7x_native_sum_hmax"),
        ("dense_8s", "jit_7x"),
        ("jit_7x", "ours_8x_native_sum"),
        ("jit_7x", "ours_7x_native_teacache"),
        ("dense_6s", "ours_7x_native_teacache"),
        ("jit_10x_rep_pad", "ours_10x_hmax"),
        ("jit_10x_rep_pad", "ours_10x_native_sum_hmax"),
        ("ours_10x_hmax", "ours_10x_native_sum_hmax"),
        ("dense_6s", "ours_10x_native_sum_hmax"),
        ("dense_6s", "jit_10x_rep_pad"),
    ]
    evaluate_dir_batched(
        out_root=out_root,
        n_prompts=len(prompts),
        configs=args.configs,
        dense_name="dense_28s",
        pairs=pairs,
        out_json=out_root / f"results_gate2b_flux1dev_pareto_N{len(prompts)}.json",
        title="Gate 2b FLUX.1-dev BF16 1024px (Disjoint Val N=50)",
        batch_size=16,
    )


if __name__ == "__main__":
    main()
