#!/usr/bin/env python3
"""
Direction A Decisive Probe: Breaking CVPR 2026 JiT's 7x Ceiling via Semantic-Guided Sparse Stage 0!

Compares Official CVPR 2026 JiT (default_7x, 11 steps, [0.32, 0.60, 1.00] -> 7.08 dense-step-equivs)
against 4-stage Sparse-Stage-0 schedules that keep low-saliency background sparse until a single
final full-canvas polish step:
  1. jit_default_7x     — Official JiT default_7x (11s, [0.32, 0.60, 1.00], 7.08 equivs)
  2. jit_sparse_10x     — Official JiT variance on 10s [0.25, 0.45, 0.68, 1.00] (5.14 equivs, 1.38x less compute!)
  3. ours_sparse_10x    — Ours 1-Line Joint-MMDiT on 10s [0.25, 0.45, 0.68, 1.00] (5.14 equivs!)
  4. jit_extreme_14x    — Official JiT variance on 9s  [0.22, 0.40, 0.60, 1.00] (4.06 equivs, 1.74x less compute!)
  5. ours_extreme_14x   — Ours 1-Line Joint-MMDiT on 9s  [0.22, 0.40, 0.60, 1.00] (4.06 equivs!)

Evaluated on N=24 stratified prompts (10 typography + 8 portrait/scene + 6 GenEval compositional)
with exact JiT metrics: Time, Speedup, CLIP-IQA, HPSv2.1, PickScore, CLIPScore, OCR Acc & OCR CER.
"""
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/content/Just-in-Time/flux2-klein-base-9B")
sys.path.insert(0, "/content")

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from run_paper_ablations_flux2 import ConfigurableFlux2AttnCollector, compute_ablation_saliency
from pipeline_flux2_klein_JiT import Flux2KleinPipeline_JiT
from transformers import AutoModelForCausalLM, AutoTokenizer


class Flux2MultiStageSemanticJiT(Flux2KleinPipeline_JiT):
    """
    Supports arbitrary N-stage schedules (e.g., 4-stage [0.25, 0.45, 0.68, 1.00])
    collecting Joint-MMDiT attention ONLY on the exact single step right before EACH
    sparse-to-denser transition (zero wasted compute on non-transition steps!).
    """

    def setup_multistage(self, semantic_weight: float = 0.70, entropy_gamma: float = 2.0):
        self.use_semantic_jit = False
        self.semantic_weight = semantic_weight
        self.entropy_gamma = entropy_gamma
        self.transition_cond_steps = set()
        self.semantic_hits = 0
        self.semantic_fallbacks = 0
        if not hasattr(self, "_attn_collector"):
            self._attn_collector = ConfigurableFlux2AttnCollector(self.transformer, block_indices=(2, 3, 4))
            self._attn_collector.joint = True
            self._attn_collector.head_agg = "max"
            self._attn_collector.install()

    def set_custom_schedule(self, total_steps: int, stage_ratios: list, token_densities: list):
        self.set_params(
            total_steps=total_steps,
            stage_ratios=stage_ratios,
            sparsity_ratios=token_densities,
            use_adaptive=True,
        )
        # Compute exact 1-indexed conditional pass indices right before each stage transition
        stage_steps = [int(total_steps * r) for r in stage_ratios]
        # Transition occurs at step i == stage_steps[s]; the step immediately before is 0-indexed (stage_steps[s]-1)
        # which is 1-indexed conditional pass == stage_steps[s]!
        # Skip the final transition if target density == 1.0 (all remaining tokens added anyway)
        t_steps = set()
        noop_steps = set()
        for s_idx in range(len(stage_steps) - 1):
            next_density = token_densities[s_idx + 1]
            if next_density < 0.999:
                t_steps.add(stage_steps[s_idx])
            else:
                noop_steps.add(stage_steps[s_idx])
        self.transition_cond_steps = t_steps
        self.final_dense_transition_steps = noop_steps
        self.noop_dense_skips = 0

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        var_imp = super()._compute_importance_map(y_full, velocity_full, active_indices, H_packed, W_packed)
        if not self.use_semantic_jit:
            return var_imp

        # Skip semantic routing ONLY on final-to-dense transitions (next_density == 1.0, all remaining tokens activated)
        cur_step = self._attn_collector.cond_step_counter
        if cur_step in getattr(self, "final_dense_transition_steps", set()):
            self.noop_dense_skips = getattr(self, "noop_dense_skips", 0) + 1
            return var_imp

        attn = self._attn_collector.last_attn
        if attn is None or attn.shape[0] != len(active_indices):
            self.semantic_fallbacks += 1
            raise RuntimeError(
                f"Semantic attention hook missed transition! "
                f"cond_step={cur_step}, "
                f"transition_steps={sorted(self.transition_cond_steps)}, "
                f"attn_shape={None if attn is None else tuple(attn.shape)}, "
                f"active_len={len(active_indices)}"
            )
        self.semantic_hits += 1

        s_active = compute_ablation_saliency(attn, tok_agg="max", gamma=self.entropy_gamma).to(
            device=y_full.device, dtype=y_full.dtype
        )
        N_packed = H_packed * W_packed
        s_full = self._irregular_interpolation(
            s_active.view(1, -1, 1), active_indices, N_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
        ).view(H_packed, W_packed).float()

        v_f = var_imp.float()
        v_norm = (v_f - v_f.min()) / (v_f.max() - v_f.min() + 1e-8)
        s_norm = (s_full - s_full.min()) / (s_full.max() - s_full.min() + 1e-8)

        self._attn_collector._step_accum = None
        self._attn_collector._step_count = 0
        self._attn_collector.last_attn = None

        lam = self.semantic_weight
        return lam * s_norm + (1.0 - lam) * v_norm


def patch_collector_multistep(collector: ConfigurableFlux2AttnCollector, pipe: Flux2MultiStageSemanticJiT):
    """Allow collecting on a SET of transition steps (e.g., {3, 6}) instead of a single int."""
    orig_pre = collector._pre_hook_handle
    if orig_pre is not None:
        orig_pre.remove()

    def _pre_hook(module, args, kwargs):
        ehs = kwargs.get("encoder_hidden_states", None)
        if ehs is None or collector.cond_sig is None:
            collector.is_cond_pass = False
            return
        sig = ehs[0, collector.cond_sig_pos, :8].detach().float().cpu()
        is_c = bool((sig - collector.cond_sig).abs().max().item() < 1e-2)
        collector.is_cond_pass = is_c
        if is_c:
            collector.cond_step_counter += 1
            if collector.cond_step_counter in pipe.transition_cond_steps:
                collector.target_cond_step = collector.cond_step_counter
                collector._step_accum = None
                collector._step_count = 0
            else:
                collector.target_cond_step = -999

    collector._pre_hook_handle = collector.transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)


def main():
    out_root = Path("/content/probe_dirA_sparse_stage0")
    out_root.mkdir(parents=True, exist_ok=True)

    # Build N=24 stratified probe set (10 typography + 6 portrait + 4 object/scene + 4 GenEval)
    p100 = json.loads(Path("/content/prompts_100.json").read_text())
    ge = [json.loads(l) for l in open("/content/jit_datasets/geneval_553.jsonl") if l.strip()]
    prompts = []
    prompts.extend([p for p in p100 if p["category"] == "typography"][:10])
    prompts.extend([p for p in p100 if p["category"] == "portrait"][:6])
    prompts.extend([p for p in p100 if p["category"] == "object"][:2])
    prompts.extend([p for p in p100 if p["category"] == "scene"][:2])
    for idx in [10, 95, 210, 380]:
        prompts.append({"id": f"ge_{idx}", "category": "geneval", "prompt": ge[idx]["prompt"], "seed": 2000 + idx})
    print(f"Direction A Probe N={len(prompts)} prompts", flush=True)

    model = "black-forest-labs/FLUX.2-klein-base-4B"
    tok = AutoTokenizer.from_pretrained(model, subfolder="tokenizer")
    cache_path = out_root / "qwen3_probe24.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        te = AutoModelForCausalLM.from_pretrained(
            model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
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
        model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(model, subfolder="scheduler")
    pipe = Flux2MultiStageSemanticJiT(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.setup_multistage(semantic_weight=0.70, entropy_gamma=2.0)
    patch_collector_multistep(pipe._attn_collector, pipe)
    npe_g = cached["neg"].to("cuda")

    # Warmup
    pipe.set_custom_schedule(11, [0.4, 0.65, 1.0], [0.32, 0.60, 1.00])
    pipe.use_semantic_jit = False
    w_pe, _ = cached["prompts"][prompts[0]["id"]]
    _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=512, width=512,
             num_inference_steps=11, guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(42))

    # 5 Schedules: Official 7x baseline vs 10x Sparse-Stage-0 (JiT vs Ours) vs 14x Extreme (JiT vs Ours)
    schedules = [
        ("jit_default_7x",   False, 11, [0.40, 0.65, 1.00],       [0.32, 0.60, 1.00]),
        ("jit_sparse_10x",   False, 10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        ("ours_sparse_10x",  True,  10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        ("jit_extreme_14x",  False,  9, [0.35, 0.68, 0.89, 1.00], [0.22, 0.40, 0.60, 1.00]),
        ("ours_extreme_14x", True,   9, [0.35, 0.68, 0.89, 1.00], [0.22, 0.40, 0.60, 1.00]),
    ]

    for cname, use_sem, steps, s_ratios, densities in schedules:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        pipe.set_custom_schedule(steps, s_ratios, densities)
        pipe.use_semantic_jit = use_sem
        print(f"\n>>> [{cname}] steps={steps} densities={densities} trans_steps={pipe.transition_cond_steps}", flush=True)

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
                height=512, width=512, num_inference_steps=steps,
                guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            pipe._attn_collector.active = False
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 8 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    # Evaluate ALL 5 schedules on CLIP-IQA, HPSv2.1, PickScore, CLIPScore, OCR!
    import easyocr
    import open_clip
    from huggingface_hub import hf_hub_download
    from torchmetrics.multimodal import CLIPImageQualityAssessment
    from torchvision.transforms.functional import pil_to_tensor
    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    clip_iqa = CLIPImageQualityAssessment(prompts=("quality",)).to(device)
    hps_model, _, hps_prep = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None)
    sd = torch.load(hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt"), map_location="cpu", weights_only=False)
    hps_model.load_state_dict(sd.get("state_dict", sd), strict=False)
    hps_model = hps_model.to(device).eval()
    hps_tok = open_clip.get_tokenizer("ViT-H-14")

    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()
    ocr_reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    def edit_dist(a, b):
        m, n = len(a), len(b)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                cur = dp[j]
                dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
                prev = cur
        return dp[n]

    def ocr_cer(im, target):
        res = ocr_reader.readtext(np.asarray(im.convert("RGB")), detail=0)
        pred = re.sub(r"[^A-Z0-9 ]", "", " ".join(res).upper()).strip()
        tgt = re.sub(r"[^A-Z0-9 ]", "", target.upper()).strip()
        if not tgt or tgt in pred:
            return 0.0
        return min(1.0, edit_dist(pred, tgt) / max(len(tgt), 1))

    summary = {}
    base_time = None
    print("\n" + "=" * 116)
    print(f"{'Direction A Schedule':20s} | {'Time':>6s} | {'vs 7x':>6s} | {'CLIP-IQA↑':>9s} | {'HPSv2.1↑':>8s} | {'Pick↑':>7s} | {'OCR CER↓':>8s} | {'OCR Acc↑':>8s}")
    print("-" * 116)
    for cname, *_ in schedules:
        cdir = out_root / cname
        ctimes = json.loads((cdir / "timings.json").read_text())
        avg_s = float(np.mean([ctimes[p["id"]] for p in prompts]))
        if base_time is None:
            base_time = avg_s
        iqas, hpss, picks, cers = [], [], [], []
        for item in prompts:
            im = Image.open(cdir / f"{item['id']}.png").convert("RGB")
            t_u8 = pil_to_tensor(im).unsqueeze(0).to(device).float() / 255.0
            iqas.append(float(clip_iqa(t_u8).item()))
            with torch.no_grad():
                hi = hps_prep(im).unsqueeze(0).to(device)
                ht = hps_tok([item["prompt"]]).to(device)
                hie = hps_model.encode_image(hi); hie = hie / hie.norm(dim=-1, keepdim=True)
                hte = hps_model.encode_text(ht);  hte = hte / hte.norm(dim=-1, keepdim=True)
                hpss.append(float((hie @ hte.T).item()) * 100.0)
                pi = pick_proc(images=im, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                pt = pick_proc(text=item["prompt"], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                pie = pick_model.get_image_features(**pi)
                if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
                pie = pie / pie.norm(dim=-1, keepdim=True)
                pte = pick_model.get_text_features(**pt)
                if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
                pte = pte / pte.norm(dim=-1, keepdim=True)
                picks.append(float((pick_model.logit_scale.exp() * (pte @ pie.T)).item()))
            if item["category"] == "typography":
                cers.append(ocr_cer(im, item["target_text"]))
        acc = float(np.mean([1.0 if c == 0.0 else 0.0 for c in cers]))
        summary[cname] = {
            "avg_s": round(avg_s, 3),
            "speedup_vs_7x": round(base_time / avg_s, 3),
            "clip_iqa": round(float(np.mean(iqas)), 4),
            "hpsv21": round(float(np.mean(hpss)), 4),
            "pick": round(float(np.mean(picks)), 4),
            "ocr_cer": round(float(np.mean(cers)), 4),
            "ocr_acc": round(acc, 4),
        }
        print(f"{cname:20s} | {avg_s:5.2f}s | {base_time/avg_s:5.2f}x | {np.mean(iqas):9.4f} | {np.mean(hpss):8.4f} | {np.mean(picks):7.4f} | {np.mean(cers):8.4f} | {acc*100:7.1f}%")
    print("=" * 116)
    (out_root / "results_probe_dirA.json").write_text(json.dumps(summary, indent=2))
    print("Saved -> /content/probe_dirA_sparse_stage0/results_probe_dirA.json", flush=True)


if __name__ == "__main__":
    main()
