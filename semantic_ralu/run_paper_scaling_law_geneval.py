#!/usr/bin/env python3
"""
Paper Scaling-Law Validation on Official GenEval (N = 200 Stratified Across All 6 Official Categories)
using black-forest-labs/FLUX.2-klein-base-4B (pure BF16/FP16, exact deterministic Stage-2 anchor grid).

Evaluates BOTH high-sparsity regimes head-to-head against Official CVPR 2026 JiT on JiT's exact dataset & metrics:
  - 10x Regime (10s, [0.25, 0.45, 0.68, 1.00]): jit_10x vs. ours_10x
  - 11x Regime ( 9s, [0.25, 0.50, 1.00]):       jit_11x vs. ours_11x
  - (Optional) 7x Anchor (11s, [0.32, 0.60, 1.00]): jit_7x (wall-clock & quality ceiling reference)

Exact JiT Table 1 Metrics:
  - CLIP-IQA ↑, HPSv2.1 ↑, GenEval ↑ (Mask2Former-Swin-L-COCO + CLIP-ViT-L/14), PickScore v1 ↑, CLIPScore ↑
  - Paired 2-sided Wilcoxon tests (N = 200) per regime!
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
from probe_dirA_sparse_stage0 import Flux2MultiStageSemanticJiT, patch_collector_multistep
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from run_paper_jit_official_benchmarks import OfficialGenEvalScorer, load_geneval_prompts
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_stratified_geneval(n_total: int = 200) -> list:
    all_ge = load_geneval_prompts()
    if n_total >= len(all_ge):
        return all_ge
    cats = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
    by_cat = {c: [p for p in all_ge if p["category"] == c] for c in cats}
    out = []
    # Distribute evenly (~33-34 per category) preserving official GenEval balance
    per_c = n_total // len(cats)
    rem = n_total - per_c * len(cats)
    for idx, c in enumerate(cats):
        k = per_c + (1 if idx < rem else 0)
        out.extend(by_cat[c][:k])
    return out


def evaluate_scaling_geneval(out_root: Path, prompts: list, configs: list):
    import open_clip
    from huggingface_hub import hf_hub_download
    from scipy.stats import wilcoxon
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

    clip_model, _, clip_prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")

    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()
    geneval_scorer = OfficialGenEvalScorer(device=device)

    @torch.no_grad()
    def score_one(im: Image.Image, item: dict):
        im_rgb = im.convert("RGB")
        ptxt = item["prompt"]
        iqa = float(clip_iqa(pil_to_tensor(im_rgb).unsqueeze(0).to(device).float() / 255.0).item())

        hi = hps_prep(im_rgb).unsqueeze(0).to(device); ht = hps_tok([ptxt]).to(device)
        hie = hps_model.encode_image(hi); hie = hie / hie.norm(dim=-1, keepdim=True)
        hte = hps_model.encode_text(ht);  hte = hte / hte.norm(dim=-1, keepdim=True)
        hps21 = float((hie @ hte.T).item()) * 100.0

        ci = clip_prep(im_rgb).unsqueeze(0).to(device); ct = clip_tok([ptxt]).to(device)
        cie = clip_model.encode_image(ci); cie = cie / cie.norm(dim=-1, keepdim=True)
        cte = clip_model.encode_text(ct);  cte = cte / cte.norm(dim=-1, keepdim=True)
        cs = float((cie @ cte.T).item())

        pi = pick_proc(images=im_rgb, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pt = pick_proc(text=ptxt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pie = pick_model.get_image_features(**pi)
        if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
        pie = pie / pie.norm(dim=-1, keepdim=True)
        pte = pick_model.get_text_features(**pt)
        if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
        pte = pte / pte.norm(dim=-1, keepdim=True)
        pk = float((pick_model.logit_scale.exp() * (pte @ pie.T)).item())

        ge_ok = 1.0 if geneval_scorer.evaluate_image(im_rgb, item["meta"])["correct"] else 0.0
        return {"id": item["id"], "cat": item["category"], "clip_iqa": iqa, "hpsv21": hps21, "pick": pk, "clip": cs, "geneval_ok": ge_ok}

    summary = {}
    for cname in configs:
        cdir = out_root / cname
        ctimes = json.loads((cdir / "timings.json").read_text())
        rows = []
        for idx, item in enumerate(prompts):
            p_path = cdir / f"{item['id']}.png"
            if not p_path.exists():
                continue
            rows.append(score_one(Image.open(p_path), item))
            if (idx + 1) % 100 == 0 or idx == len(prompts) - 1:
                print(f"  Scored [{cname}] {idx+1}/{len(prompts)}", flush=True)
        avg_s = float(np.mean([ctimes[r["id"]] for r in rows if r["id"] in ctimes]))
        cats = sorted(set(r["cat"] for r in rows))
        by_cat = {
            c: {
                "n": len([r for r in rows if r["cat"] == c]),
                "clip_iqa": round(float(np.mean([r["clip_iqa"] for r in rows if r["cat"] == c])), 4),
                "hpsv21": round(float(np.mean([r["hpsv21"] for r in rows if r["cat"] == c])), 4),
                "pick": round(float(np.mean([r["pick"] for r in rows if r["cat"] == c])), 4),
                "clip": round(float(np.mean([r["clip"] for r in rows if r["cat"] == c])), 4),
                "geneval": round(float(np.mean([r["geneval_ok"] for r in rows if r["cat"] == c])), 4),
            }
            for c in cats
        }
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "clip_iqa": round(float(np.mean([r["clip_iqa"] for r in rows])), 4),
            "hpsv21": round(float(np.mean([r["hpsv21"] for r in rows])), 4),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "geneval_overall": round(float(np.mean([by_cat[c]["geneval"] for c in cats])), 4),
            "geneval_micro": round(float(np.mean([r["geneval_ok"] for r in rows])), 4),
            "by_cat": by_cat,
            "per_image": rows,
        }

    base_t = summary[configs[0]]["avg_s"]
    print("\n" + "=" * 116)
    print(f"{'GenEval-200 Scaling Config':26s} | {'Time':>6s} | {'vs 7x':>6s} | {'CLIP-IQA↑':>9s} | {'HPSv2.1↑':>8s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {'GenEval↑':>8s}")
    print("-" * 116)
    for k in configs:
        v = summary[k]
        print(f"{k:26s} | {v['avg_s']:5.2f}s | {base_t/v['avg_s']:5.2f}x | {v['clip_iqa']:9.4f} | {v['hpsv21']:8.4f} | {v['pick']:7.4f} | {v['clip']:7.4f} | {v['geneval_overall']:8.4f}")
    print("=" * 116)

    pvals = {}
    for base, ours in [("jit_10x", "ours_10x"), ("jit_11x", "ours_11x")]:
        if base in summary and ours in summary:
            bmap = {r["id"]: r for r in summary[base]["per_image"]}
            omap = {r["id"]: r for r in summary[ours]["per_image"]}
            pair_p = {}
            print(f"\n--- 2-sided Paired Wilcoxon: {ours} vs {base} (N={len(bmap)}) ---")
            for m in ["clip_iqa", "hpsv21", "pick", "clip", "geneval_ok"]:
                b = [bmap[k][m] for k in bmap if k in omap]
                o = [omap[k][m] for k in bmap if k in omap]
                nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
                p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
                pair_p[m] = {"jit": round(float(np.mean(b)), 4), "ours": round(float(np.mean(o)), 4), "delta": round(float(np.mean(o)-np.mean(b)), 4), "p_2sided": p2}
                print(f"  {m:10s}: {np.mean(b):.4f} -> {np.mean(o):.4f} (Δ={np.mean(o)-np.mean(b):+.4f}, p={p2:.3e})")
            pvals[f"{ours}_vs_{base}"] = pair_p

    return {"summary": summary, "wilcoxon": pvals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--out-root", default="/content/paper_scaling_geneval_200")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--configs", nargs="+", default=["jit_7x", "jit_10x", "ours_10x", "jit_11x", "ours_11x"])
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_stratified_geneval(args.n_prompts)
    print(f"Stratified Official GenEval N={len(prompts)} | {Counter(p['category'] for p in prompts)}", flush=True)

    schedule_map = {
        "jit_7x":   (False, 11, [0.40, 0.65, 1.00],       [0.32, 0.60, 1.00]),
        "jit_10x":  (False, 10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        "ours_10x": (True,  10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        "jit_11x":  (False,  9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
        "ours_11x": (True,   9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
    }

    if not args.eval_only:
        tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        cache_path = out_root / f"qwen3_ge_{len(prompts)}.pt"
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        else:
            print(f"Phase A: Pre-encoding {len(prompts)} Official GenEval prompts with Qwen3-4B...", flush=True)
            te = AutoModelForCausalLM.from_pretrained(
                args.model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
            )
            tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
            cached = {"prompts": {}}
            with torch.no_grad():
                npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
                cached["neg"] = npe.cpu()
                for idx, item in enumerate(prompts):
                    pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                    v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, 512)
                    cached["prompts"][item["id"]] = (pe.cpu(), v_idx)
                    if (idx + 1) % 50 == 0 or idx == len(prompts) - 1:
                        print(f"  Encoded {idx+1}/{len(prompts)}", flush=True)
            del tmp, te
            gc.collect(); torch.cuda.empty_cache()
            torch.save(cached, cache_path)

        tf = Flux2Transformer2DModel.from_pretrained(
            args.model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
        )
        vae = AutoencoderKLFlux2.from_pretrained(
            args.model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
        )
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
        pipe = Flux2MultiStageSemanticJiT(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
        pipe.set_progress_bar_config(disable=True)
        pipe.setup_multistage(semantic_weight=0.70, entropy_gamma=2.0)
        patch_collector_multistep(pipe._attn_collector, pipe)
        npe_g = cached["neg"].to("cuda")

        # Warmup
        pipe.set_custom_schedule(11, [0.40, 0.65, 1.00], [0.32, 0.60, 1.00])
        pipe.use_semantic_jit = False
        w_pe, _ = cached["prompts"][prompts[0]["id"]]
        _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=args.res, width=args.res,
                 num_inference_steps=11, guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(42))

        for cname in args.configs:
            use_sem, steps, s_ratios, densities = schedule_map[cname]
            cdir = out_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            t_path = cdir / "timings.json"
            times = json.loads(t_path.read_text()) if t_path.exists() else {}
            pipe.set_custom_schedule(steps, s_ratios, densities)
            pipe.use_semantic_jit = use_sem
            print(f"\n>>> [{cname}] N={len(prompts)} steps={steps} densities={densities} trans={pipe.transition_cond_steps}", flush=True)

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
                    height=args.res, width=args.res, num_inference_steps=steps,
                    guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                pipe._attn_collector.active = False
                im.save(out_p)
                times[pid] = round(dt, 4)
                if (i + 1) % 40 == 0 or i == len(prompts) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
            t_path.write_text(json.dumps(times, indent=2))

        del pipe, tf, vae, cached
        gc.collect(); torch.cuda.empty_cache()

    if not args.skip_eval:
        res = evaluate_scaling_geneval(out_root, prompts, args.configs)
        out_json = out_root / f"results_scaling_geneval_N{len(prompts)}.json"
        out_json.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
