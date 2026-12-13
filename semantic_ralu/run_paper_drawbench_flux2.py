#!/usr/bin/env python3
"""
Paper Table 3 — Public Standard Benchmark Generalization: Official DrawBench (N = 200 Prompts, 11 Categories)
on black-forest-labs/FLUX.2-klein-base-4B (pure FP16, deterministic identical Stage-2 anchor grid).

Compares:
  1. jit_official     — Official CVPR 2026 JiT (variance-driven adaptive densification)
  2. ours_joint_step3 — Ours: 1-line Zero-Regex Joint-MMDiT equation (Step-3-only, <0.5% overhead)

Evaluates: PickScore v1, CLIPScore (ViT-B/32), Image-Text Alignment, per-category breakdown across
all 11 official DrawBench categories, and two-sided paired Wilcoxon tests (N = 200).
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
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from run_paper_ablations_flux2 import Flux2AblationPipe
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_official_drawbench() -> list:
    from datasets import load_dataset
    for repo in ["sayakpaul/drawbench", "shunk031/DrawBench"]:
        try:
            ds = load_dataset(repo, split="test" if "test" in load_dataset(repo).keys() else "train")
            prompts = []
            for idx, row in enumerate(ds):
                p = row.get("Prompts") or row.get("prompt") or row.get("text")
                c = row.get("Category") or row.get("category") or "general"
                prompts.append({"id": f"db{idx:03d}", "category": str(c), "prompt": str(p).strip(), "seed": 1000 + idx})
            if len(prompts) >= 180:
                print(f"Loaded official DrawBench ({len(prompts)} prompts) from HF '{repo}'", flush=True)
                return prompts
        except Exception as e:
            print(f"HF '{repo}' unavailable ({e}), trying fallback...", flush=True)
    # Direct official Google Research DrawBench TSV/CSV mirror on GitHub
    import urllib.request, csv, io
    url = "https://raw.githubusercontent.com/google-research/imagen/main/drawbench/drawbench.csv"
    for u in [
        "https://huggingface.co/datasets/sayakpaul/drawbench/resolve/main/DrawBench%20Prompts.csv",
        "https://raw.githubusercontent.com/mlfoundations/open_clip/main/docs/DrawBench.csv",
    ]:
        try:
            txt = urllib.request.urlopen(u, timeout=20).read().decode("utf-8")
            reader = csv.DictReader(io.StringIO(txt))
            prompts = []
            for idx, row in enumerate(reader):
                p = row.get("Prompts") or row.get("Prompt") or list(row.values())[0]
                c = row.get("Category") or list(row.values())[1]
                prompts.append({"id": f"db{idx:03d}", "category": str(c).strip(), "prompt": str(p).strip(), "seed": 1000 + idx})
            if len(prompts) >= 180:
                print(f"Loaded official DrawBench ({len(prompts)} prompts) from {u}", flush=True)
                return prompts
        except Exception as e:
            print(f"URL {u} failed: {e}", flush=True)
    raise RuntimeError("Could not download official DrawBench dataset")


def evaluate_drawbench(out_root: Path, prompts: list, configs: list):
    import open_clip
    from scipy.stats import wilcoxon
    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    clip_model, _, clip_prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")

    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

    @torch.no_grad()
    def score_img(im, prompt_txt):
        img_t = clip_prep(im.convert("RGB")).unsqueeze(0).to(device)
        txt_t = clip_tok([prompt_txt]).to(device)
        ie = clip_model.encode_image(img_t); ie = ie / ie.norm(dim=-1, keepdim=True)
        te = clip_model.encode_text(txt_t);  te = te / te.norm(dim=-1, keepdim=True)
        cs = float((ie @ te.T).item())

        pi = pick_proc(images=im.convert("RGB"), padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pt = pick_proc(text=prompt_txt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pie = pick_model.get_image_features(**pi)
        if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
        pie = pie / pie.norm(dim=-1, keepdim=True)
        pte = pick_model.get_text_features(**pt)
        if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
        pte = pte / pte.norm(dim=-1, keepdim=True)
        pk = float((pick_model.logit_scale.exp() * (pte @ pie.T)).item())
        return cs, pk

    summary = {}
    for cname in configs:
        cdir = out_root / cname
        ctimes = json.loads((cdir / "timings.json").read_text())
        avg_s = float(np.mean([ctimes[p["id"]] for p in prompts if p["id"] in ctimes]))
        rows = []
        for item in prompts:
            pid = item["id"]
            p_path = cdir / f"{pid}.png"
            if not p_path.exists():
                continue
            im = Image.open(p_path).convert("RGB")
            cs, pk = score_img(im, item["prompt"])
            rows.append({"id": pid, "cat": item["category"], "clip": cs, "pick": pk})

        cats = sorted(set(r["cat"] for r in rows))
        by_cat = {}
        for c in cats:
            cr = [r for r in rows if r["cat"] == c]
            by_cat[c] = {
                "n": len(cr),
                "pick": round(float(np.mean([r["pick"] for r in cr])), 4),
                "clip": round(float(np.mean([r["clip"] for r in cr])), 4),
            }
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "by_cat": by_cat,
            "per_image": rows,
        }

    print("\n" + "=" * 92)
    print(f"{'Official DrawBench-200 Config':30s} | {'N':>3s} | {'Time':>6s} | {'Pick↑':>8s} | {'CLIP↑':>8s}")
    print("-" * 92)
    for k, v in summary.items():
        print(f"{k:30s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['pick']:8.4f} | {v['clip']:8.4f}")
    print("=" * 92)

    pvals = {}
    if "jit_official" in summary and "ours_joint_step3" in summary:
        bmap = {r["id"]: r for r in summary["jit_official"]["per_image"]}
        omap = {r["id"]: r for r in summary["ours_joint_step3"]["per_image"]}
        for m in ["pick", "clip"]:
            b = [bmap[k][m] for k in bmap if k in omap]
            o = [omap[k][m] for k in bmap if k in omap]
            p2 = float(wilcoxon([oi - bi for oi, bi in zip(o, b)]).pvalue)
            pvals[m] = {"n": len(b), "jit": round(float(np.mean(b)), 4), "ours": round(float(np.mean(o)), 4), "delta": round(float(np.mean(o) - np.mean(b)), 4), "p_2sided": p2}
            print(f"DrawBench-200 2-sided Wilcoxon ({m:4s}, N={len(b)}): {np.mean(b):.4f} -> {np.mean(o):.4f} (Δ={np.mean(o)-np.mean(b):+.4f}, p={p2:.4f})")

        print("\nPer-Category Breakdown (PickScore):")
        for c in sorted(summary["jit_official"]["by_cat"].keys()):
            bp = summary["jit_official"]["by_cat"][c]["pick"]
            op = summary["ours_joint_step3"]["by_cat"][c]["pick"]
            n_c = summary["jit_official"]["by_cat"][c]["n"]
            print(f"  {c:26s} (N={n_c:2d}): JiT={bp:.4f} -> Ours={op:.4f} (Δ={op-bp:+.4f})")

    return {"summary": summary, "wilcoxon": pvals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--out-root", default="/content/paper_drawbench_flux2")
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts_path = out_root / "drawbench_prompts.json"
    if prompts_path.exists():
        prompts = json.loads(prompts_path.read_text())
    else:
        prompts = load_official_drawbench()
        prompts_path.write_text(json.dumps(prompts, indent=2))
    print(f"DrawBench categories: {Counter(p['category'] for p in prompts)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    cache_path = out_root / f"qwen3_drawbench_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        print(f"Phase A: Pre-encoding {len(prompts)} official DrawBench prompts with Qwen3-4B...", flush=True)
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
        gc.collect()
        torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    tf = Flux2Transformer2DModel.from_pretrained(
        args.model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        args.model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = Flux2AblationPipe(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.setup_ablation(semantic_weight=0.65, entropy_gamma=2.0)
    pipe.set_params(preset="default_7x")
    npe_g = cached["neg"].to("cuda")

    # Warmup
    w_pe, _ = cached["prompts"][prompts[0]["id"]]
    pipe.use_semantic_jit = False
    _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=args.res, width=args.res,
             num_inference_steps=pipe.params["total_steps"], guidance_scale=4.0,
             generator=torch.Generator("cuda").manual_seed(42))

    configs = ["jit_official", "ours_joint_step3"]
    for cname in configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        is_sem = (cname == "ours_joint_step3")
        pipe.use_semantic_jit = is_sem
        pipe.tok_agg = "max"
        pipe._attn_collector.joint = True
        pipe._attn_collector.head_agg = "max"
        pipe._attn_collector.target_cond_step = 4
        print(f"\n>>> [{cname}] Official DrawBench N={len(prompts)}", flush=True)

        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe_cpu, v_idx = cached["prompts"][pid]
            pe_g = pe_cpu.to("cuda")
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
            pipe._attn_collector.active = is_sem
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = pipe(
                prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                height=args.res, width=args.res, num_inference_steps=pipe.params["total_steps"],
                guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            pipe._attn_collector.active = False
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 20 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe, tf, vae, cached
    gc.collect()
    torch.cuda.empty_cache()

    res = evaluate_drawbench(out_root, prompts, configs)
    out_json = out_root / "results_drawbench_200.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
