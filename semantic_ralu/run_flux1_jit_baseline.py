#!/usr/bin/env python3
"""
Head-to-Head CVPR 2026 JiT Baseline + Semantic-JiT (Unified) on FLUX.1 (Freepik/flux.1-lite-8B, 1024x1024, N=100).
Uses the exact same 100 prompts & seeds as results_N100_L7_1024.json so we can directly compare:
  - Official RALU (CVPR '26 Highlight)
  - Official JiT (CVPR '26)
  - Ours: Unified Semantic-RALU
  - Ours: Unified Semantic-JiT
"""
import argparse
import gc
import json
import math
import os
import re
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
    BitsAndBytesConfig,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from pipeline_flux_JiT import FluxPipeline_JiT
from semantic_ralu_flux import (
    FluxCrossAttnCollector,
    compute_entropy_weighted_saliency,
    find_quoted_token_mask,
)
from transformers import BitsAndBytesConfig as TfBnBConfig
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast


class FluxPipeline_SemanticJiT(FluxPipeline_JiT):
    """Overrides ONLY `_compute_importance_map()` -> 100% Iso-FLOP vs Official CVPR '26 JiT!"""

    def setup_semantic_jit(self, semantic_weight: float = 0.65, entropy_gamma: float = 2.0):
        self.use_semantic_jit = False
        self.semantic_weight = semantic_weight
        self.entropy_gamma = entropy_gamma
        self._cur_boost_mask = None
        n_dbl = len(self.transformer.transformer_blocks)
        lo = max(1, n_dbl // 4)
        hi = min(n_dbl, max(lo + 1, (3 * n_dbl) // 4 + 1))
        if not hasattr(self, "_attn_collector"):
            self._attn_collector = FluxCrossAttnCollector(self.transformer, block_indices=tuple(range(lo, hi)))
            self._attn_collector.install()

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        var_imp = super()._compute_importance_map(y_full, velocity_full, active_indices, H_packed, W_packed)
        if not getattr(self, "use_semantic_jit", False):
            return var_imp
        attn = self._attn_collector.get_mean_attn()
        if attn is None or attn.shape[0] != len(active_indices):
            return var_imp
        s_active = compute_entropy_weighted_saliency(
            attn, token_boost=self._cur_boost_mask, gamma=self.entropy_gamma
        ).to(device=y_full.device, dtype=y_full.dtype)
        N_packed = H_packed * W_packed
        s_full = self._irregular_interpolation(
            s_active.view(1, -1, 1), active_indices, N_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
        ).view(H_packed, W_packed).float()
        v_f = var_imp.float()
        v_norm = (v_f - v_f.min()) / (v_f.max() - v_f.min() + 1e-8)
        s_norm = (s_full - s_full.min()) / (s_full.max() - s_full.min() + 1e-8)
        self._attn_collector.accum_attn = None
        self._attn_collector.accum_count = 0
        lam = self.semantic_weight
        return lam * s_norm + (1.0 - lam) * v_norm


def evaluate_flux1_jit(out_root: Path, prompts: list, configs: list):
    import easyocr
    import open_clip
    from scipy.stats import wilcoxon
    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    clip_model, _, clip_prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")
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
            im = Image.open(cdir / f"{pid}.png").convert("RGB")
            cs, pk = score_img(im, item["prompt"])
            cer = ocr_cer(im, item["target_text"]) if item["category"] == "typography" else None
            rows.append({"id": pid, "cat": item["category"], "clip": cs, "pick": pk, "ocr_cer": cer})
        cers = [r["ocr_cer"] for r in rows if r["ocr_cer"] is not None]
        by_cat = {
            cat: {
                "n": len([r for r in rows if r["cat"] == cat]),
                "pick": round(float(np.mean([r["pick"] for r in rows if r["cat"] == cat])), 4),
                "clip": round(float(np.mean([r["clip"] for r in rows if r["cat"] == cat])), 4),
            }
            for cat in ["portrait", "typography", "object", "scene"]
        }
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "ocr_cer": round(float(np.mean(cers)), 4),
            "ocr_exact_acc": round(float(np.mean([1.0 if c == 0.0 else 0.0 for c in cers])), 4),
            "by_cat": by_cat,
            "per_image": rows,
        }

    print("\n" + "=" * 102)
    print(f"{'FLUX.1-lite-8B JiT Config':30s} | {'N':>3s} | {'Time':>6s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {'OCR CER↓':>8s} | {'OCR Acc↑':>8s}")
    print("-" * 102)
    for k, v in summary.items():
        print(f"{k:30s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['pick']:7.4f} | {v['clip']:7.4f} | {v['ocr_cer']:8.4f} | {v['ocr_exact_acc']*100:7.1f}%")
    print("=" * 102)
    return {"summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Freepik/flux.1-lite-8B")
    ap.add_argument("--prompts", default="/content/prompts_100.json")
    ap.add_argument("--out-root", default="/content/bench_flux1lite_jit_1024")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--preset", default="default_7x")
    ap.add_argument("--configs", nargs="+", default=["jit_official", "semantic_jit_unified"])
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(args.prompts).read_text())[: args.n_prompts]

    cache_path = out_root / f"flux1_embeds_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        tok1 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        tok2 = T5TokenizerFast.from_pretrained(args.model, subfolder="tokenizer_2")
    else:
        print(f"Phase A: Pre-encoding {len(prompts)} prompts with CLIP + 8-bit T5-XXL...", flush=True)
        tok1 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        tok2 = T5TokenizerFast.from_pretrained(args.model, subfolder="tokenizer_2")
        te1 = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", dtype=torch.float16, low_cpu_mem_usage=True).to("cuda")
        bnb8 = TfBnBConfig(load_in_8bit=True)
        te2 = T5EncoderModel.from_pretrained(args.model, subfolder="text_encoder_2", quantization_config=bnb8, device_map={"": 0}, low_cpu_mem_usage=True)
        tmp = FluxPipeline(vae=None, text_encoder=te1, tokenizer=tok1, text_encoder_2=te2, tokenizer_2=tok2, transformer=None, scheduler=None)
        cached = {}
        with torch.no_grad():
            for idx, item in enumerate(prompts):
                pe, ppe, _ = tmp.encode_prompt(item["prompt"], prompt_2=item["prompt"], device="cuda", max_sequence_length=256)
                boost, n_valid = find_quoted_token_mask(item["prompt"], tok2, max_sequence_length=256)
                cached[item["id"]] = (pe.to(torch.float16).cpu(), ppe.to(torch.float16).cpu(), boost, n_valid)
                if (idx + 1) % 25 == 0 or idx == len(prompts) - 1:
                    print(f"  Encoded {idx+1}/{len(prompts)}", flush=True)
        del tmp, te1, te2
        gc.collect(); torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    # Phase B: Load 8-bit FluxTransformer2DModel (~8.0 GB VRAM) + FP16 VAE (~0.3 GB) on T4, or BF16 on L4/A100
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < 20.0:
        print(f"Loading 8-bit FluxTransformer2DModel on {vram_gb:.1f}GB GPU...", flush=True)
        tf = FluxTransformer2DModel.from_pretrained(
            args.model, subfolder="transformer",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True,
        )
        vae_dt = torch.float16
    else:
        tf = FluxTransformer2DModel.from_pretrained(args.model, subfolder="transformer", dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
        vae_dt = torch.bfloat16
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", dtype=vae_dt, low_cpu_mem_usage=True).to("cuda")
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = FluxPipeline_SemanticJiT(vae=vae, text_encoder=None, tokenizer=tok1, text_encoder_2=None, tokenizer_2=tok2, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.setup_semantic_jit(semantic_weight=0.65, entropy_gamma=2.0)
    pipe.set_params(preset=args.preset)

    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        is_sem = (cname == "semantic_jit_unified")
        print(f"\n>>> [{cname}] N={len(prompts)}", flush=True)
        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, ppe, boost, n_valid = cached[pid]
            pipe.use_semantic_jit = is_sem
            pipe._cur_boost_mask = boost
            pipe._attn_collector.reset(n_valid_txt=n_valid)
            pipe._attn_collector.active = is_sem
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = pipe(
                prompt_embeds=pe.to("cuda", dtype=vae_dt),
                pooled_prompt_embeds=ppe.to("cuda", dtype=vae_dt),
                height=args.res, width=args.res, guidance_scale=3.5,
                max_sequence_length=256,
                generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            pipe._attn_collector.active = False
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 5 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.2f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    res = evaluate_flux1_jit(out_root, prompts, args.configs)
    out_json = out_root / f"results_flux1_jit_N{len(prompts)}_{args.res}.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
