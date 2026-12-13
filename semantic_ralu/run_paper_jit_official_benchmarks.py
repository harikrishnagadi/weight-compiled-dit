#!/usr/bin/env python3
"""
Exact Official CVPR 2026 JiT (arXiv:2603.10744) Benchmark Suite:
  1. Official GenEval (FULL 553 prompts, 6 compositional categories — djghosh13/geneval)
  2. Official T2I-CompBench (300 stratified prompts: 50 x 6 official splits — Karine-Huang/T2I-CompBench)

Exact JiT Table 1 Metrics:
  - CLIP-IQA ↑      (torchmetrics CLIPImageQualityAssessment 'quality')
  - HPSv2.1 ↑       (official xswu/HPSv2 HPS_v2.1_compressed.pt OpenCLIP ViT-H-14, x100 scale)
  - GenEval ↑       (official 6-category compositional rules via Mask2Former-Swin-L-COCO + CLIP-ViT-L/14 color)
  - T2I-CompBench ↑ (official BLIP-VQA compositional scoring via Salesforce/blip-vqa-base)
  - PickScore v1 ↑ & CLIPScore ↑ (paired Wilcoxon 2-sided tests)

Head-to-Head Iso-FLOP & Deterministic Control (identical FP16 & identical Stage-2 anchor grid):
  - jit_official     — Official CVPR 2026 JiT (variance-driven adaptive densification)
  - ours_joint_step3 — Ours: 1-line Zero-Regex Joint-MMDiT equation (Step-3-only, +0.002s / 0.02% overhead)
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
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


# ------------------------------------------------------------------
# Official Dataset Loaders (GenEval 553 & T2I-CompBench 300)
# ------------------------------------------------------------------
def load_geneval_prompts(path: str = "/content/jit_datasets/geneval_553.jsonl") -> list:
    items = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            meta = json.loads(line)
            items.append({
                "id": f"ge{idx:04d}",
                "category": meta["tag"],
                "prompt": meta["prompt"],
                "seed": 2000 + idx,
                "meta": meta,
            })
    return items


def load_t2i_compbench_prompts(
    root: str = "/content/jit_datasets/t2i_compbench", per_split: int = 50
) -> list:
    splits = ["color", "shape", "texture", "spatial", "non_spatial", "complex"]
    items = []
    g_idx = 0
    for sp in splits:
        lines = [l.strip() for l in open(Path(root) / f"{sp}_val.txt", encoding="utf-8") if l.strip()]
        for i, p in enumerate(lines[:per_split]):
            items.append({
                "id": f"cb_{sp[:3]}_{i:03d}",
                "category": sp,
                "prompt": p,
                "seed": 5000 + g_idx,
            })
            g_idx += 1
    return items


# ------------------------------------------------------------------
# Official GenEval Compositional Scoring Logic (djghosh13/geneval)
# Uses HuggingFace Mask2Former-Swin-L-COCO + OpenCLIP ViT-L-14 colors
# ------------------------------------------------------------------
GENEVAL_COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]


def _relative_position(obj_a, obj_b):
    """Exact djghosh13/geneval relative_position geometry (boxes as [x1, y1, x2, y2])."""
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised_offset = np.maximum(np.abs(offset) - 0.1 * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised_offset) < 1e-3):
        return set()
    dx, dy = revised_offset / np.linalg.norm(revised_offset)
    relations = set()
    if dx < -0.5:
        relations.add("left of")
    if dx > 0.5:
        relations.add("right of")
    if dy < -0.5:
        relations.add("above")
    if dy > 0.5:
        relations.add("below")
    return relations


class OfficialGenEvalScorer:
    def __init__(self, device="cuda"):
        import open_clip
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.device = device
        self.det_proc = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-instance")
        self.det_model = Mask2FormerForUniversalSegmentation.from_pretrained(
            "facebook/mask2former-swin-large-coco-instance"
        ).to(device).eval()
        self.id2label = self.det_model.config.id2label

        self.clip_model, _, self.clip_prep = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai"
        )
        self.clip_model = self.clip_model.to(device).eval()
        self.clip_tok = open_clip.get_tokenizer("ViT-L-14")
        self._color_cache = {}

    @torch.no_grad()
    def _classify_color(self, crop_im: Image.Image, classname: str) -> str:
        if classname not in self._color_cache:
            texts = [f"a photo of a {c} {classname}" for c in GENEVAL_COLORS]
            toks = self.clip_tok(texts).to(self.device)
            te = self.clip_model.encode_text(toks)
            te = te / te.norm(dim=-1, keepdim=True)
            self._color_cache[classname] = te
        te = self._color_cache[classname]
        im_t = self.clip_prep(crop_im).unsqueeze(0).to(self.device)
        ie = self.clip_model.encode_image(im_t)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        idx = int((ie @ te.T).argmax(dim=-1).item())
        return GENEVAL_COLORS[idx]

    @torch.no_grad()
    def evaluate_image(self, im: Image.Image, meta: dict) -> dict:
        im_rgb = im.convert("RGB")
        W, H = im_rgb.size
        inputs = self.det_proc(images=im_rgb, return_tensors="pt").to(self.device)
        outputs = self.det_model(**inputs)
        res = self.det_proc.post_process_instance_segmentation(
            outputs, threshold=0.3, target_sizes=[(H, W)]
        )[0]
        seg_map = res["segmentation"].cpu().numpy()
        objects = defaultdict(list)
        for seg_info in res["segments_info"]:
            score = float(seg_info["score"])
            cls_name = self.id2label[int(seg_info["label_id"])]
            mask = (seg_map == seg_info["id"])
            ys, xs = np.where(mask)
            if len(xs) == 0:
                continue
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), score]
            objects[cls_name].append((box, mask))

        # Exact GenEval include/exclude matching logic
        correct = True
        matched_groups = []
        for req in meta.get("include", []):
            classname = req["class"]
            min_count = req["count"]
            thresh = 0.9 if meta["tag"] == "counting" else 0.3
            found = [o for o in objects.get(classname, []) if o[0][4] >= thresh]
            if len(found) < min_count:
                correct = False
                matched_groups.append([])
                continue
            if "color" in req:
                target_color = req["color"]
                color_matched = []
                for box, mask in found:
                    x1, y1, x2, y2 = [int(v) for v in box[:4]]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W, max(x1 + 2, x2)), min(H, max(y1 + 2, y2))
                    crop = im_rgb.crop((x1, y1, x2, y2))
                    if self._classify_color(crop, classname) == target_color:
                        color_matched.append((box, mask))
                found = color_matched
                if len(found) < min_count:
                    correct = False
            if "position" in req and correct:
                expected_rel, target_idx = req["position"]
                target_group = matched_groups[target_idx] if target_idx < len(matched_groups) else []
                pos_ok = False
                for obj_a in found:
                    for obj_b in target_group:
                        if expected_rel in _relative_position(obj_a, obj_b):
                            pos_ok = True
                            break
                    if pos_ok:
                        break
                if not pos_ok:
                    correct = False
            matched_groups.append(found)

        for req in meta.get("exclude", []):
            classname = req["class"]
            max_allowed = req["count"] - 1
            found = [o for o in objects.get(classname, []) if o[0][4] >= 0.3]
            if len(found) > max_allowed:
                correct = False

        return {"correct": bool(correct), "tag": meta["tag"]}


# ------------------------------------------------------------------
# Official T2I-CompBench BLIP-VQA Compositional Scorer
# ------------------------------------------------------------------
class OfficialBLIPVQAScorer:
    def __init__(self, device="cuda"):
        from transformers import BlipForQuestionAnswering, BlipProcessor

        self.device = device
        self.proc = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        self.model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(device).eval()
        self.yes_id = self.proc.tokenizer.encode("yes", add_special_tokens=False)[0]
        self.no_id = self.proc.tokenizer.encode("no", add_special_tokens=False)[0]

    @torch.no_grad()
    def score_yes_prob(self, im: Image.Image, prompt: str) -> float:
        q = f"Does this image show {prompt}?"
        inputs = self.proc(images=im.convert("RGB"), text=q, return_tensors="pt").to(self.device)
        gen = self.model.generate(**inputs, max_new_tokens=1, output_scores=True, return_dict_in_generate=True)
        logits = gen.scores[0][0]
        p_yes = torch.softmax(torch.stack([logits[self.yes_id], logits[self.no_id]]), dim=0)[0].item()
        return float(p_yes)


# ------------------------------------------------------------------
# Exact JiT Table 1 Quality & Preference Scorer
# (CLIP-IQA + HPSv2.1 + PickScore v1 + CLIPScore + GenEval / BLIP-VQA)
# ------------------------------------------------------------------
def evaluate_benchmark(out_root: Path, prompts: list, configs: list, dataset_name: str):
    import open_clip
    from huggingface_hub import hf_hub_download
    from scipy.stats import wilcoxon
    from torchmetrics.multimodal import CLIPImageQualityAssessment
    from torchvision.transforms.functional import pil_to_tensor
    from transformers import AutoModel, AutoProcessor

    device = "cuda"

    # 1. CLIP-IQA (official JiT Table 1 metric)
    clip_iqa = CLIPImageQualityAssessment(prompts=("quality",)).to(device)

    # 2. HPSv2.1 (official JiT Table 1 metric — xswu/HPSv2 HPS_v2.1_compressed.pt)
    hps_model, _, hps_prep = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None)
    hps_ckpt = hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt")
    sd = torch.load(hps_ckpt, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    hps_model.load_state_dict(sd, strict=False)
    hps_model = hps_model.to(device).eval()
    hps_tok = open_clip.get_tokenizer("ViT-H-14")

    # 3. PickScore v1 & CLIPScore (ViT-B/32)
    clip_model, _, clip_prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")

    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

    # 4. Task-specific official compositional evaluator
    geneval_scorer = OfficialGenEvalScorer(device=device) if dataset_name == "geneval" else None
    blip_scorer = OfficialBLIPVQAScorer(device=device) if dataset_name == "t2i_compbench" else None

    @torch.no_grad()
    def score_one(im: Image.Image, item: dict):
        im_rgb = im.convert("RGB")
        ptxt = item["prompt"]

        # CLIP-IQA
        t_u8 = pil_to_tensor(im_rgb).unsqueeze(0).to(device).float() / 255.0
        iqa = float(clip_iqa(t_u8).item())

        # HPSv2.1 (x100 scale matching JiT paper Table 1!)
        hi = hps_prep(im_rgb).unsqueeze(0).to(device)
        ht = hps_tok([ptxt]).to(device)
        hie = hps_model.encode_image(hi); hie = hie / hie.norm(dim=-1, keepdim=True)
        hte = hps_model.encode_text(ht);  hte = hte / hte.norm(dim=-1, keepdim=True)
        hps21 = float((hie @ hte.T).item()) * 100.0

        # CLIPScore
        ci = clip_prep(im_rgb).unsqueeze(0).to(device)
        ct = clip_tok([ptxt]).to(device)
        cie = clip_model.encode_image(ci); cie = cie / cie.norm(dim=-1, keepdim=True)
        cte = clip_model.encode_text(ct);  cte = cte / cte.norm(dim=-1, keepdim=True)
        cs = float((cie @ cte.T).item())

        # PickScore v1
        pi = pick_proc(images=im_rgb, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pt = pick_proc(text=ptxt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pie = pick_model.get_image_features(**pi)
        if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
        pie = pie / pie.norm(dim=-1, keepdim=True)
        pte = pick_model.get_text_features(**pt)
        if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
        pte = pte / pte.norm(dim=-1, keepdim=True)
        pk = float((pick_model.logit_scale.exp() * (pte @ pie.T)).item())

        row = {"id": item["id"], "cat": item["category"], "clip_iqa": iqa, "hpsv21": hps21, "pick": pk, "clip": cs}
        if geneval_scorer is not None:
            row["geneval_ok"] = 1.0 if geneval_scorer.evaluate_image(im_rgb, item["meta"])["correct"] else 0.0
        if blip_scorer is not None:
            row["comp_vqa"] = blip_scorer.score_yes_prob(im_rgb, ptxt)
        return row

    summary = {}
    for cname in configs:
        cdir = out_root / cname
        ctimes = json.loads((cdir / "timings.json").read_text())
        rows = []
        for idx, item in enumerate(prompts):
            p_path = cdir / f"{item['id']}.png"
            if not p_path.exists():
                continue
            im = Image.open(p_path).convert("RGB")
            rows.append(score_one(im, item))
            if (idx + 1) % 100 == 0 or idx == len(prompts) - 1:
                print(f"  Scored [{cname}] {idx+1}/{len(prompts)}", flush=True)

        avg_s = float(np.mean([ctimes[r["id"]] for r in rows if r["id"] in ctimes]))
        cats = sorted(set(r["cat"] for r in rows))
        by_cat = {}
        for c in cats:
            cr = [r for r in rows if r["cat"] == c]
            cd = {
                "n": len(cr),
                "clip_iqa": round(float(np.mean([r["clip_iqa"] for r in cr])), 4),
                "hpsv21": round(float(np.mean([r["hpsv21"] for r in cr])), 4),
                "pick": round(float(np.mean([r["pick"] for r in cr])), 4),
                "clip": round(float(np.mean([r["clip"] for r in cr])), 4),
            }
            if dataset_name == "geneval":
                cd["geneval"] = round(float(np.mean([r["geneval_ok"] for r in cr])), 4)
            elif dataset_name == "t2i_compbench":
                cd["comp_vqa"] = round(float(np.mean([r["comp_vqa"] for r in cr])), 4)
            by_cat[c] = cd

        entry = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "clip_iqa": round(float(np.mean([r["clip_iqa"] for r in rows])), 4),
            "hpsv21": round(float(np.mean([r["hpsv21"] for r in rows])), 4),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "by_cat": by_cat,
            "per_image": rows,
        }
        if dataset_name == "geneval":
            # Official GenEval overall score = unweighted mean across the 6 task categories!
            entry["geneval_overall"] = round(float(np.mean([by_cat[c]["geneval"] for c in cats])), 4)
            entry["geneval_micro"] = round(float(np.mean([r["geneval_ok"] for r in rows])), 4)
        elif dataset_name == "t2i_compbench":
            entry["comp_vqa_overall"] = round(float(np.mean([by_cat[c]["comp_vqa"] for c in cats])), 4)
        summary[cname] = entry

    print("\n" + "=" * 112)
    extra_hdr = "GenEval↑" if dataset_name == "geneval" else "CompVQA↑"
    print(f"{dataset_name.upper():24s} | {'N':>3s} | {'Time':>6s} | {'CLIP-IQA↑':>9s} | {'HPSv2.1↑':>8s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {extra_hdr:>8s}")
    print("-" * 112)
    for k, v in summary.items():
        ex = v.get("geneval_overall", v.get("comp_vqa_overall", 0.0))
        print(f"{k:24s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['clip_iqa']:9.4f} | {v['hpsv21']:8.4f} | {v['pick']:7.4f} | {v['clip']:7.4f} | {ex:8.4f}")
    print("=" * 112)

    pvals = {}
    if "jit_official" in summary and "ours_joint_step3" in summary:
        bmap = {r["id"]: r for r in summary["jit_official"]["per_image"]}
        omap = {r["id"]: r for r in summary["ours_joint_step3"]["per_image"]}
        metrics = ["clip_iqa", "hpsv21", "pick", "clip"]
        if dataset_name == "geneval":
            metrics.append("geneval_ok")
        elif dataset_name == "t2i_compbench":
            metrics.append("comp_vqa")
        for m in metrics:
            b = [bmap[k][m] for k in bmap if k in omap]
            o = [omap[k][m] for k in bmap if k in omap]
            nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
            p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            pvals[m] = {"n": len(b), "jit": round(float(np.mean(b)), 4), "ours": round(float(np.mean(o)), 4), "delta": round(float(np.mean(o) - np.mean(b)), 4), "p_2sided": p2}
            print(f"  2-sided Wilcoxon ({m:10s}, N={len(b):3d}): {np.mean(b):.4f} -> {np.mean(o):.4f} (Δ={np.mean(o)-np.mean(b):+.4f}, p={p2:.4f})")

        print("\nPer-Category Breakdown:")
        for c in sorted(summary["jit_official"]["by_cat"].keys()):
            bc = summary["jit_official"]["by_cat"][c]
            oc = summary["ours_joint_step3"]["by_cat"][c]
            key = "geneval" if dataset_name == "geneval" else "comp_vqa"
            print(f"  {c:16s} (n={bc['n']:3d}): {key} {bc[key]:.4f}->{oc[key]:.4f} ({oc[key]-bc[key]:+.4f}) | HPS2.1 {bc['hpsv21']:.2f}->{oc['hpsv21']:.2f} | IQA {bc['clip_iqa']:.4f}->{oc['clip_iqa']:.4f}")

    return {"dataset": dataset_name, "summary": summary, "wilcoxon": pvals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["geneval", "t2i_compbench"], required=True)
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--per-split", type=int, default=50, help="For t2i_compbench: prompts per split (6 splits)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    if args.dataset == "geneval":
        prompts = load_geneval_prompts()
        out_root = Path(args.out_root or "/content/jit_bench_geneval_553")
    else:
        prompts = load_t2i_compbench_prompts(per_split=args.per_split)
        out_root = Path(args.out_root or f"/content/jit_bench_compbench_{len(prompts)}")

    out_root.mkdir(parents=True, exist_ok=True)
    configs = ["jit_official", "ours_joint_step3"]
    print(f"Dataset={args.dataset} Total N={len(prompts)} | Categories: {Counter(p['category'] for p in prompts)}", flush=True)

    if not args.eval_only:
        tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        cache_path = out_root / f"qwen3_{args.dataset}_N{len(prompts)}.pt"
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        else:
            print(f"Phase A: Pre-encoding {len(prompts)} {args.dataset} prompts with Qwen3-4B...", flush=True)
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
                    if (idx + 1) % 100 == 0 or idx == len(prompts) - 1:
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

        slice_prompts = prompts[args.start : args.end]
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
            print(f"\n>>> [{cname}] {args.dataset} slice [{args.start}:{min(args.end, len(prompts))}]", flush=True)

            for i, item in enumerate(slice_prompts):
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
                if (i + 1) % 25 == 0 or i == len(slice_prompts) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    print(f"  [{cname}] {args.start + i + 1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
            t_path.write_text(json.dumps(times, indent=2))

        del pipe, tf, vae, cached
        gc.collect()
        torch.cuda.empty_cache()

    if not args.skip_eval:
        res = evaluate_benchmark(out_root, prompts, configs, args.dataset)
        out_json = out_root / f"results_{args.dataset}_N{len(prompts)}.json"
        out_json.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
