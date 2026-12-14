#!/usr/bin/env python3
"""
Ultra-fast A100-80GB Batched 5-Metric + FID Evaluator for Main-Track Tables:
  - CLIP-IQA ↑ (batched B=32)
  - ImageReward-v1.0 ↑ (full transformers 5.x shim)
  - HPSv2.1 ↑ (batched B=32)
  - PickScore v1 ↑ (batched B=32)
  - Official GenEval ↑ (Mask2Former-Swin-L-COCO + OpenCLIP ViT-L/14)
  - Official FID ↓ vs. dense_28s (torch-fidelity)
  - Paired 2-sided Wilcoxon tests across all key baseline pairs!
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_paper_jit_official_benchmarks import OfficialGenEvalScorer
from run_paper_scaling_law_geneval import get_stratified_geneval


def load_imagereward(device="cuda"):
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu
    from transformers import BertTokenizer

    if not hasattr(mu, "apply_chunking_to_forward"):
        mu.apply_chunking_to_forward = pu.apply_chunking_to_forward
    if not hasattr(mu, "find_pruneable_heads_and_indices"):
        mu.find_pruneable_heads_and_indices = lambda *a, **k: (set(), None)
    if not hasattr(mu, "prune_linear_layer"):
        mu.prune_linear_layer = lambda layer, *a, **k: layer
    BertTokenizer.additional_special_tokens_ids = property(
        lambda self: self.convert_tokens_to_ids(["[ENC]"])
    )
    import ImageReward.models.BLIP.med as ir_med
    ir_med.BertPreTrainedModel.all_tied_weights_keys = {}
    ir_med.BertPreTrainedModel.tie_weights = lambda self, *a, **k: None
    if not hasattr(ir_med.BertPreTrainedModel, "invert_attention_mask"):
        def _inv(self, mask):
            ext = mask[:, None, :, :] if mask.dim() == 3 else mask[:, None, None, :]
            ext = ext.to(dtype=self.dtype)
            return (1.0 - ext) * torch.finfo(self.dtype).min
        ir_med.BertPreTrainedModel.invert_attention_mask = _inv
    if not hasattr(ir_med.BertPreTrainedModel, "get_extended_attention_mask"):
        def _ext(self, mask, shape, device=None, dtype=None):
            dtype = dtype or self.dtype
            ext = mask[:, None, :, :] if mask.dim() == 3 else mask[:, None, None, :]
            ext = ext.to(dtype=dtype)
            return (1.0 - ext) * torch.finfo(dtype).min
        ir_med.BertPreTrainedModel.get_extended_attention_mask = _ext
    if not hasattr(ir_med.BertPreTrainedModel, "get_head_mask"):
        ir_med.BertPreTrainedModel.get_head_mask = lambda self, hm, n, is_attention_chunked=False: [None] * n
    import ImageReward as RM
    return RM.load("ImageReward-v1.0", device=device)


def merge_timings(cdir: Path, uncontended_timings: dict, cname: str) -> dict:
    if uncontended_timings and cname in uncontended_timings:
        return uncontended_timings[cname]
    merged = {}
    for p in sorted(cdir.glob("timings*.json")):
        merged.update(json.loads(p.read_text()))
    return merged


def evaluate_dir_batched(out_root: Path, n_prompts: int, configs: list, dense_name: str, pairs: list, out_json: Path, title: str, batch_size: int = 32):
    import open_clip
    from huggingface_hub import hf_hub_download
    from torchmetrics.multimodal import CLIPImageQualityAssessment
    from torchvision.transforms.functional import pil_to_tensor
    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    prompts = get_stratified_geneval(n_prompts)

    clip_iqa = CLIPImageQualityAssessment(prompts=("quality",)).to(device)
    hps_model, _, hps_prep = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None)
    sd = torch.load(hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt"), map_location="cpu", weights_only=False)
    incompat = hps_model.load_state_dict(sd.get("state_dict", sd), strict=False)
    real_missing = list(incompat.missing_keys)
    real_unexp = [k for k in incompat.unexpected_keys if not k.endswith("position_ids")]
    if real_missing or real_unexp:
        raise RuntimeError(f"HPSv2.1 state_dict mismatch: missing={real_missing}, unexpected={real_unexp}")
    hps_model = hps_model.to(device).eval()
    hps_tok = open_clip.get_tokenizer("ViT-H-14")

    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()
    rm_model = load_imagereward(device)
    ge_scorer = OfficialGenEvalScorer(device=device)

    uncontended_p = out_root / "uncontended_timings.json"
    uncontended = json.loads(uncontended_p.read_text()) if uncontended_p.exists() else {}

    summary = {}
    for cname in configs:
        cdir = out_root / cname
        valid_items = [it for it in prompts if (cdir / f"{it['id']}.png").exists()]
        if not valid_items:
            continue
        imgs = [Image.open(cdir / f"{it['id']}.png").convert("RGB") for it in valid_items]
        ptxts = [it["prompt"] for it in valid_items]

        # Batched CLIP-IQA, HPSv2.1, PickScore (super fast on A100!)
        iqas, hpss, picks, irs, ges = [], [], [], [], []
        with torch.no_grad():
            for st in range(0, len(imgs), batch_size):
                b_imgs = imgs[st : st + batch_size]
                b_txts = ptxts[st : st + batch_size]
                # CLIP-IQA at native image resolution (consistent across all tables)
                t_iqa = torch.stack([pil_to_tensor(im).float() / 255.0 for im in b_imgs]).to(device)
                sc_iqa = clip_iqa(t_iqa)
                if sc_iqa.ndim == 0:
                    iqas.append(float(sc_iqa.item()))
                else:
                    iqas.extend([float(x) for x in sc_iqa.cpu().tolist()])

                # HPSv2.1
                hi = torch.stack([hps_prep(im) for im in b_imgs]).to(device)
                ht = hps_tok(b_txts).to(device)
                hie = hps_model.encode_image(hi); hie = hie / hie.norm(dim=-1, keepdim=True)
                hte = hps_model.encode_text(ht);  hte = hte / hte.norm(dim=-1, keepdim=True)
                hpss.extend([float(x) * 100.0 for x in (hie * hte).sum(dim=-1).cpu().tolist()])

                # PickScore
                pi = pick_proc(images=b_imgs, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                pt = pick_proc(text=b_txts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                pie = pick_model.get_image_features(**pi)
                if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
                pie = pie / pie.norm(dim=-1, keepdim=True)
                pte = pick_model.get_text_features(**pt)
                if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
                pte = pte / pte.norm(dim=-1, keepdim=True)
                sc_pk = pick_model.logit_scale.exp() * (pie * pte).sum(dim=-1)
                picks.extend([float(x) for x in sc_pk.cpu().tolist()])

            for im, it in zip(imgs, valid_items):
                irs.append(float(rm_model.score(it["prompt"], im)))
                ges.append(1.0 if ge_scorer.evaluate_image(im, it["meta"])["correct"] else 0.0)

        rows = [
            {
                "id": it["id"], "cat": it["category"],
                "clip_iqa": round(iqas[i], 4), "imagereward": round(irs[i], 4),
                "hpsv21": round(hpss[i], 4), "pick": round(picks[i], 4), "geneval_ok": ges[i],
            }
            for i, it in enumerate(valid_items)
        ]
        ctimes = merge_timings(cdir, uncontended, cname)
        avg_s = float(np.mean(list(ctimes.values()))) if ctimes else 0.0
        cats = sorted(set(r["cat"] for r in rows))
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "clip_iqa": round(float(np.mean(iqas)), 4),
            "imagereward": round(float(np.mean(irs)), 4),
            "hpsv21": round(float(np.mean(hpss)), 4),
            "pick": round(float(np.mean(picks)), 4),
            "geneval_overall": round(float(np.mean([np.mean([r["geneval_ok"] for r in rows if r["cat"] == c]) for c in cats])), 4),
            "per_image": rows,
        }
        print(f"  Scored [{cname:22s}] N={len(rows):3d} | t={avg_s:5.2f}s | IQA={summary[cname]['clip_iqa']:.4f} | IR={summary[cname]['imagereward']:+.4f} | HPS={summary[cname]['hpsv21']:.4f} | Pick={summary[cname]['pick']:.4f} | GE={summary[cname]['geneval_overall']:.4f}", flush=True)

    # FID & unbiased KID vs dense
    if dense_name and (out_root / dense_name).exists():
        import torch_fidelity
        for cname in configs:
            if cname not in summary:
                continue
            if cname == dense_name:
                summary[cname]["fid_vs_dense"] = 0.0
                summary[cname]["kid_vs_dense"] = 0.0
                continue
            kid_sub = min(50, summary[cname]["n"], summary[dense_name]["n"])
            m = torch_fidelity.calculate_metrics(
                input1=str(out_root / cname), input2=str(out_root / dense_name),
                cuda=True, fid=True, kid=True, kid_subset_size=kid_sub, verbose=False,
            )
            summary[cname]["fid_vs_dense"] = round(float(m["frechet_inception_distance"]), 2)
            summary[cname]["kid_vs_dense"] = round(float(m["kernel_inception_distance_mean"]), 5)

    print("\n" + "=" * 126)
    print(f"{title:26s} | {'N':>3s} | {'Time':>6s} | {'CLIP-IQA↑':>9s} | {'ImgRew↑':>8s} | {'HPSv2.1↑':>8s} | {'Pick↑':>7s} | {'GenEval↑':>8s} | {'FID↓':>6s}")
    print("-" * 126)
    for k in configs:
        if k not in summary:
            continue
        v = summary[k]
        fid_s = f"{v.get('fid_vs_dense', 0.0):6.2f}" if "fid_vs_dense" in v else "   n/a"
        print(f"{k:26s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['clip_iqa']:9.4f} | {v['imagereward']:+8.4f} | {v['hpsv21']:8.4f} | {v['pick']:7.4f} | {v['geneval_overall']:8.4f} | {fid_s}")
    print("=" * 126)

    pvals = {}
    rng = np.random.default_rng(42)
    for base, ours in pairs:
        if base in summary and ours in summary:
            bmap = {r["id"]: r for r in summary[base]["per_image"]}
            omap = {r["id"]: r for r in summary[ours]["per_image"]}
            print(f"\n--- Paired Tests (Wilcoxon / Exact McNemar + 95% Bootstrap CI): {ours} vs {base} (N={len(bmap)}) ---")
            pair_p = {}
            for m in ["clip_iqa", "imagereward", "hpsv21", "pick", "geneval_ok"]:
                b = np.array([bmap[k][m] for k in bmap if k in omap], dtype=np.float64)
                o = np.array([omap[k][m] for k in bmap if k in omap], dtype=np.float64)
                diffs = o - b
                # 10,000-resample paired bootstrap 95% CI
                idx_boot = rng.integers(0, len(diffs), size=(10000, len(diffs)))
                boot_means = diffs[idx_boot].mean(axis=1)
                ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
                if m == "geneval_ok":
                    n10 = int(np.sum((o > 0.5) & (b <= 0.5)))
                    n01 = int(np.sum((o <= 0.5) & (b > 0.5)))
                    p2 = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
                    test_name = "mcnemar_exact"
                else:
                    nz = diffs[np.abs(diffs) > 1e-12]
                    p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
                    test_name = "wilcoxon_2sided"
                pair_p[m] = {
                    "jit": round(float(b.mean()), 4),
                    "ours": round(float(o.mean()), 4),
                    "delta": round(float(diffs.mean()), 4),
                    "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                    "test": test_name,
                    "p_2sided": p2,
                }
                print(f"  {m:11s}: {b.mean():.4f} -> {o.mean():.4f} (Δ={diffs.mean():+.4f}, 95%CI=[{ci_lo:+.4f},{ci_hi:+.4f}], {test_name} p={p2:.3e})")
            pvals[f"{ours}_vs_{base}"] = pair_p

    res = {"title": title, "n_prompts": n_prompts, "summary": summary, "wilcoxon": pvals}
    out_json.write_text(json.dumps(res, indent=2))
    print("Saved ->", out_json, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--n-prompts", type=int, required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--dense-name", default="")
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--title", default="MainTrack Eval")
    args = ap.parse_args()
    pairs = [tuple(p.split(":")) for p in args.pairs]
    evaluate_dir_batched(Path(args.out_root), args.n_prompts, args.configs, args.dense_name, pairs, Path(args.out_json), args.title)


if __name__ == "__main__":
    main()
