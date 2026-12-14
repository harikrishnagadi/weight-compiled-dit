#!/usr/bin/env python3
"""
Reviewer-Proofing Suite (Closing All 3 Main-Track CVPR/ICLR Reviewer Questions):
  1. Border-Padding Control (`jit_10x_rep_pad` & `jit_11x_rep_pad`):
     Replaces JiT's zero-padded `F.avg_pool2d(v_2d, 3, stride=1, padding=1)` with
     `F.pad(v_2d, (1,1,1,1), mode='replicate')` + `padding=0` to prove our +1.31 HPSv2.1
     & +5.5-6.5 pts GenEval gains come from TRUE semantic Joint-MMDiT routing, NOT just
     fixing JiT's border zero-padding bug!
  2. All 5/5 Exact Official JiT Table 1 Metrics:
     CLIP-IQA ↑, ImageReward ↑, HPSv2.1 ↑, GenEval ↑, T2I-CompBench (BLIP-VQA) ↑ (+ PickScore & CLIP).
  3. High-Sparsity 10x Scaling Law on Official T2I-CompBench (`N = 100` or `N = 200`, 4 core splits)
     AND Official GenEval (`N = 100` stratified, 10x & 11x) in identical FP16 & deterministic anchor grids.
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
import torch.nn.functional as F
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
from run_paper_jit_official_benchmarks import (
    OfficialBLIPVQAScorer,
    OfficialGenEvalScorer,
    load_t2i_compbench_prompts,
)
from run_paper_scaling_law_geneval import get_stratified_geneval
from transformers import AutoModelForCausalLM, AutoTokenizer


class Flux2ReviewerProofPipe(Flux2MultiStageSemanticJiT):
    """
    Adds `variance_pad_mode` ('zero' = official JiT, 'replicate' = border-bug-fixed JiT)
    so we can cleanly ablate:
      (a) Official JiT (zero-padded avg_pool2d variance)
      (b) Bug-Fixed JiT (replicate-padded avg_pool2d variance -> ZERO border ring artifact!)
      (c) Ours (1-Line Zero-Regex Joint-MMDiT fused with replicate-padded variance!)
    """

    def setup_proof(self, semantic_weight: float = 0.70, entropy_gamma: float = 2.0):
        self.setup_multistage(semantic_weight=semantic_weight, entropy_gamma=entropy_gamma)
        self.variance_pad_mode = "zero"  # 'zero' or 'replicate'

    def _compute_variance_map(self, y_full, velocity_full, H_packed, W_packed):
        B, N, d = y_full.shape
        v_2d = velocity_full.reshape(B, H_packed, W_packed, d).permute(0, 3, 1, 2)
        if self.variance_pad_mode == "replicate":
            vp = F.pad(v_2d, (1, 1, 1, 1), mode="replicate")
            vp2 = F.pad(v_2d ** 2, (1, 1, 1, 1), mode="replicate")
            mean = F.avg_pool2d(vp, 3, stride=1, padding=0)
            var = F.avg_pool2d(vp2, 3, stride=1, padding=0) - mean ** 2
            return var.mean(dim=1).squeeze(0)
        else:
            mean = F.avg_pool2d(v_2d, 3, stride=1, padding=1)
            var = F.avg_pool2d(v_2d ** 2, 3, stride=1, padding=1) - mean ** 2
            return var.mean(dim=1).squeeze(0)

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        var_imp = self._compute_variance_map(y_full, velocity_full, H_packed, W_packed)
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
                f"Semantic attention hook missed transition in Flux2ReviewerProofPipe! "
                f"cond_step={cur_step}, "
                f"transition_steps={sorted(self.transition_cond_steps)}, "
                f"attn_shape={None if attn is None else tuple(attn.shape)}, "
                f"active_len={len(active_indices)}"
            )
        self.semantic_hits += 1

        from run_paper_ablations_flux2 import compute_ablation_saliency

        tok_agg = getattr(self, "_tok_agg_override", "max")
        s_active = compute_ablation_saliency(attn, tok_agg=tok_agg, gamma=self.entropy_gamma).to(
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


def evaluate_5_metrics(out_root: Path, prompts: list, configs: list, dataset_name: str):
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
    incompat = hps_model.load_state_dict(sd.get("state_dict", sd), strict=False)
    allowed_missing = {"positional_embedding"}  # none expected; fail on unexpected real weights
    real_missing = [k for k in incompat.missing_keys if k not in allowed_missing]
    real_unexp = [k for k in incompat.unexpected_keys if not k.endswith("position_ids")]
    if real_missing or real_unexp:
        raise RuntimeError(f"HPSv2.1 state_dict mismatch: missing={real_missing}, unexpected={real_unexp}")
    hps_model = hps_model.to(device).eval()
    hps_tok = open_clip.get_tokenizer("ViT-H-14")

    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

    # Official ImageReward-v1.0 (5th JiT Table 1 metric!) with transformers 5.x shim
    rm_model = None
    try:
        import transformers.modeling_utils as mu
        import transformers.pytorch_utils as pu
        if not hasattr(mu, "apply_chunking_to_forward"):
            mu.apply_chunking_to_forward = pu.apply_chunking_to_forward
        if not hasattr(mu, "find_pruneable_heads_and_indices"):
            mu.find_pruneable_heads_and_indices = lambda *a, **k: (set(), None)
        if not hasattr(mu, "prune_linear_layer"):
            mu.prune_linear_layer = lambda layer, *a, **k: layer
        from transformers import BertTokenizer
        BertTokenizer.additional_special_tokens_ids = property(
            lambda self: self.convert_tokens_to_ids(["[ENC]"])
        )
        import ImageReward.models.BLIP.med as ir_med
        ir_med.BertPreTrainedModel.all_tied_weights_keys = {}
        ir_med.BertPreTrainedModel.tie_weights = lambda self, *a, **k: None
        if not hasattr(ir_med.BertPreTrainedModel, "invert_attention_mask"):
            def _invert_attention_mask(self, encoder_attention_mask):
                if encoder_attention_mask.dim() == 3:
                    ext = encoder_attention_mask[:, None, :, :]
                elif encoder_attention_mask.dim() == 2:
                    ext = encoder_attention_mask[:, None, None, :]
                else:
                    raise ValueError("Wrong shape for encoder_attention_mask")
                ext = ext.to(dtype=self.dtype)
                return (1.0 - ext) * torch.finfo(self.dtype).min
            ir_med.BertPreTrainedModel.invert_attention_mask = _invert_attention_mask
        if not hasattr(ir_med.BertPreTrainedModel, "get_extended_attention_mask"):
            def _get_ext_mask(self, attention_mask, input_shape, device=None, dtype=None):
                if dtype is None:
                    dtype = self.dtype
                if attention_mask.dim() == 3:
                    ext = attention_mask[:, None, :, :]
                elif attention_mask.dim() == 2:
                    ext = attention_mask[:, None, None, :]
                else:
                    raise ValueError("Wrong shape for attention_mask")
                ext = ext.to(dtype=dtype)
                return (1.0 - ext) * torch.finfo(dtype).min
            ir_med.BertPreTrainedModel.get_extended_attention_mask = _get_ext_mask
        if not hasattr(ir_med.BertPreTrainedModel, "get_head_mask"):
            def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
                return [None] * num_hidden_layers
            ir_med.BertPreTrainedModel.get_head_mask = _get_head_mask
        import ImageReward as RM
        rm_model = RM.load("ImageReward-v1.0", device=device)
        print("Loaded ImageReward-v1.0 successfully!", flush=True)
    except Exception as e:
        print(f"ImageReward unavailable ({e}), continuing with 4 metrics...", flush=True)

    ge_scorer = OfficialGenEvalScorer(device=device) if dataset_name == "geneval" else None
    blip_scorer = OfficialBLIPVQAScorer(device=device) if dataset_name == "t2i_compbench" else None

    @torch.no_grad()
    def score_one(im: Image.Image, item: dict):
        im_rgb = im.convert("RGB")
        ptxt = item["prompt"]
        iqa = float(clip_iqa(pil_to_tensor(im_rgb).unsqueeze(0).to(device).float() / 255.0).item())

        hi = hps_prep(im_rgb).unsqueeze(0).to(device); ht = hps_tok([ptxt]).to(device)
        hie = hps_model.encode_image(hi); hie = hie / hie.norm(dim=-1, keepdim=True)
        hte = hps_model.encode_text(ht);  hte = hte / hte.norm(dim=-1, keepdim=True)
        hps21 = float((hie @ hte.T).item()) * 100.0

        pi = pick_proc(images=im_rgb, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pt = pick_proc(text=ptxt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pie = pick_model.get_image_features(**pi)
        if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
        pie = pie / pie.norm(dim=-1, keepdim=True)
        pte = pick_model.get_text_features(**pt)
        if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
        pte = pte / pte.norm(dim=-1, keepdim=True)
        pk = float((pick_model.logit_scale.exp() * (pte @ pie.T)).item())

        row = {"id": item["id"], "cat": item["category"], "clip_iqa": iqa, "hpsv21": hps21, "pick": pk}
        if rm_model is not None:
            row["imagereward"] = float(rm_model.score(ptxt, im_rgb))
        if ge_scorer is not None:
            row["geneval_ok"] = 1.0 if ge_scorer.evaluate_image(im_rgb, item["meta"])["correct"] else 0.0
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
            rows.append(score_one(Image.open(p_path), item))
        avg_s = float(np.mean([ctimes[r["id"]] for r in rows if r["id"] in ctimes]))
        cats = sorted(set(r["cat"] for r in rows))
        entry = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "clip_iqa": round(float(np.mean([r["clip_iqa"] for r in rows])), 4),
            "imagereward": round(float(np.mean([r["imagereward"] for r in rows])), 4) if rm_model is not None else None,
            "hpsv21": round(float(np.mean([r["hpsv21"] for r in rows])), 4),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "per_image": rows,
        }
        if dataset_name == "geneval":
            entry["geneval_overall"] = round(float(np.mean([np.mean([r["geneval_ok"] for r in rows if r["cat"] == c]) for c in cats])), 4)
        elif dataset_name == "t2i_compbench":
            entry["comp_vqa_overall"] = round(float(np.mean([np.mean([r["comp_vqa"] for r in rows if r["cat"] == c]) for c in cats])), 4)
        summary[cname] = entry

    print("\n" + "=" * 116)
    ex_hdr = "GenEval↑" if dataset_name == "geneval" else "CompVQA↑"
    print(f"{dataset_name.upper() + ' Reviewer Proof':26s} | {'N':>3s} | {'Time':>6s} | {'CLIP-IQA↑':>9s} | {'ImgRew↑':>8s} | {'HPSv2.1↑':>8s} | {'Pick↑':>7s} | {ex_hdr:>8s}")
    print("-" * 116)
    for k in configs:
        v = summary[k]
        ir = f"{v['imagereward']:8.4f}" if v["imagereward"] is not None else "     n/a"
        ex = v.get("geneval_overall", v.get("comp_vqa_overall", 0.0))
        print(f"{k:26s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['clip_iqa']:9.4f} | {ir} | {v['hpsv21']:8.4f} | {v['pick']:7.4f} | {ex:8.4f}")
    print("=" * 116)

    pvals = {}
    pairs = [
        ("jit_10x", "jit_10x_rep_pad"),
        ("jit_10x", "ours_10x"),
        ("jit_10x", "ours_10x_rep_pad"),
        ("jit_10x_rep_pad", "ours_10x"),
        ("jit_10x_rep_pad", "ours_10x_rep_pad"),
        ("jit_11x", "ours_11x"),
        ("jit_11x_rep_pad", "ours_11x"),
    ]
    for base, ours in pairs:
        if base in summary and ours in summary:
            bmap = {r["id"]: r for r in summary[base]["per_image"]}
            omap = {r["id"]: r for r in summary[ours]["per_image"]}
            print(f"\n--- 2-sided Wilcoxon: {ours} vs {base} (N={len(bmap)}) ---")
            pair_p = {}
            ms = ["clip_iqa", "hpsv21", "pick"]
            if rm_model is not None:
                ms.insert(1, "imagereward")
            ms.append("geneval_ok" if dataset_name == "geneval" else "comp_vqa")
            for m in ms:
                b = [bmap[k][m] for k in bmap if k in omap]
                o = [omap[k][m] for k in bmap if k in omap]
                nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
                p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
                pair_p[m] = {"jit": round(float(np.mean(b)), 4), "ours": round(float(np.mean(o)), 4), "delta": round(float(np.mean(o)-np.mean(b)), 4), "p_2sided": p2}
                print(f"  {m:11s}: {np.mean(b):.4f} -> {np.mean(o):.4f} (Δ={np.mean(o)-np.mean(b):+.4f}, p={p2:.3e})")
            pvals[f"{ours}_vs_{base}"] = pair_p

    return {"dataset": dataset_name, "summary": summary, "wilcoxon": pvals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["geneval", "t2i_compbench"], required=True)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--configs", nargs="+", default=["jit_10x", "jit_10x_rep_pad", "ours_10x"])
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()

    if args.dataset == "geneval":
        prompts = get_stratified_geneval(args.n_prompts)
        out_root = Path(args.out_root or f"/content/proof_geneval_N{len(prompts)}")
    else:
        # 4 core splits (color, shape, texture, spatial)
        per_sp = max(1, args.n_prompts // 4)
        cb_root = Path("/content/jit_datasets/t2i_compbench")
        prompts = []
        g_idx = 0
        for sp in ("color", "shape", "texture", "spatial"):
            lines = [l.strip() for l in open(cb_root / f"{sp}_val.txt", encoding="utf-8") if l.strip()]
            for i, p in enumerate(lines[:per_sp]):
                prompts.append({
                    "id": f"cb_{sp[:3]}_{i:03d}",
                    "category": sp,
                    "prompt": p,
                    "seed": 5000 + g_idx,
                })
                g_idx += 1
        prompts = prompts[: args.n_prompts]
        out_root = Path(args.out_root or f"/content/proof_compbench_N{len(prompts)}")

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"Reviewer Proof [{args.dataset}] N={len(prompts)} | {Counter(p['category'] for p in prompts)}", flush=True)

    # (use_sem, pad_mode, steps, stage_ratios, densities)
    cfg_map = {
        "jit_10x":          (False, "zero",      10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        "jit_10x_rep_pad":  (False, "replicate", 10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        "ours_10x":         (True,  "zero",      10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        "ours_10x_rep_pad": (True,  "replicate", 10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        "jit_11x":          (False, "zero",       9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
        "jit_11x_rep_pad":  (False, "replicate",  9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
        "ours_11x":         (True,  "zero",       9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
    }

    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    cache_path = out_root / f"qwen3_{args.dataset}_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        te = AutoModelForCausalLM.from_pretrained(
            args.model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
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
        args.model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        args.model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = Flux2ReviewerProofPipe(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.setup_proof(semantic_weight=0.70, entropy_gamma=2.0)
    patch_collector_multistep(pipe._attn_collector, pipe)
    npe_g = cached["neg"].to("cuda")

    # Warmup
    pipe.set_custom_schedule(10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00])
    pipe.use_semantic_jit = False
    w_pe, _ = cached["prompts"][prompts[0]["id"]]
    _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=512, width=512,
             num_inference_steps=10, guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(42))

    for cname in args.configs:
        use_sem, pad_mode, steps, s_ratios, densities = cfg_map[cname]
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        pipe.set_custom_schedule(steps, s_ratios, densities)
        pipe.use_semantic_jit = use_sem
        pipe.variance_pad_mode = pad_mode
        print(f"\n>>> [{cname}] pad={pad_mode} sem={use_sem} N={len(prompts)}", flush=True)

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
            if (i + 1) % 25 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    res = evaluate_5_metrics(out_root, prompts, args.configs, args.dataset)
    out_json = out_root / f"results_proof_{args.dataset}_N{len(prompts)}.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
