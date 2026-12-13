#!/usr/bin/env python3
"""
Paper Table 2 (Component Ablation + Step-3-Only <0.5% Overhead + Unquoted-Prompt Stress Test)
& Figure 2 (32x32 Mechanism Saliency Heatmaps: JiT Variance vs. Text-Only vs. Ours Joint-MMDiT)
on black-forest-labs/FLUX.2-klein-base-4B (pure FP16, exact deterministic Stage-2 anchor grid).
"""
import argparse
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from diffusers.models.embeddings import apply_rotary_emb
from pipeline_flux2_klein_JiT import Flux2KleinPipeline_JiT
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from transformers import AutoModelForCausalLM, AutoTokenizer


class ConfigurableFlux2AttnCollector:
    """
    Supports every ablation axis in Table 2 + Step-3-only (<0.5% overhead) collection:
      - joint: True -> softmax(Q_img [K_txt; K_img]^T) with RoPE
               False -> text-only softmax(Q_img K_txt^T) without RoPE
      - head_agg: 'max' or 'mean'
      - target_cond_step: if int (e.g., 4 = 4th cond pass, right before Step 4 transition),
                          ONLY computes attention on that single step!
    """

    def __init__(self, transformer, block_indices=(2, 3, 4)):
        self.transformer = transformer
        self.block_indices = set(block_indices)
        self.active = False
        self.joint = True
        self.head_agg = "max"
        self.target_cond_step = 4  # 1-indexed cond pass: step 0..3 -> 4th pass is step 3 (right before transition!)
        self.cond_step_counter = 0
        self.is_cond_pass = False
        self.cond_sig_pos = 0
        self.cond_sig = None
        self.valid_txt_idx = None
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0
        self._orig_procs = {}
        self._pre_hook_handle = None

    def reset(self, cond_embeds: torch.Tensor, valid_txt_idx: torch.Tensor):
        p0 = int(valid_txt_idx[0].item())
        self.cond_sig_pos = p0
        self.cond_sig = cond_embeds[0, p0, :8].detach().float().cpu()
        self.is_cond_pass = False
        self.cond_step_counter = 0
        self.valid_txt_idx = valid_txt_idx
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0

    def install(self):
        collector = self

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

        self._pre_hook_handle = self.transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)

        for idx, blk in enumerate(self.transformer.transformer_blocks):
            if idx not in self.block_indices:
                continue
            orig_proc = blk.attn.processor
            self._orig_procs[idx] = orig_proc

            class _WrappedAblateAttn:
                def __init__(self, base_proc):
                    self.base_proc = base_proc

                def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                    should_collect = (
                        collector.active
                        and collector.is_cond_pass
                        and encoder_hidden_states is not None
                        and collector.valid_txt_idx is not None
                        and (collector.target_cond_step is None or collector.cond_step_counter == collector.target_cond_step)
                    )
                    if should_collect:
                        with torch.no_grad():
                            bsz = hidden_states.shape[0]
                            q_img = attn.to_q(hidden_states)
                            k_txt = attn.add_k_proj(encoder_hidden_states)
                            hd = q_img.shape[-1] // attn.heads
                            q_img = q_img.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                            k_txt = k_txt.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                            if getattr(attn, "norm_q", None) is not None:
                                q_img = attn.norm_q(q_img)
                            if getattr(attn, "norm_added_k", None) is not None:
                                k_txt = attn.norm_added_k(k_txt)
                            t_idx = collector.valid_txt_idx.to(k_txt.device)

                            if collector.joint:
                                k_img = attn.to_k(hidden_states).view(bsz, -1, attn.heads, hd).transpose(1, 2)
                                if getattr(attn, "norm_k", None) is not None:
                                    k_img = attn.norm_k(k_img)
                                if image_rotary_emb is not None:
                                    L_txt = k_txt.shape[2]
                                    cos, sin = image_rotary_emb
                                    q_img = apply_rotary_emb(q_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                    k_img = apply_rotary_emb(k_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                    k_txt = apply_rotary_emb(k_txt, (cos[:L_txt], sin[:L_txt]), sequence_dim=2)
                                k_all = torch.cat([k_txt, k_img], dim=2)
                                logits = torch.matmul(q_img.float(), k_all.float().transpose(-2, -1)) / math.sqrt(hd)
                                p_h = torch.softmax(logits, dim=-1)[0, :, :, t_idx]  # [H, M, L]
                            else:
                                logits = torch.matmul(q_img.float(), k_txt[:, :, t_idx, :].float().transpose(-2, -1)) / math.sqrt(hd)
                                p_h = torch.softmax(logits, dim=-1)[0]  # [H, M, L]

                            probs = p_h.amax(dim=0) if collector.head_agg == "max" else p_h.mean(dim=0)
                            if collector._step_accum is None or collector._step_accum.shape != probs.shape:
                                collector._step_accum = probs.detach()
                                collector._step_count = 1
                            else:
                                collector._step_accum += probs.detach()
                                collector._step_count += 1
                            collector.last_attn = collector._step_accum / float(collector._step_count)
                    return self.base_proc(
                        attn,
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        image_rotary_emb=image_rotary_emb,
                    )

            blk.attn.set_processor(_WrappedAblateAttn(orig_proc))


def compute_ablation_saliency(A_raw: torch.Tensor, tok_agg: str = "max", gamma: float = 2.0) -> torch.Tensor:
    M, L = A_raw.shape
    A = A_raw.float().clamp(min=0.0)
    P = A / A.sum(dim=0, keepdim=True).clamp(min=1e-8)
    H = -(P * P.clamp(min=1e-10).log()).sum(dim=0) / math.log(max(M, 2))
    conc = (1.0 - H).clamp(min=0.0).pow(gamma)

    if tok_agg == "max":
        s = (A * conc.unsqueeze(0)).amax(dim=1)
    elif tok_agg == "sum":
        s = (A * conc.unsqueeze(0)).sum(dim=1)
    elif tok_agg == "peak_sum":
        P_peak = P / P.amax(dim=0, keepdim=True).clamp(min=1e-8)
        s = (P_peak * conc.unsqueeze(0)).sum(dim=1)
    else:
        raise ValueError(tok_agg)

    s_min, s_max = s.min(), s.max()
    return (s - s_min) / (s_max - s_min) if (s_max - s_min) > 1e-8 else torch.zeros_like(s)


class Flux2AblationPipe(Flux2KleinPipeline_JiT):
    def setup_ablation(self, semantic_weight: float = 0.65, entropy_gamma: float = 2.0):
        self.use_semantic_jit = False
        self.tok_agg = "max"
        self.semantic_weight = semantic_weight
        self.entropy_gamma = entropy_gamma
        self.capture_maps = None  # optional dict to save 32x32 heatmaps for Figure 2
        if not hasattr(self, "_attn_collector"):
            self._attn_collector = ConfigurableFlux2AttnCollector(self.transformer, block_indices=(2, 3, 4))
            self._attn_collector.install()

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        var_imp = super()._compute_importance_map(y_full, velocity_full, active_indices, H_packed, W_packed)
        v_f = var_imp.float()
        v_norm = (v_f - v_f.min()) / (v_f.max() - v_f.min() + 1e-8)

        if not self.use_semantic_jit:
            if self.capture_maps is not None:
                self.capture_maps["var_norm"] = v_norm.detach().cpu().numpy()
            return var_imp

        # Only override Stage 2->1 transition (when M_active < N_packed and attention was collected)
        attn = self._attn_collector.last_attn
        if attn is None or attn.shape[0] != len(active_indices):
            # Step 7 (Stage 1->0) activates ALL remaining tokens anyway!
            if len(active_indices) < H_packed * W_packed and self._attn_collector.cond_step_counter <= 4:
                raise AssertionError(f"Hook missed Stage 2->1! attn={attn}, active={len(active_indices)}")
            return var_imp

        s_active = compute_ablation_saliency(attn, tok_agg=self.tok_agg, gamma=self.entropy_gamma).to(
            device=y_full.device, dtype=y_full.dtype
        )
        N_packed = H_packed * W_packed
        s_full = self._irregular_interpolation(
            s_active.view(1, -1, 1), active_indices, N_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
        ).view(H_packed, W_packed).float()
        s_norm = (s_full - s_full.min()) / (s_full.max() - s_full.min() + 1e-8)

        if self.capture_maps is not None:
            self.capture_maps["var_norm"] = v_norm.detach().cpu().numpy()
            self.capture_maps["sem_norm"] = s_norm.detach().cpu().numpy()

        self._attn_collector._step_accum = None
        self._attn_collector._step_count = 0
        self._attn_collector.last_attn = None

        lam = self.semantic_weight
        return lam * s_norm + (1.0 - lam) * v_norm


def evaluate_all(out_root: Path, prompts: list, configs: list):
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
            p_path = cdir / f"{pid}.png"
            if not p_path.exists():
                continue
            im = Image.open(p_path).convert("RGB")
            cs, pk = score_img(im, item["prompt"])
            cer = ocr_cer(im, item["target_text"]) if item["category"] == "typography" else None
            rows.append({"id": pid, "cat": item["category"], "clip": cs, "pick": pk, "ocr_cer": cer})
        cers = [r["ocr_cer"] for r in rows if r["ocr_cer"] is not None]
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "ocr_cer": round(float(np.mean(cers)), 4) if cers else None,
            "ocr_exact_acc": round(float(np.mean([1.0 if c == 0.0 else 0.0 for c in cers])), 4) if cers else None,
            "per_image": rows,
        }

    print("\n" + "=" * 102)
    print(f"{'Table 2 Ablation Config':30s} | {'N':>3s} | {'Time':>6s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {'OCR CER↓':>8s} | {'OCR Acc↑':>8s}")
    print("-" * 102)
    for k, v in summary.items():
        oc = f"{v['ocr_cer']:8.4f}" if v["ocr_cer"] is not None else "     n/a"
        oa = f"{v['ocr_exact_acc']*100:7.1f}%" if v["ocr_exact_acc"] is not None else "     n/a"
        print(f"{k:30s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['pick']:7.4f} | {v['clip']:7.4f} | {oc} | {oa}")
    print("=" * 102)

    if "jit_official" in summary and "ours_joint_step3" in summary:
        bmap = {r["id"]: r for r in summary["jit_official"]["per_image"]}
        omap = {r["id"]: r for r in summary["ours_joint_step3"]["per_image"]}
        for m in ["pick", "clip", "ocr_cer"]:
            b = [bmap[k][m] for k in bmap if bmap[k][m] is not None]
            o = [omap[k][m] for k in bmap if bmap[k][m] is not None]
            nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
            p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            print(f"  [Quoted]   ours_step3 vs JiT ({m:7s}): {np.mean(b):.4f} -> {np.mean(o):.4f} (2-sided p={p2:.4f})")
    if "jit_noq" in summary and "ours_joint_step3_noq" in summary:
        bmap = {r["id"]: r for r in summary["jit_noq"]["per_image"]}
        omap = {r["id"]: r for r in summary["ours_joint_step3_noq"]["per_image"]}
        for m in ["pick", "clip", "ocr_cer"]:
            b = [bmap[k][m] for k in bmap if bmap[k][m] is not None]
            o = [omap[k][m] for k in bmap if bmap[k][m] is not None]
            nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
            p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            print(f"  [UNQUOTED] ours_step3 vs JiT ({m:7s}): {np.mean(b):.4f} -> {np.mean(o):.4f} (2-sided p={p2:.4f})")
    return {"summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--prompts", default="/content/prompts_100.json")
    ap.add_argument("--out-root", default="/content/paper_table2_flux2")
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    all_prompts = json.loads(Path(args.prompts).read_text())
    typo_prompts = [p for p in all_prompts if p["category"] == "typography"]
    noq_prompts = [dict(p, prompt=p["prompt"].replace('"', "").replace("'", "")) for p in typo_prompts]
    fig2_ids = ["t07", "t13", "t28", "p01"]
    fig2_prompts = [p for p in all_prompts if p["id"] in fig2_ids]

    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    cache_path = out_root / "qwen3_table2_cache.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        print("Phase A: Pre-encoding Table 2 (quoted + unquoted + Fig 2) with Qwen3-4B...", flush=True)
        te = AutoModelForCausalLM.from_pretrained(
            args.model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
        )
        tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
        cached = {"quoted": {}, "noq": {}}
        with torch.no_grad():
            npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
            cached["neg"] = npe.cpu()
            for item in typo_prompts + [p for p in fig2_prompts if p["category"] != "typography"]:
                pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, 512)
                cached["quoted"][item["id"]] = (pe.cpu(), v_idx)
            for item in noq_prompts:
                pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, 512)
                cached["noq"][item["id"]] = (pe.cpu(), v_idx)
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
    w_pe, _ = cached["quoted"]["t07"]
    pipe.use_semantic_jit = False
    _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=args.res, width=args.res,
             num_inference_steps=pipe.params["total_steps"], guidance_scale=4.0,
             generator=torch.Generator("cuda").manual_seed(42))

    # 1. Capture Figure 2 32x32 Mechanism Heatmaps (JiT Variance vs. Text-Only vs. Ours Joint-MMDiT)
    hm_dir = out_root / "heatmaps"
    hm_dir.mkdir(exist_ok=True)
    print("\n>>> Capturing Figure 2 32x32 Saliency Heatmaps...", flush=True)
    for item in fig2_prompts:
        pid = item["id"]
        pe_cpu, v_idx = cached["quoted"][pid]
        pe_g = pe_cpu.to("cuda")
        # Pass A: Text-Only Softmax (no RoPE, head-mean, peak_sum)
        np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
        pipe.use_semantic_jit = True
        pipe.tok_agg = "peak_sum"
        pipe._attn_collector.joint = False
        pipe._attn_collector.head_agg = "mean"
        pipe._attn_collector.target_cond_step = 4
        pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
        pipe._attn_collector.active = True
        cap_txt = {}
        pipe.capture_maps = cap_txt
        _ = pipe(prompt_embeds=pe_g, negative_prompt_embeds=npe_g, height=args.res, width=args.res,
                 num_inference_steps=pipe.params["total_steps"], guidance_scale=4.0,
                 generator=torch.Generator("cuda").manual_seed(item["seed"]))
        pipe._attn_collector.active = False

        # Pass B: Ours Joint-MMDiT (RoPE, head-max, raw_max, Step-3-only)
        np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
        pipe.use_semantic_jit = True
        pipe.tok_agg = "max"
        pipe._attn_collector.joint = True
        pipe._attn_collector.head_agg = "max"
        pipe._attn_collector.target_cond_step = 4
        pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
        pipe._attn_collector.active = True
        cap_ours = {}
        pipe.capture_maps = cap_ours
        im_ours = pipe(prompt_embeds=pe_g, negative_prompt_embeds=npe_g, height=args.res, width=args.res,
                       num_inference_steps=pipe.params["total_steps"], guidance_scale=4.0,
                       generator=torch.Generator("cuda").manual_seed(item["seed"])).images[0]
        pipe._attn_collector.active = False
        pipe.capture_maps = None

        im_ours.save(hm_dir / f"{pid}_ours.png")
        np.savez(
            hm_dir / f"{pid}_maps.npz",
            var_norm=cap_ours["var_norm"],
            txt_only_norm=cap_txt["sem_norm"],
            joint_ours_norm=cap_ours["sem_norm"],
        )
        print(f"  Saved heatmaps -> {pid}_maps.npz", flush=True)

    # 2. Run Table 2 Component Ablation + Unquoted-Prompt Stress Test
    # Spec: (name, prompt_pool_key, use_sem, joint, head_agg, tok_agg, target_step)
    specs = [
        ("jit_official",           "quoted", False, False, "mean", "max",      4),
        ("ablate_txt_sum",         "quoted", True,  False, "mean", "peak_sum", 4),
        ("ablate_joint_hmean_max", "quoted", True,  True,  "mean", "max",      4),
        ("ablate_joint_hmax_sum",  "quoted", True,  True,  "max",  "sum",      4),
        ("ours_joint_step3",       "quoted", True,  True,  "max",  "max",      4),
        ("jit_noq",                "noq",    False, False, "mean", "max",      4),
        ("ours_joint_step3_noq",   "noq",    True,  True,  "max",  "max",      4),
    ]

    for cname, pkey, use_sem, joint, hagg, tagg, tstep in specs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        plist = typo_prompts if pkey == "quoted" else noq_prompts
        print(f"\n>>> [{cname}] N={len(plist)} (joint={joint}, head={hagg}, tok={tagg}, step={tstep})", flush=True)
        pipe.use_semantic_jit = use_sem
        pipe.tok_agg = tagg
        pipe._attn_collector.joint = joint
        pipe._attn_collector.head_agg = hagg
        pipe._attn_collector.target_cond_step = tstep

        for i, item in enumerate(plist):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe_cpu, v_idx = cached[pkey][pid]
            pe_g = pe_cpu.to("cuda")
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
            pipe._attn_collector.active = use_sem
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
            if (i + 1) % 10 == 0 or i == len(plist) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:2d}/{len(plist)} | avg={sum(times.values())/len(times):.3f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe, tf, vae, cached
    gc.collect()
    torch.cuda.empty_cache()

    res = evaluate_all(out_root, typo_prompts, [s[0] for s in specs])
    out_json = out_root / "results_table2_ablation.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
