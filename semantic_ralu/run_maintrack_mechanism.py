#!/usr/bin/env python3
"""
Main-Track Experiment 2: Quantitative Mechanism Analysis of Joint-MMDiT Semantic Routing
Backbone: black-forest-labs/FLUX.2-klein-base-4B (pure BF16, 512px)
Dataset:  Official GenEval (N = 50 stratified across all 6 categories)

Quantifies the 4 theoretical/empirical pillars of why 1-line Joint-MMDiT routing works:
  1. K_img Background Sink Law: Per-block (L0..L4) total softmax mass routed to K_txt on
     ground-truth Mask2Former foreground pixels vs. background pixels.
  2. Ground-Truth Foreground Allocation Quality (AUROC & Recall@Top-20% inactive tokens):
     Official JiT (zero-pad) vs. Bug-Fixed JiT (rep-pad) vs. Text-Only Softmax vs.
     Joint Head-Mean vs. Ours Joint-MMDiT (Head-Max + Shannon Concentration).
  3. Head Specialization: Foreground contrast of max_h vs. mean_h + Gini concentration across heads.
  4. Zero-Dictionary Stop-Word Suppression: Mean Shannon concentration c_j = (1 - H(p_j)/log M)^2
     on function/stop words ("a", "photo", "of", "the", ...) vs. content words (objects/colors).
"""
import argparse
import gc
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/content/Just-in-Time/flux2-klein-base-9B")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from diffusers.models.embeddings import apply_rotary_emb
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from run_paper_ablations_flux2 import compute_ablation_saliency
from run_paper_reviewer_proofs import Flux2ReviewerProofPipe
from run_paper_scaling_law_geneval import get_stratified_geneval
from transformers import (
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
    Mask2FormerForUniversalSegmentation,
)

STOP_WORDS = {
    "a", "an", "the", "photo", "of", "and", "in", "on", "at", "to", "with",
    "by", "is", "are", "above", "below", "left", "right", "next", "near", "picture", "image",
}


class MechanismProbeCollector:
    """Captures per-block joint attention statistics on the Stage 3->2 transition step (step 2)."""

    def __init__(self, transformer):
        self.transformer = transformer
        self.n_dbl = len(transformer.transformer_blocks)
        self.active = False
        self.cond_fp = None
        self.valid_txt_idx = None
        self._is_cond = False
        self._step_calls = 0
        self.target_cond_step = 2  # step index 2 (3rd cond call, right before 3->2 transition!)
        self.per_block = {}  # blk_idx -> dict of tensors
        self._orig_procs = {}
        self._pre_hook = None

    def reset(self, cond_embeds, valid_txt_idx):
        self.valid_txt_idx = valid_txt_idx
        self.cond_fp = cond_embeds[0, valid_txt_idx[0], :8].float().detach().cpu()
        self._is_cond = False
        self._step_calls = 0
        self.per_block = {}

    def install(self):
        probe = self

        def _pre(module, args, kwargs):
            if not probe.active or probe.cond_fp is None:
                probe._is_cond = False
                return
            ehs = kwargs.get("encoder_hidden_states", None)
            if ehs is None and len(args) >= 2:
                ehs = args[1]
            if ehs is None:
                probe._is_cond = False
                return
            fp = ehs[0, probe.valid_txt_idx[0], :8].float().detach().cpu()
            is_c = bool(torch.allclose(fp, probe.cond_fp, atol=1e-2, rtol=1e-2))
            if is_c:
                probe._is_cond = (probe._step_calls == probe.target_cond_step)
                probe._step_calls += 1
            else:
                probe._is_cond = False

        self._pre_hook = self.transformer.register_forward_pre_hook(_pre, with_kwargs=True)

        for idx, blk in enumerate(self.transformer.transformer_blocks):
            orig = blk.attn.processor
            self._orig_procs[idx] = orig

            def _make_wrap(b_idx, base_proc):
                class _Wrap:
                    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                        if probe.active and probe._is_cond and encoder_hidden_states is not None:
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
                                # Text-only softmax (no RoPE, head-mean)
                                t_idx = probe.valid_txt_idx.to(q_img.device)
                                logits_to = torch.matmul(q_img.float(), k_txt.float().transpose(-2, -1)) / math.sqrt(hd)
                                p_txt_only = torch.softmax(logits_to[0, :, :, t_idx], dim=-1).mean(dim=0)  # [M, L_p]

                                # Joint [K_txt; K_img] with RoPE
                                if image_rotary_emb is not None:
                                    L_txt = k_txt.shape[2]
                                    cos, sin = image_rotary_emb
                                    q_img = apply_rotary_emb(q_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                    k_img = apply_rotary_emb(k_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                    k_txt = apply_rotary_emb(k_txt, (cos[:L_txt], sin[:L_txt]), sequence_dim=2)
                                k_all = torch.cat([k_txt, k_img], dim=2)
                                logits = torch.matmul(q_img.float(), k_all.float().transpose(-2, -1)) / math.sqrt(hd)
                                probs_all = torch.softmax(logits, dim=-1)[0]  # [H, M, L_txt + M]
                                L_txt = k_txt.shape[2]
                                p_txt_total_per_head = probs_all[:, :, t_idx].sum(dim=-1)  # [H, M]
                                p_img_total_per_head = probs_all[:, :, L_txt:].sum(dim=-1)  # [H, M]
                                p_joint_hmax = probs_all[:, :, t_idx].amax(dim=0)   # [M, L_p]
                                p_joint_hmean = probs_all[:, :, t_idx].mean(dim=0)  # [M, L_p]
                                # Per-head max over prompt tokens for Gini specialization
                                head_peak_per_tok = probs_all[:, :, t_idx].amax(dim=-1)  # [H, M]

                                probe.per_block[b_idx] = {
                                    "p_txt_only": p_txt_only.detach().cpu(),
                                    "p_joint_hmax": p_joint_hmax.detach().cpu(),
                                    "p_joint_hmean": p_joint_hmean.detach().cpu(),
                                    "p_txt_total_hmean": p_txt_total_per_head.mean(dim=0).detach().cpu(),  # [M]
                                    "p_txt_total_hmax": p_txt_total_per_head.amax(dim=0).detach().cpu(),   # [M]
                                    "p_img_total_hmean": p_img_total_per_head.mean(dim=0).detach().cpu(),  # [M]
                                    "head_peak": head_peak_per_tok.detach().cpu(),                         # [H, M]
                                }
                        return base_proc(
                            attn, hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=attention_mask,
                            image_rotary_emb=image_rotary_emb,
                        )
                return _Wrap()

            blk.attn.set_processor(_make_wrap(idx, orig))


def compute_gini(x: np.ndarray) -> float:
    x = np.sort(np.maximum(0.0, x))
    n = len(x)
    if n == 0 or x.sum() <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--out-root", default="/content/maintrack_mechanism_N50")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_stratified_geneval(args.n_prompts)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Mechanism Analysis [GenEval N={len(prompts)}] dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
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
            # Decode each valid token string to classify stop-word vs content-word
            enc_out = tok.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_tensors="pt", padding="max_length", max_length=512, truncation=True,
            )
            enc_ids = enc_out["input_ids"][0] if hasattr(enc_out, "keys") else enc_out[0]
            tok_strs = [tok.decode([int(enc_ids[i])]).strip().lower() for i in v_idx.tolist()]
            cached[item["id"]] = (pe.cpu(), v_idx, tok_strs)
    del tmp, te
    gc.collect(); torch.cuda.empty_cache()

    tf = Flux2Transformer2DModel.from_pretrained(
        args.model, subfolder="transformer", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        args.model, subfolder="vae", dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")

    # Build a pipe that captures Stage 3->2 variance maps AND runs ours_10x_rep_pad to generate the image
    probe = MechanismProbeCollector(tf)
    probe.install()

    captured_maps = {}

    class ProbePipe(Flux2ReviewerProofPipe):
        def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
            if len(active_indices) == 256:  # Stage 3 -> 2 transition!
                self.variance_pad_mode = "zero"
                v_zero = self._compute_variance_map(y_full, velocity_full, H_packed, W_packed).float().cpu()
                self.variance_pad_mode = "replicate"
                v_rep = self._compute_variance_map(y_full, velocity_full, H_packed, W_packed).float().cpu()

                # Compute full 32x32 interpolated maps from late blocks [2,3,4]
                def _interp(s_act):
                    return self._irregular_interpolation(
                        s_act.to(y_full.device, y_full.dtype).view(1, -1, 1),
                        active_indices, H_packed * W_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
                    ).view(H_packed, W_packed).float().cpu()

                late_hmax = torch.stack([probe.per_block[b]["p_joint_hmax"] for b in (2, 3, 4)]).mean(dim=0)
                late_hmean = torch.stack([probe.per_block[b]["p_joint_hmean"] for b in (2, 3, 4)]).mean(dim=0)
                late_to = torch.stack([probe.per_block[b]["p_txt_only"] for b in (2, 3, 4)]).mean(dim=0)

                s_to = _interp(compute_ablation_saliency(late_to, tok_agg="sum", gamma=2.0))
                s_hmean = _interp(compute_ablation_saliency(late_hmean, tok_agg="max", gamma=2.0))
                s_ours = _interp(compute_ablation_saliency(late_hmax, tok_agg="max", gamma=2.0))

                captured_maps["cur"] = {
                    "active_indices": active_indices.detach().cpu(),
                    "v_zero": v_zero,
                    "v_rep": v_rep,
                    "s_to": s_to,
                    "s_hmean": s_hmean,
                    "s_ours": s_ours,
                    "per_block": {b: dict(v) for b, v in probe.per_block.items()},
                    "late_hmax": late_hmax,
                }
                # Return fused ours map for clean image generation
                vn = (v_rep - v_rep.min()) / (v_rep.max() - v_rep.min() + 1e-8)
                sn = (s_ours - s_ours.min()) / (s_ours.max() - s_ours.min() + 1e-8)
                return (0.70 * sn + 0.30 * vn).to(y_full.device, y_full.dtype)
            self.variance_pad_mode = "replicate"
            return self._compute_variance_map(y_full, velocity_full, H_packed, W_packed)

    pipe = ProbePipe(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.set_custom_schedule(10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00])
    npe_g = neg_cpu.to("cuda")

    # Generate all 50 images + collect all probe maps
    all_records = []
    img_dir = out_root / "imgs"
    img_dir.mkdir(exist_ok=True)
    for idx, item in enumerate(prompts):
        pid = item["id"]
        pe_cpu, v_idx, tok_strs = cached[pid]
        pe_g = pe_cpu.to("cuda")
        np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
        probe.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
        probe.active = True
        im = pipe(
            prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
            height=512, width=512, num_inference_steps=10,
            guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
        ).images[0]
        probe.active = False
        im.save(img_dir / f"{pid}.png")
        rec = captured_maps["cur"]
        rec["id"] = pid
        rec["prompt"] = item["prompt"]
        rec["tok_strs"] = tok_strs
        all_records.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"  Probed {idx+1}/{len(prompts)}", flush=True)

    del pipe, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    # Load Mask2Former-Swin-L-COCO to extract exact ground-truth foreground masks!
    m2f_proc = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-instance")
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-large-coco-instance"
    ).to("cuda").eval()

    # Accumulators
    block_stats = {b: {"fg_txt": [], "bg_txt": [], "fg_img": [], "bg_img": [], "fg_txt_hmax": [], "bg_txt_hmax": [], "head_gini": []} for b in range(5)}
    auroc_acc = {k: [] for k in ["jit_zero", "jit_rep", "text_only", "joint_hmean", "ours_pure_sem", "ours_fused"]}
    rec20_acc = {k: [] for k in ["jit_zero", "jit_rep", "text_only", "joint_hmean", "ours_pure_sem", "ours_fused"]}
    fg_bg_ratio = {k: [] for k in ["jit_zero", "jit_rep", "text_only", "joint_hmean", "ours_pure_sem", "ours_fused"]}
    stop_cj, content_cj = [], []
    valid_masks = 0

    for rec in all_records:
        im = Image.open(img_dir / f"{rec['id']}.png").convert("RGB")
        with torch.no_grad():
            inp = m2f_proc(images=im, return_tensors="pt").to("cuda")
            out = m2f(**inp)
            seg = m2f_proc.post_process_instance_segmentation(out, threshold=0.35, target_sizes=[(32, 32)])[0]
        seg_map = seg["segmentation"].cpu().numpy()
        # Any detected COCO instance (id >= 0) = foreground
        fg_mask = (seg_map >= 0).astype(np.float32)
        fg_frac = float(fg_mask.mean())
        if fg_frac < 0.02 or fg_frac > 0.95:
            continue
        valid_masks += 1

        fg_flat = fg_mask.reshape(-1)
        act_idx = rec["active_indices"].numpy()
        fg_act = fg_flat[act_idx] > 0.5
        bg_act = ~fg_act
        if fg_act.sum() < 2 or bg_act.sum() < 2:
            continue

        # Law 1 & 3: Per-block K_img sink & head specialization
        for b in range(5):
            pb = rec["per_block"][b]
            pt_mean = pb["p_txt_total_hmean"].numpy()
            pt_max = pb["p_txt_total_hmax"].numpy()
            pi_mean = pb["p_img_total_hmean"].numpy()
            block_stats[b]["fg_txt"].append(float(pt_mean[fg_act].mean()))
            block_stats[b]["bg_txt"].append(float(pt_mean[bg_act].mean()))
            block_stats[b]["fg_img"].append(float(pi_mean[fg_act].mean()))
            block_stats[b]["bg_img"].append(float(pi_mean[bg_act].mean()))
            block_stats[b]["fg_txt_hmax"].append(float(pt_max[fg_act].mean()))
            block_stats[b]["bg_txt_hmax"].append(float(pt_max[bg_act].mean()))
            # Gini across heads of foreground vs background contrast
            hp = pb["head_peak"].numpy()  # [H, M]
            h_fg_mean = hp[:, fg_act].mean(axis=1)
            block_stats[b]["head_gini"].append(compute_gini(h_fg_mean))

        # Law 2: Ground-truth foreground AUROC, Recall@Top-20% inactive tokens, FG/BG contrast ratio
        inactive = np.ones(1024, dtype=bool)
        inactive[act_idx] = False
        y_true = fg_flat[inactive]
        if y_true.sum() < 5 or (1.0 - y_true).sum() < 5:
            continue

        def _norm01(t):
            a = t.numpy().reshape(-1)
            return (a - a.min()) / (a.max() - a.min() + 1e-8)

        m_zero = _norm01(rec["v_zero"])
        m_rep = _norm01(rec["v_rep"])
        m_to = _norm01(rec["s_to"])
        m_hm = _norm01(rec["s_hmean"])
        m_sem = _norm01(rec["s_ours"])
        m_fus = 0.70 * m_sem + 0.30 * m_rep

        maps = {
            "jit_zero": m_zero,
            "jit_rep": m_rep,
            "text_only": m_to,
            "joint_hmean": m_hm,
            "ours_pure_sem": m_sem,
            "ours_fused": m_fus,
        }
        k_top = int(round(0.20 * 1024))  # 204 newly activated tokens at Stage 3->2!
        for k, mp in maps.items():
            scores = mp[inactive]
            auroc_acc[k].append(float(roc_auc_score(y_true, scores)))
            top_idx = np.argsort(scores)[-k_top:]
            # Precision/enrichment of foreground inside top-K activated tokens divided by base rate
            rec20_acc[k].append(float(y_true[top_idx].sum() / (y_true.sum() + 1e-8)))
            fg_m = float(mp[fg_flat > 0.5].mean())
            bg_m = float(mp[fg_flat <= 0.5].mean())
            fg_bg_ratio[k].append(fg_m / (bg_m + 1e-6))

        # Law 4: Stop-word vs content-word Shannon concentration c_j
        attn = rec["late_hmax"]  # [M, L_p]
        M = attn.shape[0]
        p = attn / (attn.sum(dim=0, keepdim=True) + 1e-8)
        ent = -(p * torch.log(p + 1e-12)).sum(dim=0) / math.log(M)
        cj = torch.clamp(1.0 - ent, min=0.0).pow(2.0).numpy()
        for t_s, val in zip(rec["tok_strs"], cj.tolist()):
            clean = re.sub(r"[^a-z]", "", t_s)
            if not clean:
                continue
            if clean in STOP_WORDS:
                stop_cj.append(val)
            else:
                content_cj.append(val)

    summary = {
        "valid_masks": valid_masks,
        "law1_per_block": {
            f"L{b}": {
                "fg_txt_mean": round(float(np.mean(block_stats[b]["fg_txt"])), 5),
                "bg_txt_mean": round(float(np.mean(block_stats[b]["bg_txt"])), 5),
                "fg_bg_txt_ratio": round(float(np.mean(block_stats[b]["fg_txt"]) / (np.mean(block_stats[b]["bg_txt"]) + 1e-8)), 3),
                "bg_img_sink_pct": round(float(np.mean(block_stats[b]["bg_img"]) * 100.0), 2),
                "fg_img_pct": round(float(np.mean(block_stats[b]["fg_img"]) * 100.0), 2),
                "fg_txt_hmax": round(float(np.mean(block_stats[b]["fg_txt_hmax"])), 4),
                "bg_txt_hmax": round(float(np.mean(block_stats[b]["bg_txt_hmax"])), 4),
                "fg_bg_hmax_ratio": round(float(np.mean(block_stats[b]["fg_txt_hmax"]) / (np.mean(block_stats[b]["bg_txt_hmax"]) + 1e-8)), 3),
                "head_gini": round(float(np.mean(block_stats[b]["head_gini"])), 4),
            }
            for b in range(5)
        },
        "law2_fg_routing": {
            k: {
                "auroc": round(float(np.mean(auroc_acc[k])), 4),
                "fg_recall_at_204": round(float(np.mean(rec20_acc[k])), 4),
                "fg_bg_contrast": round(float(np.mean(fg_bg_ratio[k])), 3),
            }
            for k in auroc_acc
        },
        "law4_entropy_suppression": {
            "stop_words_n": len(stop_cj),
            "stop_words_cj_mean": round(float(np.mean(stop_cj)), 4),
            "content_words_n": len(content_cj),
            "content_words_cj_mean": round(float(np.mean(content_cj)), 4),
            "content_to_stop_ratio": round(float(np.mean(content_cj) / (np.mean(stop_cj) + 1e-8)), 3),
        },
    }

    print("\n=== LAW 1: K_img Background Sink & Per-Block Grounding ===")
    for k, v in summary["law1_per_block"].items():
        print(f"  {k}: BG->K_img={v['bg_img_sink_pct']:5.2f}% | FG->K_txt={v['fg_txt_mean']:.4f} vs BG->K_txt={v['bg_txt_mean']:.4f} ({v['fg_bg_txt_ratio']:.2f}x) | hmax FG/BG={v['fg_bg_hmax_ratio']:.2f}x | Gini={v['head_gini']:.3f}")

    print("\n=== LAW 2: Ground-Truth Foreground Routing (Mask2Former, N=%d) ===" % valid_masks)
    for k, v in summary["law2_fg_routing"].items():
        print(f"  {k:16s}: AUROC={v['auroc']:.4f} | FG Recall@204={v['fg_recall_at_204']*100:5.1f}% | FG/BG Contrast={v['fg_bg_contrast']:.2f}x")

    print("\n=== LAW 4: Zero-Dictionary Stop-Word Suppression (c_j) ===")
    l4 = summary["law4_entropy_suppression"]
    print(f"  Stop-words (n={l4['stop_words_n']}): c_j={l4['stop_words_cj_mean']:.4f} | Content-words (n={l4['content_words_n']}): c_j={l4['content_words_cj_mean']:.4f} ({l4['content_to_stop_ratio']:.2f}x higher!)")

    out_json = out_root / "results_maintrack_mechanism.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("Saved ->", out_json, flush=True)


if __name__ == "__main__":
    main()
