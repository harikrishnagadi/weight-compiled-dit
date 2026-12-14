#!/usr/bin/env python3
"""
Gate 2a: Non-Circular Mechanism Probe of MMDiT Spatial Token Routing
Addresses Review Blocking Issues #1, #2, and Reviewer Q3:
  1. NON-CIRCULAR GROUND TRUTH: Mask2Former-Swin-L-COCO foreground masks are extracted strictly
     from the DENSE 28-step reference image for the exact same prompt & seed (never from `ours`).
  2. FULL COMPETITOR SUITE (Reviewer Q3):
       - jit_zero                : Official JiT zero-padded 3x3 velocity variance
       - jit_rep                 : Bug-fixed JiT replicate-padded 3x3 velocity variance
       - text_only_sum           : Text-only softmax (no K_img), head-mean, sum over prompt
       - native_joint_sum_hmean  : Plain native joint attention summed over prompt tokens (head-mean)
       - native_joint_sum_hmax   : Plain native joint attention summed over prompt tokens (head-max)
       - concept_attention       : ConceptAttention (O_img @ O_txt^T in attention output space)
       - joint_hmean_entropy     : Joint softmax + head-mean + Shannon concentration (gamma=2, max_j)
       - joint_hmax_entropy      : Joint softmax + head-max  + Shannon concentration (gamma=2, max_j)
       - ours_fused_hmean        : 0.70 * joint_hmean_entropy + 0.30 * jit_rep
       - ours_fused_hmax         : 0.70 * joint_hmax_entropy  + 0.30 * jit_rep
  3. HONEST ACCOUNTING:
       - Disjoint GenEval validation split (tail of each category, zero overlap with N=200 test).
       - `n_valid` counted strictly AFTER all filtering guards so every metric shares the exact N.
       - Separate mass breakdown for K_prompt, K_template_pad, and K_img on FG vs BG.
"""
import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon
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
from run_paper_jit_official_benchmarks import load_geneval_prompts
from run_paper_reviewer_proofs import Flux2ReviewerProofPipe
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


def get_disjoint_geneval_val(n_total: int = 50) -> list:
    """Take the TAIL of each GenEval category (100% disjoint from the first-k N=200 test split)."""
    all_ge = load_geneval_prompts()
    cats = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
    by_cat = {c: [p for p in all_ge if p["category"] == c] for c in cats}
    out = []
    per_c = n_total // len(cats)
    rem = n_total - per_c * len(cats)
    for idx, c in enumerate(cats):
        k = per_c + (1 if idx < rem else 0)
        out.extend(by_cat[c][-k:])
    return out


class NonCircularProbeCollector:
    """Captures joint attention + ConceptAttention outputs on the Stage 3->2 transition step (step 2)."""

    def __init__(self, transformer):
        self.transformer = transformer
        self.n_dbl = len(transformer.transformer_blocks)
        self.active = False
        self.cond_fp = None
        self.valid_txt_idx = None
        self._is_cond = False
        self._step_calls = 0
        self.target_cond_step = 2
        self.per_block = {}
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
                        out = base_proc(
                            attn, hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=attention_mask,
                            image_rotary_emb=image_rotary_emb,
                        )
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

                                t_idx = probe.valid_txt_idx.to(q_img.device)
                                L_txt = k_txt.shape[2]
                                # 1. Text-only softmax (no K_img, no RoPE)
                                logits_to = torch.matmul(q_img.float(), k_txt.float().transpose(-2, -1)) / math.sqrt(hd)
                                p_txt_only = torch.softmax(logits_to[0, :, :, t_idx], dim=-1).mean(dim=0)  # [M, L_p]

                                # 2. Full Joint [K_txt; K_img] softmax with RoPE
                                if image_rotary_emb is not None:
                                    cos, sin = image_rotary_emb
                                    q_img = apply_rotary_emb(q_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                    k_img = apply_rotary_emb(k_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                    k_txt = apply_rotary_emb(k_txt, (cos[:L_txt], sin[:L_txt]), sequence_dim=2)
                                k_all = torch.cat([k_txt, k_img], dim=2)
                                logits = torch.matmul(q_img.float(), k_all.float().transpose(-2, -1)) / math.sqrt(hd)
                                probs_all = torch.softmax(logits, dim=-1)[0]  # [H, M, L_txt + M]

                                # Partitioned mass: K_prompt vs K_template_pad vs K_img
                                p_prompt_sum_h = probs_all[:, :, t_idx].sum(dim=-1)  # [H, M]
                                p_txt_all_h = probs_all[:, :, :L_txt].sum(dim=-1)    # [H, M]
                                p_pad_sum_h = p_txt_all_h - p_prompt_sum_h           # [H, M]
                                p_img_sum_h = probs_all[:, :, L_txt:].sum(dim=-1)    # [H, M]

                                p_joint_hmax = probs_all[:, :, t_idx].amax(dim=0)    # [M, L_p]
                                p_joint_hmean = probs_all[:, :, t_idx].mean(dim=0)   # [M, L_p]
                                head_peak = probs_all[:, :, t_idx].amax(dim=-1)      # [H, M]

                                # 3. ConceptAttention (Helbling et al., 2025): O_img @ O_txt^T in attention output space
                                # `out` is (img_attn_out, txt_attn_out)
                                ca_map = None
                                if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                                    o_img = out[0][0].float()              # [M, D]
                                    o_txt = out[1][0, t_idx].float()       # [L_p, D]
                                    # Raw inner product & softmax over concepts per spatial patch (ConceptAttention)
                                    ca_raw = torch.matmul(o_img, o_txt.transpose(-2, -1)) / math.sqrt(o_img.shape[-1])
                                    ca_cos = torch.matmul(
                                        F.normalize(o_img, dim=-1),
                                        F.normalize(o_txt, dim=-1).transpose(-2, -1),
                                    )
                                    ca_map = (ca_raw.detach().cpu(), ca_cos.detach().cpu())

                                probe.per_block[b_idx] = {
                                    "p_txt_only": p_txt_only.detach().cpu(),
                                    "p_joint_hmax": p_joint_hmax.detach().cpu(),
                                    "p_joint_hmean": p_joint_hmean.detach().cpu(),
                                    "p_prompt_hmean": p_prompt_sum_h.mean(dim=0).detach().cpu(),
                                    "p_prompt_hmax": p_prompt_sum_h.amax(dim=0).detach().cpu(),
                                    "p_pad_hmean": p_pad_sum_h.mean(dim=0).detach().cpu(),
                                    "p_img_hmean": p_img_sum_h.mean(dim=0).detach().cpu(),
                                    "head_peak": head_peak.detach().cpu(),
                                    "ca_raw": ca_map[0] if ca_map is not None else None,
                                    "ca_cos": ca_map[1] if ca_map is not None else None,
                                }
                        return out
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
    ap.add_argument("--dense-steps", type=int, default=28)
    ap.add_argument("--out-root", default="/content/gate2a_mechanism_noncircular")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_disjoint_geneval_val(args.n_prompts)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Gate 2a NON-CIRCULAR Mechanism Probe [Disjoint GenEval Val N={len(prompts)}] dtype={dtype}", flush=True)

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
    sched_dense = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    sched_jit = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")

    # Phase 1: Generate DENSE 28-step reference images for NON-CIRCULAR Mask2Former masks!
    dense_dir = out_root / "dense_28s"
    dense_dir.mkdir(exist_ok=True)
    pipe_dense = Flux2KleinPipeline(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched_dense)
    pipe_dense.set_progress_bar_config(disable=True)
    npe_g = neg_cpu.to("cuda")

    print(f"Phase 1: Generating {len(prompts)} DENSE {args.dense_steps}-step reference images...", flush=True)
    for idx, item in enumerate(prompts):
        pid = item["id"]
        out_p = dense_dir / f"{pid}.png"
        if not out_p.exists():
            pe_cpu, _, _ = cached[pid]
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            im = pipe_dense(
                prompt_embeds=pe_cpu.to("cuda"), negative_prompt_embeds=npe_g,
                height=512, width=512, num_inference_steps=args.dense_steps,
                guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            im.save(out_p)
        if (idx + 1) % 10 == 0 or idx == len(prompts) - 1:
            print(f"  Dense {idx+1}/{len(prompts)}", flush=True)

    # Phase 2: Probe Stage 3->2 maps (identical trajectory prior to transition for ALL routing methods!)
    probe = NonCircularProbeCollector(tf)
    probe.install()
    captured_maps = {}

    class StopAtTransition(Exception):
        pass

    class ProbePipe(Flux2ReviewerProofPipe):
        def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
            if len(active_indices) == 256:  # Stage 3 -> 2 transition
                self.variance_pad_mode = "zero"
                v_zero = self._compute_variance_map(y_full, velocity_full, H_packed, W_packed).float().cpu()
                self.variance_pad_mode = "replicate"
                v_rep = self._compute_variance_map(y_full, velocity_full, H_packed, W_packed).float().cpu()

                def _interp(s_act):
                    return self._irregular_interpolation(
                        s_act.to(y_full.device, y_full.dtype).view(1, -1, 1),
                        active_indices, H_packed * W_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
                    ).view(H_packed, W_packed).float().cpu()

                if not all(b in probe.per_block for b in range(5)):
                    raise RuntimeError(f"Probe missed blocks! Got {sorted(probe.per_block.keys())}")

                late_hmax = torch.stack([probe.per_block[b]["p_joint_hmax"] for b in (2, 3, 4)]).mean(dim=0)
                late_hmean = torch.stack([probe.per_block[b]["p_joint_hmean"] for b in (2, 3, 4)]).mean(dim=0)
                late_to = torch.stack([probe.per_block[b]["p_txt_only"] for b in (2, 3, 4)]).mean(dim=0)
                late_native_sum_hmean = torch.stack([probe.per_block[b]["p_prompt_hmean"] for b in (2, 3, 4)]).mean(dim=0)
                late_native_sum_hmax = torch.stack([probe.per_block[b]["p_prompt_hmax"] for b in (2, 3, 4)]).mean(dim=0)

                s_to = _interp(compute_ablation_saliency(late_to, tok_agg="sum", gamma=2.0))
                s_native_sum_hm = _interp(late_native_sum_hmean)
                s_native_sum_hx = _interp(late_native_sum_hmax)
                s_hmean = _interp(compute_ablation_saliency(late_hmean, tok_agg="max", gamma=2.0))
                s_hmax = _interp(compute_ablation_saliency(late_hmax, tok_agg="max", gamma=2.0))

                # ConceptAttention across late double-stream blocks [2, 3, 4]
                if probe.per_block[2]["ca_raw"] is not None:
                    ca_raw = torch.stack([probe.per_block[b]["ca_raw"] for b in (2, 3, 4)]).mean(dim=0)  # [M, L_p]
                    ca_cos = torch.stack([probe.per_block[b]["ca_cos"] for b in (2, 3, 4)]).mean(dim=0)  # [M, L_p]
                    s_ca_raw = _interp(ca_raw.amax(dim=-1))
                    s_ca_cos = _interp(ca_cos.amax(dim=-1))
                else:
                    s_ca_raw = torch.zeros_like(v_rep)
                    s_ca_cos = torch.zeros_like(v_rep)

                captured_maps["cur"] = {
                    "active_indices": active_indices.detach().cpu(),
                    "v_zero": v_zero,
                    "v_rep": v_rep,
                    "s_to": s_to,
                    "s_native_sum_hm": s_native_sum_hm,
                    "s_native_sum_hx": s_native_sum_hx,
                    "s_ca_raw": s_ca_raw,
                    "s_ca_cos": s_ca_cos,
                    "s_hmean": s_hmean,
                    "s_hmax": s_hmax,
                    "per_block": {b: dict(v) for b, v in probe.per_block.items()},
                    "late_hmax": late_hmax,
                    "late_hmean": late_hmean,
                }
                raise StopAtTransition()
            raise RuntimeError(f"Unexpected active_indices len={len(active_indices)}")

    pipe = ProbePipe(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched_jit)
    pipe.set_progress_bar_config(disable=True)
    pipe.set_custom_schedule(10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00])

    print("Phase 2: Probing Stage 3->2 routing maps (early-stopping right at transition)...", flush=True)
    all_records = []
    for idx, item in enumerate(prompts):
        pid = item["id"]
        pe_cpu, v_idx, tok_strs = cached[pid]
        pe_g = pe_cpu.to("cuda")
        np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
        probe.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
        probe.active = True
        captured_maps.clear()
        try:
            _ = pipe(
                prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                height=512, width=512, num_inference_steps=10,
                guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
            )
            raise RuntimeError(f"Never reached Stage 3->2 transition for {pid}!")
        except StopAtTransition:
            pass
        probe.active = False
        rec = captured_maps["cur"]
        rec["id"] = pid
        rec["prompt"] = item["prompt"]
        rec["tok_strs"] = tok_strs
        all_records.append(rec)
        if (idx + 1) % 10 == 0 or idx == len(prompts) - 1:
            print(f"  Probed {idx+1}/{len(prompts)}", flush=True)

    del pipe, pipe_dense, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    # Phase 3: Extract NON-CIRCULAR Mask2Former masks from DENSE 28-step reference images!
    m2f_proc = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-instance")
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-large-coco-instance"
    ).to("cuda").eval()

    map_names = [
        "jit_zero", "jit_rep", "text_only_sum",
        "native_joint_sum_hmean", "native_joint_sum_hmax",
        "concept_attn_raw", "concept_attn_cos",
        "joint_hmean_entropy", "joint_hmax_entropy",
        "ours_fused_hmean", "ours_fused_hmax",
    ]
    block_stats = {
        b: {"fg_prompt": [], "bg_prompt": [], "fg_pad": [], "bg_pad": [], "fg_img": [], "bg_img": [], "fg_prompt_hmax": [], "bg_prompt_hmax": [], "head_gini": []}
        for b in range(5)
    }
    auroc_acc = {k: [] for k in map_names}
    rec20_acc = {k: [] for k in map_names}
    fg_bg_ratio = {k: [] for k in map_names}
    stop_cj_hx, content_cj_hx = [], []
    stop_cj_hm, content_cj_hm = [], []
    n_valid = 0

    for rec in all_records:
        im = Image.open(dense_dir / f"{rec['id']}.png").convert("RGB")
        with torch.no_grad():
            inp = m2f_proc(images=im, return_tensors="pt").to("cuda")
            out = m2f(**inp)
            seg = m2f_proc.post_process_instance_segmentation(out, threshold=0.35, target_sizes=[(32, 32)])[0]
        seg_map = seg["segmentation"].cpu().numpy()
        fg_mask = (seg_map >= 0).astype(np.float32)
        fg_frac = float(fg_mask.mean())
        if fg_frac < 0.02 or fg_frac > 0.95:
            continue

        fg_flat = fg_mask.reshape(-1)
        act_idx = rec["active_indices"].numpy()
        fg_act = fg_flat[act_idx] > 0.5
        bg_act = ~fg_act
        if fg_act.sum() < 2 or bg_act.sum() < 2:
            continue

        inactive = np.ones(1024, dtype=bool)
        inactive[act_idx] = False
        y_true = fg_flat[inactive]
        if y_true.sum() < 5 or (1.0 - y_true).sum() < 5:
            continue

        # Count n_valid strictly AFTER all filters pass!
        n_valid += 1

        for b in range(5):
            pb = rec["per_block"][b]
            block_stats[b]["fg_prompt"].append(float(pb["p_prompt_hmean"].numpy()[fg_act].mean()))
            block_stats[b]["bg_prompt"].append(float(pb["p_prompt_hmean"].numpy()[bg_act].mean()))
            block_stats[b]["fg_pad"].append(float(pb["p_pad_hmean"].numpy()[fg_act].mean()))
            block_stats[b]["bg_pad"].append(float(pb["p_pad_hmean"].numpy()[bg_act].mean()))
            block_stats[b]["fg_img"].append(float(pb["p_img_hmean"].numpy()[fg_act].mean()))
            block_stats[b]["bg_img"].append(float(pb["p_img_hmean"].numpy()[bg_act].mean()))
            block_stats[b]["fg_prompt_hmax"].append(float(pb["p_prompt_hmax"].numpy()[fg_act].mean()))
            block_stats[b]["bg_prompt_hmax"].append(float(pb["p_prompt_hmax"].numpy()[bg_act].mean()))
            hp = pb["head_peak"].numpy()
            block_stats[b]["head_gini"].append(compute_gini(hp[:, fg_act].mean(axis=1)))

        def _norm01(t):
            a = t.numpy().reshape(-1)
            return (a - a.min()) / (a.max() - a.min() + 1e-8)

        m_zero = _norm01(rec["v_zero"])
        m_rep = _norm01(rec["v_rep"])
        m_hm = _norm01(rec["s_hmean"])
        m_hx = _norm01(rec["s_hmax"])

        maps = {
            "jit_zero": m_zero,
            "jit_rep": m_rep,
            "text_only_sum": _norm01(rec["s_to"]),
            "native_joint_sum_hmean": _norm01(rec["s_native_sum_hm"]),
            "native_joint_sum_hmax": _norm01(rec["s_native_sum_hx"]),
            "concept_attn_raw": _norm01(rec["s_ca_raw"]),
            "concept_attn_cos": _norm01(rec["s_ca_cos"]),
            "joint_hmean_entropy": m_hm,
            "joint_hmax_entropy": m_hx,
            "ours_fused_hmean": 0.70 * m_hm + 0.30 * m_rep,
            "ours_fused_hmax": 0.70 * m_hx + 0.30 * m_rep,
        }
        k_top = int(round(0.20 * 1024))
        for k, mp in maps.items():
            scores = mp[inactive]
            auroc_acc[k].append(float(roc_auc_score(y_true, scores)))
            top_idx = np.argsort(scores)[-k_top:]
            rec20_acc[k].append(float(y_true[top_idx].sum() / (y_true.sum() + 1e-8)))
            fg_m = float(mp[fg_flat > 0.5].mean())
            bg_m = float(mp[fg_flat <= 0.5].mean())
            fg_bg_ratio[k].append(fg_m / (bg_m + 1e-6))

        for attn_key, stop_l, cont_l in [("late_hmax", stop_cj_hx, content_cj_hx), ("late_hmean", stop_cj_hm, content_cj_hm)]:
            attn = rec[attn_key]
            M = attn.shape[0]
            p = attn / (attn.sum(dim=0, keepdim=True) + 1e-8)
            ent = -(p * torch.log(p + 1e-12)).sum(dim=0) / math.log(M)
            cj = torch.clamp(1.0 - ent, min=0.0).pow(2.0).numpy()
            for t_s, val in zip(rec["tok_strs"], cj.tolist()):
                clean = t_s.strip(".,!?;:\"'()[]")
                if not clean:
                    continue
                if clean in STOP_WORDS:
                    stop_l.append(float(val))
                else:
                    cont_l.append(float(val))

    summary = {
        "ground_truth_source": f"dense_{args.dense_steps}s_mask2former_noncircular",
        "split": "disjoint_geneval_val_tail",
        "n_total": len(all_records),
        "n_valid_exact": n_valid,
        "mass_breakdown_per_block": {},
        "routing_auroc_noncircular": {},
        "paired_auroc_tests": {},
        "stop_vs_content_cj": {
            "hmax": {
                "stop_mean": round(float(np.mean(stop_cj_hx)), 4),
                "content_mean": round(float(np.mean(content_cj_hx)), 4),
                "ratio": round(float(np.mean(content_cj_hx) / (np.mean(stop_cj_hx) + 1e-8)), 2),
            },
            "hmean": {
                "stop_mean": round(float(np.mean(stop_cj_hm)), 4),
                "content_mean": round(float(np.mean(content_cj_hm)), 4),
                "ratio": round(float(np.mean(content_cj_hm) / (np.mean(stop_cj_hm) + 1e-8)), 2),
            },
        },
    }

    print(f"\n=== GATE 2A NON-CIRCULAR MASS BREAKDOWN (Exact N={n_valid} / {len(all_records)}) ===")
    print(f"{'Blk':>3s} | {'FG->Prm':>7s} {'BG->Prm':>7s} {'Ratio':>6s} | {'FG->Pad':>7s} {'BG->Pad':>7s} | {'FG->Img':>7s} {'BG->Img':>7s} | {'Gini':>5s}")
    for b in range(5):
        bs = block_stats[b]
        fp, bp = np.mean(bs["fg_prompt"]), np.mean(bs["bg_prompt"])
        fpad, bpad = np.mean(bs["fg_pad"]), np.mean(bs["bg_pad"])
        fi, bi = np.mean(bs["fg_img"]), np.mean(bs["bg_img"])
        g = np.mean(bs["head_gini"])
        summary["mass_breakdown_per_block"][f"L{b}"] = {
            "fg_prompt_pct": round(100 * fp, 2), "bg_prompt_pct": round(100 * bp, 2),
            "fg_bg_prompt_ratio": round(float(fp / (bp + 1e-8)), 2),
            "fg_pad_pct": round(100 * fpad, 2), "bg_pad_pct": round(100 * bpad, 2),
            "fg_img_pct": round(100 * fi, 2), "bg_img_pct": round(100 * bi, 2),
            "fg_prompt_hmax_pct": round(100 * float(np.mean(bs["fg_prompt_hmax"])), 2),
            "bg_prompt_hmax_pct": round(100 * float(np.mean(bs["bg_prompt_hmax"])), 2),
            "head_gini": round(float(g), 3),
        }
        print(f" L{b} | {100*fp:6.2f}% {100*bp:6.2f}% {fp/(bp+1e-8):5.2f}x | {100*fpad:6.2f}% {100*bpad:6.2f}% | {100*fi:6.2f}% {100*bi:6.2f}% | {g:5.3f}")

    print(f"\n=== GATE 2A NON-CIRCULAR FOREGROUND ROUTING QUALITY (Exact N={n_valid}, Dense-28s Masks!) ===")
    print(f"{'Method':24s} | {'AUROC ↑':>8s} | {'Rec@20% ↑':>9s} | {'FG/BG ↑':>7s}")
    print("-" * 58)
    for k in map_names:
        au = float(np.mean(auroc_acc[k]))
        rc = float(np.mean(rec20_acc[k]))
        rt = float(np.mean(fg_bg_ratio[k]))
        summary["routing_auroc_noncircular"][k] = {
            "auroc": round(au, 4),
            "recall_at_20pct": round(rc, 4),
            "fg_bg_ratio": round(rt, 3),
        }
        print(f"{k:24s} | {au:8.4f} | {rc:9.4f} | {rt:6.2f}x")

    # Paired Wilcoxon tests on AUROC for key contrasts
    for a, b in [
        ("joint_hmean_entropy", "joint_hmax_entropy"),
        ("ours_fused_hmean", "ours_fused_hmax"),
        ("joint_hmean_entropy", "native_joint_sum_hmean"),
        ("joint_hmax_entropy", "native_joint_sum_hmax"),
        ("joint_hmean_entropy", "concept_attn_raw"),
        ("joint_hmean_entropy", "concept_attn_cos"),
        ("ours_fused_hmax", "jit_rep"),
        ("ours_fused_hmean", "jit_rep"),
    ]:
        da = np.array(auroc_acc[a]) - np.array(auroc_acc[b])
        p2 = float(wilcoxon(da).pvalue) if np.sum(np.abs(da) > 1e-12) >= 5 else 1.0
        summary["paired_auroc_tests"][f"{a}_vs_{b}"] = {
            "delta": round(float(da.mean()), 4), "p_2sided": p2
        }
        print(f"  AUROC {a:22s} vs {b:22s}: Δ={da.mean():+.4f} (p={p2:.3e})")

    out_json = out_root / "results_gate2a_mechanism_noncircular.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
