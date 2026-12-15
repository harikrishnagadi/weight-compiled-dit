#!/usr/bin/env python3
"""
Standalone Zero-JiT Feasibility Probe: SemSeer-KV (Semantically-Stratified Taylor Forecasting)
NO JiT, NO checkerboard sparse-init, NO kNN interpolation, 100% FlashAttention/SDPA compatible!

Works identically on ANY FluxTransformer2DModel (FLUX.1-dev 12B on A100/H100, FLUX.1-lite-8B on L4):
  1. Dense warmup (steps 0..2) forms clean global geometry with zero sparse-init artifacts.
  2. On step 2 (1 step only), extracts our 1-line zero-hyperparameter Joint-MMDiT saliency:
       S(x) = sum_{j in P} max_h softmax(Q_img [K_txt; K_img]^T / sqrt(d))_{x, j}
  3. On dense anchor steps: computes exact full-canvas velocity + updates per-token Taylor derivatives
     (v, dv/dsigma, d2v/dsigma2) AND caches post-RoPE background K, V across all blocks.
  4. On Semantic-Refresh steps: runs the transformer (Q + FFN + projections) ONLY on the top-30%
     active tokens while attending over [fresh active K,V ; cached 70% BG K,V] (full-scene context,
     zero distribution shift!), updating active-token Taylor state and forecasting BG in 0 ms!
  5. On full-forecast steps: 0 ms Taylor forecast for all tokens from their individual last-updated state.

Head-to-head matched-wall-clock comparison (N=20 disjoint GenEval val, pure BF16, 1024x1024):
  - dense_28s         : 28-step dense BF16 reference (FID/KID anchor)
  - dense_8s          :  8-step dense BF16 (~3.5x speedup)
  - dense_6s          :  6-step dense BF16 (~4.6x speedup)
  - taylorseer_8s_o1  : Step-level TaylorSeer (O=1, 8 dense steps across 28 steps)
  - taylorseer_8s_o2  : Step-level TaylorSeer (O=2, 8 dense steps across 28 steps)
  - taylorseer_6s_o1  : Step-level TaylorSeer (O=1, 6 dense steps across 28 steps)
  - semseer_kv_3.5x   : 6 dense anchors + 6 Semantic-Refresh (30%) steps across 28 steps (~matched to dense_8s!)
  - ras_var_kv_3.5x   : Exact same KV+Taylor engine using RAS std/vel-change selection (ablation control!)
  - semseer_kv_4.6x   : 4 dense anchors + 6 Semantic-Refresh (30%) steps across 28 steps (~matched to dense_6s!)
  - ras_var_kv_4.6x   : Exact same KV+Taylor engine using RAS std/vel-change selection at 4.6x
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from diffusers.models.embeddings import apply_rotary_emb
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast


def load_disjoint_geneval_val(n_total: int = 20, path: str = "/content/jit_datasets/geneval_553.jsonl") -> list:
    """Strictly disjoint GenEval tail validation split (zero overlap with first-k N=200 test split)."""
    all_ge = []
    with open(path) as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            m = json.loads(line)
            all_ge.append({
                "id": f"ge_{idx:03d}",
                "category": m["tag"],
                "prompt": m["prompt"],
                "seed": 3000 + idx,
                "meta": m,
            })
    cats = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
    by_cat = {c: [p for p in all_ge if p["category"] == c] for c in cats}
    out = []
    per_c = n_total // len(cats)
    rem = n_total - per_c * len(cats)
    for idx, c in enumerate(cats):
        k = per_c + (1 if idx < rem else 0)
        out.extend(by_cat[c][-k:])
    return out


def find_t5_content_token_indices(prompt: str, tokenizer, max_sequence_length: int = 256) -> torch.Tensor:
    enc = tokenizer(
        prompt, padding="max_length", max_length=max_sequence_length,
        truncation=True, return_offsets_mapping=True, return_tensors="pt",
    )
    offsets = enc["offset_mapping"][0].tolist()
    attn_mask = enc["attention_mask"][0].tolist()
    valid = [i for i, ((s, e), am) in enumerate(zip(offsets, attn_mask)) if am == 1 and s < e]
    if not valid:
        valid = [i for i, am in enumerate(attn_mask) if am == 1][:32]
    return torch.tensor(valid, dtype=torch.long)


class SemSeerKVEngine:
    """
    Hooks all double-stream & single-stream attention blocks in FluxTransformer2DModel:
      - mode == 'dense'  : standard full-canvas FlashAttention/SDPA; optionally caches post-RoPE
                           image K, V per block (when cache_kv=True) and collects 1-line Joint-MMDiT
                           saliency on late double-stream blocks (when collect_saliency=True).
      - mode == 'sparse' : transformer receives ONLY M active image tokens (with exact native 2D RoPE
                           img_ids!); inside every attention block, active queries attend over
                           [fresh txt K,V ; fresh active img K,V ; cached BG img K,V] = 100% scene context!
    """

    def __init__(self, transformer: FluxTransformer2DModel):
        self.transformer = transformer
        self.n_dbl = len(transformer.transformer_blocks)
        self.n_sgl = len(transformer.single_transformer_blocks)
        self.saliency_blocks = set(range(max(1, self.n_dbl // 2), self.n_dbl))

        self.mode = "off"          # 'off' | 'dense' | 'sparse'
        self.cache_kv = False
        self.collect_saliency = False
        self.valid_txt_idx = None
        self.bg_idx = None         # LongTensor [N_bg] on GPU
        self.L_txt = 256

        # Cached post-RoPE background (or full) K, V per block: dict[(kind, idx)] -> (k_bg, v_bg)
        self._full_kv = {}
        self._bg_kv = {}
        self._sal_accum = None
        self._sal_count = 0
        self.last_saliency = None
        self._orig_dbl = {}
        self._orig_sgl = {}

    def reset(self, valid_txt_idx: torch.Tensor, L_txt: int):
        self.mode = "off"
        self.cache_kv = False
        self.collect_saliency = False
        self.valid_txt_idx = valid_txt_idx
        self.bg_idx = None
        self.L_txt = L_txt
        self._full_kv.clear()
        self._bg_kv.clear()
        self._sal_accum = None
        self._sal_count = 0
        self.last_saliency = None

    def set_bg_indices(self, bg_idx: torch.Tensor):
        """Slice cached full K, V once into contiguous BG K, V tensors for zero-copy sparse steps."""
        self.bg_idx = bg_idx
        self._bg_kv.clear()
        for key, (k_full, v_full) in self._full_kv.items():
            self._bg_kv[key] = (
                k_full[:, :, bg_idx, :].contiguous(),
                v_full[:, :, bg_idx, :].contiguous(),
            )

    def refresh_bg_kv_from_full(self):
        if self.bg_idx is not None:
            self.set_bg_indices(self.bg_idx)

    def install(self):
        eng = self

        # 1. Double-stream blocks
        for idx, blk in enumerate(self.transformer.transformer_blocks):
            orig = blk.attn.processor
            self._orig_dbl[idx] = orig
            is_sal_blk = idx in self.saliency_blocks

            def _make_dbl(b_idx, base_proc, do_sal):
                class _DblProc:
                    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                        if eng.mode == "off" or encoder_hidden_states is None:
                            return base_proc(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                                             attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)

                        bsz = hidden_states.shape[0]
                        q_img = attn.to_q(hidden_states)
                        k_img = attn.to_k(hidden_states)
                        v_img = attn.to_v(hidden_states)
                        hd = q_img.shape[-1] // attn.heads

                        q_img = q_img.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        k_img = k_img.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        v_img = v_img.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        if attn.norm_q is not None:
                            q_img = attn.norm_q(q_img)
                        if attn.norm_k is not None:
                            k_img = attn.norm_k(k_img)

                        q_txt = attn.add_q_proj(encoder_hidden_states)
                        k_txt = attn.add_k_proj(encoder_hidden_states)
                        v_txt = attn.add_v_proj(encoder_hidden_states)
                        q_txt = q_txt.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        k_txt = k_txt.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        v_txt = v_txt.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        if attn.norm_added_q is not None:
                            q_txt = attn.norm_added_q(q_txt)
                        if attn.norm_added_k is not None:
                            k_txt = attn.norm_added_k(k_txt)

                        L_txt = q_txt.shape[2]
                        q = torch.cat([q_txt, q_img], dim=2)
                        k = torch.cat([k_txt, k_img], dim=2)
                        v = torch.cat([v_txt, v_img], dim=2)

                        if image_rotary_emb is not None:
                            q = apply_rotary_emb(q, image_rotary_emb)
                            k = apply_rotary_emb(k, image_rotary_emb)

                        if eng.mode == "dense":
                            if eng.cache_kv:
                                eng._full_kv[("dbl", b_idx)] = (k[:, :, L_txt:, :].detach(), v[:, :, L_txt:, :].detach())
                            if eng.collect_saliency and do_sal and eng.valid_txt_idx is not None:
                                # 1-line zero-hyperparam Joint-MMDiT saliency: sum_{j in P} max_h softmax(Q_img [K_txt; K_img]^T / sqrt(d))
                                t_idx = eng.valid_txt_idx.to(q.device)
                                qi = q[0, :, L_txt:, :].float()          # [H, N_img, hd]
                                ka = k[0].float()                        # [H, L_txt + N_img, hd]
                                # Compute in chunks of 1024 queries to keep peak memory tiny on 4096 tokens
                                N_img = qi.shape[1]
                                sal_blk = torch.empty(N_img, device=q.device, dtype=torch.float32)
                                scale = 1.0 / math.sqrt(hd)
                                for st in range(0, N_img, 1024):
                                    ed = min(N_img, st + 1024)
                                    lg = torch.matmul(qi[:, st:ed, :], ka.transpose(-2, -1)) * scale  # [H, chunk, L+N]
                                    pr = torch.softmax(lg, dim=-1)[:, :, t_idx]                       # [H, chunk, L_p]
                                    sal_blk[st:ed] = pr.amax(dim=0).sum(dim=-1)                       # [chunk]
                                if eng._sal_accum is None:
                                    eng._sal_accum = sal_blk.detach()
                                    eng._sal_count = 1
                                else:
                                    eng._sal_accum += sal_blk.detach()
                                    eng._sal_count += 1
                                eng.last_saliency = eng._sal_accum / float(eng._sal_count)

                            hs = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
                        else:
                            # SPARSE mode: Q has L_txt + M_active, K/V attend over full [L_txt + M_active + N_bg]!
                            k_bg, v_bg = eng._bg_kv[("dbl", b_idx)]
                            k_full = torch.cat([k, k_bg], dim=2)
                            v_full = torch.cat([v, v_bg], dim=2)
                            hs = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)

                        hs = hs.transpose(1, 2).reshape(bsz, -1, attn.heads * hd).to(q.dtype)
                        ehs_out, hs_out = hs[:, :L_txt, :], hs[:, L_txt:, :]
                        hs_out = attn.to_out[0](hs_out)
                        hs_out = attn.to_out[1](hs_out)
                        ehs_out = attn.to_add_out(ehs_out)
                        return hs_out, ehs_out
                return _DblProc()

            blk.attn.set_processor(_make_dbl(idx, orig, is_sal_blk))

        # 2. Single-stream blocks
        for idx, blk in enumerate(self.transformer.single_transformer_blocks):
            orig = blk.attn.processor
            self._orig_sgl[idx] = orig

            def _make_sgl(b_idx, base_proc):
                class _SglProc:
                    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                        if eng.mode == "off":
                            return base_proc(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                                             attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)

                        bsz = hidden_states.shape[0]
                        q = attn.to_q(hidden_states)
                        k = attn.to_k(hidden_states)
                        v = attn.to_v(hidden_states)
                        hd = q.shape[-1] // attn.heads

                        q = q.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        k = k.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        v = v.view(bsz, -1, attn.heads, hd).transpose(1, 2)
                        if attn.norm_q is not None:
                            q = attn.norm_q(q)
                        if attn.norm_k is not None:
                            k = attn.norm_k(k)

                        if image_rotary_emb is not None:
                            q = apply_rotary_emb(q, image_rotary_emb)
                            k = apply_rotary_emb(k, image_rotary_emb)

                        if eng.mode == "dense":
                            if eng.cache_kv:
                                eng._full_kv[("sgl", b_idx)] = (k[:, :, eng.L_txt:, :].detach(), v[:, :, eng.L_txt:, :].detach())
                            hs = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
                        else:
                            k_bg, v_bg = eng._bg_kv[("sgl", b_idx)]
                            k_full = torch.cat([k, k_bg], dim=2)
                            v_full = torch.cat([v, v_bg], dim=2)
                            hs = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)

                        hs = hs.transpose(1, 2).reshape(bsz, -1, attn.heads * hd).to(q.dtype)
                        return hs
                return _SglProc()

            blk.attn.set_processor(_make_sgl(idx, orig))


class PerTokenTaylorState:
    """Per-token divided-difference Taylor velocity forecaster on the exact [1, N, C] latent grid (1.5 MB!)."""

    def __init__(self, N: int, C: int, device, order: int = 1):
        self.order = order
        self.d0 = torch.zeros((1, N, C), device=device, dtype=torch.float32)
        self.d1 = torch.zeros((1, N, C), device=device, dtype=torch.float32)
        self.d2 = torch.zeros((1, N, C), device=device, dtype=torch.float32)
        self.s0 = torch.zeros(N, device=device, dtype=torch.float32)
        self.s1 = torch.zeros(N, device=device, dtype=torch.float32)
        self.cnt = torch.zeros(N, device=device, dtype=torch.int32)

    def update(self, idx: torch.Tensor, v_new: torch.Tensor, sigma: float):
        """Update Taylor derivatives for subset `idx` (or all tokens if idx is None)."""
        v_f = v_new.float()
        if idx is None:
            c = self.cnt
            if self.order >= 2 and (c >= 2).all():
                dt1 = sigma - self.s0[0].item()
                dt2 = sigma - self.s1[0].item()
                new_d1 = (v_f - self.d0) / (dt1 + 1e-8)
                self.d2 = (new_d1 - self.d1) / (dt2 + 1e-8)
                self.d1 = new_d1
            elif self.order >= 1 and (c >= 1).all():
                dt1 = sigma - self.s0[0].item()
                self.d1 = (v_f - self.d0) / (dt1 + 1e-8)
            self.d0 = v_f
            self.s1.copy_(self.s0)
            self.s0.fill_(sigma)
            self.cnt += 1
        else:
            dt1 = (sigma - self.s0[idx]).view(1, -1, 1)
            dt2 = (sigma - self.s1[idx]).view(1, -1, 1)
            prev_d0 = self.d0[:, idx, :]
            prev_d1 = self.d1[:, idx, :]
            c = self.cnt[idx]
            new_d1 = torch.where((c >= 1).view(1, -1, 1), (v_f - prev_d0) / (dt1 + 1e-8), prev_d1)
            if self.order >= 2:
                new_d2 = torch.where((c >= 2).view(1, -1, 1), (new_d1 - prev_d1) / (dt2 + 1e-8), self.d2[:, idx, :])
                self.d2[:, idx, :] = new_d2
            if self.order >= 1:
                self.d1[:, idx, :] = new_d1
            self.d0[:, idx, :] = v_f
            self.s1[idx] = self.s0[idx]
            self.s0[idx] = sigma
            self.cnt[idx] += 1

    def forecast(self, sigma: float, idx: torch.Tensor = None) -> torch.Tensor:
        if idx is None:
            ds = (sigma - self.s0).view(1, -1, 1)
            out = self.d0.clone()
            if self.order >= 1:
                m1 = (self.cnt >= 2).view(1, -1, 1)
                out = out + torch.where(m1, ds * self.d1, torch.zeros_like(out))
            if self.order >= 2:
                m2 = (self.cnt >= 3).view(1, -1, 1)
                out = out + torch.where(m2, 0.5 * (ds ** 2) * self.d2, torch.zeros_like(out))
            return out
        ds = (sigma - self.s0[idx]).view(1, -1, 1)
        out = self.d0[:, idx, :].clone()
        if self.order >= 1:
            m1 = (self.cnt[idx] >= 2).view(1, -1, 1)
            out = out + torch.where(m1, ds * self.d1[:, idx, :], torch.zeros_like(out))
        if self.order >= 2:
            m2 = (self.cnt[idx] >= 3).view(1, -1, 1)
            out = out + torch.where(m2, 0.5 * (ds ** 2) * self.d2[:, idx, :], torch.zeros_like(out))
        return out


def make_flux_img_ids(H_p: int, W_p: int, device, dtype):
    ids = torch.zeros(H_p, W_p, 3, device=device, dtype=dtype)
    ids[..., 1] = torch.arange(H_p, device=device, dtype=dtype)[:, None]
    ids[..., 2] = torch.arange(W_p, device=device, dtype=dtype)[None, :]
    return ids.reshape(H_p * W_p, 3)


def compute_ras_metric(v_cur: torch.Tensor, v_prev: torch.Tensor, H_p: int, W_p: int) -> torch.Tensor:
    """RAS-style patch activity metric: per-token std of velocity residual (std + l2 change)."""
    dv = (v_cur - v_prev).float()[0]  # [N, C]
    std_score = dv.std(dim=-1) + v_cur.float()[0].std(dim=-1)
    return std_score


@torch.no_grad()
def run_semseer_flux(
    pipe: FluxPipeline,
    eng: SemSeerKVEngine,
    pe: torch.Tensor,
    ppe: torch.Tensor,
    v_idx: torch.Tensor,
    seed: int,
    res: int,
    num_steps: int,
    dense_steps: set,
    sparse_steps: set,
    active_ratio: float = 0.30,
    selector: str = "semantic",   # 'semantic' | 'ras_std' | 'none'
    taylor_order: int = 1,
    guidance_scale: float = 3.5,
) -> Image.Image:
    device = torch.device("cuda")
    dtype = pipe.transformer.dtype
    H_lat, W_lat = res // 8, res // 8
    H_p, W_p = H_lat // 2, W_lat // 2
    N = H_p * W_p
    C_packed = 64  # 16 * 2 * 2

    # Exact FluxPipeline schedule with mu shift
    image_seq_len = N
    mu = (1.15 - 0.5) / (4096 - 256) * (image_seq_len - 256) + 0.5
    sigmas_lin = np.linspace(1.0, 1.0 / num_steps, num_steps)
    pipe.scheduler.set_timesteps(sigmas=sigmas_lin, device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas.to(device=device, dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, N, C_packed), generator=gen, device=device, dtype=dtype)
    img_ids = make_flux_img_ids(H_p, W_p, device, dtype)
    txt_ids = torch.zeros((pe.shape[1], 3), device=device, dtype=dtype)
    guidance = torch.tensor([guidance_scale], device=device, dtype=dtype) if pipe.transformer.config.guidance_embeds else None

    pe_g = pe.to(device)
    ppe_g = ppe.to(device)
    eng.reset(valid_txt_idx=v_idx, L_txt=pe.shape[1])

    taylor = PerTokenTaylorState(N, C_packed, device=device, order=taylor_order)
    use_sparse = (len(sparse_steps) > 0 and selector != "none")
    active_idx = None
    bg_idx = None
    prev_dense_v = None
    # Select mask on the last warmup dense step before the first sparse step (and optionally refresh on midpoint dense anchor!)
    first_sparse = min(sparse_steps) if use_sparse else -1
    saliency_step = max([s for s in dense_steps if s < first_sparse], default=-1) if use_sparse else -1
    saliency_steps = {saliency_step} if saliency_step >= 0 else set()
    if use_sparse and num_steps >= 10:
        mid_dense = [s for s in sorted(dense_steps) if s > first_sparse and s < num_steps - 1]
        if mid_dense:
            saliency_steps.add(mid_dense[len(mid_dense) // 2])

    for i in range(num_steps):
        t_val = timesteps[i].expand(1).to(dtype) / 1000.0
        sig = float(sigmas[i].item())
        dt = float((sigmas[i + 1] - sigmas[i]).item())

        if i in dense_steps:
            eng.mode = "dense"
            eng.cache_kv = use_sparse
            eng.collect_saliency = (use_sparse and selector == "semantic" and i in saliency_steps)
            if eng.collect_saliency:
                eng._sal_accum = None
                eng._sal_count = 0
                eng.last_saliency = None
            v = pipe.transformer(
                hidden_states=latents,
                timestep=t_val,
                guidance=guidance,
                pooled_projections=ppe_g,
                encoder_hidden_states=pe_g,
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]
            eng.collect_saliency = False
            eng.cache_kv = False
            taylor.update(None, v, sig)

            if use_sparse and i in saliency_steps:
                k_act = int(round(N * active_ratio))
                if selector == "semantic":
                    if eng.last_saliency is None:
                        raise RuntimeError("SemSeer failed to collect Joint-MMDiT saliency!")
                    score = eng.last_saliency
                elif selector == "ras_std":
                    score = compute_ras_metric(v, prev_dense_v if prev_dense_v is not None else v, H_p, W_p)
                else:
                    raise ValueError(selector)
                active_idx = torch.sort(torch.topk(score, k=k_act).indices)[0]
                mask = torch.ones(N, dtype=torch.bool, device=device)
                mask[active_idx] = False
                bg_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                eng.set_bg_indices(bg_idx)
            elif use_sparse and active_idx is not None:
                eng.refresh_bg_kv_from_full()

            prev_dense_v = v.detach()
            v_step = v.float()

        elif i in sparse_steps:
            eng.mode = "sparse"
            lat_act = latents[:, active_idx, :]
            ids_act = img_ids[active_idx]
            v_act = pipe.transformer(
                hidden_states=lat_act,
                timestep=t_val,
                guidance=guidance,
                pooled_projections=ppe_g,
                encoder_hidden_states=pe_g,
                txt_ids=txt_ids,
                img_ids=ids_act,
                return_dict=False,
            )[0]
            taylor.update(active_idx, v_act, sig)
            v_step = taylor.forecast(sig)
            v_step[:, active_idx, :] = v_act.float()

        else:
            # 0 ms Taylor forecast for all tokens from their individual per-token states!
            v_step = taylor.forecast(sig)

        latents = (latents.float() + dt * v_step).to(dtype)

    eng.mode = "off"
    eng._full_kv.clear()
    eng._bg_kv.clear()

    # Unpack [1, H_p*W_p, 64] -> [1, 16, H_lat, W_lat] using official FluxPipeline._unpack_latents
    lat_2d = pipe._unpack_latents(latents, res, res, pipe.vae_scale_factor)
    lat_2d = (lat_2d / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(lat_2d, return_dict=False)[0]
    return pipe.image_processor.postprocess(img, output_type="pil")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Freepik/flux.1-lite-8B")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--out-root", default="/content/probe_semseer_flux_N20")
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[
            "dense_28s", "dense_12s", "dense_8s", "dense_6s",
            "teacache_12s_8d", "semseer_kv_12s_o0", "ras_var_kv_12s_o0", "semseer_kv_14s_o0",
            "teacache_10s_6d", "semseer_kv_10s_o0", "ras_var_kv_10s_o0",
        ],
    )
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = load_disjoint_geneval_val(args.n_prompts)
    dtype = torch.bfloat16
    print(f"SemSeer-KV Zero-JiT Feasibility Probe [{args.model}] Pure BF16 {args.res}px [N={len(prompts)}]", flush=True)

    tok1 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    tok2 = T5TokenizerFast.from_pretrained(args.model, subfolder="tokenizer_2")
    cache_path = out_root / f"embeds_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        te1 = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
        te2 = T5EncoderModel.from_pretrained(args.model, subfolder="text_encoder_2", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
        tmp = FluxPipeline(vae=None, text_encoder=te1, text_encoder_2=te2, tokenizer=tok1, tokenizer_2=tok2, transformer=None, scheduler=None)
        cached = {}
        with torch.no_grad():
            for item in prompts:
                pe, ppe, _ = tmp.encode_prompt(
                    prompt=item["prompt"], prompt_2=item["prompt"], device="cuda",
                    num_images_per_prompt=1, max_sequence_length=256,
                )
                v_idx = find_t5_content_token_indices(item["prompt"], tok2, 256)
                cached[item["id"]] = (pe.cpu().to(dtype), ppe.cpu().to(dtype), v_idx)
        del tmp, te1, te2
        gc.collect(); torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    tf = FluxTransformer2DModel.from_pretrained(args.model, subfolder="transformer", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", dtype=dtype, low_cpu_mem_usage=True).to("cuda")
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = FluxPipeline(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=tok1, tokenizer_2=tok2, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)

    eng = SemSeerKVEngine(tf)
    eng.install()
    print(f"SemSeerKVEngine installed on {eng.n_dbl} double + {eng.n_sgl} single blocks (saliency: {sorted(eng.saliency_blocks)})", flush=True)

    # Config registry: (num_steps, dense_steps, sparse_steps, active_ratio, selector, taylor_order)
    CFG = {
        "dense_28s":         (28, set(range(28)), set(), 0.0, "none", 0),
        "dense_12s":         (12, set(range(12)), set(), 0.0, "none", 0),
        "dense_8s":          ( 8, set(range( 8)), set(), 0.0, "none", 0),
        "dense_6s":          ( 6, set(range( 6)), set(), 0.0, "none", 0),
        # Matched to dense_8s (~7.8-8.0 dense-step equivs, max BG gap <= 2, 0th-order BG reuse + final dense polish!)
        "teacache_12s_8d":   (12, {0, 1, 2, 4, 6, 8, 10, 11}, set(),                  0.00, "none",     0),
        "semseer_kv_12s_o0": (12, {0, 1, 3, 6, 9, 11},        {2, 4, 5, 7, 8, 10},    0.30, "semantic", 0),
        "ras_var_kv_12s_o0": (12, {0, 1, 3, 6, 9, 11},        {2, 4, 5, 7, 8, 10},    0.30, "ras_std",  0),
        "semseer_kv_14s_o0": (14, {0, 1, 4, 7, 10, 13},       {2, 3, 5, 6, 8, 9, 11, 12}, 0.25, "semantic", 0),
        # Matched to dense_6s (~6.0-6.25 dense-step equivs, max BG gap <= 2, 0th-order BG reuse + final dense polish!)
        "teacache_10s_6d":   (10, {0, 1, 3, 5, 7, 9},         set(),                  0.00, "none",     0),
        "semseer_kv_10s_o0": (10, {0, 1, 4, 7, 9},            {2, 3, 5, 6, 8},        0.25, "semantic", 0),
        "ras_var_kv_10s_o0": (10, {0, 1, 4, 7, 9},            {2, 3, 5, 6, 8},        0.25, "ras_std",  0),
    }

    # Warmup
    w_pe, w_ppe, w_v = cached[prompts[0]["id"]]
    _ = run_semseer_flux(pipe, eng, w_pe, w_ppe, w_v, 42, args.res, 6, set(range(6)), set(), 0.0, "none", 1)

    for cname in args.configs:
        n_s, d_set, s_set, a_rat, sel, t_ord = CFG[cname]
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        print(f"\n>>> [{cname}] steps={n_s} dense={len(d_set)} sparse={len(s_set)} ({int(a_rat*100)}%) sel={sel} O={t_ord}", flush=True)

        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, ppe, v_idx = cached[pid]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = run_semseer_flux(
                pipe, eng, pe, ppe, v_idx, item["seed"], args.res,
                n_s, d_set, s_set, a_rat, sel, t_ord,
            )
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 5 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={np.mean(list(times.values())):.3f}s/img", flush=True)

    del pipe, eng, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    import types
    if "pipeline_flux2_klein_JiT" not in sys.modules:
        _stub = types.ModuleType("pipeline_flux2_klein_JiT")
        _stub.Flux2KleinPipeline_JiT = object
        sys.modules["pipeline_flux2_klein_JiT"] = _stub
    import score_maintrack_fast as smf
    smf.get_stratified_geneval = lambda n: prompts
    evaluate_dir_batched = smf.evaluate_dir_batched
    pairs = [
        ("dense_8s", "teacache_12s_8d"),
        ("dense_8s", "semseer_kv_12s_o0"),
        ("dense_8s", "semseer_kv_14s_o0"),
        ("teacache_12s_8d", "semseer_kv_12s_o0"),
        ("teacache_12s_8d", "semseer_kv_14s_o0"),
        ("ras_var_kv_12s_o0", "semseer_kv_12s_o0"),
        ("dense_6s", "teacache_10s_6d"),
        ("dense_6s", "semseer_kv_10s_o0"),
        ("teacache_10s_6d", "semseer_kv_10s_o0"),
        ("ras_var_kv_10s_o0", "semseer_kv_10s_o0"),
    ]
    evaluate_dir_batched(
        out_root=out_root,
        n_prompts=len(prompts),
        configs=args.configs,
        dense_name="dense_28s",
        pairs=pairs,
        out_json=out_root / f"results_probe_semseer_v2_N{len(prompts)}.json",
        title=f"SemSeer-KV v2 Zero-JiT [{args.model.split('/')[-1]} BF16 1024px N={len(prompts)}]",
        batch_size=8,
    )


if __name__ == "__main__":
    main()
