#!/usr/bin/env python3
"""
Paper Table 1 (Architecture 1: Freepik/flux.1-lite-8B, T5-XXL + CLIP, 1024x1024)
Unifies BOTH Official CVPR 2026 Highlight RALU AND Official CVPR 2026 JiT under the
EXACT SAME 1-line Zero-Regex Joint-MMDiT equation (identical precision & deterministic seeds):

    S(x) = max_j [ (1 - H(p_j) / log M)^gamma * max_h A_joint[h, x, j] ]

Configs evaluated head-to-head in identical 8-bit FluxTransformer2DModel + FP16 VAE:
  1. ralu_official    — Official CVPR 2026 Highlight RALU (Stage-1 VAE decode + cv2.Canny)
  2. ours_joint_ralu  — Ours: 1-line Zero-Regex Joint-MMDiT (NO VAE decode, NO quote regex!)
  3. jit_official     — Official CVPR 2026 JiT (variance map, deterministic Stage-2 anchor grid)
  4. ours_joint_jit   — Ours: 1-line Zero-Regex Joint-MMDiT (identical Stage-2 anchor grid!)
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from operator import itemgetter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/content/RALU")
sys.path.insert(0, "/content/Just-in-Time/flux")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKL,
    BitsAndBytesConfig,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from diffusers.models.embeddings import apply_rotary_emb
from pipeline_flux_JiT import FluxPipeline_JiT
from pipeline_flux_RALU import FluxPipeline_RALU
from semantic_ralu_flux import (
    compute_joint_mmdit_saliency,
    compute_latent_spatial_gradient,
    select_stage2_patches,
)
from transformers import BitsAndBytesConfig as TfBnBConfig
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast


def find_t5_content_token_indices(prompt: str, tokenizer, max_sequence_length: int = 256) -> torch.Tensor:
    """
    Returns LongTensor of valid non-special T5 prompt token positions (excluding EOS/PAD where offset s==e).
    ZERO regex, ZERO quote parsing, ZERO dictionaries!
    """
    enc = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = enc["offset_mapping"][0].tolist()
    attn_mask = enc["attention_mask"][0].tolist()
    valid = [i for i, ((s, e), am) in enumerate(zip(offsets, attn_mask)) if am == 1 and s < e]
    if not valid:
        valid = [i for i, am in enumerate(attn_mask) if am == 1][:32]
    return torch.tensor(valid, dtype=torch.long)


class Flux1JointCrossAttnCollector:
    """
    Collects TRUE Joint MMDiT Image->Text attention with RoPE + head-max on FLUX.1 double-stream blocks.
    Exact same mathematical formulation as FLUX.2:
        A_joint[x, j] = max_h softmax(Q_img [K_txt; K_img]^T / sqrt(d))[h, x, j]
    Only active on the single transition step right before Stage 1->2 (RALU) or Stage 2->1 (JiT)!
    """

    def __init__(self, transformer, block_indices=None):
        self.transformer = transformer
        n_dbl = len(transformer.transformer_blocks)
        if block_indices is None:
            # Late double-stream blocks (matching FLUX.2's [2, 3, 4] / 5 where semantic grounding peaks)
            lo = max(1, n_dbl // 2)
            block_indices = tuple(range(lo, n_dbl))
        self.block_indices = set(block_indices)
        self.active = False
        self.valid_txt_idx = None
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0
        self._orig_procs = {}
        print(f"Flux1JointCrossAttnCollector hooked double-stream blocks: {sorted(self.block_indices)} / {n_dbl}", flush=True)

    def reset(self, valid_txt_idx: torch.Tensor):
        self.valid_txt_idx = valid_txt_idx
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0

    def install(self):
        collector = self
        for idx, blk in enumerate(self.transformer.transformer_blocks):
            if idx not in self.block_indices:
                continue
            orig_proc = blk.attn.processor
            self._orig_procs[idx] = orig_proc

            class _WrappedFlux1JointAttn:
                def __init__(self, base_proc):
                    self.base_proc = base_proc

                def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                    # Guard M <= 2048 so we ONLY compute joint attention on sparse Stage-1/Stage-2 grids (<0.5% overhead, low VRAM)
                    if (
                        collector.active
                        and encoder_hidden_states is not None
                        and collector.valid_txt_idx is not None
                        and hidden_states.shape[1] <= 2048
                    ):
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
                            if image_rotary_emb is not None:
                                L_txt = k_txt.shape[2]
                                cos, sin = image_rotary_emb
                                q_img = apply_rotary_emb(q_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                k_img = apply_rotary_emb(k_img, (cos[L_txt:], sin[L_txt:]), sequence_dim=2)
                                k_txt = apply_rotary_emb(k_txt, (cos[:L_txt], sin[:L_txt]), sequence_dim=2)
                            k_all = torch.cat([k_txt, k_img], dim=2)
                            logits = torch.matmul(q_img.float(), k_all.float().transpose(-2, -1)) / math.sqrt(hd)
                            t_idx = collector.valid_txt_idx.to(logits.device)
                            probs = torch.softmax(logits, dim=-1)[0, :, :, t_idx].amax(dim=0)  # [M, L_prompt]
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

            blk.attn.set_processor(_WrappedFlux1JointAttn(orig_proc))

    def uninstall(self):
        for idx, p in self._orig_procs.items():
            self.transformer.transformer_blocks[idx].attn.set_processor(p)
        self._orig_procs.clear()


class Flux1JointRALUPipe(FluxPipeline_RALU):
    @torch.no_grad()
    def run_isoflop_joint(
        self,
        collector: Flux1JointCrossAttnCollector,
        mode: str,
        prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        valid_txt_idx: torch.Tensor,
        height: int = 1024,
        width: int = 1024,
        guidance_scale: float = 3.5,
        seed: int = 1000,
        semantic_weight: float = 0.65,
        entropy_gamma: float = 2.0,
    ):
        device = self._execution_device
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
        text_ids = text_ids.to(device)
        collector.reset(valid_txt_idx=valid_txt_idx)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        num_channels_latents = self.transformer.config.in_channels // 4
        gen = torch.Generator("cpu").manual_seed(seed)
        latents, latent_image_ids = self.prepare_latents(
            1, num_channels_latents, height, width, prompt_embeds.dtype, device, gen, None
        )

        N, shift, e, Z, up_ratio, s, alphas, betas, k = itemgetter(
            "N", "shift", "e", "Z", "up_ratio", "s", "alphas", "betas", "k"
        )(self.params)
        f0 = 2
        latents_dtype = latents.dtype
        guidance = (
            torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            if self.transformer.config.guidance_embeds
            else None
        )

        indices_1x = None
        noise_preds, noise_pred_timestep = [], []

        for idx in range(len(N)):
            S = 1.0 - s[idx]
            E = 1.0 - e[idx]
            s_prime = float(S / (shift[idx] - (shift[idx] - 1.0) * S))
            e_prime = float(E / (shift[idx] - (shift[idx] - 1.0) * E))
            sigmas = np.linspace(s_prime, e_prime, N[idx] + 1)
            timesteps = shift[idx] * sigmas / (1.0 + (shift[idx] - 1.0) * sigmas)
            timesteps = torch.from_numpy(timesteps * 1000.0).to(device=device, dtype=torch.float32)

            if idx == 0:
                latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
                latents = F.interpolate(latents, size=(latents.shape[-2] // f0, latents.shape[-1] // f0), mode="nearest")
                latents = self._pack_latents(latents, 1, num_channels_latents, height // (8 * f0), width // (8 * f0))
                latent_image_ids = self._prepare_latent_image_ids(
                    1, height // (16 * f0), width // (16 * f0), device, dtype=latent_image_ids.dtype
                )
            elif idx == 1:
                latents_x0 = (
                    latents.float() - noise_preds[-1].float() * noise_pred_timestep[-1].float() * 1e-3
                ).to(latents_dtype)
                latents_x0 = self._unpack_latents(latents_x0, height // f0, width // f0, self.vae_scale_factor)

                top_indices, _ = select_stage2_patches(
                    mode=mode,
                    latents_x0_unpacked=latents_x0,
                    up_ratio=up_ratio,
                    vae=self.vae if mode == "ralu_canny" else None,
                    mean_cross_attn=collector.last_attn,
                    token_boost=None,  # 100% ZERO-REGEX!
                    semantic_weight=semantic_weight,
                    entropy_gamma=entropy_gamma,
                )

                indices_all = torch.arange(latents.size(1), device=device)
                mask = torch.ones(latents.size(1), dtype=torch.bool, device=device)
                mask[top_indices] = False
                indices_1x = indices_all[mask]
                indices_2x, _ = torch.sort(top_indices)

                latents_1x, latents_2x = latents[:, indices_1x, :], latents[:, indices_2x, :]
                latent_image_ids_1x, latent_image_ids_2x = latent_image_ids[indices_1x, :], latent_image_ids[indices_2x, :]
                latents_2x = F.interpolate(
                    latents_2x.transpose(1, 2), size=latents_2x.size(1) * f0 * f0, mode="nearest"
                ).transpose(1, 2)
                latent_image_ids_2x = self._upsample_latent_ids(latent_image_ids_2x, 0.5)
                latents = torch.cat([latents_1x, latents_2x], dim=1)
                latent_image_ids = torch.cat([latent_image_ids_1x, latent_image_ids_2x], dim=0)
            else:
                latents_1x, latents_2x = latents[:, : len(indices_1x), :], latents[:, len(indices_1x) :, :]
                latent_image_ids_1x, latent_image_ids_2x = (
                    latent_image_ids[: len(indices_1x), :],
                    latent_image_ids[len(indices_1x) :, :],
                )
                latents_1x = F.interpolate(
                    latents_1x.transpose(1, 2), size=latents_1x.size(1) * (f0 ** 2), mode="nearest"
                ).transpose(1, 2)
                latent_image_ids_1x = self._upsample_latent_ids(latent_image_ids_1x, 0.5)
                latents = torch.cat([latents_1x, latents_2x], dim=1)
                latent_image_ids = torch.cat([latent_image_ids_1x, latent_image_ids_2x], dim=0) * f0

            if idx > 0:
                alpha, beta = alphas[idx - 1], betas[idx - 1]
                latents = beta * latents + alpha * self.n_primes[idx - 1].to(device, latents_dtype)
                if idx == 2:
                    latents, latent_image_ids = self._sort_latents_and_ids(latents, latent_image_ids)

            noise_preds, noise_pred_timestep = [], []
            for step_i in range(N[idx]):
                # Collect ONLY on the single final step of Stage 1!
                collector.active = (idx == 0 and step_i == N[idx] - 1 and mode == "semantic_joint_max")
                t = timesteps[step_i]
                timestep = t.expand(latents.shape[0]).to(latents_dtype)
                noise_pred = self.transformer(
                    hidden_states=latents,
                    timestep=timestep / 1000.0,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]
                noise_preds.append(noise_pred)
                noise_pred_timestep.append(t)
                dt = (timesteps[step_i + 1] - timesteps[step_i]) / 1000.0
                latents = (latents.float() + dt * noise_pred.float()).to(latents_dtype)
            collector.active = False

        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        image = self.vae.decode(latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type="pil")[0]
        torch.cuda.synchronize()
        return image, time.perf_counter() - t0


class Flux1JointJiTPipe(FluxPipeline_JiT):
    def setup_joint_jit(self, collector: Flux1JointCrossAttnCollector, semantic_weight: float = 0.65, entropy_gamma: float = 2.0):
        self._collector = collector
        self.use_semantic_jit = False
        self.semantic_weight = semantic_weight
        self.entropy_gamma = entropy_gamma

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        var_imp = super()._compute_importance_map(y_full, velocity_full, active_indices, H_packed, W_packed)
        if not self.use_semantic_jit:
            return var_imp
        attn = self._collector.last_attn
        if attn is None or attn.shape[0] != len(active_indices):
            if len(active_indices) <= 2048:
                raise AssertionError(f"FLUX.1 Joint JiT hook missed Stage 2->1! active={len(active_indices)}")
            return var_imp
        s_active = compute_joint_mmdit_saliency(attn, gamma=self.entropy_gamma).to(
            device=y_full.device, dtype=y_full.dtype
        )
        N_packed = H_packed * W_packed
        s_full = self._irregular_interpolation(
            s_active.view(1, -1, 1), active_indices, N_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
        ).view(H_packed, W_packed).float()
        v_f = var_imp.float()
        v_norm = (v_f - v_f.min()) / (v_f.max() - v_f.min() + 1e-8)
        s_norm = (s_full - s_full.min()) / (s_full.max() - s_full.min() + 1e-8)
        self._collector._step_accum = None
        self._collector._step_count = 0
        self._collector.last_attn = None
        self._collector.active = False  # Only needed for Stage 2->1 adaptive densification!
        lam = self.semantic_weight
        return lam * s_norm + (1.0 - lam) * v_norm


def evaluate_flux1(out_root: Path, prompts: list, configs: list):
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
        by_cat = {}
        for cat in ["portrait", "typography", "object", "scene"]:
            cr = [r for r in rows if r["cat"] == cat]
            if cr:
                by_cat[cat] = {
                    "n": len(cr),
                    "pick": round(float(np.mean([r["pick"] for r in cr])), 4),
                    "clip": round(float(np.mean([r["clip"] for r in cr])), 4),
                }
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "ocr_cer": round(float(np.mean(cers)), 4) if cers else None,
            "ocr_exact_acc": round(float(np.mean([1.0 if c == 0.0 else 0.0 for c in cers])), 4) if cers else None,
            "by_cat": by_cat,
            "per_image": rows,
        }

    print("\n" + "=" * 102)
    print(f"{'FLUX.1 Unified Joint-MMDiT':30s} | {'N':>3s} | {'Time':>6s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {'OCR CER↓':>8s} | {'OCR Acc↑':>8s}")
    print("-" * 102)
    for k, v in summary.items():
        oc = f"{v['ocr_cer']:8.4f}" if v["ocr_cer"] is not None else "     n/a"
        oa = f"{v['ocr_exact_acc']*100:7.1f}%" if v["ocr_exact_acc"] is not None else "     n/a"
        print(f"{k:30s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['pick']:7.4f} | {v['clip']:7.4f} | {oc} | {oa}")
    print("=" * 102)

    for base, ours in [("ralu_official", "ours_joint_ralu"), ("jit_official", "ours_joint_jit")]:
        if base in summary and ours in summary:
            bmap = {r["id"]: r for r in summary[base]["per_image"]}
            omap = {r["id"]: r for r in summary[ours]["per_image"]}
            print(f"\n--- 2-sided Paired Wilcoxon: {ours} vs {base} ---")
            for m in ["pick", "clip", "ocr_cer"]:
                b = [bmap[k][m] for k in bmap if k in omap and bmap[k][m] is not None]
                o = [omap[k][m] for k in bmap if k in omap and bmap[k][m] is not None]
                nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
                p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
                print(f"  {m:8s} (N={len(b):3d}): {np.mean(b):.4f} -> {np.mean(o):.4f} (Δ={np.mean(o)-np.mean(b):+.4f}, p={p2:.4f})")
            wins = [k for k in bmap if bmap[k]["cat"] == "typography" and bmap[k]["ocr_cer"] > 0 and omap[k]["ocr_cer"] == 0]
            losses = [k for k in bmap if bmap[k]["cat"] == "typography" and bmap[k]["ocr_cer"] == 0 and omap[k]["ocr_cer"] > 0]
            print(f"  Typography H2H: {ours} wins={len(wins)} {wins} | {base} wins={len(losses)} {losses}")
    return {"summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Freepik/flux.1-lite-8B")
    ap.add_argument("--prompts", default="/content/prompts_100.json")
    ap.add_argument("--out-root", default="/content/paper_flux1_unified_joint")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--only-typography", action="store_true")
    ap.add_argument("--configs", nargs="+", default=["ralu_official", "ours_joint_ralu", "jit_official", "ours_joint_jit"])
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    all_prompts = json.loads(Path(args.prompts).read_text())
    prompts = [p for p in all_prompts if p["category"] == "typography"] if args.only_typography else all_prompts

    cache_tag = "typo30" if args.only_typography else f"N{len(prompts)}"
    cache_path = out_root / f"flux1_embeds_{cache_tag}.pt"
    tok1 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    tok2 = T5TokenizerFast.from_pretrained(args.model, subfolder="tokenizer_2")
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        print(f"Phase A: Pre-encoding {len(prompts)} prompts with CLIP + 8-bit T5-XXL...", flush=True)
        te1 = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", dtype=torch.float16, low_cpu_mem_usage=True).to("cuda")
        te2 = T5EncoderModel.from_pretrained(
            args.model, subfolder="text_encoder_2", quantization_config=TfBnBConfig(load_in_8bit=True),
            dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
        )
        tmp = FluxPipeline(vae=None, text_encoder=te1, text_encoder_2=te2, tokenizer=tok1, tokenizer_2=tok2, transformer=None, scheduler=None)
        cached = {}
        with torch.no_grad():
            for idx, item in enumerate(prompts):
                pe, ppe, tids = tmp.encode_prompt(
                    prompt=item["prompt"], prompt_2=item["prompt"], device="cuda",
                    num_images_per_prompt=1, max_sequence_length=256
                )
                v_idx = find_t5_content_token_indices(item["prompt"], tok2, 256)
                cached[item["id"]] = (pe.cpu().to(torch.float16), ppe.cpu().to(torch.float16), tids.cpu().to(torch.float16), v_idx)
                if (idx + 1) % 25 == 0 or idx == len(prompts) - 1:
                    print(f"  Encoded {idx+1}/{len(prompts)}", flush=True)
        del tmp, te1, te2
        gc.collect()
        torch.cuda.empty_cache()
        torch.save(cached, cache_path)

    # Phase B: Load 8-bit FluxTransformer2DModel + FP16 VAE ONCE, share across RALU and JiT!
    tf = FluxTransformer2DModel.from_pretrained(
        args.model, subfolder="transformer",
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    collector = Flux1JointCrossAttnCollector(tf)
    collector.install()

    # Build BOTH pipelines sharing the exact same transformer & VAE!
    pipe_ralu = Flux1JointRALUPipe(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=tok1, tokenizer_2=tok2, transformer=tf, scheduler=sched)
    pipe_ralu.set_progress_bar_config(disable=True)
    pipe_ralu.vae.enable_tiling()
    pipe_ralu.set_params(use_RALU_default=True, level=7)
    pipe_ralu.generate_noise("cuda", args.res, args.res)

    pipe_jit = Flux1JointJiTPipe(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=tok1, tokenizer_2=tok2, transformer=tf, scheduler=sched)
    pipe_jit.set_progress_bar_config(disable=True)
    pipe_jit.vae.enable_tiling()
    pipe_jit.setup_joint_jit(collector, semantic_weight=0.65, entropy_gamma=2.0)
    pipe_jit.set_params(preset="default_7x")

    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}
        print(f"\n>>> [{cname}] FLUX.1-lite-8B N={len(prompts)} (res={args.res})", flush=True)

        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, ppe, tids, v_idx = cached[pid]
            if cname in ("ralu_official", "ours_joint_ralu"):
                mode = "ralu_canny" if cname == "ralu_official" else "semantic_joint_max"
                im, dt = pipe_ralu.run_isoflop_joint(
                    collector=collector, mode=mode,
                    prompt_embeds=pe, pooled_prompt_embeds=ppe, text_ids=tids, valid_txt_idx=v_idx,
                    height=args.res, width=args.res, guidance_scale=3.5, seed=item["seed"],
                )
            else:
                is_sem = (cname == "ours_joint_jit")
                pipe_jit.use_semantic_jit = is_sem
                np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
                collector.reset(valid_txt_idx=v_idx)
                # Note: FLUX.1 JiT is guidance-distilled (no CFG uncond pass), so active during Stage 2!
                collector.active = is_sem
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe_jit(
                    prompt_embeds=pe.to("cuda"),
                    pooled_prompt_embeds=ppe.to("cuda"),
                    height=args.res, width=args.res,
                    num_inference_steps=pipe_jit.params["total_steps"],
                    guidance_scale=3.5,
                    generator=torch.Generator("cuda").manual_seed(item["seed"]),
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                collector.active = False

            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 10 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={sum(times.values())/len(times):.2f}s/img", flush=True)
        t_path.write_text(json.dumps(times, indent=2))

    del pipe_ralu, pipe_jit, tf, vae, cached
    gc.collect()
    torch.cuda.empty_cache()

    res = evaluate_flux1(out_root, prompts, args.configs)
    out_json = out_root / f"results_flux1_unified_{cache_tag}.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
