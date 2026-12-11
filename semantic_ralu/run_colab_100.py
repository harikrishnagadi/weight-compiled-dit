#!/usr/bin/env python3
"""
Headless 100-Sample Iso-FLOP Benchmark Runner for Colab A100 / L4:
  Official CVPR 2026 Highlight RALU vs. Semantic-RALU (Ours) on FLUX.1-dev.

Matches official ignoww/RALU (`pipeline_flux_RALU.py`) timestep shifting, correlated noise
injection, and Euler update 100% bit-for-bit, switching ONLY the Stage-1->2 patch selector!
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from operator import itemgetter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.abspath("RALU"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import FluxPipeline
from pipeline_flux_RALU import FluxPipeline_RALU
from semantic_ralu_flux import (
    FluxCrossAttnCollector,
    find_quoted_token_mask,
    select_stage2_patches,
)


class FluxPipeline_SemanticRALU(FluxPipeline_RALU):
    """Exact bit-for-bit match to FluxPipeline_RALU with switchable Stage-2 selector."""

    def configure_semantic(
        self,
        mode="semantic_guided",
        semantic_weight=0.65,
        entropy_gamma=2.0,
        block_indices=None,
    ):
        self.sem_mode = mode
        self.sem_weight = semantic_weight
        self.sem_gamma = entropy_gamma
        if block_indices is None:
            n_dbl = len(self.transformer.transformer_blocks)
            # Mid-to-late double-stream blocks where cross-modal alignment peaks
            lo = max(1, n_dbl // 4)
            hi = min(n_dbl, max(lo + 1, (3 * n_dbl) // 4 + 1))
            block_indices = tuple(range(lo, hi))
        print(f"Semantic-RALU hooked double-stream blocks: {block_indices} / {len(self.transformer.transformer_blocks)}", flush=True)
        if not hasattr(self, "_attn_collector"):
            self._attn_collector = FluxCrossAttnCollector(self.transformer, block_indices=block_indices)
            self._attn_collector.install()

    @torch.no_grad()
    def run_isoflop(
        self,
        prompt: str,
        height: int = 1024,
        width: int = 1024,
        guidance_scale: float = 3.5,
        seed: int = 1000,
        max_sequence_length: int = 256,
        cached_embeds=None,
    ):
        device = self._execution_device
        if cached_embeds is not None:
            prompt_embeds, pooled_prompt_embeds, text_ids, boost_mask, n_valid = cached_embeds
            prompt_embeds = prompt_embeds.to(device)
            pooled_prompt_embeds = pooled_prompt_embeds.to(device)
            text_ids = text_ids.to(device)
        else:
            boost_mask, n_valid = find_quoted_token_mask(
                prompt, self.tokenizer_2, max_sequence_length=max_sequence_length
            )
            prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
                prompt=prompt,
                prompt_2=prompt,
                device=device,
                num_images_per_prompt=1,
                max_sequence_length=max_sequence_length,
            )
        self._attn_collector.reset(n_valid_txt=n_valid)
        self._last_saliency = None
        self._last_top_indices = None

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
            # Exact official RALU tailored scheduler shifting (pipeline_flux_RALU.py L446-454)
            S = 1.0 - s[idx]
            E = 1.0 - e[idx]
            s_prime = float(S / (shift[idx] - (shift[idx] - 1.0) * S))
            e_prime = float(E / (shift[idx] - (shift[idx] - 1.0) * E))
            sigmas = np.linspace(s_prime, e_prime, N[idx] + 1)
            timesteps = shift[idx] * sigmas / (1.0 + (shift[idx] - 1.0) * sigmas)
            timesteps = torch.from_numpy(timesteps * 1000.0).to(device=device, dtype=torch.float32)

            if idx == 0:
                C, M, D = latents.shape
                latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
                latents = F.interpolate(
                    latents, size=(latents.shape[-2] // f0, latents.shape[-1] // f0), mode="nearest"
                )
                latents = self._pack_latents(
                    latents, 1, num_channels_latents, height // (8 * f0), width // (8 * f0)
                )
                latent_image_ids = self._prepare_latent_image_ids(
                    1, height // (16 * f0), width // (16 * f0), device, dtype=latent_image_ids.dtype
                )
            elif idx == 1:
                latents_x0 = (
                    latents.float() - noise_preds[-1].float() * noise_pred_timestep[-1].float() * 1e-3
                ).to(latents_dtype)
                latents_x0 = self._unpack_latents(
                    latents_x0, height // f0, width // f0, self.vae_scale_factor
                )

                top_indices, scores = select_stage2_patches(
                    mode=self.sem_mode,
                    latents_x0_unpacked=latents_x0,
                    up_ratio=up_ratio,
                    vae=self.vae if self.sem_mode.startswith("ralu_canny") else None,
                    mean_cross_attn=self._attn_collector.get_mean_attn(),
                    token_boost=boost_mask,
                    semantic_weight=self.sem_weight,
                    entropy_gamma=self.sem_gamma,
                )
                self._last_saliency = scores.detach().cpu().numpy()
                self._last_top_indices = top_indices.detach().cpu().numpy()

                indices_all = torch.arange(latents.size(1), device=device)
                mask = torch.ones(latents.size(1), dtype=torch.bool, device=device)
                mask[top_indices] = False
                indices_1x = indices_all[mask]
                indices_2x, _ = torch.sort(top_indices)

                latents_1x, latents_2x = latents[:, indices_1x, :], latents[:, indices_2x, :]
                latent_image_ids_1x, latent_image_ids_2x = (
                    latent_image_ids[indices_1x, :],
                    latent_image_ids[indices_2x, :],
                )
                latents_2x = F.interpolate(
                    latents_2x.transpose(1, 2), size=latents_2x.size(1) * f0 * f0, mode="nearest"
                ).transpose(1, 2)
                latent_image_ids_2x = self._upsample_latent_ids(latent_image_ids_2x, 0.5)
                latents = torch.cat([latents_1x, latents_2x], dim=1)
                latent_image_ids = torch.cat([latent_image_ids_1x, latent_image_ids_2x], dim=0)
            else:
                latents_1x, latents_2x = (
                    latents[:, : len(indices_1x), :],
                    latents[:, len(indices_1x) :, :],
                )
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
                self._attn_collector.active = (
                    idx == 0
                    and self.sem_mode.startswith("semantic")
                    and step_i >= max(0, N[idx] - 2)
                )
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
                noise_pred_timestep.append(timesteps[step_i + 1])
                latents = (
                    latents.float()
                    + noise_pred.float() * (timesteps[step_i + 1] - timesteps[step_i]).float() * 1e-3
                ).to(latents_dtype)
            self._attn_collector.active = False

        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        image = self.vae.decode(latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type="pil")[0]
        torch.cuda.synchronize()
        return image, time.perf_counter() - t0


def get_stratified_prompts(all_prompts, n_total):
    if n_total >= len(all_prompts):
        return all_prompts
    weights = {"portrait": 0.3, "typography": 0.3, "object": 0.2, "scene": 0.2}
    out = []
    for c in ["portrait", "typography", "object", "scene"]:
        k = max(1, int(round(n_total * weights[c])))
        out.extend([p for p in all_prompts if p["category"] == c][:k])
    return out[:n_total]


def evaluate_all(out_root: Path, prompts: list, configs: list):
    import easyocr
    import lpips
    import open_clip
    from facenet_pytorch import MTCNN
    from scipy.stats import wilcoxon
    from skimage.metrics import peak_signal_noise_ratio as calc_psnr
    from skimage.metrics import structural_similarity as calc_ssim
    from transformers import AutoModel, AutoProcessor
    import cv2

    device = "cuda"
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    clip_model, _, clip_prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")

    # Human preference / aesthetic reward model (layout-invariant, standard in FLUX/SD3/RALU papers)
    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

    mtcnn = MTCNN(keep_all=False, device=device)
    ocr_reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    @torch.no_grad()
    def calc_pickscore(im, prompt_txt):
        image_inputs = pick_proc(images=im.convert("RGB"), padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        text_inputs = pick_proc(text=prompt_txt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        ie = pick_model.get_image_features(**image_inputs)
        if not isinstance(ie, torch.Tensor):
            ie = ie.pooler_output if hasattr(ie, "pooler_output") else ie[0]
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = pick_model.get_text_features(**text_inputs)
        if not isinstance(te, torch.Tensor):
            te = te.pooler_output if hasattr(te, "pooler_output") else te[0]
        te = te / te.norm(dim=-1, keepdim=True)
        return float((pick_model.logit_scale.exp() * (te @ ie.T)).item())

    def calc_face_quality(im):
        """Layout-invariant face metrics: MTCNN detection prob + Laplacian sharpness on detected face crop."""
        boxes, probs = mtcnn.detect(im.convert("RGB"))
        if boxes is None or len(boxes) == 0 or probs[0] is None:
            return 0.0, 0.0
        x1, y1, x2, y2 = [int(v) for v in boxes[0]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(im.width, x2), min(im.height, y2)
        if x2 <= x1 + 8 or y2 <= y1 + 8:
            return float(probs[0]), 0.0
        crop = np.asarray(im.convert("RGB").crop((x1, y1, x2, y2)).resize((256, 256), Image.BICUBIC))
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return float(probs[0]), sharp

    def pil_to_lpips(im):
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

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
        if not tgt:
            return 0.0
        if tgt in pred:
            return 0.0
        return min(1.0, edit_dist(pred, tgt) / max(len(tgt), 1))

    @torch.no_grad()
    def clip_feats(im, text):
        img_t = clip_prep(im.convert("RGB")).unsqueeze(0).to(device)
        txt_t = clip_tok([text]).to(device)
        ie = clip_model.encode_image(img_t)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = clip_model.encode_text(txt_t)
        te = te / te.norm(dim=-1, keepdim=True)
        return ie, float((ie @ te.T).item())

    ref_dir = out_root / "ref_dense_28s"
    ref_times = json.loads((ref_dir / "timings.json").read_text())
    ref_avg_s = float(np.mean([ref_times[p["id"]] for p in prompts]))

    ref_cache = {}
    for item in prompts:
        pid = item["id"]
        im = Image.open(ref_dir / f"{pid}.png").convert("RGB")
        ie, cs = clip_feats(im, item["prompt"])
        box = None
        if item["category"] == "portrait":
            boxes, _ = mtcnn.detect(im)
            if boxes is not None and len(boxes) > 0:
                x1, y1, x2, y2 = [int(v) for v in boxes[0]]
                w, h = x2 - x1, y2 - y1
                pad = int(0.15 * max(w, h))
                box = (
                    max(0, x1 - pad),
                    max(0, y1 - pad),
                    min(im.width, x2 + pad),
                    min(im.height, y2 + pad),
                )
        fconf, fsharp = calc_face_quality(im) if item["category"] == "portrait" else (None, None)
        ref_cache[pid] = {
            "im": im,
            "ie": ie,
            "clip": cs,
            "pick": calc_pickscore(im, item["prompt"]),
            "box": box,
            "face_conf": fconf,
            "face_sharp": fsharp,
            "ocr": ocr_cer(im, item["target_text"]) if item["category"] == "typography" else None,
        }

    summary = {}
    for cname, _ in configs[1:]:
        cdir = out_root / cname
        ctimes = json.loads((cdir / "timings.json").read_text())
        avg_s = float(np.mean([ctimes[p["id"]] for p in prompts]))
        rows = []
        for item in prompts:
            pid = item["id"]
            ref_im = ref_cache[pid]["im"]
            cand_im = Image.open(cdir / f"{pid}.png").convert("RGB")
            r_np, c_np = np.asarray(ref_im), np.asarray(cand_im)
            with torch.no_grad():
                lp = float(lpips_fn(pil_to_lpips(ref_im), pil_to_lpips(cand_im)).item())
            ss = float(calc_ssim(r_np, c_np, channel_axis=2, data_range=255))
            ps = float(calc_psnr(r_np, c_np, data_range=255))
            cie, ccs = clip_feats(cand_im, item["prompt"])
            csim = float((ref_cache[pid]["ie"] @ cie.T).item())
            pk = calc_pickscore(cand_im, item["prompt"])
            flp = None
            fconf, fsharp = (None, None)
            if item["category"] == "portrait":
                fconf, fsharp = calc_face_quality(cand_im)
                if ref_cache[pid]["box"] is not None:
                    b = ref_cache[pid]["box"]
                    rc = ref_im.crop(b).resize((256, 256), Image.BICUBIC)
                    cc = cand_im.crop(b).resize((256, 256), Image.BICUBIC)
                    with torch.no_grad():
                        flp = float(lpips_fn(pil_to_lpips(rc), pil_to_lpips(cc)).item())
            cer = ocr_cer(cand_im, item["target_text"]) if item["category"] == "typography" else None
            rows.append(
                {
                    "id": pid,
                    "cat": item["category"],
                    "lpips": lp,
                    "ssim": ss,
                    "psnr": ps,
                    "clip": ccs,
                    "clip_sim": csim,
                    "pick": pk,
                    "face_lpips": flp,
                    "face_conf": fconf,
                    "face_sharp": fsharp,
                    "ocr_cer": cer,
                }
            )
        flps = [r["face_lpips"] for r in rows if r["face_lpips"] is not None]
        fconfs = [r["face_conf"] for r in rows if r["face_conf"] is not None]
        fsharps = [r["face_sharp"] for r in rows if r["face_sharp"] is not None]
        cers = [r["ocr_cer"] for r in rows if r["ocr_cer"] is not None]
        by_cat = {}
        for cat in ["portrait", "typography", "object", "scene"]:
            cr = [r for r in rows if r["cat"] == cat]
            if cr:
                by_cat[cat] = {
                    "n": len(cr),
                    "pick": round(float(np.mean([r["pick"] for r in cr])), 4),
                    "clip": round(float(np.mean([r["clip"] for r in cr])), 4),
                    "lpips": round(float(np.mean([r["lpips"] for r in cr])), 4),
                }
        summary[cname] = {
            "n": len(rows),
            "avg_s": round(avg_s, 3),
            "speedup": round(ref_avg_s / avg_s, 3),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "clip": round(float(np.mean([r["clip"] for r in rows])), 4),
            "clip_sim": round(float(np.mean([r["clip_sim"] for r in rows])), 4),
            "delta_clip": round(
                float(np.mean([r["clip"] - ref_cache[r["id"]]["clip"] for r in rows])), 4
            ),
            "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "psnr": round(float(np.mean([r["psnr"] for r in rows])), 2),
            "face_lpips": round(float(np.mean(flps)), 4) if flps else None,
            "face_conf": round(float(np.mean(fconfs)), 4) if fconfs else None,
            "face_sharp": round(float(np.mean(fsharps)), 2) if fsharps else None,
            "n_faces": len(fconfs),
            "ocr_cer": round(float(np.mean(cers)), 4) if cers else None,
            "ocr_exact_acc": round(float(np.mean([1.0 if c == 0.0 else 0.0 for c in cers])), 4)
            if cers
            else None,
            "by_cat": by_cat,
            "per_image": rows,
        }

    ref_ocr = float(np.mean([v["ocr"] for v in ref_cache.values() if v["ocr"] is not None]))
    ref_ocr_acc = float(np.mean([1.0 if v["ocr"] == 0.0 else 0.0 for v in ref_cache.values() if v["ocr"] is not None]))
    ref_pick = float(np.mean([v["pick"] for v in ref_cache.values()]))
    ref_clip = float(np.mean([v["clip"] for v in ref_cache.values()]))
    ref_fsharp = float(np.mean([v["face_sharp"] for v in ref_cache.values() if v["face_sharp"] is not None]))
    print("\n" + "=" * 136)
    print(
        f"{'Config':24s} | {'Time':>6s} | {'Spd':>5s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {'CLIPSim↑':>8s} | {'FaceShrp↑':>9s} | {'OCR CER↓':>8s} | {'OCR Acc↑':>8s} | {'LPIPS↓':>7s}"
    )
    print("-" * 136)
    print(
        f"{'ref_dense_28s':24s} | {ref_avg_s:5.2f}s | 1.00x | {ref_pick:7.4f} | {ref_clip:7.4f} |   1.0000 | {ref_fsharp:9.2f} | {ref_ocr:8.4f} | {ref_ocr_acc:8.4f} |  0.0000"
    )
    for k, v in summary.items():
        fs = f"{v['face_sharp']:9.2f}" if v["face_sharp"] is not None else "      n/a"
        oc = f"{v['ocr_cer']:8.4f}" if v["ocr_cer"] is not None else "     n/a"
        oa = f"{v['ocr_exact_acc']:8.4f}" if v["ocr_exact_acc"] is not None else "     n/a"
        print(
            f"{k:24s} | {v['avg_s']:5.2f}s | {v['speedup']:4.2f}x | {v['pick']:7.4f} | {v['clip']:7.4f} | {v['clip_sim']:8.4f} | {fs} | {oc} | {oa} | {v['lpips']:7.4f}"
        )
    print("=" * 136)

    pvals = {}
    if "ralu_official" in summary and "semantic_ralu_guided" in summary:
        base_rows = {r["id"]: r for r in summary["ralu_official"]["per_image"]}
        ours_rows = {r["id"]: r for r in summary["semantic_ralu_guided"]["per_image"]}
        for metric, alt in [("pick", "greater"), ("clip", "greater"), ("face_sharp", "greater"), ("ocr_cer", "less"), ("lpips", "less")]:
            b = [
                base_rows[k][metric]
                for k in base_rows
                if base_rows[k][metric] is not None and ours_rows[k][metric] is not None
            ]
            o = [
                ours_rows[k][metric]
                for k in base_rows
                if base_rows[k][metric] is not None and ours_rows[k][metric] is not None
            ]
            if len(b) >= 6:
                diffs = [oi - bi for oi, bi in zip(o, b)]
                if any(abs(d) > 1e-12 for d in diffs):
                    _, pval = wilcoxon(o, b, alternative=alt)
                else:
                    pval = 1.0
                delta = float(np.mean(o)) - float(np.mean(b))
                pvals[metric] = {
                    "n": len(b),
                    "ralu": round(float(np.mean(b)), 4),
                    "ours": round(float(np.mean(o)), 4),
                    "delta": round(delta, 4),
                    "wilcoxon_p": float(pval),
                    "alternative": alt,
                }
                print(
                    f"Paired Wilcoxon ({metric:10s}, N={len(b):3d}, {alt:7s}): RALU={np.mean(b):.4f} -> Semantic-RALU={np.mean(o):.4f} (Δ={delta:+.4f}, p={pval:.3e})"
                )

    return {
        "ref_avg_s": round(ref_avg_s, 3),
        "ref_pick": round(ref_pick, 4),
        "ref_clip": round(ref_clip, 4),
        "ref_face_sharp": round(ref_fsharp, 2),
        "ref_ocr_cer": round(ref_ocr, 4),
        "ref_ocr_acc": round(ref_ocr_acc, 4),
        "summary": summary,
        "wilcoxon": pvals,
    }


def make_contact_sheet(out_root: Path, prompts: list, configs: list, out_path: Path):
    from PIL import ImageDraw

    pids = (
        [p["id"] for p in prompts if p["category"] == "portrait"][:2]
        + [p["id"] for p in prompts if p["category"] == "typography"][:2]
    )
    cols = [c[0] for c in configs]
    cell, pad, hh = 256, 8, 30
    W = pad + len(cols) * (cell + pad)
    H = hh + pad + len(pids) * (cell + pad)
    canvas = Image.new("RGB", (W, H), (12, 15, 22))
    draw = ImageDraw.Draw(canvas)
    for ci, cname in enumerate(cols):
        x = pad + ci * (cell + pad)
        draw.text((x + 4, 8), cname, fill=(160, 205, 255))
        for ri, pid in enumerate(pids):
            y = hh + pad + ri * (cell + pad)
            im = Image.open(out_root / cname / f"{pid}.png").convert("RGB").resize((cell, cell), Image.BICUBIC)
            canvas.paste(im, (x, y))
    canvas.save(out_path)
    print(f"Saved contact sheet -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--prompts", default="prompts_100.json")
    ap.add_argument("--out-root", default="bench_out")
    ap.add_argument("--level", type=int, default=7, choices=[4, 7])
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--semantic-weight", type=float, default=0.65)
    ap.add_argument("--entropy-gamma", type=float, default=2.0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    all_prompts = json.loads(Path(args.prompts).read_text())
    prompts = get_stratified_prompts(all_prompts, args.n_prompts)
    print(f"Running N={len(prompts)} prompts (level={args.level}x, res={args.res}): {Counter(p['category'] for p in prompts)}", flush=True)

    configs = [
        ("ref_dense_28s", "dense"),
        ("ralu_official", "ralu_canny"),
        ("ralu_canny_fixed", "ralu_canny_fixed"),
        ("semantic_ralu_entropy", "semantic_entropy"),
        ("semantic_ralu_guided", "semantic_guided"),
    ]

    if not args.eval_only:
        import gc
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Detected GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)", flush=True)

        pipe = FluxPipeline_SemanticRALU.from_pretrained(args.model, torch_dtype=torch.bfloat16)

        # Phase A: Pre-encode all prompts once on GPU, then free T5-XXL + CLIP-L from VRAM!
        print(f"Phase A: Pre-encoding {len(prompts)} prompts on GPU...", flush=True)
        pipe.text_encoder.to("cuda")
        pipe.text_encoder_2.to("cuda")
        cached_prompt_embeds = {}
        with torch.no_grad():
            for item in prompts:
                boost_mask, n_valid = find_quoted_token_mask(item["prompt"], pipe.tokenizer_2, max_sequence_length=256)
                pe, ppe, tids = pipe.encode_prompt(
                    prompt=item["prompt"], prompt_2=item["prompt"], device="cuda",
                    num_images_per_prompt=1, max_sequence_length=256,
                )
                cached_prompt_embeds[item["id"]] = (pe.cpu(), ppe.cpu(), tids.cpu(), boost_mask, n_valid)
            # Warmup prompt
            w_boost, w_nv = find_quoted_token_mask("a ceramic mug on a table", pipe.tokenizer_2, max_sequence_length=256)
            w_pe, w_ppe, w_tids = pipe.encode_prompt(
                prompt="a ceramic mug on a table", prompt_2="a ceramic mug on a table", device="cuda",
                num_images_per_prompt=1, max_sequence_length=256,
            )
            warmup_embeds = (w_pe.cpu(), w_ppe.cpu(), w_tids.cpu(), w_boost, w_nv)

        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")
        del pipe.text_encoder
        del pipe.text_encoder_2
        pipe.text_encoder = None
        pipe.text_encoder_2 = None
        gc.collect()
        torch.cuda.empty_cache()

        # Phase B: Load DiT + VAE resident on GPU (pure BF16 whenever transformer fits with >=5GB headroom!)
        tf_bytes = sum(p.numel() * p.element_size() for p in pipe.transformer.parameters())
        tf_gb = tf_bytes / (1024 ** 3)
        print(f"Transformer size: {tf_gb:.2f} GB vs GPU VRAM: {vram_gb:.1f} GB", flush=True)
        if tf_gb + 4.5 > vram_gb:
            try:
                from torchao.quantization import quantize_, float8_weight_only
                print("Applying torchao float8_weight_only() to FLUX transformer for 100% resident GPU execution...", flush=True)
                quantize_(pipe.transformer, float8_weight_only())
                pipe.transformer.to("cuda")
                pipe.vae.to("cuda")
            except Exception as qe:
                print(f"torchao FP8 fallback ({qe}) -> using enable_model_cpu_offload()", flush=True)
                pipe.enable_model_cpu_offload()
        else:
            print("Running transformer + VAE 100% resident in PURE BF16!", flush=True)
            pipe.transformer.to("cuda")
            pipe.vae.to("cuda")

        print(f"GPU VRAM allocated after load: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

        pipe.set_params(use_RALU_default=True, level=args.level)
        pipe.generate_noise("cuda", args.res, args.res)
        pipe.configure_semantic(
            mode="semantic_guided",
            semantic_weight=args.semantic_weight,
            entropy_gamma=args.entropy_gamma,
        )
        # Warmup
        _ = pipe.run_isoflop("a ceramic mug on a table", height=args.res, width=args.res, seed=42, cached_embeds=warmup_embeds)

        for cname, mode in configs:
            cdir = out_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            t_path = cdir / "timings.json"
            times = json.loads(t_path.read_text()) if t_path.exists() else {}
            print(f"\n>>> [{cname}] mode={mode} (N={len(prompts)})", flush=True)
            if mode != "dense":
                pipe.sem_mode = mode
            for i, item in enumerate(prompts):
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and pid in times:
                    continue
                ce = cached_prompt_embeds[pid]
                if mode == "dense":
                    pipe._attn_collector.active = False
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    img = FluxPipeline.__call__(
                        pipe,
                        prompt_embeds=ce[0].to("cuda"),
                        pooled_prompt_embeds=ce[1].to("cuda"),
                        height=args.res,
                        width=args.res,
                        guidance_scale=3.5,
                        num_inference_steps=28,
                        max_sequence_length=256,
                        generator=torch.Generator("cpu").manual_seed(item["seed"]),
                    ).images[0]
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                else:
                    img, dt = pipe.run_isoflop(
                        item["prompt"],
                        height=args.res,
                        width=args.res,
                        guidance_scale=3.5,
                        seed=item["seed"],
                        max_sequence_length=256,
                        cached_embeds=ce,
                    )
                    if i < 6 and pipe._last_saliency is not None:
                        np.save(cdir / f"{pid}_saliency.npy", pipe._last_saliency)
                img.save(out_p)
                times[pid] = round(dt, 4)
                if (i + 1) % 5 == 0 or i == len(prompts) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    avg_t = sum(times.values()) / len(times)
                    print(f"  [{cname}] {i+1:3d}/{len(prompts)} | avg={avg_t:.2f}s/img", flush=True)
            t_path.write_text(json.dumps(times, indent=2))

        # Free FLUX from VRAM before loading LPIPS + OpenCLIP + MTCNN + EasyOCR
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    res = evaluate_all(out_root, prompts, configs)
    res["meta"] = {
        "model": args.model,
        "level": args.level,
        "res": args.res,
        "n_prompts": len(prompts),
        "semantic_weight": args.semantic_weight,
        "entropy_gamma": args.entropy_gamma,
    }
    res_path = out_root / f"results_N{len(prompts)}_L{args.level}_{args.res}.json"
    res_path.write_text(json.dumps(res, indent=2))
    print(f"Saved JSON -> {res_path}", flush=True)
    make_contact_sheet(out_root, prompts, configs, out_root / f"contact_N{len(prompts)}_L{args.level}.png")


if __name__ == "__main__":
    main()
