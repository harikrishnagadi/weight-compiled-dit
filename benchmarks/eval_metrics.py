#!/usr/bin/env python3
"""
Quantitative Image Generation Evaluation Suite for Weight-Compiled DiT Research.
Computes rigorous, reproducible diffusion acceleration metrics against a reference run:
  - LPIPS (AlexNet perceptual distance, lower is better)
  - SSIM (structural similarity, higher is better)
  - PSNR (dB, higher is better)
  - CLIPScore (OpenCLIP ViT-B-32 text-image alignment, higher is better)
  - CLIP-ImgSim (OpenCLIP image-image cosine similarity vs reference, higher is better)
  - Face-Crop LPIPS (Apple Vision face detection -> LPIPS strictly on zoomed face crop)
  - OCR Character Error Rate (CER) & Exact Word Match on typography prompts (Apple Vision OCR)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import numpy as np
from PIL import Image
import torch
import lpips
import open_clip
from skimage.metrics import structural_similarity as ssim_fn

VISION_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_eval")


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def vision_call(mode: str, img_path: str):
    if not os.path.exists(VISION_BIN):
        return {}
    out = subprocess.check_output([VISION_BIN, mode, img_path], text=True)
    return json.loads(out)


def ocr_cer(img_path: str, target_text: str):
    target_norm = re.sub(r"[^A-Z0-9]", "", target_text.upper())
    res = vision_call("ocr", img_path)
    texts = [t.get("text", "") for t in res.get("texts", [])]
    joined = " ".join(texts)
    joined_norm = re.sub(r"[^A-Z0-9]", "", joined.upper())
    # Best substring match (since signs/covers may have small secondary text)
    if not target_norm:
        return 0.0, True, joined
    if target_norm in joined_norm:
        return 0.0, True, joined
    # Check each recognized line/word for closest Levenshtein distance
    candidates = [re.sub(r"[^A-Z0-9]", "", t.upper()) for t in texts]
    for t in texts:
        for tok in t.split():
            candidates.append(re.sub(r"[^A-Z0-9]", "", tok.upper()))
    candidates = [c for c in candidates if c]
    if not candidates:
        return 1.0, False, joined
    best_dist = min(levenshtein(c, target_norm) for c in candidates)
    cer = min(1.0, best_dist / max(len(target_norm), 1))
    return round(cer, 4), (best_dist == 0), joined


def load_img_rgb(path: str, size=None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return im


def to_lpips_tensor(im: Image.Image, device):
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return t


def compute_psnr_ssim(im_ref: Image.Image, im_cand: Image.Image):
    a = np.asarray(im_ref, dtype=np.float32)
    b = np.asarray(im_cand, dtype=np.float32)
    diff = a - b
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
    ssim = float(ssim_fn(a, b, data_range=255.0, channel_axis=2))
    return psnr, ssim


@torch.no_grad()
def evaluate_dirs(ref_dir: str, cand_dir: str, prompts_path: str, out_json: str = None, label: str = "Candidate"):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    with open(prompts_path) as f:
        prompts = json.load(f)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    rows = []
    for item in prompts:
        pid = item["id"]
        ref_p = os.path.join(ref_dir, f"{pid}.png")
        cand_p = os.path.join(cand_dir, f"{pid}.png")
        if not (os.path.exists(ref_p) and os.path.exists(cand_p)):
            continue

        im_ref = load_img_rgb(ref_p)
        im_cand = load_img_rgb(cand_p, size=im_ref.size)

        psnr, ssim = compute_psnr_ssim(im_ref, im_cand)
        lp = float(lpips_fn(to_lpips_tensor(im_ref, device), to_lpips_tensor(im_cand, device)).item())

        # CLIPScore (text-image) & CLIP image cosine similarity
        img_r = clip_preprocess(im_ref).unsqueeze(0).to(device)
        img_c = clip_preprocess(im_cand).unsqueeze(0).to(device)
        txt = tokenizer([item["prompt"]]).to(device)
        fr = clip_model.encode_image(img_r)
        fc = clip_model.encode_image(img_c)
        ft = clip_model.encode_text(txt)
        fr = fr / fr.norm(dim=-1, keepdim=True)
        fc = fc / fc.norm(dim=-1, keepdim=True)
        ft = ft / ft.norm(dim=-1, keepdim=True)
        clip_ref = float((fr @ ft.T).item())
        clip_cand = float((fc @ ft.T).item())
        clip_img_sim = float((fr @ fc.T).item())

        rec = {
            "id": pid,
            "category": item["category"],
            "psnr": round(psnr, 2),
            "ssim": round(ssim, 4),
            "lpips": round(lp, 4),
            "clip_ref": round(clip_ref, 4),
            "clip_cand": round(clip_cand, 4),
            "delta_clip": round(clip_cand - clip_ref, 4),
            "clip_img_sim": round(clip_img_sim, 4),
        }

        # Face-crop LPIPS on portraits (detect face box on reference image, crop both identically)
        if item["category"] == "portrait":
            fres = vision_call("face", ref_p)
            faces = fres.get("faces") or []
            if faces:
                # Pick largest face box with 20% padding
                f0 = max(faces, key=lambda b: (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
                w, h = im_ref.size
                bw, bh = f0["x2"] - f0["x1"], f0["y2"] - f0["y1"]
                x1 = max(0, int(f0["x1"] - 0.2 * bw))
                y1 = max(0, int(f0["y1"] - 0.2 * bh))
                x2 = min(w, int(f0["x2"] + 0.2 * bw))
                y2 = min(h, int(f0["y2"] + 0.2 * bh))
                crop_r = im_ref.crop((x1, y1, x2, y2)).resize((256, 256), Image.BICUBIC)
                crop_c = im_cand.crop((x1, y1, x2, y2)).resize((256, 256), Image.BICUBIC)
                flp = float(lpips_fn(to_lpips_tensor(crop_r, device), to_lpips_tensor(crop_c, device)).item())
                _, fssim = compute_psnr_ssim(crop_r, crop_c)
                rec["face_lpips"] = round(flp, 4)
                rec["face_ssim"] = round(fssim, 4)

        # OCR Character Error Rate on typography prompts
        if item["category"] == "typography" and item.get("target_text"):
            cer_r, exact_r, txt_r = ocr_cer(ref_p, item["target_text"])
            cer_c, exact_c, txt_c = ocr_cer(cand_p, item["target_text"])
            rec["ocr_cer_ref"] = cer_r
            rec["ocr_cer_cand"] = cer_c
            rec["delta_ocr_cer"] = round(cer_c - cer_r, 4)
            rec["ocr_exact_ref"] = exact_r
            rec["ocr_exact_cand"] = exact_c
            rec["ocr_text_cand"] = txt_c

        rows.append(rec)

    def avg(key):
        vals = [r[key] for r in rows if key in r]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "label": label,
        "n_images": len(rows),
        "lpips": avg("lpips"),
        "ssim": avg("ssim"),
        "psnr": round(avg("psnr"), 2) if avg("psnr") is not None else None,
        "clip_ref": avg("clip_ref"),
        "clip_cand": avg("clip_cand"),
        "delta_clip": avg("delta_clip"),
        "clip_img_sim": avg("clip_img_sim"),
        "face_lpips": avg("face_lpips"),
        "face_ssim": avg("face_ssim"),
        "ocr_cer_ref": avg("ocr_cer_ref"),
        "ocr_cer_cand": avg("ocr_cer_cand"),
        "delta_ocr_cer": avg("delta_ocr_cer"),
        "per_image": rows,
    }

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    print(f"\n=== {label} (N={len(rows)}) ===")
    print(f"  LPIPS ↓       : {summary['lpips']}")
    print(f"  SSIM ↑        : {summary['ssim']}")
    print(f"  PSNR ↑        : {summary['psnr']} dB")
    print(f"  CLIP-ImgSim ↑ : {summary['clip_img_sim']}")
    print(f"  CLIPScore     : {summary['clip_ref']} -> {summary['clip_cand']} (Δ={summary['delta_clip']:+.4f})")
    if summary["face_lpips"] is not None:
        print(f"  Face-LPIPS ↓  : {summary['face_lpips']} (Face-SSIM={summary['face_ssim']})")
    if summary["ocr_cer_cand"] is not None:
        print(f"  OCR CER ↓     : {summary['ocr_cer_ref']} -> {summary['ocr_cer_cand']} (Δ={summary['delta_ocr_cer']:+.4f})")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--label", default="Candidate")
    args = ap.parse_args()
    evaluate_dirs(args.ref_dir, args.cand_dir, args.prompts, args.out_json, args.label)
