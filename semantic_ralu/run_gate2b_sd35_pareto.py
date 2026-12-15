#!/usr/bin/env python3
"""
Gate 2b (SD3.5-Medium MMDiT-X, Pure BF16 1024x1024) — Matched-Wall-Clock & Unified lam=0.70 Pareto Check
Disjoint GenEval validation split (tail N=50 across all 6 categories):
  1. dense_28s                   : 28-step Dense BF16 Reference (FID/KID anchor)
  2. dense_8s                    :  8-step Dense BF16 (~1.6s — matched wall-clock check!)
  3. dense_6s                    :  6-step Dense BF16 (~1.2s — matched wall-clock to sparse 10x!)
  4. sd35_jit_10x_rep_pad        : Bug-Fixed Variance Routing (12s multi-res, ~1.32s)
  5. sd35_ours_10x_hmax          : Ours Eq. 2 (lam=0.70, gamma=2.0, head-max)
  6. sd35_ours_10x_native_sum    : Ours 1-Line Zero-Hyperparam (lam=0.70, native_sum_hmax)
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import StableDiffusion3Pipeline
from run_gate2a_mechanism_noncircular import get_disjoint_geneval_val
from run_maintrack_sd35_1024 import (
    SD3JointAttnCollector,
    irregular_knn_interp,
    pack_sd3_latents,
    sparse_sd3_transformer_forward,
    unpack_sd3_latents,
)
from run_paper_flux1_10x_scaling import find_t5_content_token_indices
from score_maintrack_fast import evaluate_dir_batched
from semantic_ralu_flux import compute_joint_mmdit_saliency


@torch.no_grad()
def run_sd35_sparse_cfg(
    pipe, collector, pe, ppe, npe, nppe, v_idx, seed,
    pad_mode: str, sem_mode: str, res: int = 1024,
    total_steps: int = 12, s1_steps: int = 4, s2_steps: int = 6,
    s2_density: float = 0.45, guidance_scale: float = 4.5, semantic_weight: float = 0.70,
):
    device = torch.device("cuda")
    dtype = pipe.transformer.dtype
    H_lat, W_lat = res // 8, res // 8
    H_p, W_p = H_lat // 2, W_lat // 2

    pipe.scheduler.set_timesteps(total_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas.to(device=device, dtype=torch.float32)

    np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    noise_1024 = torch.randn((1, 16, H_lat, W_lat), generator=gen, device=device, dtype=dtype)
    lat_512 = F.avg_pool2d(noise_1024.float(), 2, stride=2).to(dtype) * 2.0

    pe_both = torch.cat([npe.to(device), pe.to(device)], dim=0)
    ppe_both = torch.cat([nppe.to(device), ppe.to(device)], dim=0)
    collector.reset(valid_txt_idx=v_idx)
    use_sem = (sem_mode != "none")

    last_v512 = None
    for i in range(s1_steps):
        collector.active = (use_sem and i == s1_steps - 1)
        vel = pipe.transformer(
            hidden_states=torch.cat([lat_512, lat_512], dim=0),
            timestep=timesteps[i].expand(2),
            encoder_hidden_states=pe_both,
            pooled_projections=ppe_both,
            return_dict=False,
        )[0]
        collector.active = False
        vu, vc = vel.chunk(2, dim=0)
        v_cfg = vu + guidance_scale * (vc - vu)
        last_v512 = v_cfg
        dt = (sigmas[i + 1] - sigmas[i]).item()
        lat_512 = (lat_512.float() + dt * v_cfg.float()).to(dtype)

    sc = sigmas[s1_steps]
    x0_512 = lat_512.float() - sc * last_v512.float()
    x0_1024 = F.interpolate(x0_512, size=(H_lat, W_lat), mode="bilinear", align_corners=False)
    y_1024 = ((1.0 - sc) * x0_1024 + sc * noise_1024.float()).to(dtype)
    y_full = pack_sd3_latents(y_1024)

    v_p = F.avg_pool2d(last_v512.float(), 2, stride=2)
    if pad_mode == "zero":
        m = F.avg_pool2d(v_p, 3, stride=1, padding=1)
        imp32 = (F.avg_pool2d(v_p ** 2, 3, stride=1, padding=1) - m ** 2).mean(dim=1).squeeze(0)
    else:
        vp = F.pad(v_p, (1, 1, 1, 1), mode="replicate")
        vp2 = F.pad(v_p ** 2, (1, 1, 1, 1), mode="replicate")
        m = F.avg_pool2d(vp, 3, stride=1, padding=0)
        imp32 = (F.avg_pool2d(vp2, 3, stride=1, padding=0) - m ** 2).mean(dim=1).squeeze(0)

    if use_sem:
        if collector.last_attn is None:
            raise RuntimeError("SD3.5 collector missed Stage-1 transition step!")
        if sem_mode == "native_sum":
            s32 = collector.last_attn.float().sum(dim=-1).view(H_p // 2, W_p // 2).to(device)
        else:
            s32 = compute_joint_mmdit_saliency(collector.last_attn, gamma=2.0).view(H_p // 2, W_p // 2).to(device).float()
        vn = (imp32 - imp32.min()) / (imp32.max() - imp32.min() + 1e-8)
        sn = (s32 - s32.min()) / (s32.max() - s32.min() + 1e-8)
        imp32 = semantic_weight * sn + (1.0 - semantic_weight) * vn

    imp64 = F.interpolate(imp32[None, None], size=(H_p, W_p), mode="bilinear", align_corners=False).view(-1)
    gy, gx = torch.meshgrid(torch.arange(H_p, device=device), torch.arange(W_p, device=device), indexing="ij")
    base_idx = torch.nonzero(((gy % 2 == 0) & (gx % 2 == 0)).reshape(-1), as_tuple=False).squeeze(-1)
    imp64[base_idx] = -1e9
    k_add = int(H_p * W_p * s2_density) - len(base_idx)
    add_idx = torch.topk(imp64, k=k_add).indices
    s2_idx = torch.sort(torch.cat([base_idx, add_idx]))[0]

    for i in range(s1_steps, s1_steps + s2_steps):
        lat_2d = unpack_sd3_latents(y_full, H_lat, W_lat)
        vel_act = sparse_sd3_transformer_forward(
            pipe.transformer, torch.cat([lat_2d, lat_2d], dim=0), s2_idx, timesteps[i].expand(2), pe_both, ppe_both
        )
        vu, vc = vel_act.chunk(2, dim=0)
        v_cfg = vu + guidance_scale * (vc - vu)
        v_full = irregular_knn_interp(v_cfg, s2_idx, H_p, W_p)
        dt = (sigmas[i + 1] - sigmas[i]).item()
        y_full = (y_full.float() + dt * v_full.float()).to(dtype)

    for i in range(s1_steps + s2_steps, total_steps):
        lat_2d = unpack_sd3_latents(y_full, H_lat, W_lat)
        vel = pipe.transformer(
            hidden_states=torch.cat([lat_2d, lat_2d], dim=0),
            timestep=timesteps[i].expand(2),
            encoder_hidden_states=pe_both,
            pooled_projections=ppe_both,
            return_dict=False,
        )[0]
        vu, vc = vel.chunk(2, dim=0)
        v_cfg = vu + guidance_scale * (vc - vu)
        dt = (sigmas[i + 1] - sigmas[i]).item()
        y_full = (y_full.float() + dt * pack_sd3_latents(v_cfg).float()).to(dtype)

    lat_out = unpack_sd3_latents(y_full, H_lat, W_lat)
    lat_out = (lat_out / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(lat_out, return_dict=False)[0]
    return pipe.image_processor.postprocess(img, output_type="pil")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="adamo1139/stable-diffusion-3.5-medium-ungated")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[
            "dense_28s", "dense_8s", "dense_6s",
            "sd35_jit_10x_rep_pad", "sd35_ours_10x_hmax", "sd35_ours_10x_native_sum",
        ],
    )
    ap.add_argument("--out-root", default="/content/gate2b_sd35_pareto_N50")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = get_disjoint_geneval_val(args.n_prompts)
    dtype = torch.bfloat16
    print(f"Gate 2b SD3.5-Medium BF16 1024px Pareto Check [Disjoint GenEval Val N={len(prompts)}]", flush=True)

    pipe = StableDiffusion3Pipeline.from_pretrained(args.model, torch_dtype=dtype).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    cache_path = out_root / f"sd35_val_N{len(prompts)}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cached = {}
        with torch.no_grad():
            _, npe, _, nppe = pipe.encode_prompt(
                prompt="", prompt_2="", prompt_3="", device="cuda",
                do_classifier_free_guidance=True, max_sequence_length=256,
            )
            cached["__neg__"] = (npe.cpu().to(dtype), nppe.cpu().to(dtype))
            for item in prompts:
                pe, _, ppe, _ = pipe.encode_prompt(
                    prompt=item["prompt"], prompt_2=item["prompt"], prompt_3=item["prompt"],
                    device="cuda", do_classifier_free_guidance=False, max_sequence_length=256,
                )
                v_idx = find_t5_content_token_indices(item["prompt"], pipe.tokenizer_3, 256) + 77
                cached[item["id"]] = (pe.cpu().to(dtype), ppe.cpu().to(dtype), v_idx)
        torch.save(cached, cache_path)

    # Free text encoders to keep VRAM super light
    pipe.text_encoder = None; pipe.text_encoder_2 = None; pipe.text_encoder_3 = None
    gc.collect(); torch.cuda.empty_cache()

    collector = SD3JointAttnCollector(pipe.transformer)
    collector.install()
    npe_c, nppe_c = cached["__neg__"]

    # Warmup
    w_pe, w_ppe, w_v = cached[prompts[0]["id"]]
    _ = run_sd35_sparse_cfg(pipe, collector, w_pe, w_ppe, npe_c, nppe_c, w_v, 42, "replicate", "none", args.res)

    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        t_path = cdir / "timings.json"
        times = json.loads(t_path.read_text()) if t_path.exists() else {}

        if cname.startswith("dense_"):
            n_steps = int(cname.split("_")[1].rstrip("s"))
            collector.active = False
            print(f"\n>>> [{cname}] {n_steps}-step Dense BF16 1024px ({len(prompts)} imgs)", flush=True)
            for i, item in enumerate(prompts):
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and pid in times:
                    continue
                pe, ppe, _ = cached[pid]
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe(
                    prompt_embeds=pe.to("cuda"), pooled_prompt_embeds=ppe.to("cuda"),
                    negative_prompt_embeds=npe_c.to("cuda"), negative_pooled_prompt_embeds=nppe_c.to("cuda"),
                    height=args.res, width=args.res, num_inference_steps=n_steps, guidance_scale=4.5,
                    generator=torch.Generator("cuda").manual_seed(item["seed"]),
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                im.save(out_p)
                times[pid] = round(dt, 4)
                if (i + 1) % 10 == 0 or i == len(prompts) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={np.mean(list(times.values())):.3f}s/img", flush=True)
            continue

        sem_mode = "none" if cname == "sd35_jit_10x_rep_pad" else ("native_sum" if "native_sum" in cname else "hmax_entropy")
        print(f"\n>>> [{cname}] sem_mode={sem_mode} lam=0.70 ({len(prompts)} imgs)", flush=True)
        for i, item in enumerate(prompts):
            pid = item["id"]
            out_p = cdir / f"{pid}.png"
            if out_p.exists() and pid in times:
                continue
            pe, ppe, v_idx = cached[pid]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            im = run_sd35_sparse_cfg(
                pipe, collector, pe, ppe, npe_c, nppe_c, v_idx, item["seed"],
                pad_mode="replicate", sem_mode=sem_mode, res=args.res, semantic_weight=0.70,
            )
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            im.save(out_p)
            times[pid] = round(dt, 4)
            if (i + 1) % 10 == 0 or i == len(prompts) - 1:
                t_path.write_text(json.dumps(times, indent=2))
                print(f"  [{cname}] {i+1:2d}/{len(prompts)} | avg={np.mean(list(times.values())):.3f}s/img", flush=True)

    del pipe, collector, cached
    gc.collect(); torch.cuda.empty_cache()

    import score_maintrack_fast as smf
    smf.get_stratified_geneval = lambda n: prompts
    pairs = [
        ("sd35_jit_10x_rep_pad", "sd35_ours_10x_hmax"),
        ("sd35_jit_10x_rep_pad", "sd35_ours_10x_native_sum"),
        ("sd35_ours_10x_hmax", "sd35_ours_10x_native_sum"),
        ("dense_6s", "sd35_ours_10x_native_sum"),
        ("dense_8s", "sd35_ours_10x_native_sum"),
    ]
    evaluate_dir_batched(
        out_root=out_root,
        n_prompts=len(prompts),
        configs=args.configs,
        dense_name="dense_28s",
        pairs=pairs,
        out_json=out_root / f"results_gate2b_sd35_pareto_N{len(prompts)}.json",
        title="Gate 2b SD3.5-Medium BF16 1024px (Disjoint Val N=50)",
        batch_size=16,
    )


if __name__ == "__main__":
    main()
