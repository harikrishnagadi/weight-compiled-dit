#!/usr/bin/env python3
"""
Exact Official CVPR 2026 JiT (Wenhao-Sun77/Just-in-Time) Showcase Comparison at 1024x1024 (seed=42).

Uses the 6 VERBATIM showcase prompts directly from official JiT's repo:
  1. infer_flux2.py default: "A futuristic CPU chip with the text 'JiT' laser-etched on the center..."
  2. README Teaser #2:       "A magical ancient book where glowing, golden runes forming the word 'Just in Time'..."
  3. README Teaser #1:       "A panda wearing a hoodie is looking at a blackboard... reads “空间域加速”"
  4. infer.py default:       "A grand piano made entirely of transparent, crystal-clear ice..."
  5. README Teaser #3:       "A hyper-realistic portrait of a young woman in natural sunlight..."
  6. README Teaser #4:       "A steaming cup of espresso on a rain-streaked window sill..."

Compares Dense 50-step Reference vs. Official JiT & Ours (1-Line Zero-Regex Joint-MMDiT)
at 7x (default_7x), 10x, and 11x on black-forest-labs/FLUX.2-klein-base-4B (1024x1024, pure FP16, L4).
"""
import gc
import json
import os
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
from probe_dirA_sparse_stage0 import Flux2MultiStageSemanticJiT, patch_collector_multistep
from run_flux2_semantic_jit import find_qwen3_prompt_token_indices
from transformers import AutoModelForCausalLM, AutoTokenizer

JIT_OFFICIAL_PROMPTS = [
    {
        "id": "jit01_cpu",
        "source": "infer_flux2.py",
        "short": 'CPU Chip "JiT"',
        "prompt": "A futuristic CPU chip with the text 'JiT' laser-etched on the center, intricate circuits, macro shot.",
        "seed": 42,
    },
    {
        "id": "jit02_book",
        "source": "README Teaser #2",
        "short": 'Runes "Just in Time"',
        "prompt": "A magical ancient book where glowing, golden runes forming the word 'Just in Time' are lifting off the page, mystical atmosphere.",
        "seed": 42,
    },
    {
        "id": "jit03_panda",
        "source": "README Teaser #1",
        "short": 'Panda "空间域加速"',
        "prompt": "A panda wearing a hoodie is looking at a blackboard with a rocket drawn on it, the blackboard reads “空间域加速”",
        "seed": 42,
    },
    {
        "id": "jit04_piano",
        "source": "infer.py (FLUX.1)",
        "short": "Ice Grand Piano",
        "prompt": "A grand piano made entirely of transparent, crystal-clear ice, with delicate frost patterns on its surface. It sits in a warm, sunlit concert hall, slowly melting, with water dripping onto the polished wooden floor. Photorealistic, poignant.",
        "seed": 42,
    },
    {
        "id": "jit05_woman",
        "source": "README Teaser #3",
        "short": "Sunlight Portrait",
        "prompt": "A hyper-realistic portrait of a young woman in natural sunlight, soft shadows, shallow depth of field.",
        "seed": 42,
    },
    {
        "id": "jit06_espresso",
        "source": "README Teaser #4",
        "short": "Rain Espresso",
        "prompt": "A steaming cup of espresso on a rain-streaked window sill, soft morning light, hyper-realistic texture.",
        "seed": 42,
    },
]


def main():
    out_root = Path("/content/jit_official_teaser_1024")
    out_root.mkdir(parents=True, exist_ok=True)
    model = "black-forest-labs/FLUX.2-klein-base-4B"
    res = 1024

    # Phase A: Pre-encode the 6 official JiT prompts with Qwen3-4B
    tok = AutoTokenizer.from_pretrained(model, subfolder="tokenizer")
    te = AutoModelForCausalLM.from_pretrained(
        model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
    cached = {"prompts": {}}
    with torch.no_grad():
        npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
        cached["neg"] = npe.cpu()
        for item in JIT_OFFICIAL_PROMPTS:
            pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
            v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, 512)
            cached["prompts"][item["id"]] = (pe.cpu(), v_idx)
    del tmp, te
    gc.collect(); torch.cuda.empty_cache()

    # Phase B: Load DiT + VAE FP16 resident on L4 (24 GB)
    tf = Flux2Transformer2DModel.from_pretrained(
        model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(model, subfolder="scheduler")
    pipe = Flux2MultiStageSemanticJiT(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    pipe.setup_multistage(semantic_weight=0.70, entropy_gamma=2.0)
    patch_collector_multistep(pipe._attn_collector, pipe)
    npe_g = cached["neg"].to("cuda")

    # Warmup
    pipe.set_custom_schedule(11, [0.40, 0.65, 1.00], [0.32, 0.60, 1.00])
    pipe.use_semantic_jit = False
    w_pe, _ = cached["prompts"][JIT_OFFICIAL_PROMPTS[0]["id"]]
    _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=res, width=res,
             num_inference_steps=11, guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(42))

    configs = [
        ("dense_50s", None,  50, None,                     None),
        ("jit_7x",    False, 11, [0.40, 0.65, 1.00],       [0.32, 0.60, 1.00]),
        ("ours_7x",   True,  11, [0.40, 0.65, 1.00],       [0.32, 0.60, 1.00]),
        ("jit_10x",   False, 10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        ("ours_10x",  True,  10, [0.35, 0.65, 0.90, 1.00], [0.25, 0.45, 0.68, 1.00]),
        ("jit_11x",   False,  9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
        ("ours_11x",  True,   9, [0.34, 0.78, 1.00],       [0.25, 0.50, 1.00]),
    ]

    all_timings = {}
    for cname, use_sem, steps, s_ratios, densities in configs:
        cdir = out_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        times = {}
        if s_ratios is not None:
            pipe.set_custom_schedule(steps, s_ratios, densities)
            pipe.use_semantic_jit = bool(use_sem)
        print(f"\n>>> [{cname}] 1024x1024 (6 official JiT teaser prompts)", flush=True)

        for item in JIT_OFFICIAL_PROMPTS:
            pid = item["id"]
            pe_cpu, v_idx = cached["prompts"][pid]
            pe_g = pe_cpu.to("cuda")
            np.random.seed(item["seed"]); torch.manual_seed(item["seed"])
            gen = torch.Generator("cuda").manual_seed(item["seed"])

            if cname == "dense_50s":
                pipe.use_semantic_jit = False
                pipe._attn_collector.active = False
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = Flux2KleinPipeline.__call__(
                    pipe, prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                    height=res, width=res, num_inference_steps=50,
                    guidance_scale=4.0, generator=gen,
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
            else:
                pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
                pipe._attn_collector.active = bool(use_sem)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe(
                    prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                    height=res, width=res, num_inference_steps=steps,
                    guidance_scale=4.0, generator=gen,
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                pipe._attn_collector.active = False

            im.save(cdir / f"{pid}.png")
            times[pid] = round(dt, 4)
        avg_s = sum(times.values()) / len(times)
        all_timings[cname] = {"avg_s": round(avg_s, 3), "per_prompt": times}
        print(f"  [{cname}] avg={avg_s:.2f}s/img", flush=True)

    del pipe, tf, vae, cached
    gc.collect(); torch.cuda.empty_cache()

    # Score all 7 configs on HPSv2.1, CLIP-IQA, PickScore!
    import open_clip
    from huggingface_hub import hf_hub_download
    from torchmetrics.multimodal import CLIPImageQualityAssessment
    from torchvision.transforms.functional import pil_to_tensor
    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    clip_iqa = CLIPImageQualityAssessment(prompts=("quality",)).to(device)
    hps_model, _, hps_prep = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None)
    sd = torch.load(hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt"), map_location="cpu", weights_only=False)
    hps_model.load_state_dict(sd.get("state_dict", sd), strict=False)
    hps_model = hps_model.to(device).eval()
    hps_tok = open_clip.get_tokenizer("ViT-H-14")
    pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

    dense_t = all_timings["dense_50s"]["avg_s"]
    summary = {}
    print("\n" + "=" * 102)
    print(f"{'Official JiT Teaser 1024px':22s} | {'Time':>6s} | {'Spd↑':>6s} | {'CLIP-IQA↑':>9s} | {'HPSv2.1↑':>8s} | {'Pick↑':>7s}")
    print("-" * 102)
    for cname, *_ in configs:
        cdir = out_root / cname
        rows = []
        for item in JIT_OFFICIAL_PROMPTS:
            im = Image.open(cdir / f"{item['id']}.png").convert("RGB")
            iqa = float(clip_iqa(pil_to_tensor(im).unsqueeze(0).to(device).float() / 255.0).item())
            with torch.no_grad():
                hi = hps_prep(im).unsqueeze(0).to(device); ht = hps_tok([item["prompt"]]).to(device)
                hie = hps_model.encode_image(hi); hie = hie / hie.norm(dim=-1, keepdim=True)
                hte = hps_model.encode_text(ht);  hte = hte / hte.norm(dim=-1, keepdim=True)
                hps21 = float((hie @ hte.T).item()) * 100.0
                pi = pick_proc(images=im, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                pt = pick_proc(text=item["prompt"], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                pie = pick_model.get_image_features(**pi)
                if not isinstance(pie, torch.Tensor): pie = pie.pooler_output if hasattr(pie, "pooler_output") else pie[0]
                pie = pie / pie.norm(dim=-1, keepdim=True)
                pte = pick_model.get_text_features(**pt)
                if not isinstance(pte, torch.Tensor): pte = pte.pooler_output if hasattr(pte, "pooler_output") else pte[0]
                pte = pte / pte.norm(dim=-1, keepdim=True)
                pk = float((pick_model.logit_scale.exp() * (pte @ pie.T)).item())
            rows.append({"id": item["id"], "clip_iqa": round(iqa, 4), "hpsv21": round(hps21, 4), "pick": round(pk, 4)})
        t_s = all_timings[cname]["avg_s"]
        summary[cname] = {
            "avg_s": t_s,
            "speedup": round(dense_t / t_s, 2),
            "clip_iqa": round(float(np.mean([r["clip_iqa"] for r in rows])), 4),
            "hpsv21": round(float(np.mean([r["hpsv21"] for r in rows])), 4),
            "pick": round(float(np.mean([r["pick"] for r in rows])), 4),
            "per_image": rows,
        }
        print(f"{cname:22s} | {t_s:5.2f}s | {dense_t/t_s:5.2f}x | {summary[cname]['clip_iqa']:9.4f} | {summary[cname]['hpsv21']:8.4f} | {summary[cname]['pick']:7.4f}")
    print("=" * 102)
    (out_root / "results_jit_teasers_1024.json").write_text(json.dumps(summary, indent=2))
    print("Saved -> /content/jit_official_teaser_1024/results_jit_teasers_1024.json", flush=True)


if __name__ == "__main__":
    main()
