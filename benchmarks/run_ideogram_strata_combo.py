#!/usr/bin/env python3
"""
Second-Architecture 2x2 Factorial Benchmark on Apple M2: Ideogram 4.6 dev (9.28B, 34-Layer Single-Stream DiT).
Uses sequential `sd-cli` (unloads Qwen3-VL-8B before loading DiT -> ~5.4 GB peak RAM instead of 10.1 GB!)
and scores all configs against `ablation_ideogram_384/ref_12s` (Q4_K_M 5.40 GB, 12s dense) via `eval_metrics.py`.

Opposite architecture geometry to FLUX.2-klein-4B:
  - Front Conditioning Tower (L00-L19, 20 layers = 59%): low-rank, stable -> Q4_0 / Q3_K + Front-Tower Depth Reuse
  - Rear Synthesis Tower    (L20-L33, 14 layers = 41%): high-rank, detail -> preserved Q4_K (zero requantization loss)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

IDEO_DIR  = os.environ.get("IDEO_MODEL_DIR", "./models/ideogram46")
Q4K_PATH  = os.path.join(IDEO_DIR, "ideogram_4.6-Q4_K_M.gguf")
Q40_PATH  = os.path.join(IDEO_DIR, "ideogram_4.6-strata-q40.gguf")
MX34_PATH = os.path.join(IDEO_DIR, "ideogram_4.6-strata-mx34.gguf")
LLM_PATH  = os.path.join(IDEO_DIR, "Qwen3VL-8B-Instruct-Q4_K_M.gguf")
VAE_PATH  = os.environ.get("IDEO_VAE", "./flux-klein-4b/vae/diffusion_pytorch_model.safetensors")
SD_CLI    = os.environ.get("SD_CLI_BIN", "./sd.cpp/build/bin/sd-cli")
REF_DIR   = Path(__file__).resolve().parent / "ablation_ideogram_384" / "ref_12s"

CONFIGS = [
    # (name, dit_path, steps, trough, cache_mode, cache_opt, label)
    ("1_sys_strata_mx34_12s", MX34_PATH, 12, None,                "disabled", "",                 "Sys-Only: Strata MX34 Q3K-Front/Q4K-Rear (4.4G, 12s)"),
    ("2_algo_q4k_champ",      Q4K_PATH,  12, "0:20:11101000:0.0", "spectrum", "warmup=3,window=2","Algo-Only: Q4_K_M (5.4G) + Spectrum x Front-Trough"),
    ("3_comb_q40_champ",      Q40_PATH,  12, "0:20:11101000:0.0", "spectrum", "warmup=3,window=2","Combined: Strata Q40 (5.1G) + Spectrum x Front-Trough"),
    ("4_comb_mx34_champ",     MX34_PATH, 12, "0:20:11101000:0.0", "spectrum", "warmup=3,window=2","Combined: Strata MX34 (4.4G) + Spectrum x Front-Trough"),
]


def load_stratified_prompts(path: Path, limit_per_cat: int = 1):
    all_p = json.loads(path.read_text())
    by_cat = {}
    out = []
    for p in all_p:
        c = p["category"]
        if by_cat.get(c, 0) < limit_per_cat:
            out.append(p)
            by_cat[c] = by_cat.get(c, 0) + 1
    return out


def run_sd_cli(dit_path, prompt, seed, steps, res, out_png, trough=None, cache_mode="disabled", cache_opt=""):
    env = os.environ.copy()
    if trough:
        env["IDEO_TROUGH"] = trough
    else:
        env.pop("IDEO_TROUGH", None)
    env.pop("IDEO_TRACE", None)
    cmd = [
        SD_CLI,
        "--diffusion-model", dit_path,
        "--llm", LLM_PATH,
        "--vae", VAE_PATH,
        "--mmap",
        "--attn-type", "off,diffusion=flash",
        "--cfg-scale", "1.0",
        "--steps", str(steps),
        "--sampling-method", "euler",
        "--scheduler", "logit_normal",
        "-W", str(res), "-H", str(res),
        "-s", str(seed),
        "-p", prompt,
        "-o", str(out_png),
    ]
    if cache_mode and cache_mode != "disabled":
        cmd += ["--cache-mode", cache_mode]
        if cache_opt:
            cmd += ["--cache-option", cache_opt]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"sd-cli failed ({p.returncode}):\n{(p.stdout + p.stderr)[-800:]}")
    out = p.stdout + "\n" + p.stderr
    def grab(pat):
        m = re.search(pat, out)
        if not m:
            return 0.0
        return float(m.group(1)) / (1000.0 if m.group(2) == "ms" else 1.0)
    enc = grab(r"encode_prompt completed in ([0-9.]+)\s*(ms|s)")
    dit = grab(r"sample completed in ([0-9.]+)\s*(ms|s)")
    vae = grab(r"vae_decode completed in ([0-9.]+)\s*(ms|s)")
    return {
        "encode_s": round(enc, 3),
        "dit_s": round(dit, 3),
        "vae_s": round(vae, 3),
        "stage_sum_s": round(enc + dit + vae, 3),
        "wall_s": round(wall, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "prompts.json"))
    ap.add_argument("--out-root", default="./results_ideogram_strata_combo_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--limit-per-cat", type=int, default=1)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = load_stratified_prompts(Path(args.prompts), args.limit_per_cat)
    print(f"Ideogram 4.6 dev Strata Systems x Algo 2x2 Benchmark [{args.res}px, N={len(prompts)}]", flush=True)

    ref_tm = json.loads((REF_DIR / "timings.json").read_text())
    all_timings = {
        "0_ref_q4k_12s": {
            "label": "Reference Q4_K_M Dense (5.4G, 12s)",
            "size_gb": round(os.path.getsize(Q4K_PATH) / 1e9, 2),
            "total_s": round(float(ref_tm["avg_total_s"]), 2),
            "dit_s": round(float(ref_tm["avg_dit_s"]), 2),
            "encode_s": round(float(ref_tm["avg_encode_s"]), 2),
            "vae_s": round(float(ref_tm["avg_vae_s"]), 2),
        }
    }

    for name, dit_path, steps, trough, cache_mode, cache_opt, label in CONFIGS:
        cdir = out_root / name
        cdir.mkdir(parents=True, exist_ok=True)
        t_file = cdir / "timings.json"
        timings = json.loads(t_file.read_text()) if t_file.exists() else {}
        print(f"\n>>> [{name}] {label} ({os.path.getsize(dit_path)/1e9:.2f} GB)", flush=True)
        for it in prompts:
            pid = it["id"]
            out_png = cdir / f"{pid}.png"
            if out_png.exists() and pid in timings:
                tm = timings[pid]
                print(f"  [cached] {pid:26s}: sum={tm['stage_sum_s']:6.2f}s (enc={tm['encode_s']:4.2f}s dit={tm['dit_s']:6.2f}s vae={tm['vae_s']:4.2f}s)", flush=True)
                continue
            tm = run_sd_cli(dit_path, it["prompt"], it["seed"], steps, args.res, out_png, trough, cache_mode, cache_opt)
            timings[pid] = tm
            t_file.write_text(json.dumps(timings, indent=2))
            print(f"  {pid:28s}: sum={tm['stage_sum_s']:6.2f}s wall={tm['wall_s']:6.2f}s (enc={tm['encode_s']:4.2f}s dit={tm['dit_s']:6.2f}s vae={tm['vae_s']:4.2f}s)", flush=True)
        avg_sum = sum(v["stage_sum_s"] for v in timings.values()) / len(timings)
        avg_dit = sum(v["dit_s"] for v in timings.values()) / len(timings)
        avg_enc = sum(v["encode_s"] for v in timings.values()) / len(timings)
        avg_vae = sum(v["vae_s"] for v in timings.values()) / len(timings)
        all_timings[name] = {
            "label": label,
            "size_gb": round(os.path.getsize(dit_path) / 1e9, 2),
            "total_s": round(avg_sum, 2),
            "dit_s": round(avg_dit, 2),
            "encode_s": round(avg_enc, 2),
            "vae_s": round(avg_vae, 2),
        }
        print(f"  ==> [{name}] AVG total={avg_sum:.2f}s | dit={avg_dit:.2f}s | enc={avg_enc:.2f}s | vae={avg_vae:.2f}s", flush=True)

    venv_py = os.environ.get("EVAL_PYTHON", sys.executable)
    eval_py = str(Path(__file__).resolve().parent / "eval_metrics.py")
    summary = {
        "0_ref_q4k_12s": {
            **all_timings["0_ref_q4k_12s"],
            "lpips": 0.0, "ssim": 1.0, "psnr": 99.9,
            "clip_imgsim": 1.0, "face_lpips": 0.0, "face_ssim": 1.0, "ocr_cer": 0.25,
        }
    }
    for name, _, _, _, _, _, _ in CONFIGS:
        out_json = str(out_root / f"metrics_{name}.json")
        r = subprocess.run(
            [venv_py, eval_py, "--ref-dir", str(REF_DIR), "--cand-dir", str(out_root / name),
             "--prompts", args.prompts, "--label", name, "--out-json", out_json],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"eval_metrics failed for {name}: {r.stderr[-400:]}")
        m = json.loads(Path(out_json).read_text())
        summary[name] = {
            **all_timings[name],
            "lpips": round(float(m.get("lpips") or 0.0), 4),
            "ssim": round(float(m.get("ssim") or 0.0), 4),
            "psnr": round(float(m.get("psnr") or 0.0), 2),
            "clip_imgsim": round(float(m.get("clip_img_sim") or 0.0), 4),
            "face_lpips": round(float(m.get("face_lpips") or 0.0), 4),
            "face_ssim": round(float(m.get("face_ssim") or 0.0), 4),
            "ocr_cer": round(float(m.get("ocr_cer_cand") or 0.0), 4),
        }

    t_ref = summary["0_ref_q4k_12s"]["total_s"]
    d_ref = summary["0_ref_q4k_12s"]["dit_s"]
    print("\n" + "=" * 124)
    print(f"{'Config':22s} | {'Size':>5s} | {'Total':>6s} | {'Spd':>5s} | {'DiT':>6s} | {'DiTSpd':>6s} | {'LPIPS↓':>6s} | {'SSIM↑':>6s} | {'PSNR↑':>6s} | {'CLIPSim↑':>8s} | {'FaceLP↓':>7s} | {'CER↓':>5s}")
    print("-" * 124)
    for name in ["0_ref_q4k_12s"] + [c[0] for c in CONFIGS]:
        v = summary[name]
        print(f"{name:22s} | {v['size_gb']:4.2f}G | {v['total_s']:5.2f}s | {t_ref/v['total_s']:4.2f}x | {v['dit_s']:5.2f}s | {d_ref/v['dit_s']:5.2f}x | {v['lpips']:6.4f} | {v['ssim']:6.4f} | {v['psnr']:6.2f} | {v['clip_imgsim']:8.4f} | {v['face_lpips']:7.4f} | {v['ocr_cer']:5.3f}")
    print("=" * 124)
    (out_root / "summary_ideogram_strata_combo.json").write_text(json.dumps(summary, indent=2))
    print("Saved ->", out_root / "summary_ideogram_strata_combo.json", flush=True)


if __name__ == "__main__":
    main()
