#!/usr/bin/env python3
"""
Local Apple Silicon M2 2x2 Factorial Benchmark:
  Does combining Strata-style Systems (Per-Layer Mixed Precision MX48 + Single-Pass Fused Nunchaku-Metal NF4+r32)
  with DiT Algorithmic Acceleration (Causal-128 Trim + Mid-Trough Depth Reuse + sgl.19 r=512 + Step Reduction)
  strictly beat BOTH Systems-Only AND Algorithm-Only end-to-end?

Evaluates 9 configs apples-to-apples in persistent `--serve` mode on N=8 stratified 512x512 prompts
(2 portrait, 2 typography, 2 object, 2 scene) with real wall-clock timings + LPIPS, SSIM, PSNR,
CLIP-ImgSim, Face-LPIPS, Face-SSIM, and OCR CER via Apple Vision + PyTorch LPIPS/OpenCLIP.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from run_flux2_bench import IrisRunner

WEB_DIR = os.environ.get("IRIS_WEB_DIR", ".")
MODEL_DIR = os.environ.get("FLUX2_MODEL_DIR", "./flux-klein-4b")
SQ8_BIN = os.path.join(WEB_DIR, "flux_klein_4b_dit.sq8")
NF4_BIN = os.path.join(WEB_DIR, "flux_klein_4b_dit.nf4")
MX48_BIN = os.path.join(WEB_DIR, "flux_klein_4b_dit.mx48")

CONFIGS = [
    # (name, dit_bin, kernel, steps, txt, trough, sgl19, label)
    # Note: sgl19=0 avoids loading the 1.71 GB legacy W_in+sgl19 blob so all configs stay below the 16 GB swap cliff!
    ("0_ref_int8_dense",     SQ8_BIN,  "mps16",    4, 512, 0, 0, "Reference INT8 Dense (3.80 GB)"),
    ("1_sys_nf4_nunchaku",   NF4_BIN,  "nunchaku", 4, 512, 0, 0, "Systems-Only: Fused NF4+r32 (2.05 GB)"),
    ("2_sys_strata_mx48",    MX48_BIN, "nunchaku", 4, 512, 0, 0, "Systems-Only: Strata MX48 (2.80 GB)"),
    ("3_algo_only_4s",       SQ8_BIN,  "mps16",    4, 128, 3, 0, "Algo-Only: INT8 + C128+Trough (4s)"),
    ("4_algo_only_3s",       SQ8_BIN,  "mps16",    3, 128, 3, 0, "Algo-Only: INT8 + C128+Trough (3s)"),
    ("5_comb_nf4_4s",        NF4_BIN,  "nunchaku", 4, 128, 3, 0, "Combined: Fused NF4+r32 + Algo (4s)"),
    ("6_comb_strata_4s",     MX48_BIN, "nunchaku", 4, 128, 3, 0, "Combined: Strata MX48 + Algo (4s)"),
    ("7_comb_strata_3s",     MX48_BIN, "nunchaku", 3, 128, 3, 0, "Combined: Strata MX48 + Algo (3s)"),
    ("8_comb_nf4_3s",        NF4_BIN,  "nunchaku", 3, 128, 3, 0, "Combined: Fused NF4+r32 + Algo (3s)"),
    ("9_mpp_sys_mx48",       MX48_BIN, "mpp",      4, 512, 0, 0, "MPP Sys-Only: Strata MX48 (2.80 GB, 0-scratch)"),
    ("10_mpp_comb_mx48_4s",  MX48_BIN, "mpp",      4, 128, 3, 1, "MPP Combined: MX48 + Algo + sgl19 (4s)"),
    ("11_mpp_comb_mx48_3s",  MX48_BIN, "mpp",      3, 128, 3, 1, "MPP Combined: MX48 + Algo + sgl19 (3s)"),
    ("12_mpp_comb_nf4_3s",   NF4_BIN,  "mpp",      3, 128, 3, 1, "MPP Combined: NF4+r32 + Algo + sgl19 (3s)"),
]


def load_stratified_prompts(path: Path, limit_per_cat: int = 2):
    all_p = json.loads(path.read_text())
    by_cat = {}
    out = []
    for p in all_p:
        c = p["category"]
        if by_cat.get(c, 0) < limit_per_cat:
            out.append(p)
            by_cat[c] = by_cat.get(c, 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "prompts.json"))
    ap.add_argument("--out-root", default="./results_strata_combo_512")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--limit-per-cat", type=int, default=1)
    args = ap.parse_args()

    os.environ["IRIS_WEB_DIR"] = WEB_DIR
    os.environ["FLUX2_MODEL_DIR"] = MODEL_DIR
    import run_flux2_bench as rfb
    rfb.WEB_DIR = WEB_DIR
    rfb.IRIS_BIN = os.path.join(WEB_DIR, "iris_compiled")
    rfb.MODEL_DIR = MODEL_DIR
    rfb.LR_BIN = os.path.join(WEB_DIR, "flux_klein_4b_sgl19_only.bin")
    rfb.SQ8_BIN = SQ8_BIN
    rfb.NF4_BIN = NF4_BIN

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = load_stratified_prompts(Path(args.prompts), args.limit_per_cat)
    print(f"Strata Systems x DiT Algo 2x2 Factorial Benchmark on Apple M2 [{args.res}px, N={len(prompts)}]", flush=True)

    # Group by (dit_bin, kernel) so each binary is loaded ONCE in persistent --serve mode!
    groups = {}
    for cfg in CONFIGS:
        groups.setdefault((cfg[1], cfg[2]), []).append(cfg)

    all_timings = {}
    for (dit_bin, kernel), cfgs in groups.items():
        # Skip loading binary if every config in this group already has all PNGs + timings on disk!
        group_done = True
        for name, _, _, _, _, _, _, _ in cfgs:
            cdir = out_root / name
            t_file = cdir / "timings.json"
            if not t_file.exists():
                group_done = False; break
            tm = json.loads(t_file.read_text())
            if not all((cdir / f"{it['id']}.png").exists() and it["id"] in tm for it in prompts):
                group_done = False; break
        if group_done:
            print(f"\n=== Skipping already-completed group ({Path(dit_bin).name}, kernel={kernel}) ===", flush=True)
            for name, _, _, _, _, _, _, label in cfgs:
                timings = json.loads((out_root / name / "timings.json").read_text())
                avg_tot = sum(v["total_s"] for v in timings.values()) / len(timings)
                avg_dit = sum(v["dit_s"] for v in timings.values()) / len(timings)
                avg_enc = sum(v["encode_s"] for v in timings.values()) / len(timings)
                all_timings[name] = {
                    "label": label, "size_gb": round(os.path.getsize(dit_bin) / 1e9, 2),
                    "total_s": round(avg_tot, 2), "dit_s": round(avg_dit, 2), "encode_s": round(avg_enc, 2),
                }
            continue

        print(f"\n=== Starting iris_compiled ({Path(dit_bin).name}, kernel={kernel}) ===", flush=True)
        runner = IrisRunner(use_sq8=True, dit_bin=dit_bin, sq4_kernel=kernel)
        # 1 warmup run (untimed) so Metal pipelines & resident buffers are warm
        warm_p = str(out_root / "_warmup.png")
        runner.set_env("IRIS_TXT_TRIM", "128")
        runner.set_env("IRIS_TROUGH_MODE", "0")
        runner.set_env("IRIS_LR_SGL19", "0")
        runner.set_env("IRIS_LR_WIN", "0")
        _ = runner.run(prompts[0]["prompt"], 777, 2, args.res, args.res, warm_p)

        for name, _, _, steps, txt, trough, sgl19, label in cfgs:
            cdir = out_root / name
            cdir.mkdir(parents=True, exist_ok=True)
            t_file = cdir / "timings.json"
            timings = json.loads(t_file.read_text()) if t_file.exists() else {}
            runner.set_env("IRIS_TXT_TRIM", str(txt))
            runner.set_env("IRIS_TROUGH_MODE", str(trough))
            runner.set_env("IRIS_LR_SGL19", str(sgl19))
            runner.set_env("IRIS_LR_WIN", "0")
            print(f"\n>>> [{name}] {label}", flush=True)
            for item in prompts:
                pid = item["id"]
                out_png = cdir / f"{pid}.png"
                if out_png.exists() and pid in timings:
                    continue
                tm = runner.run(item["prompt"], item["seed"], steps, args.res, args.res, str(out_png))
                timings[pid] = tm
                t_file.write_text(json.dumps(timings, indent=2))
                print(f"  {pid:28s}: total={tm['total_s']:5.2f}s (enc={tm['encode_s']:4.2f}s dit={tm['dit_s']:5.2f}s vae={tm['vae_s']:4.2f}s)", flush=True)
            avg_tot = sum(v["total_s"] for v in timings.values()) / len(timings)
            avg_dit = sum(v["dit_s"] for v in timings.values()) / len(timings)
            avg_enc = sum(v["encode_s"] for v in timings.values()) / len(timings)
            all_timings[name] = {
                "label": label, "size_gb": round(os.path.getsize(dit_bin) / 1e9, 2),
                "total_s": round(avg_tot, 2), "dit_s": round(avg_dit, 2), "encode_s": round(avg_enc, 2),
            }
            print(f"  ==> [{name}] AVG total={avg_tot:.2f}s | dit={avg_dit:.2f}s | enc={avg_enc:.2f}s", flush=True)
        runner.close()

    # Score every config against 0_ref_int8_dense using benchmarks/eval_metrics.py!
    venv_py = os.environ.get("EVAL_PYTHON", sys.executable)
    eval_py = str(Path(__file__).resolve().parent / "eval_metrics.py")
    ref_dir = str(out_root / "0_ref_int8_dense")
    summary = {}
    for name, _, _, _, _, _, _, label in CONFIGS:
        cand_dir = str(out_root / name)
        out_json = str(out_root / f"metrics_{name}.json")
        if name == "0_ref_int8_dense":
            summary[name] = {**all_timings[name], "lpips": 0.0, "ssim": 1.0, "psnr": 99.9, "clip_imgsim": 1.0, "face_lpips": 0.0, "face_ssim": 1.0, "ocr_cer": 0.0}
            continue
        r = subprocess.run(
            [venv_py, eval_py, "--ref-dir", ref_dir, "--cand-dir", cand_dir,
             "--prompts", args.prompts, "--label", name, "--out-json", out_json],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            print(f"Eval error for {name}:", r.stderr[-500:], flush=True)
            raise RuntimeError(f"eval_metrics failed for {name}")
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

    t_ref = summary["0_ref_int8_dense"]["total_s"]
    d_ref = summary["0_ref_int8_dense"]["dit_s"]
    print("\n" + "=" * 124)
    print(f"{'Config':22s} | {'Size':>5s} | {'Total':>6s} | {'Spd':>5s} | {'DiT':>6s} | {'DiTSpd':>6s} | {'LPIPS↓':>6s} | {'SSIM↑':>6s} | {'PSNR↑':>6s} | {'CLIPSim↑':>8s} | {'FaceLP↓':>7s} | {'CER↓':>5s}")
    print("-" * 124)
    for name, _, _, _, _, _, _, _ in CONFIGS:
        v = summary[name]
        print(f"{name:22s} | {v['size_gb']:4.2f}G | {v['total_s']:5.2f}s | {t_ref/v['total_s']:4.2f}x | {v['dit_s']:5.2f}s | {d_ref/v['dit_s']:5.2f}x | {v['lpips']:6.4f} | {v['ssim']:6.4f} | {v['psnr']:6.2f} | {v['clip_imgsim']:8.4f} | {v['face_lpips']:7.4f} | {v['ocr_cer']:5.3f}")
    print("=" * 124)
    (out_root / "summary_strata_combo.json").write_text(json.dumps(summary, indent=2))
    print("Saved ->", out_root / "summary_strata_combo.json", flush=True)


if __name__ == "__main__":
    main()
