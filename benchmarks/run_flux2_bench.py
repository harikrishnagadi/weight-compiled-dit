#!/usr/bin/env python3
"""
Reproducible 16-prompt Quantitative Benchmark Runner for Track 1: FLUX.2-klein-4B.
Runs iris_compiled in persistent --serve mode across:
  1. ref_int8_dense   : Lossless INT8 DiT, 4 steps, txt=512 (Reference)
  2. int8_tierA       : Lossless INT8 DiT, 4 steps, txt=128 + TroughReuse + sgl19-r512
  3. int8_tierB       : Lossless INT8 DiT, 3 steps, txt=128 + TroughReuse + sgl19-r512
  4. int8_tierC       : Lossless INT8 DiT, 2 steps, txt=128 + sgl19-r512
  5. sq4_4bit_ablation: 4-bit (.sq4) DiT, 4 steps, txt=128 + TroughReuse + sgl19-r512 (Face-LPIPS ablation)
"""
import argparse
import json
import os
import re
import subprocess
import time

WEB_DIR = "/Volumes/SSD/cpugen/webui"
IRIS_BIN = os.path.join(WEB_DIR, "iris_compiled")
MODEL_DIR = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b"
LR_BIN = os.path.join(WEB_DIR, "flux_klein_4b_compiled_lr.bin")
SQ8_BIN = os.path.join(WEB_DIR, "flux_klein_4b_dit.sq8")
NF4_BIN = os.path.join(WEB_DIR, "flux_klein_4b_dit.nf4")


class IrisRunner:
    def __init__(self, use_sq8=True, dit_bin=None, sq4_kernel="mps16"):
        env = os.environ.copy()
        env["IRIS_SQ4"] = "1"
        env["IRIS_DIT_BF16"] = "0"
        env["IRIS_SQ8"] = "1" if (use_sq8 or dit_bin) else "0"
        if dit_bin:
            env["IRIS_DIT_SQ8"] = dit_bin
        elif use_sq8:
            env["IRIS_DIT_SQ8"] = SQ8_BIN
        env["IRIS_SQ4_KERNEL"] = sq4_kernel
        env["IRIS_LR_BIN"] = LR_BIN
        self.proc = subprocess.Popen(
            [IRIS_BIN, "-d", MODEL_DIR, "--serve", "--no-license-info"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris_compiled failed to start")
            if "SERVE READY" in line:
                break

    def set_env(self, k, v):
        cmd = f"UNSET {k}\n" if (v is None or v == "") else f"SET {k}={v}\n"
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris died on SET")
            if "SET OK" in line:
                return

    def run(self, prompt, seed, steps, width, height, out_path):
        clean = prompt.replace("\t", " ").replace("\n", " ").strip()
        t0 = time.time()
        self.proc.stdin.write(f"{seed}\t{steps}\t{width}\t{height}\t{out_path}\t{clean}\n")
        self.proc.stdin.flush()
        enc_s = vae_s = dbl_ms = sgl_ms = total_s = 0.0
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris died mid-run")
            s = line.strip()
            m = re.search(r"Encoding text\.\.\. done \(([0-9.]+)s\)", s)
            if m: enc_s = float(m.group(1))
            m = re.search(r"Decoding image\.\.\. done \(([0-9.]+)s\)", s)
            if m: vae_s = float(m.group(1))
            m = re.search(r"STEP_TIMING double=([0-9.]+) single=([0-9.]+)", s)
            if m:
                dbl_ms += float(m.group(1))
                sgl_ms += float(m.group(2))
            m = re.search(r"SERVE DONE (\d+) ([0-9.]+)", s)
            if m:
                total_s = float(m.group(2))
                break
        wall = time.time() - t0
        return {
            "encode_s": round(enc_s, 3),
            "dit_s": round((dbl_ms + sgl_ms) / 1000.0, 3),
            "vae_s": round(vae_s, 3),
            "total_s": round(total_s if total_s > 0 else wall, 3),
        }

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


CONFIGS = {
    "ref_int8_dense":    {"mode": "sq8", "steps": 4, "txt": 512, "trough": 0, "sgl19": 0, "lr_win": 0},
    "int8_tierA":        {"mode": "sq8", "steps": 4, "txt": 128, "trough": 3, "sgl19": 1, "lr_win": 0},
    "int8_tierB":        {"mode": "sq8", "steps": 3, "txt": 128, "trough": 3, "sgl19": 1, "lr_win": 0},
    "int8_tierC":        {"mode": "sq8", "steps": 2, "txt": 128, "trough": 0, "sgl19": 1, "lr_win": 0},
    "int8_lr_win_neg":   {"mode": "sq8", "steps": 4, "txt": 128, "trough": 0, "sgl19": 1, "lr_win": 1},
    "sq4_4bit_ablation": {"mode": "sq4", "steps": 4, "txt": 128, "trough": 3, "sgl19": 1, "lr_win": 0},
    "nunchaku_nf4_tierA":{"mode": "nf4", "steps": 4, "txt": 128, "trough": 3, "sgl19": 1, "lr_win": 0},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/Volumes/SSD/cpugen/weight-compiled-dit/benchmarks/prompts.json")
    ap.add_argument("--out-root", default="/Volumes/SSD/cpugen/weight-compiled-dit/benchmarks/results_flux2_512")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--limit-per-cat", type=int, default=2)
    ap.add_argument("--configs", nargs="+", default=["ref_int8_dense", "int8_tierA", "int8_tierB", "int8_tierC", "int8_lr_win_neg", "sq4_4bit_ablation"])
    args = ap.parse_args()

    with open(args.prompts) as f:
        all_prompts = json.load(f)
    by_cat = {}
    prompts = []
    for p in all_prompts:
        c = p["category"]
        by_cat.setdefault(c, 0)
        if by_cat[c] < args.limit_per_cat:
            prompts.append(p)
            by_cat[c] += 1

    # Group by quantization mode so we minimize model reloads
    for qmode in ["sq8", "sq4", "nf4"]:
        group = [c for c in args.configs if CONFIGS[c]["mode"] == qmode]
        if not group:
            continue
        print(f"\n>>> Starting iris_compiled (mode={qmode}) for {group}", flush=True)
        dit_bin = SQ8_BIN if qmode == "sq8" else (NF4_BIN if qmode == "nf4" else None)
        runner = IrisRunner(use_sq8=(qmode == "sq8"), dit_bin=dit_bin)
        try:
            for cname in group:
                cfg = CONFIGS[cname]
                out_dir = os.path.join(args.out_root, cname)
                os.makedirs(out_dir, exist_ok=True)
                runner.set_env("IRIS_TXT_TRIM", str(cfg["txt"]) if cfg["txt"] < 512 else None)
                runner.set_env("IRIS_TROUGH_MODE", str(cfg["trough"]))
                runner.set_env("IRIS_LR_SGL19", str(cfg["sgl19"]))
                runner.set_env("IRIS_LR_WIN", str(cfg["lr_win"]))
                runner.set_env("IRIS_SWIGLU_KEEP", None)

                timings = []
                for idx, p in enumerate(prompts):
                    out_p = os.path.join(out_dir, f"{p['id']}.png")
                    t = runner.run(p["prompt"], p["seed"], cfg["steps"], args.res, args.res, out_p)
                    t["id"] = p["id"]
                    timings.append(t)
                    print(f"  [{cname}] {idx+1:2d}/{len(prompts)} {p['id']:26s} | {t['total_s']:5.2f}s (enc={t['encode_s']}s dit={t['dit_s']}s vae={t['vae_s']}s)", flush=True)

                summary = {
                    "config": cname,
                    "params": cfg,
                    "res": args.res,
                    "avg_encode_s": round(sum(x["encode_s"] for x in timings) / len(timings), 3),
                    "avg_dit_s": round(sum(x["dit_s"] for x in timings) / len(timings), 3),
                    "avg_vae_s": round(sum(x["vae_s"] for x in timings) / len(timings), 3),
                    "avg_total_s": round(sum(x["total_s"] for x in timings) / len(timings), 3),
                    "per_image": timings,
                }
                with open(os.path.join(out_dir, "timings.json"), "w") as tf:
                    json.dump(summary, tf, indent=2)
                print(f"==> {cname} AVG: total={summary['avg_total_s']}s (enc={summary['avg_encode_s']}s, dit={summary['avg_dit_s']}s, vae={summary['avg_vae_s']}s)", flush=True)
        finally:
            runner.close()


if __name__ == "__main__":
    main()
