#!/usr/bin/env python3
"""
Reproducible Quantitative Benchmark Runner for Track 2: Ideogram 4.6 dev (9B Q4_K_M).
Uses persistent sd-server per configuration (avoiding Metal shader recompile overhead)
and logs exact per-stage timings (encode_s, dit_s, vae_s, total_s) across the stratified prompt set.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import threading
import time
import urllib.request

SD_SERVER_BIN = "/Volumes/SSD/cpugen/webui/sd.cpp/build/bin/sd-server"
IDEO_DIT = "/Volumes/SSD/cpugen/webui/models/ideogram46/ideogram_4.6-Q4_K_M.gguf"
IDEO_LLM = "/Volumes/SSD/cpugen/webui/models/ideogram46/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
IDEO_VAE = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b/vae/diffusion_pytorch_model.safetensors"


def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


class IdeoServer:
    def __init__(self, port=7865, trough_env=None, dit_path=IDEO_DIT):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.last_timings = {"encode_s": 0.0, "dit_s": 0.0, "vae_s": 0.0}
        self._stop = False
        env = os.environ.copy()
        if trough_env:
            env["IDEO_TROUGH"] = trough_env
        else:
            env.pop("IDEO_TROUGH", None)
        env.pop("IDEO_TRACE", None)

        cmd = [
            SD_SERVER_BIN,
            "--listen-ip", "127.0.0.1",
            "--listen-port", str(port),
            "--diffusion-model", dit_path,
            "--llm", IDEO_LLM,
            "--vae", IDEO_VAE,
            "--mmap",
            "--attn-type", "off,diffusion=flash",
            "--cfg-scale", "1.0",
            "--steps", "12",
            "--weight-residency-ttl", "600",
            "-v",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()
        t0 = time.time()
        while time.time() - t0 < 90:
            if self.proc.poll() is not None:
                raise RuntimeError(f"sd-server exited early ({self.proc.returncode})")
            try:
                st, _ = http_json(f"{self.base}/sdcpp/v1/models/status", timeout=2)
                if st == 200:
                    return
            except Exception:
                time.sleep(0.3)
        raise RuntimeError("sd-server startup timeout")

    def _reader(self):
        buf = ""
        while not self._stop:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            if ch in ("\n", "\r"):
                line = buf.strip()
                buf = ""
                m = re.search(r"encode_prompt completed in ([0-9.]+)\s*(ms|s)", line)
                if m:
                    v = float(m.group(1)) / (1000.0 if m.group(2) == "ms" else 1.0)
                    self.last_timings["encode_s"] = v
                m = re.search(r"sample completed in ([0-9.]+)\s*(ms|s)", line)
                if m:
                    v = float(m.group(1)) / (1000.0 if m.group(2) == "ms" else 1.0)
                    self.last_timings["dit_s"] = v
                m = re.search(r"vae_decode completed in ([0-9.]+)\s*(ms|s)", line)
                if m:
                    v = float(m.group(1)) / (1000.0 if m.group(2) == "ms" else 1.0)
                    self.last_timings["vae_s"] = v
            else:
                buf += ch

    def generate(self, prompt, seed, steps, width, height, out_path, cache_mode="disabled", cache_option="", scm_mask="", scm_policy_dynamic=True):
        self.last_timings = {"encode_s": 0.0, "dit_s": 0.0, "vae_s": 0.0}
        body = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "seed": int(seed),
            "batch_count": 1,
            "sample_params": {
                "sample_method": "euler",
                "scheduler": "logit_normal",
                "sample_steps": int(steps),
                "guidance": {"txt_cfg": 1.0},
            },
            "cache_mode": cache_mode,
            "cache_option": cache_option,
            "scm_mask": scm_mask,
            "scm_policy_dynamic": bool(scm_policy_dynamic),
            "output_format": "png",
        }
        t0 = time.time()
        _, resp = http_json(f"{self.base}/sdcpp/v1/img_gen", body, timeout=30)
        jid = resp["id"]
        while True:
            time.sleep(0.35)
            _, job = http_json(f"{self.base}/sdcpp/v1/jobs/{jid}", timeout=15)
            st = job.get("status", "")
            if st == "completed":
                break
            if st in ("failed", "cancelled"):
                raise RuntimeError(str(job.get("error")))
        wall = time.time() - t0
        b64 = job["result"]["images"][0]["b64_json"]
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(b64))
        return {
            "encode_s": round(self.last_timings["encode_s"], 3),
            "dit_s": round(self.last_timings["dit_s"], 3),
            "vae_s": round(self.last_timings["vae_s"], 3),
            "total_s": round(wall, 3),
        }

    def close(self):
        self._stop = True
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/Volumes/SSD/cpugen/weight-compiled-dit/benchmarks/prompts.json")
    ap.add_argument("--out-root", default="/Volumes/SSD/cpugen/weight-compiled-dit/benchmarks/results_ideogram_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--limit-per-cat", type=int, default=2, help="Prompts per category (2 -> 8 total, 4 -> all 16)")
    ap.add_argument("--config-json", required=True, help="JSON dict of config_name -> {steps, trough, cache_mode, cache_option, scm_mask}")
    args = ap.parse_args()

    with open(args.prompts) as f:
        all_prompts = json.load(f)
    # Stratified subset
    by_cat = {}
    prompts = []
    for p in all_prompts:
        c = p["category"]
        by_cat.setdefault(c, 0)
        if by_cat[c] < args.limit_per_cat:
            prompts.append(p)
            by_cat[c] += 1

    configs = json.loads(args.config_json)
    for cname, cfg in configs.items():
        out_dir = os.path.join(args.out_root, cname)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n>>> Running Ideogram 4.6 config [{cname}]: {cfg}", flush=True)
        srv = IdeoServer(trough_env=cfg.get("trough"))
        try:
            timings = []
            for idx, p in enumerate(prompts):
                out_p = os.path.join(out_dir, f"{p['id']}.png")
                t = srv.generate(
                    p["prompt"], p["seed"], cfg.get("steps", 12), args.res, args.res, out_p,
                    cache_mode=cfg.get("cache_mode", "disabled"),
                    cache_option=cfg.get("cache_option", ""),
                    scm_mask=cfg.get("scm_mask", ""),
                    scm_policy_dynamic=cfg.get("scm_policy_dynamic", True),
                )
                t["id"] = p["id"]
                timings.append(t)
                print(f"  [{cname}] {idx+1:2d}/{len(prompts)} {p['id']:26s} | {t['total_s']:6.2f}s (enc={t['encode_s']}s dit={t['dit_s']}s vae={t['vae_s']}s)", flush=True)
            summary = {
                "config": cname,
                "params": cfg,
                "res": args.res,
                "n_images": len(timings),
                "avg_encode_s": round(sum(x["encode_s"] for x in timings) / len(timings), 3),
                "avg_dit_s": round(sum(x["dit_s"] for x in timings) / len(timings), 3),
                "avg_vae_s": round(sum(x["vae_s"] for x in timings) / len(timings), 3),
                "avg_total_s": round(sum(x["total_s"] for x in timings) / len(timings), 3),
                "per_image": timings,
            }
            with open(os.path.join(out_dir, "timings.json"), "w") as tf:
                json.dump(summary, tf, indent=2)
            print(f"==> {cname} AVG: total={summary['avg_total_s']}s (dit={summary['avg_dit_s']}s)", flush=True)
        finally:
            srv.close()


if __name__ == "__main__":
    main()
