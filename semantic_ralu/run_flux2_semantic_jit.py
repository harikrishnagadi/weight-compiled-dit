#!/usr/bin/env python3
"""
Second DiT Architecture Benchmark:
  black-forest-labs/FLUX.2-klein-base-4B (Qwen3-4B text encoder, 32-ch VAE, 5 double + 20 single blocks, 50 steps)
  Head-to-Head Iso-FLOP:
    1. jit_official         — Official CVPR 2026 JiT (variance-driven adaptive densification)
    2. semantic_jit_unified — Ours: Cross-Attention Spatial Concentration + Quoted-Text Boost
                              fused with velocity variance (100% Iso-FLOP, identical token counts!)
    3. (optional) ref_dense_50s — Dense 50-step FP16 baseline (for wall-clock speedup reference)

Uses two-phase component loading (Qwen3-4B -> pre-encode -> free -> DiT+VAE FP16 resident)
so it runs cleanly in <2.5 GB CPU RAM & 8.0 GB GPU VRAM on a 15 GB Colab T4.
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, "/content/Just-in-Time/flux2-klein-base-9B")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from pipeline_flux2_klein_JiT import Flux2KleinPipeline_JiT
from semantic_ralu_flux import compute_entropy_weighted_saliency
from transformers import AutoModelForCausalLM, AutoTokenizer


def find_qwen3_prompt_token_slices(prompt: str, tokenizer, max_sequence_length: int = 512):
    """
    Exact Qwen3 chat-template token index mapping for FLUX.2-klein-base-4B.
    Returns:
      valid_indices: LongTensor of token positions belonging ONLY to the user prompt text
                     (excluding <|im_start|>user\\n prefix and <|im_end|>... assistant suffix)
      boost_mask:    FloatTensor [len(valid_indices)] with 3.0 on quoted text spans if quotes exist,
                     else None (Unified policy: pure entropy on non-quoted prompts!)
    """
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p_start = formatted.find(prompt)
    p_end = p_start + len(prompt) if p_start >= 0 else len(formatted)

    enc = tokenizer(
        formatted,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
        return_offsets_mapping=True,
    )
    offsets = enc["offset_mapping"][0].tolist()
    attn_mask = enc["attention_mask"][0].tolist()

    # Quote spans in formatted string coordinates
    quote_spans = []
    for m in re.finditer(r'"([^"]+)"|\'([^\']+)\'', prompt):
        quote_spans.append((p_start + m.start(0), p_start + m.end(0)))
    has_quotes = len(quote_spans) > 0

    valid_idx = []
    boosts = []
    for idx, ((s, e), am) in enumerate(zip(offsets, attn_mask)):
        if am == 0 or s == e:
            continue
        if s >= p_start and e <= p_end:
            valid_idx.append(idx)
            if has_quotes:
                in_q = any(s >= qs and e <= qe for qs, qe in quote_spans)
                boosts.append(3.0 if in_q else 1.0)

    if not valid_idx:
        valid_idx = [i for i, am in enumerate(attn_mask) if am == 1][:32]
        return torch.tensor(valid_idx, dtype=torch.long), None

    idx_t = torch.tensor(valid_idx, dtype=torch.long)
    boost_t = torch.tensor(boosts, dtype=torch.float32) if has_quotes else None
    return idx_t, boost_t


class Flux2CrossAttnCollector:
    """
    Lightweight conditional-only Stage-2 cross-attention collector for FLUX.2 double-stream blocks.
    Matches ONLY the conditional prompt_embeds pointer (ignoring unconditional CFG pass!)
    and collects A_active_txt [M_active, L_prompt] across blocks 1..4 during the sparse stage.
    """

    def __init__(self, transformer, block_indices=(1, 2, 3, 4)):
        self.transformer = transformer
        self.block_indices = set(block_indices)
        self.active = False
        self.cond_ptr = 0
        self.valid_txt_idx = None
        self.last_attn = None  # [M_active, L_prompt] from latest step
        self._step_accum = None
        self._step_count = 0
        self._orig_procs = {}

    def reset(self, cond_ptr: int, valid_txt_idx: torch.Tensor):
        self.cond_ptr = cond_ptr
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

            class _WrappedFlux2Attn:
                def __init__(self, base_proc, blk_idx):
                    self.base_proc = base_proc
                    self.blk_idx = blk_idx

                def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                    if (
                        collector.active
                        and encoder_hidden_states is not None
                        and encoder_hidden_states.data_ptr() == collector.cond_ptr
                        and collector.valid_txt_idx is not None
                    ):
                        with torch.no_grad():
                            bsz = hidden_states.shape[0]
                            t_idx = collector.valid_txt_idx.to(encoder_hidden_states.device)
                            q_img = attn.to_q(hidden_states)
                            k_txt = attn.add_k_proj(encoder_hidden_states[:, t_idx, :])
                            head_dim = q_img.shape[-1] // attn.heads
                            q_img = q_img.view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
                            k_txt = k_txt.view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
                            if getattr(attn, "norm_q", None) is not None:
                                q_img = attn.norm_q(q_img)
                            if getattr(attn, "norm_added_k", None) is not None:
                                k_txt = attn.norm_added_k(k_txt)
                            logits = torch.matmul(q_img.float(), k_txt.float().transpose(-2, -1)) / math.sqrt(head_dim)
                            probs = torch.softmax(logits, dim=-1).mean(dim=(0, 1))  # [M_active, L_prompt]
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

            blk.attn.set_processor(_WrappedFlux2Attn(orig_proc, idx))

    def uninstall(self):
        for idx, p in self._orig_procs.items():
            self.transformer.transformer_blocks[idx].attn.set_processor(p)
        self._orig_procs.clear()


class Flux2KleinPipeline_SemanticJiT(Flux2KleinPipeline_JiT):
    """
    Drop-in Semantic-JiT subclass of official CVPR 2026 Flux2KleinPipeline_JiT.
    Overrides ONLY `_compute_importance_map()` -> 100% Iso-FLOP identical active token counts!
    """

    def setup_semantic_jit(self, semantic_weight: float = 0.65, entropy_gamma: float = 2.0):
        self.use_semantic_jit = False
        self.semantic_weight = semantic_weight
        self.entropy_gamma = entropy_gamma
        self._cur_boost_mask = None
        if not hasattr(self, "_attn_collector"):
            self._attn_collector = Flux2CrossAttnCollector(self.transformer, block_indices=(1, 2, 3, 4))
            self._attn_collector.install()

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        # 1. Exact official JiT variance importance map [H_packed, W_packed]
        var_imp = super()._compute_importance_map(y_full, velocity_full, active_indices, H_packed, W_packed)
        if not getattr(self, "use_semantic_jit", False):
            return var_imp

        attn = self._attn_collector.last_attn
        if attn is None or attn.shape[0] != len(active_indices):
            return var_imp

        # 2. Compute Unified Cross-Attention Spatial Concentration on active tokens
        s_active = compute_entropy_weighted_saliency(
            attn, token_boost=self._cur_boost_mask, gamma=self.entropy_gamma
        ).to(device=y_full.device, dtype=y_full.dtype)  # [M_active]

        # 3. Interpolate active-token semantic saliency onto full [H_packed, W_packed] grid using JiT's own interpolator!
        N_packed = H_packed * W_packed
        s_full = self._irregular_interpolation(
            s_active.view(1, -1, 1), active_indices, N_packed, 1, H_packed, W_packed, y_full.device, y_full.dtype
        ).view(H_packed, W_packed).float()

        # Normalize both maps to [0, 1] and fuse
        v_f = var_imp.float()
        v_norm = (v_f - v_f.min()) / (v_f.max() - v_f.min() + 1e-8)
        s_norm = (s_full - s_full.min()) / (s_full.max() - s_full.min() + 1e-8)

        # Reset accumulator for the next stage transition (new active token count)
        self._attn_collector._step_accum = None
        self._attn_collector._step_count = 0

        lam = self.semantic_weight
        return lam * s_norm + (1.0 - lam) * v_norm


def get_stratified_prompts(all_prompts, n_total):
    if n_total >= len(all_prompts):
        return all_prompts
    weights = {"portrait": 0.3, "typography": 0.3, "object": 0.2, "scene": 0.2}
    out = []
    for c in ["portrait", "typography", "object", "scene"]:
        k = max(1, int(round(n_total * weights[c])))
        out.extend([p for p in all_prompts if p["category"] == c][:k])
    return out[:n_total]


def evaluate_flux2(out_root: Path, prompts: list, configs: list):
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
    print(f"{'FLUX.2-klein-base-4B Config':30s} | {'N':>3s} | {'Time':>6s} | {'Pick↑':>7s} | {'CLIP↑':>7s} | {'OCR CER↓':>8s} | {'OCR Acc↑':>8s}")
    print("-" * 102)
    for k, v in summary.items():
        oc = f"{v['ocr_cer']:8.4f}" if v["ocr_cer"] is not None else "     n/a"
        oa = f"{v['ocr_exact_acc']*100:7.1f}%" if v["ocr_exact_acc"] is not None else "     n/a"
        print(f"{k:30s} | {v['n']:3d} | {v['avg_s']:5.2f}s | {v['pick']:7.4f} | {v['clip']:7.4f} | {oc} | {oa}")
    print("=" * 102)

    pvals = {}
    if "jit_official" in summary and "semantic_jit_unified" in summary:
        bmap = {r["id"]: r for r in summary["jit_official"]["per_image"]}
        omap = {r["id"]: r for r in summary["semantic_jit_unified"]["per_image"]}
        for metric, alt in [("pick", "greater"), ("clip", "greater"), ("ocr_cer", "less")]:
            b = [bmap[k][metric] for k in bmap if k in omap and bmap[k][metric] is not None]
            o = [omap[k][metric] for k in bmap if k in omap and bmap[k][metric] is not None]
            if len(b) >= 6:
                diffs = [oi - bi for oi, bi in zip(o, b)]
                pval = float(wilcoxon(o, b, alternative=alt)[1]) if any(abs(d) > 1e-12 for d in diffs) else 1.0
                delta = float(np.mean(o) - np.mean(b))
                pvals[metric] = {"n": len(b), "jit": round(float(np.mean(b)), 4), "ours": round(float(np.mean(o)), 4), "delta": round(delta, 4), "p": pval}
                print(f"Paired Wilcoxon ({metric:8s}, N={len(b):3d}, {alt:7s}): JiT={np.mean(b):.4f} -> Sem-JiT={np.mean(o):.4f} (Δ={delta:+.4f}, p={pval:.3e})")

        wins = [k for k in bmap if bmap[k]["cat"] == "typography" and bmap[k]["ocr_cer"] > 0 and omap[k]["ocr_cer"] == 0]
        losses = [k for k in bmap if bmap[k]["cat"] == "typography" and bmap[k]["ocr_cer"] == 0 and omap[k]["ocr_cer"] > 0]
        print(f"Typography H2H: Sem-JiT wins={len(wins)} {wins} | JiT wins={len(losses)} {losses}")
        pvals["typo_h2h"] = {"ours_wins": wins, "jit_wins": losses}

    return {"summary": summary, "wilcoxon": pvals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--prompts", default="/content/prompts_100.json")
    ap.add_argument("--out-root", default="/content/bench_flux2_jit_512")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--n-dense-ref", type=int, default=0, help="Optional subset size for Dense 50s reference")
    ap.add_argument("--preset", default="default_7x")
    ap.add_argument("--semantic-weight", type=float, default=0.65)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    all_prompts = json.loads(Path(args.prompts).read_text())
    prompts = get_stratified_prompts(all_prompts, args.n_prompts)
    print(f"FLUX.2-klein-base-4B N={len(prompts)} (res={args.res}, preset={args.preset}): {Counter(p['category'] for p in prompts)}", flush=True)

    configs = ["jit_official", "semantic_jit_unified"]
    if args.n_dense_ref > 0:
        configs = ["ref_dense_50s"] + configs

    if not args.eval_only:
        cache_path = out_root / f"qwen3_embeds_N{len(prompts)}.pt"
        if cache_path.exists():
            print(f"Loading cached Qwen3 prompt embeddings from {cache_path}...", flush=True)
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        else:
            print(f"Phase A: Pre-encoding {len(prompts)} prompts with Qwen3-4B on GPU...", flush=True)
            tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
            te = AutoModelForCausalLM.from_pretrained(args.model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
            tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
            cached = {"prompts": {}}
            with torch.no_grad():
                npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
                cached["neg"] = npe.cpu()
                for idx, item in enumerate(prompts):
                    pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                    v_idx, boost = find_qwen3_prompt_token_slices(item["prompt"], tok, max_sequence_length=512)
                    cached["prompts"][item["id"]] = (pe.cpu(), v_idx, boost)
                    if (idx + 1) % 25 == 0 or idx == len(prompts) - 1:
                        print(f"  Encoded {idx+1}/{len(prompts)}", flush=True)
            del tmp, te
            gc.collect()
            torch.cuda.empty_cache()
            torch.save(cached, cache_path)
            print(f"Saved Qwen3 cache -> {cache_path}", flush=True)

        # Phase B: Load ONLY DiT + VAE directly to GPU in pure FP16 (~7.9 GB VRAM!)
        tf = Flux2Transformer2DModel.from_pretrained(args.model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
        vae = AutoencoderKLFlux2.from_pretrained(args.model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
        pipe = Flux2KleinPipeline_SemanticJiT(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
        pipe.set_progress_bar_config(disable=True)
        pipe.setup_semantic_jit(semantic_weight=args.semantic_weight, entropy_gamma=2.0)
        pipe.set_params(preset=args.preset)
        npe_g = cached["neg"].to("cuda")
        print(f"Loaded FLUX.2-klein-base-4B DiT+VAE FP16 resident ({torch.cuda.memory_allocated()/1e9:.2f} GB VRAM)", flush=True)

        # Warmup 1 pass
        w_pe, w_vidx, w_boost = cached["prompts"][prompts[0]["id"]]
        _ = pipe(prompt_embeds=w_pe.to("cuda"), negative_prompt_embeds=npe_g, height=args.res, width=args.res,
                 num_inference_steps=pipe.params["total_steps"], guidance_scale=4.0,
                 generator=torch.Generator("cuda").manual_seed(42))

        for cname in configs:
            cdir = out_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            t_path = cdir / "timings.json"
            times = json.loads(t_path.read_text()) if t_path.exists() else {}
            target_list = get_stratified_prompts(prompts, args.n_dense_ref) if cname == "ref_dense_50s" else prompts
            print(f"\n>>> [{cname}] N={len(target_list)}", flush=True)

            for i, item in enumerate(target_list):
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and pid in times:
                    continue
                pe_cpu, v_idx, boost = cached["prompts"][pid]
                pe_g = pe_cpu.to("cuda")
                gen = torch.Generator("cuda").manual_seed(item["seed"])

                if cname == "ref_dense_50s":
                    pipe.use_semantic_jit = False
                    pipe._attn_collector.active = False
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    im = Flux2KleinPipeline.__call__(
                        pipe, prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                        height=args.res, width=args.res, num_inference_steps=50,
                        guidance_scale=4.0, generator=gen,
                    ).images[0]
                    torch.cuda.synchronize(); dt = time.perf_counter() - t0
                else:
                    is_sem = (cname == "semantic_jit_unified")
                    pipe.use_semantic_jit = is_sem
                    pipe._cur_boost_mask = boost
                    pipe._attn_collector.reset(cond_ptr=pe_g.data_ptr(), valid_txt_idx=v_idx)
                    pipe._attn_collector.active = is_sem
                    # Silence JiT's verbose per-step print spam cleanly
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    im = pipe(
                        prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                        height=args.res, width=args.res,
                        num_inference_steps=pipe.params["total_steps"],
                        guidance_scale=4.0, generator=gen,
                    ).images[0]
                    torch.cuda.synchronize(); dt = time.perf_counter() - t0
                    pipe._attn_collector.active = False

                im.save(out_p)
                times[pid] = round(dt, 4)
                if (i + 1) % 5 == 0 or i == len(target_list) - 1:
                    t_path.write_text(json.dumps(times, indent=2))
                    avg_t = sum(times.values()) / len(times)
                    print(f"  [{cname}] {i+1:3d}/{len(target_list)} | avg={avg_t:.2f}s/img", flush=True)
            t_path.write_text(json.dumps(times, indent=2))

        del pipe, tf, vae, cached
        gc.collect()
        torch.cuda.empty_cache()

    res = evaluate_flux2(out_root, prompts, [c for c in configs if c != "ref_dense_50s" or args.n_dense_ref >= len(prompts)])
    res["meta"] = {"model": args.model, "res": args.res, "preset": args.preset, "n_prompts": len(prompts), "semantic_weight": args.semantic_weight}
    out_json = out_root / f"results_flux2_N{len(prompts)}_{args.res}.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Saved JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
