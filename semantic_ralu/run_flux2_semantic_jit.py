#!/usr/bin/env python3
"""
Second DiT Architecture Benchmark (100% Zero-Regex, Zero-Dictionary, Exact Deterministic Control):
  black-forest-labs/FLUX.2-klein-base-4B (Qwen3-4B LLM encoder, 32-ch VAE, 5 double + 20 single blocks)

Head-to-Head Iso-FLOP (identical active token counts & identical initial Stage-2 anchor grid):
  1. jit_official    — Official CVPR 2026 JiT (variance-driven adaptive densification)
  2. sem_jit_raw_max — Ours: 1-line Joint-MMDiT Semantic Saliency
                         S(x) = max_j [ (1 - H(p_j)/log M)^gamma * max_h A_joint[h, x, j] ]
                       using true joint MMDiT softmax over [K_txt; K_img] with RoPE + head-max,
                       with ZERO regex, ZERO quote parsing, and ZERO dictionaries.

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
from diffusers.models.embeddings import apply_rotary_emb
from pipeline_flux2_klein_JiT import Flux2KleinPipeline_JiT
from semantic_ralu_flux import compute_joint_mmdit_saliency
from transformers import AutoModelForCausalLM, AutoTokenizer


def find_qwen3_prompt_token_indices(prompt: str, tokenizer, max_sequence_length: int = 512) -> torch.Tensor:
    """
    Returns LongTensor of Qwen3 chat-template token positions belonging ONLY to the user prompt text
    (excluding <|im_start|>user\\n prefix and <|im_end|>... assistant suffix). No quote/regex parsing.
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

    valid_idx = [
        idx
        for idx, ((s, e), am) in enumerate(zip(offsets, attn_mask))
        if am == 1 and s < e and s >= p_start and e <= p_end
    ]
    if not valid_idx:
        valid_idx = [i for i, am in enumerate(attn_mask) if am == 1][:32]
    return torch.tensor(valid_idx, dtype=torch.long)


class Flux2JointCrossAttnCollector:
    """
    Collects TRUE Joint MMDiT Image->Text attention with RoPE + head-max
    ONLY on conditional CFG passes and ONLY on late double-stream blocks (2, 3, 4).
    """

    def __init__(self, transformer, block_indices=(2, 3, 4)):
        self.transformer = transformer
        self.block_indices = set(block_indices)
        self.active = False
        self.is_cond_pass = False
        self.cond_sig_pos = 0
        self.cond_sig = None
        self.valid_txt_idx = None
        self.last_attn = None  # [M_active, L_prompt]
        self._step_accum = None
        self._step_count = 0
        self._orig_procs = {}
        self._pre_hook_handle = None

    def reset(self, cond_embeds: torch.Tensor, valid_txt_idx: torch.Tensor):
        p0 = int(valid_txt_idx[0].item())
        self.cond_sig_pos = p0
        self.cond_sig = cond_embeds[0, p0, :8].detach().float().cpu()
        self.is_cond_pass = False
        self.valid_txt_idx = valid_txt_idx
        self.last_attn = None
        self._step_accum = None
        self._step_count = 0

    def install(self):
        collector = self

        def _pre_hook(module, args, kwargs):
            ehs = kwargs.get("encoder_hidden_states", None)
            if ehs is None or collector.cond_sig is None:
                collector.is_cond_pass = False
                return
            sig = ehs[0, collector.cond_sig_pos, :8].detach().float().cpu()
            collector.is_cond_pass = bool((sig - collector.cond_sig).abs().max().item() < 1e-2)

        self._pre_hook_handle = self.transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)

        for idx, blk in enumerate(self.transformer.transformer_blocks):
            if idx not in self.block_indices:
                continue
            orig_proc = blk.attn.processor
            self._orig_procs[idx] = orig_proc

            class _WrappedJointAttn:
                def __init__(self, base_proc):
                    self.base_proc = base_proc

                def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
                    if (
                        collector.active
                        and collector.is_cond_pass
                        and encoder_hidden_states is not None
                        and collector.valid_txt_idx is not None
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
                            probs = torch.softmax(logits, dim=-1)[0, :, :, t_idx].amax(dim=0)  # [M_active, L_prompt]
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

            blk.attn.set_processor(_WrappedJointAttn(orig_proc))

    def uninstall(self):
        if self._pre_hook_handle is not None:
            self._pre_hook_handle.remove()
            self._pre_hook_handle = None
        for idx, p in self._orig_procs.items():
            self.transformer.transformer_blocks[idx].attn.set_processor(p)
        self._orig_procs.clear()


class Flux2KleinPipeline_SemanticJiT(Flux2KleinPipeline_JiT):
    """
    Drop-in Zero-Regex Joint-MMDiT Semantic-JiT subclass of official CVPR 2026 Flux2KleinPipeline_JiT.
    Overrides ONLY `_compute_importance_map()` -> 100% Iso-FLOP identical active token counts!
    """

    def setup_semantic_jit(self, semantic_weight: float = 0.65, entropy_gamma: float = 2.0):
        self.use_semantic_jit = False
        self.semantic_weight = semantic_weight
        self.entropy_gamma = entropy_gamma
        if not hasattr(self, "_attn_collector"):
            self._attn_collector = Flux2JointCrossAttnCollector(self.transformer, block_indices=(2, 3, 4))
            self._attn_collector.install()

    def _compute_importance_map(self, y_full, velocity_full, active_indices, H_packed, W_packed):
        var_imp = super()._compute_importance_map(y_full, velocity_full, active_indices, H_packed, W_packed)
        if not getattr(self, "use_semantic_jit", False):
            return var_imp

        attn = self._attn_collector.last_attn
        assert attn is not None and attn.shape[0] == len(active_indices), (
            f"Joint MMDiT hook failed! attn={None if attn is None else tuple(attn.shape)}, active={len(active_indices)}"
        )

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

        self._attn_collector._step_accum = None
        self._attn_collector._step_count = 0

        lam = self.semantic_weight
        return lam * s_norm + (1.0 - lam) * v_norm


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

    if "jit_official" in summary and "sem_jit_raw_max" in summary:
        bmap = {r["id"]: r for r in summary["jit_official"]["per_image"]}
        omap = {r["id"]: r for r in summary["sem_jit_raw_max"]["per_image"]}
        for metric in ["pick", "clip", "ocr_cer"]:
            b = [bmap[k][metric] for k in bmap if k in omap and bmap[k][metric] is not None]
            o = [omap[k][metric] for k in bmap if k in omap and bmap[k][metric] is not None]
            nz = [oi - bi for oi, bi in zip(o, b) if abs(oi - bi) > 1e-12]
            p2 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            print(f"2-sided Wilcoxon ({metric:8s}, N={len(b):3d}): {np.mean(b):.4f} -> {np.mean(o):.4f} (p={p2:.4f})")
    return {"summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--prompts", default="/content/prompts_100.json")
    ap.add_argument("--out-root", default="/content/ablate_zero_regex_flux2")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--preset", default="default_7x")
    ap.add_argument("--semantic-weight", type=float, default=0.65)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(args.prompts).read_text())
    configs = ["jit_official", "sem_jit_raw_max"]

    if not args.eval_only:
        cache_path = out_root / f"qwen3_N{len(prompts)}.pt"
        tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        else:
            te = AutoModelForCausalLM.from_pretrained(
                args.model, subfolder="text_encoder", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
            )
            tmp = Flux2KleinPipeline(vae=None, text_encoder=te, tokenizer=tok, transformer=None, scheduler=None)
            cached = {"prompts": {}}
            with torch.no_grad():
                npe, _ = tmp.encode_prompt("", device="cuda", max_sequence_length=512)
                cached["neg"] = npe.cpu()
                for item in prompts:
                    pe, _ = tmp.encode_prompt(item["prompt"], device="cuda", max_sequence_length=512)
                    v_idx = find_qwen3_prompt_token_indices(item["prompt"], tok, max_sequence_length=512)
                    cached["prompts"][item["id"]] = (pe.cpu(), v_idx)
            del tmp, te
            gc.collect()
            torch.cuda.empty_cache()
            torch.save(cached, cache_path)

        tf = Flux2Transformer2DModel.from_pretrained(
            args.model, subfolder="transformer", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
        )
        vae = AutoencoderKLFlux2.from_pretrained(
            args.model, subfolder="vae", dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
        )
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
        pipe = Flux2KleinPipeline_SemanticJiT(vae=vae, text_encoder=None, tokenizer=tok, transformer=tf, scheduler=sched)
        pipe.set_progress_bar_config(disable=True)
        pipe.setup_semantic_jit(semantic_weight=args.semantic_weight, entropy_gamma=args.gamma)
        pipe.set_params(preset=args.preset)
        npe_g = cached["neg"].to("cuda")

        for cname in configs:
            cdir = out_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            t_path = cdir / "timings.json"
            times = json.loads(t_path.read_text()) if t_path.exists() else {}
            is_sem = (cname == "sem_jit_raw_max")
            pipe.use_semantic_jit = is_sem

            for item in prompts:
                pid = item["id"]
                out_p = cdir / f"{pid}.png"
                if out_p.exists() and pid in times:
                    continue
                pe_cpu, v_idx = cached["prompts"][pid][0], cached["prompts"][pid][1]
                pe_g = pe_cpu.to("cuda")
                # Deterministic global RNG seed -> identical Stage-2 anchor grid for JiT & Semantic-JiT
                np.random.seed(item["seed"])
                torch.manual_seed(item["seed"])
                pipe._attn_collector.reset(cond_embeds=pe_g, valid_txt_idx=v_idx)
                pipe._attn_collector.active = is_sem
                torch.cuda.synchronize(); t0 = time.perf_counter()
                im = pipe(
                    prompt_embeds=pe_g, negative_prompt_embeds=npe_g,
                    height=args.res, width=args.res, num_inference_steps=pipe.params["total_steps"],
                    guidance_scale=4.0, generator=torch.Generator("cuda").manual_seed(item["seed"]),
                ).images[0]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                pipe._attn_collector.active = False
                im.save(out_p)
                times[pid] = round(dt, 4)
            t_path.write_text(json.dumps(times, indent=2))

        del pipe, tf, vae, cached
        gc.collect()
        torch.cuda.empty_cache()

    res = evaluate_flux2(out_root, prompts, configs)
    out_json = out_root / f"results_flux2_N{len(prompts)}_{args.res}.json"
    out_json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
