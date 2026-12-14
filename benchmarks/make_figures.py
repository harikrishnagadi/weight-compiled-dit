#!/usr/bin/env python3
"""
Generate publication-grade figures & visual contact sheets for the weight-compiled-dit repo:
  1. Ideogram 4.6 dev 34-layer weight spectrum + 34x12 activation residual-stability heatmap
  2. Speedup vs. LPIPS / Face-LPIPS Pareto curves
  3. Labeled visual comparison grids (portraits + typography + objects + scenes)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = str(Path(__file__).resolve().parent.parent)
ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)


def make_ideogram_anatomy_figure():
    spec_path = os.path.join(ROOT, "scratch/ideogram46_spectrum.json")
    trace_path = os.path.join(ROOT, "scratch/ideogram46_trace_12s.json")
    if not (os.path.exists(spec_path) and os.path.exists(trace_path)):
        print("Missing spectrum or trace json, skipping anatomy figure.")
        return

    with open(spec_path) as f:
        spec = json.load(f)
    with open(trace_path) as f:
        trace = json.load(f)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#0b0e14")
    for ax in axes:
        ax.set_facecolor("#131823")

    # Panel A: Weight Participation Ratio across depth
    layers = sorted([int(k) for k in spec.keys()])
    for comp, label, col in [
        ("attention.o", "Attn O (4608×4608)", "#60a5fa"),
        ("feed_forward.w1", "FFN Gate w1 (4608→12288)", "#34d399"),
        ("feed_forward.w2", "FFN Down w2 (12288→4608)", "#fbbf24"),
        ("feed_forward.w3", "FFN Value w3 (4608→12288)", "#f472b6"),
    ]:
        ys = [spec[str(l)][comp]["pr_rank"] for l in layers]
        axes[0].plot(layers, ys, marker="o", linewidth=2.0, markersize=5, label=label, color=col)
    axes[0].axvspan(0, 19, color="#34d399", alpha=0.08, label="Front Tower (L00–L19)")
    axes[0].set_title("A. Weight Spectral Rank (Participation Ratio)", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Transformer Layer Index (0–33)")
    axes[0].set_ylabel("Effective Rank (PR out of 4608)")
    axes[0].grid(alpha=0.18)
    axes[0].legend(fontsize=8, loc="upper left", frameon=True, facecolor="#0b0e14", edgecolor="#263044")

    # Panel B: 34x11 Step-to-Step Residual Cosine Similarity Heatmap
    nL = len(trace[0]["layers"])
    nS = len(trace) - 1
    mat = np.zeros((nL, nS))
    for s in range(nS):
        for l in range(nL):
            mat[l, s] = trace[s + 1]["layers"][l]["cos_prev"]
    im = axes[1].imshow(mat, aspect="auto", origin="upper", cmap="viridis", vmin=0.70, vmax=1.00)
    axes[1].axhline(19.5, color="#f59e0b", linestyle="--", linewidth=1.8, label="L19/L20 split")
    axes[1].set_title("B. Step-to-Step Residual Cosine cos(Δh_t, Δh_{t-1})", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("Denoising Step Transition (t-1 → t)")
    axes[1].set_ylabel("Layer Index (0–33)")
    axes[1].set_xticks(range(nS))
    axes[1].set_xticklabels([f"{i}→{i+1}" for i in range(nS)], fontsize=7.5, rotation=45)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=8.5)

    # Panel C: Per-Layer Residual Norm vs Stability
    ls = np.arange(nL)
    rel_d = [np.mean([d["layers"][l]["rel_delta"] for d in trace]) for l in ls]
    cos_m = [np.mean([d["layers"][l]["cos_prev"] for d in trace[2:11]]) for l in ls]
    ax_c = axes[2]
    ax_c2 = ax_c.twinx()
    ax_c.bar(ls, rel_d, color="#60a5fa", alpha=0.55, label="Mean ||Δh_l|| / ||h_l||")
    ax_c2.plot(ls, cos_m, color="#34d399", linewidth=2.4, marker="o", markersize=3.5, label="Mean cos_prev (steps 2–10)")
    ax_c.axvspan(-0.5, 19.5, color="#34d399", alpha=0.07)
    ax_c.axvline(19.5, color="#f59e0b", linestyle="--", linewidth=1.6)
    ax_c.set_title("C. Two-Stage Depth Anatomy (L00–L19 vs L20–L33)", fontsize=11, fontweight="bold", pad=10)
    ax_c.set_xlabel("Layer Index (0–33)")
    ax_c.set_ylabel("Relative Residual Norm", color="#60a5fa")
    ax_c2.set_ylabel("Step-to-Step Cosine Stability", color="#34d399")
    ax_c2.set_ylim(0.72, 1.02)
    ax_c.grid(alpha=0.18)
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower left", frameon=True, facecolor="#0b0e14", edgecolor="#263044")

    fig.suptitle("Ideogram 4.6 dev (9B, 34 Layers) — Weight Spectrum & Activation Residual Anatomy", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(ASSETS, "ideogram46_anatomy.png")
    plt.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def make_contact_sheet(bench_root, configs, prompt_ids, out_path, title="", cell_size=256):
    """Build a crisp dark-themed visual comparison grid with timing + metric headers."""
    pad = 10
    header_h = 46
    top_h = 42 if title else 0
    cols = len(configs)
    rows = len(prompt_ids)
    W = pad + cols * (cell_size + pad)
    H = top_h + header_h + pad + rows * (cell_size + pad)

    canvas = Image.new("RGB", (W, H), (11, 14, 20))
    draw = ImageDraw.Draw(canvas)
    try:
        font_b = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        font_s = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except Exception:
        font_b = ImageFont.load_default()
        font_s = font_b

    if title:
        draw.text((pad, 10), title, fill=(230, 236, 245), font=font_b)

    for c_idx, (cname, label, sublabel) in enumerate(configs):
        x = pad + c_idx * (cell_size + pad)
        draw.text((x + 2, top_h + 4), label, fill=(147, 197, 253), font=font_b)
        draw.text((x + 2, top_h + 24), sublabel, fill=(156, 163, 175), font=font_s)

        for r_idx, pid in enumerate(prompt_ids):
            y = top_h + header_h + pad + r_idx * (cell_size + pad)
            img_p = os.path.join(bench_root, cname, f"{pid}.png")
            if os.path.exists(img_p):
                im = Image.open(img_p).convert("RGB").resize((cell_size, cell_size), Image.BICUBIC)
                canvas.paste(im, (x, y))

    canvas.save(out_path)
    print(f"Saved {out_path}")


def make_dual_pareto_figure():
    ideo_path = os.path.join(ROOT, "benchmarks/ablation_ideogram_384/master_pareto_ideogram.json")
    flux_path = os.path.join(ROOT, "benchmarks/results_flux2_512/master_pareto_flux2.json")
    if not (os.path.exists(ideo_path) and os.path.exists(flux_path)):
        print("Missing pareto json files, skipping dual pareto figure.")
        return

    with open(ideo_path) as f:
        ideo = json.load(f)
    with open(flux_path) as f:
        flux = json.load(f)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)
    fig.patch.set_facecolor("#0b0e14")
    for row in axes:
        for ax in row:
            ax.set_facecolor("#131823")
            ax.grid(alpha=0.18, linestyle="--")

    # ---- Track 2: Ideogram 4.6 dev (384x384, N=4) ----
    ideo_map = {c["label"]: c for c in ideo["configs"]}
    ideo_groups = {
        "SOTA Temporal Cache (Baseline)": (
            ["easycache_12s", "taylorseer_12s", "spectrum_12s", "spectrum_agg_12s"],
            "#60a5fa", "o", 72,
        ),
        "Naive Step Reduction": (
            ["steps_8", "steps_6"],
            "#f87171", "X", 85,
        ),
        "Front-Tower Trough Only [Ours]": (
            ["trough_L04_20_6", "trough_L00_20_8"],
            "#fbbf24", "D", 76,
        ),
        "Temporal x Depth Composition [Ours]": (
            ["ts_x_trough_studio", "ts_x_trough_champ", "spec_x_trough_champ", "spec_x_trough_L00", "trough_6s_turbo"],
            "#34d399", "*", 175,
        ),
    }
    ideo_short = {
        "easycache_12s": ("EasyCache", (6, -12)),
        "taylorseer_12s": ("TaylorSeer", (7, -11)),
        "spectrum_12s": ("Spectrum", (-64, 6)),
        "spectrum_agg_12s": ("Spectrum (aggr)", (-108, 7)),
        "steps_8": ("8 steps", (-52, 8)),
        "steps_6": ("6 steps", (8, 5)),
        "trough_L04_20_6": ("Trough L04-19", (8, 5)),
        "trough_L00_20_8": ("Trough L00-19", (-94, 8)),
        "ts_x_trough_studio": ("TS x L04-19", (8, -14)),
        "ts_x_trough_champ": ("TS x L00-19", (9, -3)),
        "spec_x_trough_champ": ("Spec x L04-19", (8, -16)),
        "spec_x_trough_L00": ("Spec x L00-19", (9, -14)),
        "trough_6s_turbo": ("6s x L04-19", (-80, -16)),
    }
    ideo_short_face = {
        "easycache_12s": ("EasyCache", (6, -12)),
        "taylorseer_12s": ("TaylorSeer", (7, -11)),
        "spectrum_12s": ("Spectrum", (-64, 6)),
        "spectrum_agg_12s": ("Spectrum (aggr)", (-28, 12)),
        "steps_8": ("8 steps", (-50, 8)),
        "steps_6": ("6 steps", (-52, 8)),
        "trough_L04_20_6": ("Trough L04-19", (8, 5)),
        "trough_L00_20_8": ("Trough L00-19", (-94, 5)),
        "ts_x_trough_studio": ("TS x L04-19", (8, -14)),
        "ts_x_trough_champ": ("TS x L00-19", (9, 4)),
        "spec_x_trough_champ": ("Spec x L04-19", (-104, 4)),
        "spec_x_trough_L00": ("Spec x L00-19", (9, -15)),
        "trough_6s_turbo": ("6s x L04-19", (-80, -16)),
    }

    for panel_idx, (metric_key, ylabel, title, offsets) in enumerate([
        ("lpips", "Full-Image LPIPS (lower is better)", "A. Track 2: Ideogram 4.6 dev (9B) — Speedup vs. LPIPS", ideo_short),
        ("face_lpips", "Face-Crop LPIPS (lower is better)", "B. Track 2: Ideogram 4.6 dev (9B) — Speedup vs. Face LPIPS", ideo_short_face),
    ]):
        ax = axes[0, panel_idx]
        # Connect our Pareto frontier
        ours_keys = ["ts_x_trough_studio", "ts_x_trough_champ", "spec_x_trough_champ", "spec_x_trough_L00", "trough_6s_turbo"]
        ox = [ideo_map[k]["dit_speedup"] for k in ours_keys if k in ideo_map]
        oy = [ideo_map[k][metric_key] for k in ours_keys if k in ideo_map]
        ax.plot(ox, oy, color="#34d399", linestyle="-", linewidth=1.8, alpha=0.65, zorder=2)

        # Connect SOTA temporal cache curve
        sota_keys = ["easycache_12s", "taylorseer_12s", "spectrum_12s", "spectrum_agg_12s"]
        sx = [ideo_map[k]["dit_speedup"] for k in sota_keys if k in ideo_map]
        sy = [ideo_map[k][metric_key] for k in sota_keys if k in ideo_map]
        ax.plot(sx, sy, color="#60a5fa", linestyle="--", linewidth=1.4, alpha=0.55, zorder=2)

        for gname, (keys, col, mk, sz) in ideo_groups.items():
            xs = [ideo_map[k]["dit_speedup"] for k in keys if k in ideo_map]
            ys = [ideo_map[k][metric_key] for k in keys if k in ideo_map]
            ax.scatter(xs, ys, color=col, marker=mk, s=sz, label=gname, zorder=4, edgecolors="#0b0e14", linewidths=0.7)
            for k in keys:
                if k not in ideo_map:
                    continue
                lbl, (dx, dy) = offsets[k]
                ax.annotate(lbl, (ideo_map[k]["dit_speedup"], ideo_map[k][metric_key]),
                            xytext=(dx, dy), textcoords="offset points",
                            fontsize=8.2, color="#e5e7eb",
                            fontweight="bold" if gname.startswith("Temporal") else "normal")

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("DiT Speedup vs. Dense 12-Step Ref (x)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(1.02, 3.08)
        ax.set_ylim(-0.02, 0.27)
        ax.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="#0b0e14", edgecolor="#263044")

    # ---- Track 1: FLUX.2-klein-4B (512x512, N=8) ----
    flux_map = {c["label"]: c for c in flux["configs"]}
    flux_groups = {
        "Weight-Compiled INT8 Tiers [Ours]": (
            ["int8_tierA", "int8_tierB", "int8_tierC"],
            "#34d399", "*", 190,
        ),
        "4-Bit Quantization Baseline (.sq4)": (
            ["sq4_4bit_ablation"],
            "#fbbf24", "s", 95,
        ),
        "Negative Ablation (Weight-Only SVD W_in)": (
            ["int8_lr_win_neg"],
            "#f87171", "X", 105,
        ),
    }
    flux_labels_lpips = {
        "int8_tierA": ("Tier A: 4s + Reuse\n(32.1s, LPIPS 0.209)", (10, -18)),
        "int8_tierB": ("Tier B: 3s + Reuse\n(24.6s, LPIPS 0.236)", (10, -24)),
        "int8_tierC": ("Tier C: 2s Draft\n(16.3s, LPIPS 0.274)", (-122, -24)),
        "sq4_4bit_ablation": ("4-bit .sq4 DiT\n(28.4s, LPIPS 0.249)", (10, 8)),
        "int8_lr_win_neg": ("Weight-only SVD W_in\n(30.0s, LPIPS 0.540,\nOCR CER 0.875)", (10, -22)),
    }
    flux_labels_face = {
        "int8_tierA": ("Tier A (INT8)\nFace-LPIPS 0.261", (10, -18)),
        "int8_tierB": ("Tier B (INT8, 2.05x)\nFace-LPIPS 0.293", (10, 8)),
        "int8_tierC": ("Tier C (INT8, 3.09x)\nFace-LPIPS 0.284", (-118, -22)),
        "sq4_4bit_ablation": ("4-bit .sq4 DiT\nFace-LPIPS 0.350\n(+34% worse faces!)", (10, 6)),
        "int8_lr_win_neg": ("Weight-only SVD W_in\nFace-LPIPS 0.449", (10, -10)),
    }

    for panel_idx, (metric_key, ylabel, title, offsets, ylim) in enumerate([
        ("lpips", "Full-Image LPIPS vs. Dense INT8 Ref (lower is better)", "C. Track 1: FLUX.2-klein-4B (4B) — Speedup vs. LPIPS (N=8)", flux_labels_lpips, (0.14, 0.60)),
        ("face_lpips", "Face-Crop LPIPS vs. Dense INT8 Ref (lower is better)", "D. Track 1: FLUX.2-klein-4B (4B) — Speedup vs. Face LPIPS (N=8)", flux_labels_face, (0.20, 0.50)),
    ]):
        ax = axes[1, panel_idx]
        ours_keys = ["int8_tierA", "int8_tierB", "int8_tierC"]
        ox = [flux_map[k]["total_speedup"] for k in ours_keys]
        oy = [flux_map[k][metric_key] for k in ours_keys]
        ax.plot(ox, oy, color="#34d399", linestyle="-", linewidth=2.0, alpha=0.7, zorder=2)

        for gname, (keys, col, mk, sz) in flux_groups.items():
            xs = [flux_map[k]["total_speedup"] for k in keys]
            ys = [flux_map[k][metric_key] for k in keys]
            ax.scatter(xs, ys, color=col, marker=mk, s=sz, label=gname, zorder=4, edgecolors="#0b0e14", linewidths=0.7)
            for k in keys:
                lbl, (dx, dy) = offsets[k]
                ax.annotate(lbl, (flux_map[k]["total_speedup"], flux_map[k][metric_key]),
                            xytext=(dx, dy), textcoords="offset points",
                            fontsize=8.4, color="#e5e7eb",
                            fontweight="bold" if gname.startswith("Weight") else "normal")

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("End-to-End Speedup vs. Dense INT8 Baseline (x)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(1.35, 3.30)
        ax.set_ylim(*ylim)
        ax.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="#0b0e14", edgecolor="#263044")

    fig.suptitle("Weight- & Anatomy-Compiled DiT Inference — Dual-Track Speed-Quality Pareto Frontiers (Apple M2)",
                 fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(ASSETS, "pareto_dual_track.png")
    plt.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def make_all_contact_sheets():
    # 1. Ideogram 4.6 dev contact sheet (clean ASCII labels, no missing glyphs)
    ideo_configs = [
        ("ref_12s", "Ref 12s (1.00x)", "140.7s | LPIPS 0.000"),
        ("spectrum_12s", "Spectrum SOTA (1.47x)", "96.0s | LPIPS 0.083"),
        ("ts_x_trough_studio", "[Ours] TS x L04-19", "89.7s (1.6x) | 0.094"),
        ("spec_x_trough_champ", "[Ours] Spec x L04-19", "77.5s (1.9x) | 0.137"),
        ("spectrum_agg_12s", "Spectrum Aggr (1.9x)", "75.9s | LPIPS 0.213"),
        ("spec_x_trough_L00", "[Ours] Spec x L00-19", "68.1s (2.2x) | 0.153"),
    ]
    make_contact_sheet(
        os.path.join(ROOT, "benchmarks/ablation_ideogram_384"),
        ideo_configs,
        ["portrait_indian_fashion", "text_neon_open", "obj_coffee_mug", "scene_sports_car"],
        os.path.join(ASSETS, "ideogram46_contact_sheet.png"),
        title="Ideogram 4.6 dev (9B, 384x384, seed 777) — Temporal x Depth Composition [Ours] vs. SOTA Baselines",
        cell_size=240,
    )

    # 2. FLUX.2-klein-4B contact sheet (512x512, 4 stratified categories x 6 configs)
    flux_configs = [
        ("ref_int8_dense", "Dense INT8 (1.00x)", "50.3s | Ref | Face 0.00"),
        ("int8_tierA", "[Ours] Tier A (1.57x)", "32.1s | 0.209 | Face 0.26"),
        ("int8_tierB", "[Ours] Tier B (2.05x)", "24.6s | 0.236 | OCR 0.00"),
        ("int8_tierC", "[Ours] Tier C (3.09x)", "16.3s | 0.274 | OCR 0.00"),
        ("sq4_4bit_ablation", "4-Bit .sq4 (1.77x)", "28.4s | 0.249 | Face 0.35"),
        ("int8_lr_win_neg", "Neg: SVD W_in (1.68x)", "30.0s | 0.540 | OCR 0.88"),
    ]
    make_contact_sheet(
        os.path.join(ROOT, "benchmarks/results_flux2_512"),
        flux_configs,
        ["portrait_indian_fashion", "text_neon_open", "obj_red_fox", "scene_sports_car"],
        os.path.join(ASSETS, "flux2_contact_sheet.png"),
        title="FLUX.2-klein-4B (4B, 512x512, seed 777) — Weight-Compiled INT8 Tiers [Ours] vs. 4-Bit (.sq4) & Weight-Only SVD",
        cell_size=240,
    )


if __name__ == "__main__":
    make_ideogram_anatomy_figure()
    make_dual_pareto_figure()
    make_all_contact_sheets()
