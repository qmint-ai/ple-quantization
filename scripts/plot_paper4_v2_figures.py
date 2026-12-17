#!/usr/bin/env python3
"""Paper 4 v2 — Camera-Ready Figure 4:
  Panel (a): Universal 3-Family Embedding Phase Diagram (PLE vs token_embd across Qwen4, Gemma-4-E4B, Gemma-3n-E4B)
  Panel (b): Proposition 2 Rate-Distortion Tightness to 2-Bit Gaussian Lloyd-Max + Linear-Layer Generality Inset
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_A = ROOT / "results/p4v2_blockA_cpu_anatomy.json"
RES_SVD = ROOT / "results/p4v2_full_262k_svd.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig4() -> None:
    data = json.loads(RES_A.read_text())
    svd_full = json.loads(RES_SVD.read_text())["exact_streaming_svd"]
    a1 = data["a1_lloyd_max_theorem"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.28, left=0.065, right=0.985, top=0.87, bottom=0.16)

    # ================= PANEL (a): Universal 3-Family Embedding Phase Diagram (Full 262K SVD) =================
    ple_box = patches.FancyBboxPatch(
        (25.8, 0.852), 14.0, 0.162,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#E8F5E9", edgecolor="#2E7D32", linewidth=1.0, linestyle="--", alpha=0.85, zorder=1
    )
    ax1.add_patch(ple_box)
    ax1.text(
        31.8, 0.862,
        "High-Rank Near-Isotropic\nPLE Regime",
        fontsize=6.9, color="#1B5E20", fontweight="bold", va="bottom", ha="center", zorder=2
    )

    tok_box = patches.FancyBboxPatch(
        (43.8, 0.605), 5.6, 0.242,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#FFEBEE", edgecolor="#C62828", linewidth=1.0, linestyle="--", alpha=0.85, zorder=1
    )
    ax1.add_patch(tok_box)
    ax1.text(
        46.6, 0.610,
        "Anisotropic\nToken Emb.",
        fontsize=6.9, color="#B71C1C", fontweight="bold", va="bottom", ha="center", zorder=2
    )

    # Exact full-vocab (100K/248K/262K) streaming X^T X SVD points
    pts = [
        ("qwen4_ple_100k", "Qwen4 PLE (N-gram, $d{=}128$, $\\kappa{=}3.03$)", True, "o", "#1565C0", 41.2, 0.996, "left"),
        ("gemma3n_ple_L17_full262k", "Gemma-3n PLE (L17, $d{=}256$, $\\kappa{=}3.42$)", True, "s", "#00838F", 41.2, 0.966, "left"),
        ("gemma4_ple_L21_full262k", "Gemma-4 PLE (L21, $d{=}256$, $\\kappa{=}3.64$)", True, "D", "#2E7D32", 41.2, 0.936, "left"),
        ("gemma3n_ple_full35L_full262k", "Gemma-3n PLE (full 35L, $d{=}8960$)", True, "^", "#00838F", 41.2, 0.902, "left"),
        ("gemma4_ple_full42L_full262k", "Gemma-4 PLE (full 42L, $d{=}10752$)", True, "v", "#2E7D32", 41.2, 0.868, "left"),
        ("qwen4_token_embd_full", "Qwen4 token_embd ($d{=}2048$)", False, "o", "#D84315", 42.4, 0.822, "right"),
        ("gemma4_token_embd_full262k", "Gemma-4 token_embd ($d{=}2560$)", False, "D", "#AD1457", 42.4, 0.755, "right"),
        ("gemma3n_token_embd_full262k", "Gemma-3n token_embd ($d{=}2048$)", False, "s", "#6A1B9A", 42.4, 0.680, "right"),
    ]

    for k, lbl, is_ple, mk, col, tx, ty, ha in pts:
        rec = svd_full[k]
        x = rec["top_25pct_energy"]
        y = rec["r_eff_over_d"]
        ax1.scatter(
            x, y, s=80 if (is_ple and mk not in ("^", "v")) else 68, marker=mk,
            facecolor=col if is_ple else "white",
            edgecolor="#1B5E20" if mk == "v" else ("#004D40" if mk == "^" else col),
            linewidth=1.4 if mk in ("^", "v") else 1.7, zorder=5
        )
        ax1.annotate(
            lbl, xy=(x, y), xytext=(tx, ty),
            fontsize=6.8, color="#212121", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col if mk in ("^", "v") else "#757575", lw=0.75, shrinkA=2, shrinkB=5),
            zorder=6
        )

    ax1.set_xlim(24.5, 58.5)
    ax1.set_ylim(0.585, 1.028)
    ax1.set_xlabel("Top-25% Singular Value Energy Concentration (%)  $\\leftarrow$ flatter spectrum")
    ax1.set_ylabel("Normalized Effective Rank  $r_{\\mathrm{eff}} / d$")
    ax1.set_title("(a) 3-Family Embedding Phase Diagram ($\\gamma \\leq 0.041$)", fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.45, zorder=0)

    # ================= PANEL (b): Proposition 2 Rate-Distortion Tightness =================
    labels = ["Lloyd–Max\n(2b asymp.)", "Signed\nQ2_0-opt", "Positive\nQ2_0 ($d>0$)", "Ref.\nQ2_0-stk"]
    mses = [
        a1["mse_lloyd_max_free"],
        a1["mse_signed_q2_0_opt"],
        a1["mse_unsigned_opt"],
        a1["mse_stock_amax"],
    ]
    colors = ["#455A64", "#1565C0", "#FB8C00", "#C62828"]
    x_pos = np.arange(len(labels))

    bars = ax2.bar(x_pos, mses, width=0.56, color=colors, edgecolor="#212121", linewidth=0.7, zorder=3)
    ax2.axhline(mses[0], color="#455A64", linestyle="--", linewidth=0.9, alpha=0.8, zorder=2)

    # Annotate exact MSE & gap above each bar
    annots = [
        f"{mses[0]:.4f}\n(LM 2b)",
        f"{mses[1]:.4f}\n(+{a1['gap_signed_vs_lloyd_pct']:.1f}%)",
        f"{mses[2]:.4f}\n(+{a1['gap_unsigned_vs_lloyd_pct']:.1f}%)",
        f"{mses[3]:.4f}\n(4.38$\\times$ LM;\n4.18$\\times$ opt)",
    ]
    for b, txt, col in zip(bars, annots, colors):
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2.0, h + 0.014, txt,
            ha="center", va="bottom", fontsize=7.4, fontweight="bold" if col == "#1565C0" else "normal",
            color="#0D47A1" if col == "#1565C0" else "#212121"
        )

    # Inset box: Linear-Layer Generality (real Qwen4 weights!)
    lin = a1["linear_layer_generality"]
    inset_txt = (
        "Linear-Layer Generality (Qwen4):\n"
        f"• ffn_down_shexp: {lin['blk.10.ffn_down_shexp.weight']['stock_vs_signed_x']:.2f}$\\times$ lower MSE\n"
        f"• ffn_gate_shexp: {lin['blk.20.ffn_gate_shexp.weight']['stock_vs_signed_x']:.2f}$\\times$ lower MSE\n"
        f"• attn_q.weight:  {lin['blk.3.attn_q.weight']['stock_vs_signed_x']:.2f}$\\times$ lower MSE"
    )
    ax2.text(
        0.04, 0.94, inset_txt, transform=ax2.transAxes,
        fontsize=6.9, va="top", ha="left", family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F7FA", edgecolor="#90A4AE", linewidth=0.8),
        zorder=6
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_xlim(-0.55, 3.65)
    ax2.set_ylim(0.0, 0.65)
    ax2.set_ylabel("Unit Gaussian Block MSE ($B{=}64$)")
    ax2.set_title("(b) Reference vs. Signed Q2_0-opt Distortion ($B{=}64$)", fontweight="bold", pad=8)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)

    out_pdf = FIG_DIR / "fig4_phase_diagram_lloydmax.pdf"
    out_png = FIG_DIR / "fig4_phase_diagram_lloydmax.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_fig4()
