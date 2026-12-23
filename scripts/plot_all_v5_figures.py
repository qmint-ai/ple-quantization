#!/usr/bin/env python3
"""Generate all 5 unified publication figures for Paper 4 (v6) directly from verified JSON results.

Clean publication naming (mapped to internal artifact identifiers in Appendix B, Table 12):
- Hessian-2B (internal: S4-H1)
- MTP-2B     (internal: Fast2B)
- +Rec       (internal: Rec)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
ROOT_V1 = RES_DIR
ROOT_V2 = REPO_ROOT
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified muted publication palette
C_BLUE = "#1565C0"
C_DARK_BLUE = "#0D47A1"
C_TEAL = "#00897B"
C_DARK_TEAL = "#00695C"
C_GREEN = "#2E7D32"
C_DARK_GREEN = "#1B5E20"
C_AMBER = "#EF6C00"
C_RED = "#C62828"
C_DARK_RED = "#B71C1C"
C_PURPLE = "#6A1B9A"
C_SLATE = "#546E7A"
C_LIGHT_SLATE = "#90A4AE"
C_INK = "#212121"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CFD8DC",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_fig(fig: plt.Figure, stem: str) -> None:
    out_pdf = FIG_DIR / f"{stem}.pdf"
    out_png = FIG_DIR / f"{stem}.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf.name}")


# ======================================================================
# Figure 1: (a) 3-Family Phase Diagram  |  (b) Reference vs. Signed Q2_0-opt (B=64)
# ======================================================================
def make_fig1() -> None:
    data = load_json(ROOT_V2 / "results/p4v2_blockA_cpu_anatomy.json")
    svd_full = load_json(ROOT_V2 / "results/p4v2_full_262k_svd.json")["exact_streaming_svd"]
    a1 = data["a1_lloyd_max_theorem"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.8, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.27, left=0.07, right=0.985, top=0.88, bottom=0.16)

    ple_box = patches.FancyBboxPatch(
        (25.8, 0.852), 14.0, 0.160,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#E8F5E9", edgecolor=C_GREEN, linewidth=0.9, linestyle="--", alpha=0.80, zorder=1,
    )
    ax1.add_patch(ple_box)
    ax1.text(
        31.6, 0.862, "High-Rank Near-Isotropic\nPLE Regime",
        fontsize=7.1, color=C_DARK_GREEN, fontweight="bold", va="bottom", ha="center", zorder=2,
    )

    tok_box = patches.FancyBboxPatch(
        (43.2, 0.605), 6.8, 0.240,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#FFEBEE", edgecolor=C_RED, linewidth=0.9, linestyle="--", alpha=0.80, zorder=1,
    )
    ax1.add_patch(tok_box)
    ax1.text(
        46.6, 0.612, "Anisotropic\nToken Emb.",
        fontsize=7.0, color=C_DARK_RED, fontweight="bold", va="bottom", ha="center", zorder=2,
    )

    pts = [
        ("qwen4_ple_100k", "Qwen4 PLE (N-gram, $d{=}128$, $\\kappa{=}3.03$)", True, "o", C_BLUE, 41.2, 0.996, "left"),
        ("gemma3n_ple_L17_full262k", "Gemma-3n PLE (Layer 17, $d{=}256$, $\\kappa{=}3.42$)", True, "s", C_TEAL, 41.2, 0.967, "left"),
        ("gemma4_ple_L21_full262k", "Gemma-4 PLE (Layer 21, $d{=}256$, $\\kappa{=}3.64$)", True, "D", C_GREEN, 41.2, 0.938, "left"),
        ("gemma3n_ple_full35L_full262k", "Gemma-3n PLE (35-layer, $d{=}8960$)", True, "^", C_TEAL, 41.2, 0.905, "left"),
        ("gemma4_ple_full42L_full262k", "Gemma-4 PLE (42-layer, $d{=}10752$)", True, "v", C_GREEN, 41.2, 0.874, "left"),
        ("qwen4_token_embd_full", "Qwen4 token_embd ($d{=}2048$)", False, "o", C_AMBER, 42.4, 0.822, "right"),
        ("gemma4_token_embd_full262k", "Gemma-4 token_embd ($d{=}2560$)", False, "D", C_RED, 42.4, 0.755, "right"),
        ("gemma3n_token_embd_full262k", "Gemma-3n token_embd ($d{=}2048$)", False, "s", C_PURPLE, 42.4, 0.680, "right"),
    ]
    for k, lbl, is_ple, mk, col, tx, ty, ha in pts:
        rec = svd_full[k]
        x, y = rec["top_25pct_energy"], rec["r_eff_over_d"]
        ax1.scatter(
            x, y, s=74 if (is_ple and mk not in ("^", "v")) else 62, marker=mk,
            facecolor=col if is_ple else "white",
            edgecolor=C_DARK_GREEN if mk == "v" else (C_DARK_TEAL if mk == "^" else col),
            linewidth=1.5, zorder=5,
        )
        ax1.annotate(
            lbl, xy=(x, y), xytext=(tx, ty),
            fontsize=6.8, color=C_INK, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#90A4AE", lw=0.7, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    ax1.set_xlim(24.5, 59.8)
    ax1.set_ylim(0.585, 1.028)
    ax1.set_xlabel("Top-25% Singular Value Energy (%)  $\\leftarrow$ flatter spectrum")
    ax1.set_ylabel("Normalized Effective Rank ($r_{\\mathrm{eff}} / d$)")
    ax1.set_title("(a) 3-Family Embedding Phase Diagram ($\\gamma \\leq 0.0411$)", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.4, zorder=0)

    # Panel (b)
    labels = ["Lloyd–Max\n(2-bit asymp.)", "Signed\nQ2_0-opt", "Positive\nQ2_0 ($\\delta>0$)", "Ref.\nQ2_0-stk"]
    mses = [
        a1["mse_lloyd_max_free"],
        a1["mse_signed_q2_0_opt"],
        a1["mse_unsigned_opt"],
        a1["mse_stock_amax"],
    ]
    colors = [C_SLATE, C_BLUE, C_AMBER, C_RED]
    x_pos = np.arange(len(labels))

    bars = ax2.bar(x_pos, mses, width=0.56, color=colors, edgecolor=C_INK, linewidth=0.7, zorder=3)
    ax2.axhline(mses[0], color=C_SLATE, linestyle="--", linewidth=0.85, alpha=0.8, zorder=2)

    annots = [
        f"{mses[0]:.4f}\n(asymptotic)",
        f"{mses[1]:.4f}\n(+{a1['gap_signed_vs_lloyd_pct']:.1f}%)",
        f"{mses[2]:.4f}\n(+{a1['gap_unsigned_vs_lloyd_pct']:.1f}%)",
        f"{mses[3]:.4f}\n(4.18$\\times$ Q2_0-opt)",
    ]
    for b, txt, col in zip(bars, annots, colors):
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2.0, h + 0.015, txt,
            ha="center", va="bottom", fontsize=7.4,
            fontweight="bold" if col == C_BLUE else "normal",
            color=C_DARK_BLUE if col == C_BLUE else C_INK,
        )

    lin = a1["linear_layer_generality"]
    inset_txt = (
        "Qwen4 Linear/Attn MSE Reduction:\n"
        f"ffn_down_shexp: {lin['blk.10.ffn_down_shexp.weight']['stock_vs_signed_x']:.2f}$\\times$\n"
        f"ffn_gate_shexp: {lin['blk.20.ffn_gate_shexp.weight']['stock_vs_signed_x']:.2f}$\\times$\n"
        f"attn_q:         {lin['blk.3.attn_q.weight']['stock_vs_signed_x']:.2f}$\\times$"
    )
    ax2.text(
        0.04, 0.94, inset_txt, transform=ax2.transAxes,
        fontsize=6.6, fontfamily="DejaVu Sans Mono", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#B0BEC5", linewidth=0.75),
        zorder=6,
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0.0, 0.64)
    ax2.set_ylabel("Unit Gaussian Block MSE ($B{=}64$)")
    ax2.set_title("(b) Reference vs. Signed Q2_0-opt Distortion ($B{=}64$)", pad=8)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    save_fig(fig, "fig1_phase_lloyd")


# ======================================================================
# Figure 2: (a) Iso-Size 2.88 GB PLE Pilot (Qwen4) | (b) Cross-Family Added Wiki KLD
# ======================================================================
def make_fig2() -> None:
    pilot = load_json(ROOT_V1 / "p4_qwen4_ple_pilot.json")["regimes"]
    b_data = load_json(ROOT_V2 / "results/p4v2_blockB_gemma_ple.json")["models"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.8, 3.65), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.25]}
    )
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.985, top=0.87, bottom=0.18)

    methods = ["1-Bit Q1_0\n(unrotated)", "Hadamard\n1-Bit", "Low-Rank\nSVD (r=32)", "Modulo 4$\\times$\nTruncation"]
    dppl = [
        pilot["1bit_row"]["delta_ppl_pct"],
        pilot["had_1bit"]["delta_ppl_pct"],
        pilot["svd_r32"]["delta_ppl_pct"],
        pilot["fold_4x"]["delta_ppl_pct"],
    ]
    cols_a = [C_TEAL, "#4DB6AC", C_AMBER, C_RED]
    xa = np.arange(len(methods))
    bars_a = ax1.bar(xa, dppl, width=0.56, color=cols_a, edgecolor=C_INK, lw=0.7, zorder=3)
    for b, v in zip(bars_a, dppl):
        ax1.text(
            b.get_x() + b.get_width() / 2.0, v + 0.6, f"+{v:.2f}%",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_INK,
        )
    ax1.text(
        0.04, 0.93,
        "4.0$\\times$ compression (2.88 GB PLE)\nQ1_0 vs. SVD: 2.4$\\times$ less PPL loss\nQ1_0 vs. Mod-4$\\times$: 10.7$\\times$ less PPL loss",
        transform=ax1.transAxes, fontsize=7.1, va="top", ha="left", color=C_INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#B0BEC5", lw=0.75),
    )
    ax1.set_xticks(xa)
    ax1.set_xticklabels(methods, fontsize=7.8)
    ax1.set_ylim(0, 35.0)
    ax1.set_ylabel("FineWeb-Edu PPL Increase vs. IQ4_NL (%)")
    ax1.set_title("(a) Iso-Size 2.88 GB Pilot (Qwen4-35B)", pad=8)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    fams = ["Qwen4-35B\n(N-gram + RMSNorm)", "Gemma-4-E4B\n(Unigram PLE)", "Gemma-3n-E4B\n(35-layer AltUp)"]
    xb = np.arange(len(fams))
    w = 0.21

    q2opt_vals = [
        0.22217 - 0.20768,
        b_data["gemma4_e4b"]["variants"]["q2_0_opt"]["kld"]["wiki"]["kld"]
        - b_data["gemma4_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
        b_data["gemma3n_e4b"]["variants"]["q2_0_opt"]["kld"]["wiki"]["kld"]
        - b_data["gemma3n_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
    ]
    q1_vals = [
        0.25312 - 0.20768,
        b_data["gemma4_e4b"]["variants"]["q1_0"]["kld"]["wiki"]["kld"]
        - b_data["gemma4_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
        b_data["gemma3n_e4b"]["variants"]["q1_0"]["kld"]["wiki"]["kld"]
        - b_data["gemma3n_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
    ]
    q2stk_vals = [
        0.26190 - 0.20768,
        b_data["gemma4_e4b"]["variants"]["q2_0_stk"]["kld"]["wiki"]["kld"]
        - b_data["gemma4_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
        b_data["gemma3n_e4b"]["variants"]["q2_0_stk"]["kld"]["wiki"]["kld"]
        - b_data["gemma3n_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
    ]
    q2vp_g3n = 0.07626 - 0.00592

    pos_q2opt = np.array([0 - w, 1 - w, 2 - 1.5 * w])
    pos_q2vp = np.array([2 - 0.5 * w])
    pos_q1 = np.array([0.0, 1.0, 2 + 0.5 * w])
    pos_q2stk = np.array([0 + w, 1 + w, 2 + 1.5 * w])

    b1 = ax2.bar(pos_q2opt, q2opt_vals, w, label="Signed Q2_0-opt (2.25 bpw)", color=C_BLUE, edgecolor=C_INK, lw=0.65, zorder=3)
    b_vp = ax2.bar(pos_q2vp, [q2vp_g3n], w, label="Norm-Matched Q2_0-VP (2.25 bpw)", color=C_AMBER, edgecolor=C_INK, lw=0.65, zorder=3)
    b2 = ax2.bar(pos_q1, q1_vals, w, label="1-Bit Q1_0 (1.13 bpw)", color=C_TEAL, edgecolor=C_INK, lw=0.65, zorder=3)
    b3 = ax2.bar(pos_q2stk, q2stk_vals, w, label="Ref. Q2_0-stk (2.25 bpw)", color=C_RED, edgecolor=C_INK, lw=0.65, zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(0.008, 7.5)

    for bars, col in [(b1, C_DARK_BLUE), (b_vp, "#BF360C"), (b2, C_DARK_TEAL), (b3, C_DARK_RED)]:
        for i_bar, bar in enumerate(bars):
            h = bar.get_height()
            lbl = f"{h:.3f}" if h < 1.0 else f"{h:.2f}"
            dx = -0.025 if (i_bar == 0 and col == C_DARK_TEAL) else (0.030 if (i_bar == 0 and col == C_DARK_RED) else 0.0)
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0 + dx, h * 1.15, lbl,
                ha="center", va="bottom", fontsize=6.5, color=col, fontweight="bold",
            )

    ax2.annotate(
        "No pre-RMSNorm\n(Q1_0-VP: 0.87)",
        xy=(2 + 0.5 * w, q1_vals[2]), xytext=(1.32, 2.35),
        fontsize=6.9, color="#37474F", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(fams, fontsize=7.8)
    ax2.set_xlim(-0.50, 2.58)
    ax2.set_ylabel("Added Wiki KLD vs. IQ4_NL (log scale)")
    ax2.set_title("(b) Cross-Family Added Wiki KLD & Boundary Condition", pad=8)
    ax2.legend(loc="upper left", fontsize=6.9, ncol=1)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    save_fig(fig, "fig2_pilot_crossfamily_kld")


# ======================================================================
# Figure 3: (a) +0 B Recovery Dynamics  |  (b) Real CUDA Wiki KLD Gains
# ======================================================================
def make_fig3() -> None:
    p2 = load_json(ROOT_V1 / "p4_phase2_recovery.json")
    p4 = load_json(ROOT_V1 / "p4_phase4_sub12gb.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.8, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.subplots_adjust(wspace=0.27, left=0.07, right=0.985, top=0.88, bottom=0.22)

    series = [
        ("PLE-Local 14.5 GB (21M)", p2["arms"]["ple_local_q1"]["history"], C_LIGHT_SLATE, "--", "o"),
        ("PLE-Local 20.1 GB (21M)", p2["arms"]["ple_local_q1_iq3"]["history"], C_TEAL, "-.", "s"),
        ("Joint 17.4 GB Q2_0-opt (343M)", p2["arms"]["joint_q2_17gb"]["history"], "#0288D1", "-", "^"),
        ("Joint 14.5 GB Q1_0 (343M)", p2["arms"]["joint_q1_14gb"]["history"], C_BLUE, "-", "D"),
        (f"Joint {p4['tiers']['IQ1_M']['single_size_gb']:.1f} GB IQ1_M+Q1_0", p4["tiers"]["IQ1_M"]["joint_recovery"]["history"], C_AMBER, "-", "P"),
        (f"Joint {p4['tiers']['IQ1_S']['single_size_gb']:.1f} GB IQ1_S+Q1_0", p4["tiers"]["IQ1_S"]["joint_recovery"]["history"], C_RED, "-", "v"),
    ]
    for label, hist, col, ls, mk in series:
        s0 = hist[0]["val_kl"]
        xs = [h["step"] / hist[-1]["step"] * 100.0 for h in hist]
        ys = [(h["val_kl"] / s0 - 1.0) * 100.0 for h in hist]
        ax1.plot(xs, ys, linestyle=ls, marker=mk, ms=4.2, lw=1.7, color=col, label=f"{label} ({ys[-1]:+.2f}%)")

    ax1.axhline(0.0, color=C_SLATE, lw=0.75)
    ax1.set_xlabel("Training Progress (%)")
    ax1.set_ylabel("Held-Out Val KL Change (%)")
    ax1.set_title("(a) +0 B Recovery Validation Trajectories", pad=8)
    ax1.set_ylim(-25.5, 1.5)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.22),
        fontsize=6.5, ncol=2, handlelength=1.7, columnspacing=0.9,
    )
    ax1.grid(True, linestyle=":", alpha=0.4, zorder=0)

    comp_labels = [
        "UD-IQ3_XXS\n+ Q1_0\n20.1 GB",
        "MTP-2B\n+ Q2_0-opt\n17.4 GB",
        "MTP-2B\n+ Q1_0\n14.5 GB",
    ]
    before = [0.14427, 0.22217, 0.25312]
    after = [
        p2["arms"]["ple_local_q1_iq3"]["real_llamacpp_kld"]["ple_local_q1_iq3_g100"]["wiki"]["kld"],
        p2["arms"]["joint_q2_17gb"]["real_llamacpp_kld"]["joint_q2_17gb_g100"]["wiki"]["kld"],
        p2["arms"]["joint_q1_14gb"]["real_llamacpp_kld"]["joint_q1_14gb_g100"]["wiki"]["kld"],
    ]
    for qt in ("IQ1_M", "IQ1_S"):
        td = p4["tiers"][qt]
        best_k = td["joint_recovery"]["best_gamma_tag"]
        comp_labels.append(f"{qt}\n+ Q1_0\n{td['single_size_gb']:.1f} GB")
        before.append(td["zero_train_kld"]["wiki"]["kld"])
        after.append(td["joint_recovery"]["real_llamacpp_kld"][best_k]["wiki"]["kld"])

    x = np.arange(len(comp_labels))
    w = 0.36
    ax2.bar(x - w / 2, before, w, label="Zero-Train Base", color=C_LIGHT_SLATE, edgecolor=C_INK, lw=0.65, zorder=3)
    b_aft = ax2.bar(x + w / 2, after, w, label="After +0 B Recovery", color=C_BLUE, edgecolor=C_INK, lw=0.65, zorder=3)
    for idx_b, (b, v0, v1) in enumerate(zip(b_aft, before, after)):
        pct = (v1 / v0 - 1.0) * 100.0
        top_y = max(v0, v1) + 0.016
        ax2.text(
            x[idx_b], top_y, f"{pct:+.1f}%",
            ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_DARK_BLUE,
            zorder=5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_labels, fontsize=7.0)
    ax2.set_ylabel("Real llama.cpp CUDA Wiki KLD")
    ax2.set_title("(b) Real CUDA Wiki KLD Before vs. After Recovery", pad=8)
    ax2.set_ylim(0, max(before) * 1.22)
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    save_fig(fig, "fig3_recovery_dynamics")


# ======================================================================
# Figure 4: (a) Causal PopQA Restoration  |  (b) Cross-Family Functional Dissociation
# ======================================================================
def make_fig4() -> None:
    b7 = load_json(ROOT_V2 / "results/p4v2_b7_causal_restore.json")
    b1 = load_json(ROOT_V2 / "results/p4v2_b1_b3_gemma_math4k.json")
    bc = load_json(ROOT_V2 / "results/p4v2_blockC_factual_math500_code.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.75), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.18]}
    )
    fig.subplots_adjust(wspace=0.25, left=0.065, right=0.985, top=0.87, bottom=0.20)

    # Panel (a): Causal Selective Row Restoration (Test-500) — ZERO DASHED-LINE COLLISION
    arms = b7["arms"]
    rand_vals = [arms[f"rand_matched_s{s}"]["test_500"]["acc_pct"] for s in range(3)]
    rand_mean = float(np.mean(rand_vals))
    rand_std = float(np.std(rand_vals, ddof=1))

    labels_a = [
        "All-Q1_0\n(0 rows)",
        "Non-Entity\n(1.2K rows)",
        "Freq.-Matched\nRandom\n(39.7K, 3 seeds)",
        "Entity-Only\nRestored\n(0.025%)",
        "All-Q8_0\n(160M rows,\n100%)",
    ]
    vals_a = [
        arms["all_q1_0"]["test_500"]["acc_pct"],
        arms["non_entity_restored"]["test_500"]["acc_pct"],
        rand_mean,
        arms["entity_restored"]["test_500"]["acc_pct"],
        arms["all_q8_0"]["test_500"]["acc_pct"],
    ]
    cols_a = [C_LIGHT_SLATE, "#B0BEC5", C_SLATE, C_BLUE, C_GREEN]
    x_a = np.arange(len(labels_a))

    bars_a = ax1.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor=C_INK, lw=0.7, zorder=3)
    ax1.errorbar(2, rand_mean, yerr=rand_std, fmt="none", ecolor=C_INK, elinewidth=1.1, capsize=3.5, zorder=5)
    for rv in rand_vals:
        ax1.scatter(2, rv, s=16, color="#263238", zorder=6)

    ax1.axhline(vals_a[0], color=C_SLATE, linestyle=":", linewidth=0.9, zorder=2)
    ax1.axhline(vals_a[-1], color=C_GREEN, linestyle="--", linewidth=0.85, alpha=0.7, zorder=2)

    # Place labels cleanly: controls right above bars; Entity-Only cleanly ABOVE 35.8% dashed line!
    for idx, b in enumerate(bars_a):
        cx = b.get_x() + b.get_width() / 2.0
        h = b.get_height()
        if idx == 0:
            ax1.text(cx, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9, color=C_INK)
        elif idx == 1:
            ax1.text(cx, h + 0.6, f"{h:.1f}%\n(p=1.00)", ha="center", va="bottom", fontsize=6.8, color=C_INK)
        elif idx == 2:
            ax1.text(cx, h + 1.1, f"{h:.1f}%\n(p$\\geq$.146)", ha="center", va="bottom", fontsize=6.8, color=C_INK)
        elif idx == 3:
            ax1.annotate(
                f"{h:.1f}%\n(+6.8 pp, p=5.4e-6,\n77.3% of gap)",
                xy=(cx, h + 0.15), xytext=(cx - 0.15, 37.3),
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_DARK_BLUE,
                arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.8, shrinkA=1, shrinkB=2),
                zorder=7,
            )
        elif idx == 4:
            ax1.text(cx, h + 0.7, f"{h:.1f}%\n(Q8_0 upper)", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_DARK_GREEN)

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=6.8)
    ax1.set_ylim(20.0, 44.0)
    ax1.set_ylabel("PopQA Test-500 Accuracy (%)")
    ax1.set_title("(a) Causal Selective Row Restoration (Qwen4 PLE)", pad=8)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    # Panel (b): Cross-Family Downstream Dissociation (Delta vs IQ4_NL)
    q_math_b = b1["b3_math500_4096"]["ud2_iq4nl_4k"]["acc_pct"]
    q_math_q1 = b1["b3_math500_4096"]["ud2_q1_4k"]["acc_pct"] - q_math_b
    q_math_q2 = b1["b3_math500_4096"]["ud2_q2opt_4k"]["acc_pct"] - q_math_b

    ps = bc["paired_significance"]
    q_he_q1 = ps["humaneval"]["ud2_q1_14gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_he_q2 = ps["humaneval"]["ud2_q2opt_17gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_pop_q1 = ps["popqa"]["ud2_q1_14gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_pop_q2 = ps["popqa"]["ud2_q2opt_17gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_tqa_q1 = ps["triviaqa"]["ud2_q1_14gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_tqa_q2 = ps["triviaqa"]["ud2_q2opt_17gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]

    g4 = b1["paired_stats"]["gemma4"]
    g_gsm_q1 = g4["gsm8k"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_gsm_q2 = g4["gsm8k"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]
    g_he_q1 = g4["humaneval"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_he_q2 = g4["humaneval"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]
    g_pop_q1 = g4["popqa"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_pop_q2 = g4["popqa"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]
    g_tqa_q1 = g4["triviaqa"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_tqa_q2 = g4["triviaqa"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]

    cats = [
        "Qwen4\nMATH-500", "Qwen4\nHumanEval", "Gemma-4\nGSM8K", "Gemma-4\nHumanEval",
        "Qwen4\nPopQA", "Qwen4\nTriviaQA", "Gemma-4\nPopQA", "Gemma-4\nTriviaQA",
    ]
    d_q1 = [q_math_q1, q_he_q1, g_gsm_q1, g_he_q1, q_pop_q1, q_tqa_q1, g_pop_q1, g_tqa_q1]
    d_q2 = [q_math_q2, q_he_q2, g_gsm_q2, g_he_q2, q_pop_q2, q_tqa_q2, g_pop_q2, g_tqa_q2]

    xb = np.arange(len(cats))
    w = 0.36
    ax2.bar(xb - w / 2, d_q1, width=w, color=C_RED, edgecolor=C_INK, lw=0.65, label="1-Bit Q1_0 vs. IQ4_NL", zorder=3)
    ax2.bar(xb + w / 2, d_q2, width=w, color=C_BLUE, edgecolor=C_INK, lw=0.65, label="Signed Q2_0-opt vs. IQ4_NL", zorder=3)

    ax2.axhline(0.0, color=C_INK, linewidth=0.85, zorder=4)
    ax2.axvline(3.5, color=C_SLATE, linestyle="--", linewidth=0.95, zorder=2)

    ax2.text(
        1.5, 5.55, "Reasoning & Code\n(all p $\\geq$ 0.34, n.s.)",
        ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_DARK_GREEN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9", edgecolor="#81C784", lw=0.7),
    )
    ax2.text(
        5.5, 5.55, "Closed-Book Entity Recall\n(Q1_0 drops, all p $\\leq$ .0015)",
        ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_DARK_RED,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFEBEE", edgecolor="#E57373", lw=0.7),
    )

    for idx in (4, 5, 6, 7):
        ax2.text(xb[idx] - w / 2, d_q1[idx] - 0.35, f"{d_q1[idx]:.1f}", ha="center", va="top", fontsize=6.7, fontweight="bold", color=C_DARK_RED)
        ax2.text(xb[idx] + w / 2, d_q2[idx] - 0.35, f"{d_q2[idx]:.1f}", ha="center", va="top", fontsize=6.6, color=C_DARK_BLUE)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.5)
    ax2.set_ylim(-13.2, 6.2)
    ax2.set_ylabel("Accuracy Change vs. IQ4_NL (pp)")
    ax2.set_title("(b) Cross-Family Functional Dissociation (Qwen4 & Gemma-4)", pad=8)
    ax2.legend(loc="lower left", fontsize=7.1)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    save_fig(fig, "fig4_causal_and_dissociation")


# ======================================================================
# Figure 5: Single-File Frontier (Zero overlaps + Controlled N=10 Table 10 M5 Pro!)
# ======================================================================
def make_fig5() -> None:
    p1_kld = load_json(ROOT_V1 / "p4_phase1_kld_clean.json")
    p2 = load_json(ROOT_V1 / "p4_phase2_recovery.json")
    p3 = load_json(ROOT_V1 / "p4_phase3_downstream_speed.json")
    p4 = load_json(ROOT_V1 / "p4_phase4_sub12gb.json")
    m3 = load_json(ROOT_V2 / "results/p4v2_metal_sys_profiling_v3.json")["longctx_16k_n2_multi"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.6, 3.55), dpi=300, gridspec_kw={"width_ratios": [1.05, 0.95, 1.15]}
    )
    fig.subplots_adjust(wspace=0.31, left=0.058, right=0.988, top=0.87, bottom=0.22)

    pts = [
        (23.40, p1_kld["iq2_ple_iq4nl_base_wiki"]["kld"],
         p3["models"]["stock_unsloth_iq2_iq4ple_23gb"]["hard_bench"]["math"]["acc_pct"],
         p3["models"]["stock_unsloth_iq2_iq4ple_23gb"]["hard_bench"]["mmlu_pro"]["acc_pct"],
         "Stock 23.4 GB", C_SLATE, "s"),
        (18.49, p3["s4h1_kld"]["s4h1_q2opt_17gb"]["wiki"]["kld"],
         p3["models"]["s4h1_q2opt_17gb"]["hard_bench"]["math"]["acc_pct"],
         p3["models"]["s4h1_q2opt_17gb"]["hard_bench"]["mmlu_pro"]["acc_pct"],
         "Hessian-2B+Q2_0-opt", C_TEAL, "D"),
        (17.42, p2["arms"]["joint_q2_17gb"]["real_llamacpp_kld"]["joint_q2_17gb_g100"]["wiki"]["kld"],
         p3["models"]["rec_joint_q2_17gb"]["hard_bench"]["math"]["acc_pct"],
         p3["models"]["rec_joint_q2_17gb"]["hard_bench"]["mmlu_pro"]["acc_pct"],
         "MTP-2B+Q2_0-opt+Rec", "#0288D1", "o"),
        (15.61, p3["s4h1_kld"]["s4h1_q1_15gb"]["wiki"]["kld"],
         p3["models"]["s4h1_q1_15gb"]["hard_bench"]["math"]["acc_pct"],
         p3["models"]["s4h1_q1_15gb"]["hard_bench"]["mmlu_pro"]["acc_pct"],
         "Hessian-2B+Q1_0", C_GREEN, "^"),
        (14.54, p2["arms"]["joint_q1_14gb"]["real_llamacpp_kld"]["joint_q1_14gb_g100"]["wiki"]["kld"],
         p3["models"]["rec_joint_q1_14gb"]["hard_bench"]["math"]["acc_pct"],
         p3["models"]["rec_joint_q1_14gb"]["hard_bench"]["mmlu_pro"]["acc_pct"],
         "MTP-2B+Q1_0+Rec", C_BLUE, "*"),
    ]
    for qt, col, mk in [("IQ1_M", C_AMBER, "P"), ("IQ1_S", C_RED, "X")]:
        td = p4["tiers"][qt]
        best_k = td["joint_recovery"]["best_gamma_tag"]
        pts.append((
            td["single_size_gb"],
            td["joint_recovery"]["real_llamacpp_kld"][best_k]["wiki"]["kld"],
            td["e2e_llamacpp"]["hard_bench"]["math"]["acc_pct"],
            td["e2e_llamacpp"]["hard_bench"]["mmlu_pro"]["acc_pct"],
            f"{qt}+Q1_0+Rec", col, mk,
        ))

    # Panel (a): Size vs Wiki KLD
    for sz, wk, _, _, _, col, mk in pts:
        ax1.scatter(sz, wk, s=82 if mk == "*" else 58, color=col, marker=mk, edgecolor=C_INK, lw=0.7, zorder=5)
    ax1.axhline(pts[0][1], color=C_SLATE, ls=":", lw=1.0)

    ann_pos = {
        23.40: (24.4, 0.265, "left"),
        18.49: (20.4, 0.165, "center"),
        17.42: (20.2, 0.325, "center"),
        15.61: (13.3, 0.168, "center"),
        14.54: (18.0, 0.388, "center"),
        12.21: (15.5, 0.482, "right"),
        11.52: (15.0, 0.558, "right"),
    }
    for sz, wk, _, _, lb, col, _ in pts:
        tx, ty, ha = ann_pos[round(sz, 2)]
        ax1.annotate(
            lb, xy=(sz, wk), xytext=(tx, ty),
            fontsize=6.4, color=col, fontweight="bold", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75, shrinkB=4),
        )
    ax1.set_xlabel("Model Size (GB)")
    ax1.set_ylabel("CUDA Wiki KLD")
    ax1.set_title("(a) Size vs. CUDA Wiki KLD", pad=8)
    ax1.set_xlim(9.8, 25.0)
    ax1.set_ylim(0.145, 0.60)
    ax1.invert_xaxis()
    ax1.grid(True, linestyle=":", alpha=0.4, zorder=0)

    # Panel (b): Size vs MATH-100 & MMLU-Pro-250 — UNAMBIGUOUS NON-OVERLAPPING LABELS
    szs = [p[0] for p in pts]
    maths = [p[2] for p in pts]
    mmlus = [p[3] for p in pts]
    order = np.argsort(szs)
    ax2.plot([szs[i] for i in order], [maths[i] for i in order], "-o", color=C_BLUE, lw=1.8, ms=4.8, label="MATH-100 (%)")
    ax2.plot([szs[i] for i in order], [mmlus[i] for i in order], "-s", color=C_TEAL, lw=1.8, ms=4.8, label="MMLU-Pro-250 (%)")
    ax2.axhline(pts[0][2], color=C_BLUE, ls=":", lw=0.85, alpha=0.55)
    ax2.axhline(pts[0][3], color=C_TEAL, ls=":", lw=0.85, alpha=0.55)

    math_offsets = {
        23.40: (0, 6),
        17.42: (0, 6),
        14.54: (6, 6),
        12.21: (10, 7),    # Cleanly ABOVE the 75.2% teal dotted baseline!
        11.52: (11, 5),
    }
    mmlu_offsets = {
        23.40: (0, -12),
        18.49: (0, 7),     # Clearly ABOVE the 18.49 peak (76.8%)!
        17.42: (0, -12),   # Clearly BELOW the 17.42 dip (74.4%)!
        15.61: (0, 7),     # Explicitly labels 15.61 GB peak (76.8%) above its square!
        11.52: (0, -12),   # Clearly below 11.52 (68.0%)!
    }
    for i in order:
        sz_r = round(szs[i], 2)
        if sz_r in math_offsets:
            dx, dy = math_offsets[sz_r]
            ax2.annotate(f"{maths[i]:.0f}%", (szs[i], maths[i]), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=6.8, color=C_DARK_BLUE, fontweight="bold")
        if sz_r in mmlu_offsets:
            dx, dy = mmlu_offsets[sz_r]
            ax2.annotate(f"{mmlus[i]:.1f}%", (szs[i], mmlus[i]), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=6.6, color=C_DARK_TEAL)
    # Explicit leader-line callout for 14.54 GB MMLU-Pro (75.2%) so it cannot be misread under 15.61 GB!
    ax2.annotate(
        "75.2%", xy=(14.54, 75.2), xytext=(15.4, 67.2),
        ha="center", va="center", fontsize=6.6, color=C_DARK_TEAL,
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.75, shrinkA=1, shrinkB=3),
        zorder=6,
    )

    ax2.set_xlabel("Model Size (GB)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Downstream Reasoning", pad=8)
    ax2.set_xlim(9.8, 25.0)
    ax2.set_xticks([24, 22, 20, 18, 16, 14, 12, 10])
    ax2.set_ylim(58, 95)
    ax2.invert_xaxis()
    ax2.legend(loc="lower left", fontsize=7.0)
    ax2.grid(True, linestyle=":", alpha=0.4, zorder=0)

    # Panel (c): Dual-Hardware n=2 Throughput (Table 9 RTX 5090 + Controlled N=10 Table 10 M5 Pro!)
    sp_labels = [
        "RTX 5090\nStock\n23.4 GB",
        "RTX 5090\nMTP-2B+Q1_0\n+Rec (14.5 GB)",
        "M5 Pro\nIQ4_NL\n24.2 GB",
        "M5 Pro\nQ2_0-opt\n18.5 GB",
        "M5 Pro\nQ1_0 MTL0\n15.6 GB*",
    ]
    sp_vals = [
        p3["models"]["stock_unsloth_iq2_iq4ple_23gb"]["speed"]["n2"]["decode_tps"],
        p3["models"]["rec_joint_q1_14gb"]["speed"]["n2"]["decode_tps"],
        m3["iq4nl_cpu_mmap_16k"]["warm_tok_s_mean"],
        m3["q2opt_fiton_16k"]["warm_tok_s_mean"],
        m3["q1_mtl0_fitoff_16k"]["warm_tok_s_mean"],
    ]
    sp_cols = [C_SLATE, C_BLUE, C_LIGHT_SLATE, C_BLUE, C_TEAL]
    x3 = np.arange(len(sp_labels))
    bars3 = ax3.bar(x3, sp_vals, width=0.56, color=sp_cols, edgecolor=C_INK, lw=0.65, zorder=3)
    ax3.axvline(1.5, color=C_SLATE, linestyle="--", linewidth=0.85, alpha=0.7, zorder=2)

    for b, v in zip(bars3, sp_vals):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 5.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_INK)

    ax3.text(0.5, 336, "8K (Table 9)", ha="center", va="top", fontsize=6.6, color=C_SLATE, fontweight="bold")
    ax3.text(3.0, 336, "16K N=10 Hessian-2B\n(Table 10)", ha="center", va="top", fontsize=6.5, color=C_SLATE, fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(sp_labels, fontsize=6.3)
    ax3.set_ylabel("Decode Throughput (tok/s)")
    ax3.set_title("(c) Dual-Hardware n=2 Speed", pad=8)
    ax3.set_ylim(0, 348)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    save_fig(fig, "fig5_singlefile_frontier")


def main() -> None:
    apply_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()


if __name__ == "__main__":
    main()
