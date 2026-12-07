#!/usr/bin/env python3
"""
Generates 9 publication-ready English dark-theme figures (210 DPI) in
results/charts_en/ for the two-column IEEEtran technical report
(dch_prediction_ieee_paper.tex).

  fig01_architecture_protocol.png   -- Out-of-order strided prediction pipeline & 56-B DHVP header
  fig02_predictor_distance_dmax.png -- Gap-PSNR decay, Sunset H0 crossover & d_max (30 dB) heatmap
  fig03_factorial_2x2_predictors.png-- Complete 2x2 codec matrix x 9 predictors (corpus & natural)
  fig04_ooo_batch_vs_distance.png   -- 8/16/32/64-bit x stride d (32b crossover, natural splines, buf)
  fig05_ooo_schedule_and_pareto.png -- Real DHVP schedule (N=24, d=4) & drop-gap buffer Pareto
  fig06_drop_gap_rd_and_tol2.png    -- Sunset drop-gap R-D, Calm 87x curve & closed-loop tol=+-2
  fig07_heatmap_wire_and_fps.png    -- 6x9 per-video delta vs d=1, anchor/gap wire & live TCP FPS
  fig08_visual_aurora_vs_dynamic.png-- Smooth Aurora (+7.2 dB) vs sharp Dynamic (Gibbs ringing)
  fig09_distance_breakdown_1d.png   -- Visual d_max breakdown (Sunset t=37) & real 1D pixel splines
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from codec.predictors import (
    PREDICTOR_ORDER,
    build_anchor_schedule,
    compute_residual_stats,
    predict_gap_frames,
    render_error_heatmap_ppm,
)
from network.stream_nodes import plan_out_of_order_schedule
from video.generator import create_preset_source

JSON_PATH = os.path.join(ROOT, "results", "experiment_results.json")
CHART_DIR = os.path.join(ROOT, "results", "charts_en")
os.makedirs(CHART_DIR, exist_ok=True)

BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"

C_8 = "#38bdf8"
C_16 = "#10b981"
C_32 = "#f59e0b"
C_64 = "#f43f5e"
C_PURP = "#a78bfa"
C_CYAN = "#22d3ee"
C_YEL = "#facc15"
C_PINK = "#ec4899"
C_SLATE = "#94a3b8"

BIT_COLORS = {8: C_8, 16: C_16, 32: C_32, 64: C_64}
BIT_WIDTHS = [8, 16, 32, 64]

PRED_COLORS = {
    "prev_hold": C_SLATE,
    "nearest": "#60a5fa",
    "linear": C_16,
    "linear_extrap": C_64,
    "catmull_rom": C_32,
    "pchip": C_CYAN,
    "akima": C_PURP,
    "cubic_natural": C_PINK,
    "bspline_cubic": C_YEL,
}

PRED_EN = {
    "prev_hold": "Prev-Hold",
    "nearest": "Nearest",
    "linear": "Linear",
    "linear_extrap": "Lin-Extrap",
    "catmull_rom": "Catmull-Rom",
    "pchip": "PCHIP",
    "akima": "Akima",
    "cubic_natural": "Cubic Nat.",
    "bspline_cubic": "B-Spline",
}

PRESET_ORDER = [
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
]
PRESET_EN = {
    "natur_nordlys": "Aurora (nat.)",
    "natur_fossefall": "Waterfall (nat.)",
    "natur_solnedgang": "Sunset (nat.)",
    "dynamisk": "Dynamic (syn.)",
    "rolig": "Calm (syn.)",
    "stress": "Stress (syn.)",
}

plt.rcParams.update({
    "figure.facecolor": BG_ROOT,
    "axes.facecolor": BG_CARD,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": FG_TEXT,
    "axes.titlecolor": FG_TEXT,
    "xtick.color": FG_MUTED,
    "ytick.color": FG_MUTED,
    "text.color": FG_TEXT,
    "grid.color": BORDER,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
    "savefig.facecolor": BG_ROOT,
    "savefig.dpi": 210,
})


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls="--", alpha=0.35, color=BORDER)
    ax.tick_params(colors=FG_MUTED, labelsize=7.9)


def _ppm_to_rgb(ppm_bytes: bytes) -> np.ndarray:
    nl1 = ppm_bytes.index(b"\n")
    nl2 = ppm_bytes.index(b"\n", nl1 + 1)
    nl3 = ppm_bytes.index(b"\n", nl2 + 1)
    w_s, h_s = ppm_bytes[nl1 + 1:nl2].split()
    w, h = int(w_s), int(h_s)
    return np.frombuffer(ppm_bytes[nl3 + 1:], dtype=np.uint8).reshape(h, w, 3)


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str,
         ec: str, fc: str = BG_PANEL, title_col: str | None = None, fs_t: float = 7.7, fs_b: float = 6.3) -> None:
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                       facecolor=fc, edgecolor=ec, linewidth=1.35)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
            fontsize=fs_t, fontweight="bold", color=title_col or ec)
    if body:
        ax.text(x + w / 2, y + h * 0.29, body, ha="center", va="center",
                fontsize=fs_b, color=FG_TEXT, linespacing=1.22)


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, col: str = FG_MUTED,
           label: str = "", lx: float = 0.0, ly: float = 0.0) -> None:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=col, lw=1.35))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                ha="center", va="center", fontsize=6.0, color=col, fontweight="bold")


# ───────────────────────────────────────────────────────────────────────────
# Fig 01: End-to-End Out-of-Order Architecture & 56-byte DHVP Binary Header
# ───────────────────────────────────────────────────────────────────────────

def fig01_architecture() -> None:
    fig = plt.figure(figsize=(15.4, 6.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.25, 0.92], hspace=0.14,
                           left=0.015, right=0.985, top=0.91, bottom=0.03)

    # Panel A: Pipeline
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.005, 0.04), 0.99, 0.90, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor=BG_CARD, edgecolor=BORDER, lw=1.0))
    ax.text(0.02, 0.88, "(A)  Out-of-Order Strided Anchor Batching, Temporal Prediction & 2×2 Codec Pipeline (Live Loopback TCP)",
            fontsize=9.1, fontweight="bold", color=FG_TEXT, va="center")

    _box(ax, 0.022, 0.36, 0.125, 0.36, "Input Video",
         "N frames (128×96 RGB)\nStride d ≥ 1, gap g = d−1\nA = {0, d, 2d, …} ∪ {N−1}", C_8)

    # Upper branch: Anchor stream
    _box(ax, 0.185, 0.56, 0.145, 0.24, "PASS_ANCHOR (0)",
         "k = W/8 strided anchors\nΔA_j = (A_j − A_{j−1}) mod 256\nAlways 100% lossless!", C_32)
    _box(ax, 0.365, 0.56, 0.155, 0.24, "2×2 Codec (Anchor)",
         "QT ∈ {flat, skip, dual, hybrid}\nHuff ∈ {Off (raw), On (canon.)}\nSeparate Anchor Codebook", C_32)

    # Lower branch: Gap stream
    _box(ax, 0.185, 0.14, 0.145, 0.29, "9-Predictor Engine",
         "float64 → clip(⌊x+0.5⌋,0,255)\nLocal stencil A[l..r(t)]\n(max_diff = 0 vs. SciPy)", C_CYAN)
    _box(ax, 0.365, 0.14, 0.155, 0.29, "2×2 Codec (Gap)",
         "R_t = (F_t − P_t) mod 256\ntol=0 lossless | tol>0 SKIP\ndrop-gap: 0 gap wire bytes", C_16)

    # Scheduler + TCP
    _box(ax, 0.555, 0.31, 0.125, 0.42, "Interleaved\nScheduler",
         "Emit gap batch once\nr(t) ≤ max anchor rx\nDHVP header + frame_ids\nTCP_NODELAY loopback", C_PURP)

    # Receiver + Reorder buffer
    _box(ax, 0.715, 0.31, 0.135, 0.42, "Receiver +\nReorder Buffer",
         "Dual Huff Decoders\nDeterministic P_t synth.\nFlush ready F_t in order\nPeak Buf = f(k, d, r)", C_PINK)

    _box(ax, 0.880, 0.36, 0.100, 0.36, "Display Out",
         "F_0, F_1, …, F_{N−1}\nPer-packet CRC32\n+ display-order\nintegrity check", C_16)

    _arrow(ax, 0.147, 0.60, 0.185, 0.68, C_32, "A_j", 0, 0.04)
    _arrow(ax, 0.147, 0.47, 0.185, 0.29, C_CYAN, "G_t", -0.002, -0.05)
    _arrow(ax, 0.258, 0.56, 0.258, 0.43, C_YEL, "Â_j = A_j\n(zero drift)", 0.042, 0.0)
    _arrow(ax, 0.330, 0.68, 0.365, 0.68, C_32)
    _arrow(ax, 0.330, 0.285, 0.365, 0.285, C_16, "P_t", 0, 0.035)
    _arrow(ax, 0.520, 0.66, 0.555, 0.57, C_32)
    _arrow(ax, 0.520, 0.30, 0.555, 0.44, C_16)
    _arrow(ax, 0.680, 0.52, 0.715, 0.52, C_PURP, "TCP", 0, 0.045)
    _arrow(ax, 0.850, 0.52, 0.880, 0.52, C_16, "CRC", 0, 0.045)

    # Bottom caption strip inside panel A
    ax.text(0.50, 0.08,
            "2×2 Factorial Matrix:   raw_flat (No Huff, No QT)   |   raw_qt (No Huff, QT-Skip)   |   huff_flat (Huff, No QT)   |   huff_qt_skip (Huff + QT-Skip)   |   huff_qt_dual (Huff + QT-Dual)",
            ha="center", va="center", fontsize=6.5, color=FG_MUTED)

    # Panel B: 56-byte DHVP Binary Packet Layout
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.add_patch(FancyBboxPatch((0.005, 0.04), 0.99, 0.90, boxstyle="round,pad=0.008,rounding_size=0.015",
                                 facecolor=BG_CARD, edgecolor=BORDER, lw=1.0))
    ax2.text(0.02, 0.85, "(B)  Fixed 56-Byte Big-Endian DHVP Header (>4sIHHBBBBBBBBBBHIIIIIIII)  +  2m-Byte frame_ids  +  Variable Payloads",
             fontsize=9.0, fontweight="bold", color=FG_TEXT, va="center")

    # Byte fields row 1 (bytes 0..27)
    row1 = [
        ("0–3 (4B)", "magic\nb'DHVP'", 0.082, C_8),
        ("4–7 (4B)", "packet_id\nuint32 tx", 0.082, C_8),
        ("8–11 (4B)", "width, height\n2×uint16", 0.085, C_8),
        ("12 (1B)", "ch\n1|3", 0.042, C_CYAN),
        ("13 (1B)", "W\n8..64", 0.044, C_CYAN),
        ("14 (1B)", "m\n1..k", 0.042, C_CYAN),
        ("15 (1B)", "pass\n0|1|2", 0.045, C_32),
        ("16 (1B)", "pred\n0..8", 0.045, C_32),
        ("17 (1B)", "stride\nd", 0.045, C_32),
        ("18 (1B)", "qt_m\n0..3", 0.045, C_16),
        ("19 (1B)", "b_min\n2..16", 0.045, C_16),
        ("20 (1B)", "tol\n0..255", 0.045, C_16),
        ("21 (1B)", "flags\n8 bits", 0.050, C_PINK),
        ("22–23 (2B)", "N_clip\nuint16", 0.062, C_PURP),
        ("24–27 (4B)", "recon_crc32\nuint32", 0.095, C_64),
        ("28–31 (4B)", "tree_len\nuint32", 0.096, C_16),
    ]
    cx = 0.022
    for off, txt, bw, col in row1:
        ax2.add_patch(FancyBboxPatch((cx, 0.50), bw - 0.004, 0.25,
                                     boxstyle="round,pad=0.002,rounding_size=0.006",
                                     facecolor=BG_PANEL, edgecolor=col, lw=1.05))
        ax2.text(cx + (bw - 0.004) / 2, 0.695, off, ha="center", va="center", fontsize=4.9, color=col, fontweight="bold")
        ax2.text(cx + (bw - 0.004) / 2, 0.585, txt, ha="center", va="center", fontsize=5.3, color=FG_TEXT, linespacing=1.15)
        cx += bw

    # Row 2 (bytes 32..55 + variable trailing payloads)
    row2 = [
        ("32–35 (4B)", "calm_tbl_len", 0.088, C_16),
        ("36–39 (4B)", "calm_bit_cnt", 0.088, C_16),
        ("40–43 (4B)", "calm_data_len", 0.090, C_16),
        ("44–47 (4B)", "act_tbl_len", 0.086, C_32),
        ("48–51 (4B)", "act_bit_cnt", 0.086, C_32),
        ("52–55 (4B)", "act_data_len", 0.090, C_32),
        ("56..56+2m−1", "frame_ids\nm × uint16 (OOO!)", 0.130, C_PURP),
        ("var", "QT Δ-tree\nKEEP|RAW|XOR", 0.095, C_16),
        ("var", "CALM tbl + bits\n(optional)", 0.100, C_CYAN),
        ("var", "ACT tbl + bits\n(or raw bytes)", 0.100, C_32),
    ]
    cx = 0.022
    for off, txt, bw, col in row2:
        ax2.add_patch(FancyBboxPatch((cx, 0.19), bw - 0.004, 0.24,
                                     boxstyle="round,pad=0.002,rounding_size=0.006",
                                     facecolor=BG_PANEL, edgecolor=col, lw=1.05))
        ax2.text(cx + (bw - 0.004) / 2, 0.375, off, ha="center", va="center", fontsize=5.0, color=col, fontweight="bold")
        ax2.text(cx + (bw - 0.004) / 2, 0.270, txt, ha="center", va="center", fontsize=5.4, color=FG_TEXT, linespacing=1.15)
        cx += bw

    ax2.text(0.50, 0.10,
             "Byte 21 flags bitfield:   bits 0..1 = act_update (KEEP/DELTA/FULL)   •   bits 2..3 = calm_update   •   bits 4..5 = tree_ser (KEEP/RAW/XOR_RLE)   •   bit 6 = use_huffman (0x40)   •   bit 7 = escape_singletons (0x80)",
             ha="center", va="center", fontsize=6.15, color=C_PINK, fontweight="bold")

    fig.suptitle(
        "Out-of-Order Temporal Prediction + Multi-Width Batch-DCH + Quadtree Architecture (DHVP v1)",
        fontsize=11.8, fontweight="bold", y=0.965, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig01_architecture_protocol.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 02: Gap-PSNR Decay, Sunset H0 Crossover & d_max (30 dB) Heatmap
# ───────────────────────────────────────────────────────────────────────────

def fig02_distance_and_dmax(data: dict) -> None:
    curves = data["part_a_curves"]
    strides = sorted(set(r["stride"] for r in curves))

    fig = plt.figure(figsize=(15.8, 5.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.05, 1.15], wspace=0.25,
                           left=0.05, right=0.975, top=0.82, bottom=0.16)

    # Panel A: Mean 3-nature gap-PSNR vs stride d
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "both")
    for pr in PREDICTOR_ORDER:
        ys = [float(np.mean([r["gap_psnr_db"] for r in curves
                             if r["predictor"] == pr and r["stride"] == s and r["preset"].startswith("natur_")]))
              for s in strides]
        lw = 2.0 if pr in ("pchip", "catmull_rom", "cubic_natural", "linear") else 1.35
        ls = "--" if pr in ("prev_hold", "linear_extrap", "nearest") else "-"
        ax1.plot(strides, ys, marker="o", ms=3.4, lw=lw, ls=ls, color=PRED_COLORS[pr], label=PRED_EN[pr])
    for thr, col, lbl in [(35, C_16, "35 dB"), (30, C_YEL, "30 dB"), (25, C_64, "25 dB")]:
        ax1.axhline(thr, color=col, ls=":", lw=0.95, alpha=0.8)
        ax1.text(24.2, thr + 0.25, lbl, fontsize=6.4, color=col, ha="right", fontweight="bold")
    ax1.set_xticks(strides)
    ax1.set_xlabel("Anchor Stride d  (gap = d − 1 dropped frames)", fontsize=8.4)
    ax1.set_ylabel("Mean Gap-Frame PSNR (3 natural clips) [dB]", fontsize=8.4)
    ax1.set_title("(A) Natural-Video Prediction Decay vs. d\n(Higher is better; causal extrap. diverges fastest)", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(17.5, 37.2)
    ax1.legend(fontsize=6.4, ncol=2, loc="upper right", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Sunset combined H0(d) vs d=1 sequential baseline
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "both")
    sol_d1 = [r["d1_combined_h0_bpb"] for r in curves if r["preset"] == "natur_solnedgang"][0]
    ax2.axhline(sol_d1, color="#ffffff", ls="--", lw=1.35, label=f"d=1 baseline ({sol_d1:.2f} b/B)")
    for pr in ("pchip", "akima", "catmull_rom", "cubic_natural", "linear", "bspline_cubic", "nearest", "linear_extrap"):
        ys = [[r["combined_h0_bpb"] for r in curves
               if r["preset"] == "natur_solnedgang" and r["predictor"] == pr and r["stride"] == s][0]
              for s in strides]
        ls = "--" if pr in ("nearest", "linear_extrap") else "-"
        ax2.plot(strides, ys, marker="s", ms=3.0, lw=1.55, ls=ls, color=PRED_COLORS[pr], label=PRED_EN[pr])
    ax2.axhspan(3.2, sol_d1, color=C_16, alpha=0.09)
    ax2.text(13.0, sol_d1 - 0.14, "Lossless entropy win (H₀ < d=1)", fontsize=6.6, color=C_16, ha="center", fontweight="bold")
    ax2.set_xticks(strides)
    ax2.set_xlabel("Anchor Stride d", fontsize=8.4)
    ax2.set_ylabel("Combined 0th-Order Entropy H₀ [bit/byte]", fontsize=8.4)
    ax2.set_title("(B) Sunset Entropy Crossover vs. d=1\n(Only d = 2 beats d = 1 on fast wave shimmer)", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(3.32, 4.90)
    ax2.legend(fontsize=6.2, ncol=2, loc="center right", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: d_max (gap-PSNR >= 30 dB) heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    mat = np.zeros((len(PRESET_ORDER), len(PREDICTOR_ORDER)), dtype=int)
    for ri, p in enumerate(PRESET_ORDER):
        for ci, pr in enumerate(PREDICTOR_ORDER):
            row = [x for x in data["dmax_summary"] if x["preset"] == p and x["predictor"] == pr][0]
            mat[ri, ci] = row["d_max_psnr30"]
    im = ax3.imshow(mat, cmap="viridis", vmin=1, vmax=6, aspect="auto")
    for ri in range(len(PRESET_ORDER)):
        for ci in range(len(PREDICTOR_ORDER)):
            v = mat[ri, ci]
            rgba = im.cmap(im.norm(v))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax3.text(ci, ri, f"d={v}", ha="center", va="center", fontsize=7.0,
                     fontweight="bold", color="#0b1120" if lum > 0.5 else "#ffffff")
    ax3.set_xticks(range(len(PREDICTOR_ORDER)))
    ax3.set_xticklabels([PRED_EN[p] for p in PREDICTOR_ORDER], rotation=32, ha="right", fontsize=7.3)
    ax3.set_yticks(range(len(PRESET_ORDER)))
    ax3.set_yticklabels([PRESET_EN[p] for p in PRESET_ORDER], fontsize=7.6)
    ax3.set_title("(C) Maximum Safe Stride d_max (PSNR ≥ 30 dB)\n(6 clips × 9 predictors; d=1 = no safe gap)", fontsize=9.2, fontweight="bold")
    cb = fig.colorbar(im, ax=ax3, fraction=0.042, pad=0.02, ticks=[1, 2, 3, 4, 5, 6])
    cb.set_label("d_max", fontsize=7.4, color=FG_MUTED)
    cb.ax.tick_params(labelsize=7.0, colors=FG_MUTED)

    fig.suptitle(
        "Part A (540 Curves): Prediction Quality Decay, Entropy Crossover, and Maximum Distance Bounds d_max",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig02_predictor_distance_dmax.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 03: Complete 2x2 Codec Factorial Matrix x 9 Predictors (d=2, 16-bit)
# ───────────────────────────────────────────────────────────────────────────

def fig03_factorial_2x2(data: dict) -> None:
    pb = data["part_b_factorial"]
    pc = data["part_c_batch_stride"]
    combos = [
        ("raw_flat", "No Huff, No QT (raw_flat)", C_SLATE),
        ("raw_qt", "No Huff + QT (raw_qt)", C_32),
        ("huff_flat", "Huff, No QT (huff_flat)", C_8),
        ("huff_qt_skip", "Huff + QT-Skip", C_PURP),
        ("huff_qt_dual", "Huff + QT-Dual", C_16),
    ]

    fig = plt.figure(figsize=(15.8, 5.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.48, 1.0], wspace=0.20,
                           left=0.05, right=0.98, top=0.82, bottom=0.18)

    # Panel A: All 6 videos corpus (18.5625 MiB)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "y")
    xs = np.arange(len(PREDICTOR_ORDER))
    bw_bar = 0.165
    for ci, (ck, clbl, col) in enumerate(combos):
        vals = []
        for pr in PREDICTOR_ORDER:
            rs = [r for r in pb if r["predictor"] == pr and r["codec_combo"] == ck]
            vals.append(sum(r["raw_bytes"] for r in rs) / sum(r["wire_bytes"] for r in rs))
        off = (ci - 2) * bw_bar
        bars = ax1.bar(xs + off, vals, width=bw_bar * 0.94, color=col, label=clbl, edgecolor="#0b1120", lw=0.4)
        if ck == "huff_qt_dual":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v - 0.08, f"{v:.2f}×",
                         ha="center", va="top", fontsize=5.6, rotation=90, color="#0b1120", fontweight="bold")
    d1_all = [r for r in pc if r["stride"] == 1 and r["bit_width"] == 16 and r["codec_combo"] == "huff_qt_dual"]
    r_d1_all = sum(r["raw_bytes"] for r in d1_all) / sum(r["wire_bytes"] for r in d1_all)
    ax1.axhline(r_d1_all, color=C_YEL, ls="--", lw=1.25, label=f"In-order d=1 ref ({r_d1_all:.2f}×)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([PRED_EN[p] for p in PREDICTOR_ORDER], rotation=26, ha="right", fontsize=7.9)
    ax1.set_ylabel("Total Lossless TCP Ratio (raw / wire) [×]", fontsize=8.4)
    ax1.set_ylim(0, 4.38)
    ax1.set_title("(A) Full 6-Video Corpus — 2×2 Codec Factorial Matrix\n(d = 2, 16-bit, 100% lossless, 528 frames = 18.5625 MiB)", fontsize=9.3, fontweight="bold")
    ax1.legend(fontsize=6.5, ncol=3, loc="upper left", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: 3 Natural clips only (huff_qt_dual vs d=1)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "y")
    d1_nat = [r for r in pc if r["stride"] == 1 and r["bit_width"] == 16 and r["codec_combo"] == "huff_qt_dual" and r["preset"].startswith("natur_")]
    r_d1_nat = sum(r["raw_bytes"] for r in d1_nat) / sum(r["wire_bytes"] for r in d1_nat)
    nat_vals = []
    for pr in PREDICTOR_ORDER:
        rs = [r for r in pb if r["predictor"] == pr and r["codec_combo"] == "huff_qt_dual" and r["preset"].startswith("natur_")]
        nat_vals.append(sum(r["raw_bytes"] for r in rs) / sum(r["wire_bytes"] for r in rs))
    cols_b = [C_16 if v > r_d1_nat else (C_CYAN if v >= r_d1_nat - 0.01 else C_SLATE) for v in nat_vals]
    bars2 = ax2.bar(xs, nat_vals, width=0.66, color=cols_b, edgecolor="#0b1120", lw=0.6)
    ax2.axhline(r_d1_nat, color=C_YEL, ls="--", lw=1.35, label=f"In-order d=1 natural ref ({r_d1_nat:.3f}×)")
    for b, v in zip(bars2, nat_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}×",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold" if v > r_d1_nat else "normal",
                 color=C_16 if v > r_d1_nat else FG_TEXT)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([PRED_EN[p] for p in PREDICTOR_ORDER], rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylabel("Lossless TCP Ratio (3 natural clips) [×]", fontsize=8.4)
    ax2.set_ylim(2.0, 2.92)
    ax2.set_title("(B) Natural Videos Only (264 frames, 16-bit Huff+QT-Dual)\nGreen bars BEAT sequential d = 1 losslessly!", fontsize=9.3, fontweight="bold")
    ax2.legend(fontsize=7.1, loc="lower right", facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Part B (270 Live TCP Runs): Complete 2×2 Huffman × Quadtree Matrix Across All Nine Predictors",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig03_factorial_2x2_predictors.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 04: Out-of-Order Batch Width (8/16/32/64b) vs. Stride d
# ───────────────────────────────────────────────────────────────────────────

def fig04_ooo_batch_vs_distance(data: dict) -> None:
    pc = data["part_c_batch_stride"]
    pc2 = data["part_c2_pred_bitwidth"]
    pd = data["part_d_drop_gap"]
    strides_c = [1, 2, 4, 6, 8, 12, 16]

    fig = plt.figure(figsize=(15.8, 5.3))
    gs = gridspec.GridSpec(1, 3, wspace=0.23, left=0.05, right=0.98, top=0.82, bottom=0.14)

    # Panel A: Corpus lossless ratio vs d (linear, huff_qt_dual)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "both")
    for bw in BIT_WIDTHS:
        ys = []
        for s in strides_c:
            rs = [r for r in pc if r["stride"] == s and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual"]
            ys.append(sum(r["raw_bytes"] for r in rs) / sum(r["wire_bytes"] for r in rs))
        ax1.plot(strides_c, ys, "-o", ms=4.5, lw=1.9, color=BIT_COLORS[bw], label=f"{bw}-bit (k={bw//8})")
        if bw == 64:
            ax1.scatter([16], [ys[-1]], marker="X", s=110, color="#ffffff", edgecolor=C_64, lw=1.2, zorder=7)
            ax1.annotate("span=112 ≥ 88!", (16, ys[-1]), xytext=(-10, -16), textcoords="offset points",
                         fontsize=6.5, color=C_64, fontweight="bold", ha="right")
    ax1.axvline(6, color=C_32, ls=":", lw=1.1, alpha=0.85)
    ax1.text(6.25, 3.63, "32-bit overtakes\n16-bit at d ≥ 6", fontsize=6.6, color=C_32, fontweight="bold")
    ax1.set_xticks(strides_c)
    ax1.set_xlabel("Anchor Stride d", fontsize=8.4)
    ax1.set_ylabel("Corpus Lossless TCP Ratio [×]", fontsize=8.4)
    ax1.set_ylim(1.65, 4.0)
    ax1.set_title("(A) Corpus Lossless Ratio vs. Stride d\n(Linear predictor, Huff+QT-Dual, 528 frames)", fontsize=9.1, fontweight="bold")
    ax1.legend(fontsize=7.0, loc="lower left", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Natural lossless ratio across bit-widths (d=1 vs d=2 splines & d=4 cubic)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "y")
    bx = np.arange(len(BIT_WIDTHS))
    bar_w = 0.17
    series = [
        ("d=1 in-order", C_SLATE, [
            sum(r["raw_bytes"] for r in pc if r["stride"] == 1 and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual" and r["preset"].startswith("natur_")) /
            sum(r["wire_bytes"] for r in pc if r["stride"] == 1 and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual" and r["preset"].startswith("natur_"))
            for bw in BIT_WIDTHS]),
        ("d=2 Linear", C_16, [
            sum(r["raw_bytes"] for r in pc2 if r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == "linear" and r["preset"].startswith("natur_")) /
            sum(r["wire_bytes"] for r in pc2 if r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == "linear" and r["preset"].startswith("natur_"))
            for bw in BIT_WIDTHS]),
        ("d=2 Catmull-Rom", C_32, [
            sum(r["raw_bytes"] for r in pc2 if r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == "catmull_rom" and r["preset"].startswith("natur_")) /
            sum(r["wire_bytes"] for r in pc2 if r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == "catmull_rom" and r["preset"].startswith("natur_"))
            for bw in BIT_WIDTHS]),
        ("d=2 Cubic Nat.", C_PINK, [
            sum(r["raw_bytes"] for r in pc2 if r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == "cubic_natural" and r["preset"].startswith("natur_")) /
            sum(r["wire_bytes"] for r in pc2 if r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == "cubic_natural" and r["preset"].startswith("natur_"))
            for bw in BIT_WIDTHS]),
        ("d=4 Cubic Nat.", C_PURP, [
            sum(r["raw_bytes"] for r in pc2 if r["stride"] == 4 and r["bit_width"] == bw and r["predictor"] == "cubic_natural" and r["preset"].startswith("natur_")) /
            sum(r["wire_bytes"] for r in pc2 if r["stride"] == 4 and r["bit_width"] == bw and r["predictor"] == "cubic_natural" and r["preset"].startswith("natur_"))
            for bw in BIT_WIDTHS]),
    ]
    for si, (lbl, col, vals) in enumerate(series):
        off = (si - 2) * bar_w
        ax2.bar(bx + off, vals, width=bar_w * 0.93, color=col, label=lbl, edgecolor="#0b1120", lw=0.4)
    # Annotate key gains over d=1
    ax2.text(0, 2.64, "+6.2%", ha="center", fontsize=6.4, color=C_32, fontweight="bold")
    ax2.text(1, 2.75, "+1.0%", ha="center", fontsize=6.4, color=C_32, fontweight="bold")
    ax2.text(3 + 2 * bar_w, 1.98, "+6.6%", ha="center", fontsize=6.3, color=C_PURP, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([f"{w}-bit\n(k={w//8})" for w in BIT_WIDTHS], fontsize=7.9)
    ax2.set_ylabel("Natural-Video Lossless Ratio [×]", fontsize=8.4)
    ax2.set_ylim(1.4, 2.95)
    ax2.set_title("(B) Natural-Video Lossless Splines × Width\n(Part C2: beats d=1 at 8b, 16b & 64b)", fontsize=9.1, fontweight="bold")
    ax2.legend(fontsize=6.3, ncol=2, loc="upper right", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Peak reorder buffer — lossless interleaved (solid) vs drop-gap streaming (dashed)
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "both")
    for bw in BIT_WIDTHS:
        buf_ll = [max(r["peak_reorder_frames"] for r in pc
                      if r["stride"] == s and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual")
                  for s in strides_c]
        ax3.plot(strides_c, buf_ll, "-o", ms=3.8, lw=1.8, color=BIT_COLORS[bw], label=f"{bw}b lossless (interl.)")
    for bw in (16, 32):
        dg_s = [2, 4, 6, 8, 12, 16]
        buf_dg = [max(r["peak_reorder_frames"] for r in pd
                      if r["stride"] == s and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual" and r["predictor"] == "linear")
                  for s in dg_s]
        ax3.plot(dg_s, buf_dg, "--^", ms=3.6, lw=1.35, color=BIT_COLORS[bw], alpha=0.85, label=f"{bw}b drop-gap (k·d)")
    ax3.set_xticks(strides_c)
    ax3.set_xlabel("Anchor Stride d", fontsize=8.4)
    ax3.set_ylabel("Peak Client Reorder Buffer [frames]", fontsize=8.4)
    ax3.set_ylim(0, 54)
    ax3.set_title("(C) Measured Peak Reorder Buffer (Linear)\n(Interleaved lossless stays flat; drop-gap = k·d)", fontsize=9.1, fontweight="bold")
    ax3.legend(fontsize=6.3, loc="upper left", facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Parts C & C2 (1,008 Table Rows): Out-of-Order Batch Bit-Width (8/16/32/64-bit) vs. Anchor Stride",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig04_ooo_batch_vs_distance.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 05: Real DHVP Out-of-Order Schedule & Drop-Gap Buffer Pareto
# ───────────────────────────────────────────────────────────────────────────

def fig05_schedule_and_pareto(data: dict) -> None:
    fig = plt.figure(figsize=(15.8, 5.7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22,
                           left=0.055, right=0.975, top=0.83, bottom=0.13)

    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "both")
    sub_preds = [
        ("linear", "Linear (stencil {i, i+1})", C_16, 0.22),
        ("catmull_rom", "Catmull-Rom / PCHIP ({i−1..i+2})", C_32, 0.0),
        ("cubic_natural", "Cubic Natural (global: waits for F_23!)", C_PINK, -0.22),
    ]
    n_demo = 24
    for pr, lbl, col, yoff in sub_preds:
        _, _, pkts = plan_out_of_order_schedule(n_demo, bit_width=16, stride=4, predictor=pr)
        tx_a, f_a, tx_g, f_g = [], [], [], []
        for tx_idx, (ptype, fids) in enumerate(pkts):
            for fid in fids:
                if ptype == 0:
                    tx_a.append(tx_idx); f_a.append(fid + yoff)
                else:
                    tx_g.append(tx_idx); f_g.append(fid + yoff)
        ax1.plot(tx_g, f_g, "-", color=col, lw=1.1, alpha=0.55)
        ax1.scatter(tx_g, f_g, color=col, s=26, marker="o", alpha=0.92, label=f"Gap — {lbl}", zorder=4)
        ax1.scatter(tx_a, f_a, color=col, s=62, marker="s", edgecolor="#ffffff", lw=0.7, zorder=5)

    in_tx = [i // 2 for i in range(n_demo)]
    ax1.plot(in_tx, list(range(n_demo)), "--", color=C_SLATE, lw=1.2, alpha=0.75, label="Sequential in-order (d = 1)")
    ax1.scatter([], [], color=BG_PANEL, edgecolor="#ffffff", marker="s", s=58, label="Square = Anchor batch (PASS_ANCHOR)")
    ax1.set_xlabel("TCP Packet Index (Wire Transmission Order)", fontsize=8.6)
    ax1.set_ylabel("Display Frame Index t (0..23)", fontsize=8.6)
    ax1.set_title("(A) Exact Out-of-Order DHVP Schedule\n(N = 24 frames, 16-bit k = 2, stride d = 4)", fontsize=9.4, fontweight="bold")
    ax1.set_xlim(-0.6, 12.6); ax1.set_ylim(-1.2, 24.4)
    ax1.legend(fontsize=6.9, loc="lower right", facecolor=BG_PANEL, edgecolor=BORDER, framealpha=0.92)

    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "both")
    strides_show = [(2, "o", "d=2 (3.93×)"), (4, "D", "d=4 (6.19×)"), (8, "^", "d=8 (10.50×)")]
    for s, mk, slbl in strides_show:
        for pr in PREDICTOR_ORDER:
            rs = [r for r in data["part_d_drop_gap"]
                  if r["stride"] == s and r["bit_width"] == 16 and r["codec_combo"] == "huff_qt_dual"
                  and r["predictor"] == pr and r["preset"].startswith("natur_")]
            vals = list({r["preset"]: r for r in rs}.values())
            psnr = float(np.mean([v["recon_psnr_db"] for v in vals]))
            buf = max(v["peak_reorder_frames"] for v in vals)
            lat = buf / 15.0
            ax2.scatter(lat, psnr, color=PRED_COLORS[pr], marker=mk, s=72, edgecolor="#0b1120", lw=0.7, zorder=5)
            if s == 4 and pr in ("prev_hold", "linear_extrap", "nearest", "linear", "catmull_rom", "akima", "cubic_natural"):
                offs = {
                    "cubic_natural": (-12, -13, "right"),
                    "catmull_rom": (0, 10, "center"),
                    "akima": (8, -2, "left"),
                    "linear": (-8, -2, "right"),
                    "nearest": (8, -2, "left"),
                    "prev_hold": (8, -2, "left"),
                    "linear_extrap": (8, -2, "left"),
                }
                dx, dy, ha = offs[pr]
                ax2.annotate(f"{PRED_EN[pr]} ({buf}f)", (lat, psnr), xytext=(dx, dy), textcoords="offset points",
                             fontsize=6.8, color=PRED_COLORS[pr], ha=ha, fontweight="bold")
            elif s == 2 and pr in ("pchip", "cubic_natural"):
                ax2.annotate(f"{PRED_EN[pr]} ({buf}f)", (lat, psnr),
                             xytext=(6 if pr == "pchip" else -8, 5 if pr == "pchip" else -11),
                             textcoords="offset points", fontsize=6.6, color=PRED_COLORS[pr],
                             ha="left" if pr == "pchip" else "right")
            elif s == 8 and pr in ("linear", "cubic_natural"):
                ax2.annotate(f"{PRED_EN[pr]} ({buf}f)", (lat, psnr),
                             xytext=(6 if pr == "linear" else -8, 5),
                             textcoords="offset points", fontsize=6.6, color=PRED_COLORS[pr],
                             ha="left" if pr == "linear" else "right")
        ax2.scatter([], [], color=FG_TEXT, marker=mk, s=55, label=slbl)

    ax2.annotate(
        "9.7× smaller buffer\n(9f vs. 87f, −0.25 dB)",
        xy=(9 / 15.0 + 0.02, 32.21), xytext=(2.1, 34.4),
        arrowprops=dict(arrowstyle="->", color=C_32, lw=1.3),
        fontsize=7.4, color=C_32, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_PANEL, edgecolor=C_32, alpha=0.92),
    )
    ax2.axhline(30.0, color=C_YEL, ls=":", lw=1.0, alpha=0.75, label="30 dB quality target")
    ax2.set_xscale("log")
    ax2.set_xticks([0.2, 0.33, 0.6, 1.0, 2.0, 4.0, 6.0])
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xticklabels(["0.20s\n(3f)", "0.33s\n(5f)", "0.60s\n(9f)", "1.0s\n(15f)", "2.0s\n(30f)", "4.0s\n(60f)", "6.0s\n(90f)"], fontsize=7.4)
    ax2.set_xlabel("Peak Reorder-Buffer Latency @ 15 FPS (log scale)", fontsize=8.6)
    ax2.set_ylabel("Mean All-Frame PSNR (3 natural clips) [dB]", fontsize=8.6)
    ax2.set_title("(B) Lossy Drop-Gap Pareto: PSNR vs. Latency\n(All 9 predictors, 16-bit Huff+QT-Dual)", fontsize=9.4, fontweight="bold")
    ax2.set_ylim(20.0, 39.6)
    ax2.legend(fontsize=7.1, loc="lower left", facecolor=BG_PANEL, edgecolor=BORDER, framealpha=0.92)

    fig.suptitle(
        "Out-of-Order Packet Scheduling and Client Reorder-Buffer Cost: Local vs. Global Cubic Splines",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig05_ooo_schedule_and_pareto.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 06: Lossy Drop-Gap R-D & Closed-Loop Near-Lossless tol=+-2
# ───────────────────────────────────────────────────────────────────────────

def fig06_drop_gap_and_tol2(data: dict) -> None:
    pd = data["part_d_drop_gap"]
    pe = data["part_e_tol2"]
    ds_d = [2, 3, 4, 6, 8, 12, 16, 24]

    fig = plt.figure(figsize=(15.8, 5.2))
    gs = gridspec.GridSpec(1, 3, wspace=0.23, left=0.05, right=0.98, top=0.82, bottom=0.14)

    # Panel A: Sunset R-D across 2x2 matrix (16b, linear)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "both")
    for ck, lbl, col, ls, mk in [
        ("raw_flat", "raw_flat (anchors)", C_SLATE, "--", "o"),
        ("raw_qt", "raw_qt (anchors)", C_32, "--", "s"),
        ("huff_flat", "huff_flat (anchors)", C_8, "-", "^"),
        ("huff_qt_dual", "huff_qt_dual (anchors)", C_16, "-", "D"),
    ]:
        xs_r, ys_p = [], []
        for s in ds_d:
            r = [x for x in pd if x["preset"] == "natur_solnedgang" and x["stride"] == s
                 and x["bit_width"] == 16 and x["codec_combo"] == ck and x["predictor"] == "linear"][0]
            xs_r.append(r["ratio_wire"]); ys_p.append(r["recon_psnr_db"])
        ax1.plot(xs_r, ys_p, ls=ls, marker=mk, ms=4.5, lw=1.7, color=col, label=lbl)
        if ck == "huff_qt_dual":
            for s, xv, yv in zip(ds_d, xs_r, ys_p):
                if s in (2, 4, 8, 16, 24):
                    ax1.annotate(f"d={s}", (xv, yv), xytext=(3, 6), textcoords="offset points",
                                 fontsize=6.3, color=C_16, fontweight="bold")
    ax1.axhline(30.0, color=C_YEL, ls=":", lw=1.0, alpha=0.8)
    ax1.set_xlabel("Total TCP Compression Ratio (drop-gap) [×]", fontsize=8.3)
    ax1.set_ylabel("All-Frame Reconstructed PSNR [dB]", fontsize=8.3)
    ax1.set_title("(A) Sunset Lossy Drop-Gap R–D Curve\n(2×2 matrix, 16-bit, linear, d = 2..24)", fontsize=9.1, fontweight="bold")
    ax1.legend(fontsize=6.6, loc="upper right", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Calm drop-gap ratio across 8/16/32/64-bit
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "both")
    for bw in BIT_WIDTHS:
        ys = []
        for s in ds_d:
            r = [x for x in pd if x["preset"] == "rolig" and x["stride"] == s
                 and x["bit_width"] == bw and x["codec_combo"] == "huff_qt_dual" and x["predictor"] == "linear"][0]
            ys.append(r["ratio_wire"])
        ax2.plot(ds_d, ys, "-o", ms=4.2, lw=1.9, color=BIT_COLORS[bw], label=f"{bw}-bit (k={bw//8})")
        ax2.annotate(f"{ys[-1]:.1f}×", (24, ys[-1]), xytext=(-4, 5), textcoords="offset points",
                     fontsize=6.5, color=BIT_COLORS[bw], ha="right", fontweight="bold")
    ax2.set_xticks(ds_d)
    ax2.set_xlabel("Anchor Stride d  (0 gap bytes on wire)", fontsize=8.3)
    ax2.set_ylabel("Total TCP Compression Ratio [×]", fontsize=8.3)
    ax2.set_ylim(18, 95)
    ax2.set_title("(B) Calm Drop-Gap Ratio vs. Stride d\n(8/16/32/64-bit, Huff+QT-Dual → 87.0×!)", fontsize=9.1, fontweight="bold")
    ax2.legend(fontsize=6.9, loc="upper left", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Near-lossless closed-loop tol=+-2 (3 natural clips, arithmetic mean)
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "both")
    ds_e = [1, 2, 4, 8]
    for ck, pr, lbl, col, ls, mk in [
        ("huff_qt_skip", "pchip", "Huff+QT: PCHIP", C_CYAN, "-", "^"),
        ("huff_qt_skip", "linear", "Huff+QT: Linear", C_16, "-", "o"),
        ("huff_qt_skip", "bspline_cubic", "Huff+QT: B-Spline", C_YEL, "-", "s"),
        ("huff_qt_skip", "nearest", "Huff+QT: Nearest", "#60a5fa", "-", "v"),
        ("raw_qt", "pchip", "Raw QT (no Huff): PCHIP", C_32, "--", "^"),
        ("raw_qt", "linear", "Raw QT (no Huff): Linear", C_PINK, "--", "o"),
    ]:
        ys = []
        for s in ds_e:
            p_q = "linear" if s == 1 else pr
            rs = [x for x in pe if x["codec_combo"] == ck and x["predictor"] == p_q
                  and x["stride"] == s and x["preset"].startswith("natur_")]
            ys.append(float(np.mean([x["ratio_wire"] for x in rs])))
        ax3.plot(ds_e, ys, ls=ls, marker=mk, ms=4.8, lw=1.75, color=col, label=lbl)
    ax3.annotate("2.96× (+8.8%)\n65.5% gap SKIP", (2, 2.956), xytext=(12, -4), textcoords="offset points",
                 fontsize=6.4, color=C_CYAN, fontweight="bold")
    ax3.annotate("1.60× (+25.2%)", (4, 1.599), xytext=(6, 4), textcoords="offset points",
                 fontsize=6.3, color=C_32, fontweight="bold")
    ax3.set_xticks(ds_e)
    ax3.set_xticklabels(["d=1\n(in-order)", "d=2\n(1 gap)", "d=4\n(3 gap)", "d=8\n(7 gap)"], fontsize=7.6)
    ax3.set_ylabel("Mean TCP Ratio (3 natural clips) [×]", fontsize=8.3)
    ax3.set_ylim(1.18, 3.16)
    ax3.set_title("(C) Closed-Loop Near-Lossless tol = ±2\n(Lossless anchors, max |e| = 2, zero drift!)", fontsize=9.1, fontweight="bold")
    ax3.legend(fontsize=5.9, ncol=2, loc="center", bbox_to_anchor=(0.56, 0.38), facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Parts D & E (1,086 Live TCP Runs): Lossy Drop-Gap (0 Gap Bytes) and Zero-Drift Near-Lossless tol = ±2",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig06_drop_gap_rd_and_tol2.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 07: 6x9 Per-Video Heatmap vs d=1, Wire Breakdown & Live TCP FPS
# ───────────────────────────────────────────────────────────────────────────

def fig07_heatmap_wire_fps(data: dict) -> None:
    fig = plt.figure(figsize=(16.2, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.48, 1.0, 0.85], wspace=0.25,
                           left=0.068, right=0.98, top=0.82, bottom=0.16)

    ax1 = fig.add_subplot(gs[0, 0])
    mat_pct = np.zeros((len(PRESET_ORDER), len(PREDICTOR_ORDER)), dtype=float)
    mat_rat = np.zeros_like(mat_pct)
    for ri, preset in enumerate(PRESET_ORDER):
        r1 = [x for x in data["part_c_batch_stride"]
              if x["preset"] == preset and x["stride"] == 1 and x["bit_width"] == 16 and x["codec_combo"] == "huff_qt_dual"][0]["ratio_wire"]
        for ci, pr in enumerate(PREDICTOR_ORDER):
            r2 = [x for x in data["part_b_factorial"]
                  if x["preset"] == preset and x["predictor"] == pr and x["codec_combo"] == "huff_qt_dual"][0]["ratio_wire"]
            mat_rat[ri, ci] = r2
            mat_pct[ri, ci] = 100.0 * (r2 - r1) / r1

    im = ax1.imshow(mat_pct, cmap="RdYlGn", vmin=-45.0, vmax=12.0, aspect="auto")
    for ri in range(len(PRESET_ORDER)):
        for ci in range(len(PREDICTOR_ORDER)):
            pct, rat = mat_pct[ri, ci], mat_rat[ri, ci]
            rgba = im.cmap(im.norm(pct))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            tcol = "#0b1120" if lum > 0.48 else "#ffffff"
            sign = "+" if pct >= 0 else ""
            ax1.text(ci, ri, f"{rat:.2f}×\n({sign}{pct:.1f}%)",
                     ha="center", va="center", fontsize=6.3,
                     fontweight="bold" if pct > 0 else "normal", color=tcol)
    ax1.set_xticks(range(len(PREDICTOR_ORDER)))
    ax1.set_xticklabels([PRED_EN[p] for p in PREDICTOR_ORDER], rotation=32, ha="right", fontsize=7.5)
    ax1.set_yticks(range(len(PRESET_ORDER)))
    ax1.set_yticklabels([PRESET_EN[p] for p in PRESET_ORDER], fontsize=7.7)
    ax1.set_title("(A) Per-Video Lossless TCP Ratio (d = 2, 16-bit)\nColor = % delta vs. sequential d = 1", fontsize=9.2, fontweight="bold")
    cb = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.02)
    cb.set_label("% vs. d=1", fontsize=7.4, color=FG_MUTED)
    cb.ax.tick_params(labelsize=6.9, colors=FG_MUTED)

    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "y")
    combos = ["raw_flat", "raw_qt", "huff_flat", "huff_qt_skip", "huff_qt_dual"]
    clabels = ["Raw\nFlat", "Raw\nQT", "Huff\nFlat", "Huff +\nQT-Skip", "Huff +\nQT-Dual"]
    anc_mib, gap_mib, ovh_pct = [], [], []
    for cb_name in combos:
        rs = [x for x in data["part_b_factorial"] if x["predictor"] == "pchip" and x["codec_combo"] == cb_name]
        ab = sum(x["anchor_wire_bytes"] for x in rs)
        gb = sum(x["gap_wire_bytes"] for x in rs)
        wb = sum(x["wire_bytes"] for x in rs)
        ov = sum(x["header_bytes"] + x["tree_bytes"] + x["table_bytes"] for x in rs)
        anc_mib.append(ab / 1048576.0); gap_mib.append(gb / 1048576.0); ovh_pct.append(100.0 * ov / wb)
    xs = np.arange(len(combos))
    ax2.bar(xs, anc_mib, width=0.62, color=C_32, label="Anchor stream (PASS_ANCHOR)")
    ax2.bar(xs, gap_mib, width=0.62, bottom=anc_mib, color=C_CYAN, label="Gap stream (PASS_GAP_RESIDUAL)")
    for i, (a, g, ov) in enumerate(zip(anc_mib, gap_mib, ovh_pct)):
        ax2.text(i, a + g + 0.35, f"{a+g:.2f} MiB\n(ovh {ov:.1f}%)", ha="center", va="bottom", fontsize=6.6, color=FG_TEXT)
    ax2.axhline(18.5625, color=C_SLATE, ls="--", lw=1.0, alpha=0.7, label="Raw corpus (18.56 MiB)")
    ax2.set_xticks(xs); ax2.set_xticklabels(clabels, fontsize=7.6)
    ax2.set_ylabel("Total TCP Wire Volume [MiB]", fontsize=8.3)
    ax2.set_ylim(0, 22.0)
    ax2.set_title("(B) Anchor vs. Gap Wire Decomposition\n(PCHIP, d = 2, 16-bit, lossless)", fontsize=9.2, fontweight="bold")
    ax2.legend(fontsize=6.8, loc="upper right", facecolor=BG_PANEL, edgecolor=BORDER)

    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "x")
    fps_rows = [(pr, float(np.mean([x["effective_fps"] for x in data["part_b_factorial"]
                                    if x["predictor"] == pr and x["codec_combo"] == "huff_qt_dual"])))
                for pr in PREDICTOR_ORDER]
    fps_rows.sort(key=lambda t: t[1])
    ys = np.arange(len(fps_rows))
    ax3.barh(ys, [v for _, v in fps_rows], height=0.65, color=[PRED_COLORS[p] for p, _ in fps_rows], alpha=0.92)
    for i, (_, v) in enumerate(fps_rows):
        ax3.text(v + 0.8, i, f"{v:.1f} FPS", va="center", ha="left", fontsize=7.2, color=FG_TEXT, fontweight="bold")
    ax3.axvline(15.0, color=C_YEL, ls=":", lw=1.2)
    ax3.axvline(30.0, color=C_16, ls=":", lw=1.2)
    ax3.text(15.0, len(fps_rows) - 0.36, "15 FPS", color=C_YEL, fontsize=6.5, ha="center", va="bottom", fontweight="bold")
    ax3.text(30.0, len(fps_rows) - 0.36, "30 FPS", color=C_16, fontsize=6.5, ha="center", va="bottom", fontweight="bold")
    ax3.set_yticks(ys); ax3.set_yticklabels([PRED_EN[p] for p, _ in fps_rows], fontsize=7.6)
    ax3.set_xlabel("End-to-End Live TCP [FPS]", fontsize=8.2)
    ax3.set_xlim(0, 60); ax3.set_ylim(-0.6, len(fps_rows) + 0.15)
    ax3.set_title("(C) Live Loopback TCP Speed\n(d = 2, 16-bit, Huff+QT-Dual)", fontsize=9.2, fontweight="bold")

    fig.suptitle(
        "Per-Video Lossless Gain vs. d = 1, Anchor/Gap Wire Anatomy, and Live TCP Throughput",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig07_heatmap_wire_and_fps.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 08: Smooth Natural Motion (Aurora) vs. Sharp Synthetic Edges (Dynamic)
# ───────────────────────────────────────────────────────────────────────────

def fig08_aurora_vs_dynamic() -> None:
    w, h, ch = 128, 96, 3
    d = 4
    t_show = 22
    preds_show = ["nearest", "linear", "catmull_rom", "pchip", "cubic_natural"]

    fig = plt.figure(figsize=(15.8, 9.2))
    outer = gridspec.GridSpec(2, 1, hspace=0.28, left=0.02, right=0.985, top=0.88, bottom=0.03)

    scenes = [
        ("natur_nordlys", "(A) Natural Video — Aurora Fjord (smooth C² motion → cubic splines gain up to +7.2 dB over Nearest!)", C_16),
        ("dynamisk", "(B) Synthetic Video — Dynamic (sharp C⁰ step edges → cubic splines suffer ghost halos & Gibbs ringing!)", C_64),
    ]
    for si, (preset, heading, hcol) in enumerate(scenes):
        src = create_preset_source(preset, w, h, ch); src.reset()
        frames = [src.next_frame()[0] for _ in range(44)]
        anchors, _ = build_anchor_schedule(len(frames), d, pin_last=True)
        anc_frames = [frames[a] for a in anchors]
        orig_u8 = np.frombuffer(frames[t_show], dtype=np.uint8).reshape(h, w, ch)

        gs = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[si, 0], wspace=0.06, hspace=0.22)
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(orig_u8, interpolation="nearest")
        ax0.set_title(f"Original (t={t_show})", fontsize=7.9, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        ax0b = fig.add_subplot(gs[1, 0])
        hm0 = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], frames[20], w, h, ch, zoom=2, gain=5.0))
        st0 = compute_residual_stats(orig_u8, np.frombuffer(frames[20], dtype=np.uint8).reshape(h, w, ch))
        ax0b.imshow(hm0, interpolation="nearest")
        ax0b.set_title(f"|F_22 − F_20| (hold)\nPSNR={st0['psnr_db']:.1f} dB | H₀={st0['entropy_h0_bpb']:.2f}", fontsize=6.9, color=FG_MUTED)
        ax0b.set_xticks([]); ax0b.set_yticks([])

        for ci, pr in enumerate(preds_show, start=1):
            pm = predict_gap_frames(anchors, anc_frames, [t_show], pr, (h, w, ch))[t_show]
            st = compute_residual_stats(orig_u8, pm)
            ax_t = fig.add_subplot(gs[0, ci])
            ax_t.imshow(pm, interpolation="nearest")
            ax_t.set_title(f"{PRED_EN[pr]} (d={d})", fontsize=7.9, fontweight="bold", color=PRED_COLORS[pr])
            ax_t.set_xticks([]); ax_t.set_yticks([])

            ax_b = fig.add_subplot(gs[1, ci])
            hm = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], pm.tobytes(), w, h, ch, zoom=2, gain=5.0))
            ax_b.imshow(hm, interpolation="nearest")
            ax_b.set_title(f"PSNR={st['psnr_db']:.1f} dB | Zero={st['zero_pct']:.0f}%\nMAE={st['mae']:.2f} | H₀={st['entropy_h0_bpb']:.2f} b/B", fontsize=6.8, color=FG_TEXT)
            ax_b.set_xticks([]); ax_b.set_yticks([])

            if ci == 3:
                ax_t.text(-0.04, 1.18, heading, transform=ax_t.transAxes,
                          ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=hcol)

    for ax in fig.axes:
        for sp in ax.spines.values():
            sp.set_color(BORDER); sp.set_linewidth(1.0)

    fig.suptitle(
        "Empirical Validation of Theorem 4: Smooth Natural Spline Gain vs. Synthetic Step-Edge Ringing (t = 22, d = 4)",
        fontsize=11.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig08_visual_aurora_vs_dynamic.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Fig 09: Visual d_max Breakdown (Sunset t=37) + Real 1D Pixel Splines
# ───────────────────────────────────────────────────────────────────────────

def fig09_distance_breakdown_1d(data: dict) -> None:
    w, h, ch = 128, 96, 3
    n_frames = 88
    t_show = 37  # Odd: guaranteed gap frame for ALL d in {2, 4, 8, 16, 24}

    src_sol = create_preset_source("natur_solnedgang", w, h, ch); src_sol.reset()
    sol_frames = [src_sol.next_frame()[0] for _ in range(n_frames)]
    sol_arr = np.stack([np.frombuffer(f, dtype=np.uint8).reshape(h, w, ch) for f in sol_frames], axis=0)

    src_dyn = create_preset_source("dynamisk", w, h, ch); src_dyn.reset()
    dyn_frames = [src_dyn.next_frame()[0] for _ in range(n_frames)]
    dyn_arr = np.stack([np.frombuffer(f, dtype=np.uint8).reshape(h, w, ch) for f in dyn_frames], axis=0)

    fig = plt.figure(figsize=(15.8, 8.6))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.16, 1.0], hspace=0.29,
                              left=0.045, right=0.98, top=0.89, bottom=0.07)

    top_gs = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[0, 0], wspace=0.06, hspace=0.22)
    orig_u8 = sol_arr[t_show]
    for ci, d in enumerate([1, 2, 4, 8, 16, 24]):
        if d == 1:
            pm = orig_u8
            r_row = [x for x in data["part_c_batch_stride"]
                     if x["preset"] == "natur_solnedgang" and x["stride"] == 1 and x["bit_width"] == 16 and x["codec_combo"] == "huff_qt_dual"][0]
            rate_str = f"{r_row['ratio_wire']:.2f}× (lossless)"
            sub_b = "Reference (0 error)\nPSNR = ∞ dB"
            hm = np.full((h * 2, w * 2, 3), (11, 17, 32), dtype=np.uint8)
            tcol = FG_TEXT
        else:
            anchors, _ = build_anchor_schedule(n_frames, d, pin_last=True)
            anc_list = [sol_frames[a] for a in anchors]
            pm = predict_gap_frames(anchors, anc_list, [t_show], "pchip", (h, w, ch))[t_show]
            st = compute_residual_stats(orig_u8, pm)
            rate = [x for x in data["part_d_drop_gap"]
                    if x["preset"] == "natur_solnedgang" and x["stride"] == d and x["bit_width"] == 16 and x["codec_combo"] == "huff_qt_dual"][0]["ratio_wire"]
            rate_str = f"{rate:.2f}× (drop-gap)"
            a_l = max(a for a in anchors if a <= t_show)
            a_r = min(a for a in anchors if a >= t_show)
            sub_b = f"Anchors [{a_l}, {a_r}] • {st['psnr_db']:.1f} dB\nMAE={st['mae']:.2f} | H₀={st['entropy_h0_bpb']:.2f} b/B"
            hm = _ppm_to_rgb(render_error_heatmap_ppm(sol_frames[t_show], pm.tobytes(), w, h, ch, zoom=2, gain=5.0))
            tcol = C_16 if st["psnr_db"] >= 30 else (C_32 if st["psnr_db"] >= 24 else C_64)

        ax_t = fig.add_subplot(top_gs[0, ci])
        ax_t.imshow(pm, interpolation="nearest")
        ax_t.set_title(f"d = {d}  (gap = {d-1})\n{rate_str}", fontsize=7.8, fontweight="bold", color=tcol)
        ax_t.set_xticks([]); ax_t.set_yticks([])

        ax_b = fig.add_subplot(top_gs[1, ci])
        ax_b.imshow(hm, interpolation="nearest")
        ax_b.set_title(sub_b, fontsize=6.8, color=FG_TEXT)
        ax_b.set_xticks([]); ax_b.set_yticks([])
        for ax in (ax_t, ax_b):
            for sp in ax.spines.values():
                sp.set_color(BORDER); sp.set_linewidth(1.0)

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.16)
    t_end = 33
    ts_all = list(range(t_end))
    anc_1d, gap_1d = build_anchor_schedule(t_end, 4, pin_last=True)

    sol_sub = sol_arr[:t_end, 60:90, 48:80, 0].astype(float)
    sy, sx = np.unravel_index(np.argmax(np.std(sol_sub, axis=0)), sol_sub.shape[1:])
    sol_sig = sol_arr[:t_end, 60 + sy, 48 + sx, 0]

    dyn_sub = dyn_arr[:t_end, 20:76, 20:108, 1].astype(float)
    jumps = np.abs(np.diff(dyn_sub, axis=0))
    score = np.max(jumps, axis=0) * ((jumps > 40).sum(axis=0) >= 2) * ((jumps > 40).sum(axis=0) <= 5)
    dy, dx = np.unravel_index(np.argmax(score), score.shape)
    dyn_sig = dyn_arr[:t_end, 20 + dy, 20 + dx, 1]

    specs = [
        (sol_sig, f"(A) 1D Pixel Trajectory — Sunset (y={60+sy}, x={48+sx}, R-ch, d=4)\nWave glint: PCHIP/Catmull-Rom track lobes; Lin-Extrap clips at 0/255", 0),
        (dyn_sig, f"(B) 1D Pixel Trajectory — Dynamic (y={20+dy}, x={20+dx}, G-ch, d=4)\nStep edge: Cubic Nat./Catmull-Rom undershoot t=20..24; PCHIP is monotone", 1),
    ]
    curve_preds = [
        ("nearest", "--", 1.15),
        ("linear", "-", 1.35),
        ("catmull_rom", "-", 1.55),
        ("pchip", "-", 2.0),
        ("cubic_natural", ":", 1.65),
        ("linear_extrap", "-.", 1.15),
    ]
    for sig, title, bi in specs:
        ax = fig.add_subplot(bot_gs[0, bi])
        style_ax(ax, "both")
        anc_set = set(anc_1d)
        anc_bytes = [bytes([int(sig[a])]) for a in anc_1d]
        ax.plot(ts_all, sig, "-", color="#ffffff", lw=2.2, alpha=0.88, label="Original F(t)", zorder=3)
        for pr, ls, lw in curve_preds:
            pm_map = predict_gap_frames(anc_1d, anc_bytes, gap_1d, pr, (1, 1, 1))
            y_curve = [int(sig[t]) if t in anc_set else int(pm_map[t][0, 0, 0]) for t in ts_all]
            ax.plot(ts_all, y_curve, ls=ls, lw=lw, color=PRED_COLORS[pr], alpha=0.9, label=PRED_EN[pr], zorder=4)
        ax.scatter(anc_1d, [sig[a] for a in anc_1d], color=C_YEL, edgecolor="#0b1120", s=60, zorder=6, label="Anchors (d=4)")
        ax.set_xlabel("Display Frame Index t", fontsize=8.4)
        ax.set_ylabel("Pixel Intensity (0..255)", fontsize=8.4)
        ax.set_title(title, fontsize=8.7, fontweight="bold")
        ax.set_xlim(-0.5, t_end - 0.5)
        ax.set_ylim(-8, 305)
        ax.set_yticks([0, 50, 100, 150, 200, 255])
        ax.legend(fontsize=6.8, ncol=4, loc="upper center", facecolor=BG_PANEL, edgecolor=BORDER, framealpha=0.94)

    fig.suptitle(
        f"Visual Maximum-Distance Breakdown (Sunset t = {t_show}, PCHIP Drop-Gap) and Real 1D Pixel Interpolation Curves",
        fontsize=11.9, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig09_distance_breakdown_1d.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    fig01_architecture()
    fig02_distance_and_dmax(data)
    fig03_factorial_2x2(data)
    fig04_ooo_batch_vs_distance(data)
    fig05_schedule_and_pareto(data)
    fig06_drop_gap_and_tol2(data)
    fig07_heatmap_wire_fps(data)
    fig08_aurora_vs_dynamic()
    fig09_distance_breakdown_1d(data)
    print("Saved 9 English 210-DPI IEEE figures to:", CHART_DIR)


if __name__ == "__main__":
    main()
