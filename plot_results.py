#!/usr/bin/env python3
"""
Genererer 5 mørke norske analysediagrammer (195 DPI) i results/charts/ fra
results/experiment_results.json:

  01_predictor_distance_dmax.png     — PSNR & H0-entropi vs. avstand d (2..24) + d_max-grenser
  02_factorial_2x2_predictors.png    — 2×2 kodek-matrise (med/uten Huff × QT) × alle 9 prediktorer
  03_ooo_batch_vs_distance.png       — Out-of-order 8/16/32/64-bit vs. avstand d (tapsfri + buffer)
  04_drop_gap_rd_and_tol2.png        — Rate-Distortion (lossy drop-gap) + nær-tapsfri tol=±2
  05_visual_predictions_errors.png   — Ekte rendrede prediksjoner & feilkart (linear/splines/nearest)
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
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from codec.predictors import (
    PREDICTOR_INFO,
    PREDICTOR_ORDER,
    build_anchor_schedule,
    compute_residual_stats,
    predict_gap_frames,
    render_error_heatmap_ppm,
)
from video.generator import create_preset_source

JSON_PATH = os.path.join(ROOT, "results", "experiment_results.json")
CHART_DIR = os.path.join(ROOT, "results", "charts")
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
C_AMBER = C_32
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

PRESET_ORDER = [
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
]
PRESET_SHORT = {
    "natur_nordlys": "Nordlys\n(natur)",
    "natur_fossefall": "Fossefall\n(natur)",
    "natur_solnedgang": "Solnedgang\n(natur)",
    "dynamisk": "Dynamisk\n(synt.)",
    "rolig": "Rolig\n(synt.)",
    "stress": "Stress\n(synt.)",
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
    "savefig.dpi": 195,
})


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls="--", alpha=0.35, color=BORDER)
    ax.tick_params(colors=FG_MUTED, labelsize=8.0)


def _ppm_to_rgb(ppm: bytes) -> np.ndarray:
    i1 = ppm.index(b"\n")
    i2 = ppm.index(b"\n", i1 + 1)
    i3 = ppm.index(b"\n", i2 + 1)
    ws, hs = ppm[i1 + 1 : i2].decode("ascii").split()
    return np.frombuffer(ppm[i3 + 1 :], dtype=np.uint8).reshape(int(hs), int(ws), 3)


def plot_01_distance_and_dmax(data: dict) -> None:
    """PSNR & kombinert H0-entropi vs. anker-avstand d = 2..24 + d_max-varmekart."""
    curves = data["part_a_curves"]
    strides = sorted(set(r["stride"] for r in curves))
    fig = plt.figure(figsize=(15.8, 5.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.26,
                           left=0.05, right=0.98, top=0.81, bottom=0.14)

    # Panel A: Snitt gap-PSNR over de 3 naturvideoene vs. avstand d
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    nat_p = ("natur_nordlys", "natur_fossefall", "natur_solnedgang")
    for pred in PREDICTOR_ORDER:
        ys = []
        for d in strides:
            vals = [r["gap_psnr_db"] for r in curves if r["preset"] in nat_p and r["predictor"] == pred and r["stride"] == d and r["gap_psnr_db"] is not None]
            ys.append(float(np.mean(vals)))
        ls = "--" if pred in ("prev_hold", "linear_extrap") else "-"
        lw = 2.1 if pred in ("linear", "bspline_cubic", "pchip", "nearest") else 1.35
        ax1.plot(strides, ys, ls=ls, marker="o", markersize=3.6, lw=lw,
                 color=PRED_COLORS[pred], label=PREDICTOR_INFO[pred].short_label)
    ax1.axhline(30.0, color=C_YEL, lw=0.95, ls=":", label="30 dB grense")
    ax1.axhline(35.0, color=C_16, lw=0.85, ls=":", alpha=0.8)
    ax1.set_xticks(strides)
    ax1.set_xlabel("Anker-avstand d  (gap = d − 1 bilder)", fontsize=8.4)
    ax1.set_ylabel("Snitt gap-prediksjons PSNR [dB]", fontsize=8.4)
    ax1.set_title("A. Naturvideo (snitt 3 klipp):\nPSNR-fall når mellomrommet d øker", fontsize=9.1, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=5.8, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel B: Kombinert H0-entropi (ankre + gap) vs. in-order d=1 på Solnedgang
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    pk_b = "natur_solnedgang"
    d1_ref = [r["d1_combined_h0_bpb"] for r in curves if r["preset"] == pk_b][0]
    for pred in PREDICTOR_ORDER:
        ys = [
            [r["combined_h0_bpb"] for r in curves if r["preset"] == pk_b and r["predictor"] == pred and r["stride"] == d][0]
            for d in strides
        ]
        ls = "--" if pred in ("prev_hold", "linear_extrap") else "-"
        lw = 2.1 if pred in ("linear", "bspline_cubic", "pchip", "nearest") else 1.35
        ax2.plot(strides, ys, ls=ls, marker="s", markersize=3.4, lw=lw,
                 color=PRED_COLORS[pred], label=PREDICTOR_INFO[pred].short_label)
    ax2.axhline(d1_ref, color="#ffffff", lw=1.3, ls="--", label=f"d=1 in-order ({d1_ref:.2f})")
    ax2.set_xticks(strides)
    ax2.set_xlabel("Anker-avstand d  (gap = d − 1 bilder)", fontsize=8.4)
    ax2.set_ylabel("Vektet residual-entropi H₀ [b/B]", fontsize=8.4)
    ax2.set_title("B. Solnedgang: Når bryter d tapsfri gevinst?\n(Over stiplet linje slår d=1 prediksjon!)", fontsize=9.0, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=5.8, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel C: Varmekart for maks tillatt avstand d_max (gap-PSNR >= 30 dB)
    ax3 = fig.add_subplot(gs[2])
    dmax = data["dmax_summary"]
    d_idx = {(r["preset"], r["predictor"]): r["d_max_psnr30"] for r in dmax}
    mat = np.array([[d_idx[(pk, pr)] for pk in PRESET_ORDER] for pr in PREDICTOR_ORDER], dtype=float)
    im = ax3.imshow(mat, cmap="viridis", aspect="auto", vmin=1, vmax=max(8, mat.max()))
    for ri in range(len(PREDICTOR_ORDER)):
        for ci in range(len(PRESET_ORDER)):
            v = int(mat[ri, ci])
            txt_col = "#0b1120" if v >= mat.max() * 0.55 else FG_TEXT
            ax3.text(ci, ri, f"d={v}" if v > 1 else "1", ha="center", va="center",
                     fontsize=6.9, fontweight="bold", color=txt_col)
    ax3.set_xticks(range(len(PRESET_ORDER)))
    ax3.set_xticklabels([PRESET_SHORT[p].replace("\n", "\n") for p in PRESET_ORDER], fontsize=6.9, color=FG_TEXT)
    ax3.set_yticks(range(len(PREDICTOR_ORDER)))
    ax3.set_yticklabels([PREDICTOR_INFO[p].short_label for p in PREDICTOR_ORDER], fontsize=7.4, color=FG_TEXT)
    ax3.set_title("C. Maks anbefalt avstand d_max\n(høyeste d med gap-PSNR ≥ 30 dB)", fontsize=9.1, fontweight="bold", pad=10)
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cb.set_label("d_max [bilder]", fontsize=7.4, color=FG_MUTED)
    cb.ax.tick_params(labelsize=7.0, colors=FG_MUTED)

    fig.suptitle(
        "Effekt av mellomrom (stride d = 2..24) og prediktorvalg på PSNR, H₀-entropi og maks avstand d_max",
        fontsize=12.6, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "01_predictor_distance_dmax.png"), bbox_inches="tight")
    plt.close(fig)


def plot_02_factorial_2x2(data: dict) -> None:
    """2×2 kodek-matrise (med/uten Huffman × med/uten QT + QT-Dual) over alle 9 prediktorer (d=2, 16b)."""
    pb = data["part_b_factorial"]
    pc = data["part_c_batch_stride"]
    combos = [
        ("raw_flat",     "#64748b", "Ingen (Huff=AV, QT=AV)"),
        ("raw_qt",       C_AMBER,   "Kun QT (Huff=AV, QT=PÅ)"),
        ("huff_flat",    C_8,       "Kun Huffman (Huff=PÅ, QT=AV)"),
        ("huff_qt_skip", C_PURP,    "Huff + QT-Skip (PÅ, PÅ)"),
        ("huff_qt_dual", C_16,      "Huff + QT-Dual (PÅ, PÅ)"),
    ]
    raw_tot = 6 * data["meta"]["frames"] * data["meta"]["bytes_per_frame"]

    fig = plt.figure(figsize=(15.8, 6.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.38, 1.0], wspace=0.22,
                           left=0.05, right=0.985, top=0.81, bottom=0.17)

    # Panel A: Alle 9 prediktorer × 5 kodeker (korpus-total rate, 528 bilder, d=2, 16-bit tapsfri)
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    x = np.arange(len(PREDICTOR_ORDER))
    w = 0.16
    offs = np.linspace(-2 * w, 2 * w, len(combos))
    for (ck, col, lbl), off in zip(combos, offs):
        vals = []
        for pr in PREDICTOR_ORDER:
            wb = sum(r["wire_bytes"] for r in pb if r["predictor"] == pr and r["codec_combo"] == ck)
            vals.append(raw_tot / wb)
        bars = ax1.bar(x + off, vals, width=w * 0.92, color=col, edgecolor=BG_ROOT, label=lbl)
        if ck == "huff_qt_dual":
            for rect, v in zip(bars, vals):
                ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.06, f"{v:.2f}×",
                         ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_16, rotation=90)

    # Referanselinje: d=1 in-order 16b huff_qt_dual
    d1_wb = sum(r["wire_bytes"] for r in pc if r["stride"] == 1 and r["bit_width"] == 16 and r["codec_combo"] == "huff_qt_dual")
    d1_rate = raw_tot / d1_wb
    ax1.axhline(d1_rate, color=C_YEL, lw=1.2, ls="--", label=f"d=1 in-order Dual 16b ({d1_rate:.2f}×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([PREDICTOR_INFO[p].short_label for p in PREDICTOR_ORDER], fontsize=7.6, color=FG_TEXT, rotation=20, ha="right")
    ax1.set_ylim(0, max(d1_rate, 4.1) * 1.24)
    ax1.set_ylabel("Samlet TCP kompresjonsrate (6 videoer) [×]", fontsize=8.4)
    ax1.set_title("A. 2×2-matrise × alle 9 prediktorer (d=2, 16-bit, 100 % tapsfri)\nSamlet over 528 bilder = 18,56 MiB rå", fontsize=9.1, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.0, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel B: Per-video gevinst av 2×2-kombinasjonene (d=2, 16b, lineær interpolasjon)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    xp = np.arange(len(PRESET_ORDER))
    wb_p = 0.19
    core4 = [c for c in combos if c[0] != "huff_qt_skip"]
    offs4 = [-1.5 * wb_p, -0.5 * wb_p, 0.5 * wb_p, 1.5 * wb_p]
    max_pv = 0.0
    for (ck, col, lbl), off in zip(core4, offs4):
        vals = [
            [r["ratio_wire"] for r in pb if r["preset"] == pk and r["predictor"] == "linear" and r["codec_combo"] == ck][0]
            for pk in PRESET_ORDER
        ]
        max_pv = max(max_pv, max(vals))
        bars = ax2.bar(xp + off, vals, width=wb_p * 0.90, color=col, edgecolor=BG_ROOT, label=lbl)
        for rect, v in zip(bars, vals):
            if v >= 2.0 or ck == "raw_qt":
                ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.25,
                         f"{v:.1f}×" if v >= 10 else f"{v:.2f}×",
                         ha="center", va="bottom", fontsize=5.3, color=col, fontweight="bold", rotation=90)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax2.set_ylim(0, max_pv * 1.28)
    ax2.set_ylabel("Per-video TCP kompresjonsrate [×]", fontsize=8.4)
    ax2.set_title("B. Per-video 2×2-dekomponering (d=2, 16b, lineær)\nRen QT uten Huffman vs. ren Huffman vs. kombo", fontsize=9.1, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=6.0, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Komplett 2×2 Kodek-Matrise: Med og uten Huffman × Med og uten Quadtree (100 % tapsfri live TCP)",
        fontsize=12.6, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "02_factorial_2x2_predictors.png"), bbox_inches="tight")
    plt.close(fig)


def plot_03_ooo_batch_vs_distance(data: dict) -> None:
    """Out-of-order 8/16/32/64-bit vs. avstand d (1..16): tapsfri korpus-rate, naturvideo & reorder-buffer."""
    pc = data["part_c_batch_stride"]
    pc2 = data["part_c2_pred_bitwidth"]
    strides = sorted(set(r["stride"] for r in pc))
    raw_tot = 6 * data["meta"]["frames"] * data["meta"]["bytes_per_frame"]
    raw_nat = 3 * data["meta"]["frames"] * data["meta"]["bytes_per_frame"]
    nat_p = ("natur_nordlys", "natur_fossefall", "natur_solnedgang")

    fig = plt.figure(figsize=(15.8, 5.7))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Korpus-total tapsfri rate vs avstand d for 8/16/32/64 bit (huff_qt_dual, linear)
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    for bw in BIT_WIDTHS:
        ys = [
            raw_tot / sum(r["wire_bytes"] for r in pc if r["stride"] == d and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual")
            for d in strides
        ]
        # Marker punkter der (k-1)*d >= 88 med kryss!
        fits_x = [d for d in strides if (bw // 8 - 1) * d < data["meta"]["frames"]]
        fits_y = [y for d, y in zip(strides, ys) if (bw // 8 - 1) * d < data["meta"]["frames"]]
        over_x = [d for d in strides if (bw // 8 - 1) * d >= data["meta"]["frames"]]
        over_y = [y for d, y in zip(strides, ys) if (bw // 8 - 1) * d >= data["meta"]["frames"]]
        ax1.plot(strides, ys, "-", lw=1.9, color=BIT_COLORS[bw], label=f"{bw}-bit (k={bw//8})")
        ax1.scatter(fits_x, fits_y, s=30, color=BIT_COLORS[bw], zorder=4)
        if over_x:
            ax1.scatter(over_x, over_y, marker="X", s=65, color="#ffffff", edgecolor=BIT_COLORS[bw], lw=1.2,
                        zorder=6, label="span ≥ N (✖)" if bw == 64 else None)
    ax1.set_xticks(strides)
    ax1.set_xlabel("Anker-avstand d  (1 = vanlig in-order)", fontsize=8.4)
    ax1.set_ylabel("Korpus TCP-rate (528 bilder) [×]", fontsize=8.4)
    ax1.set_title("A. Tapsfri rate: 8/16/32/64b vs. avstand d\n(huff_qt_dual, lineær; ✖ = batch-spenn ≥ 88)", fontsize=9.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.4, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Naturvideo (3 klipp) ved d=2 — prediktorer × 8/16/32/64-bit (huff_qt_dual)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    c2_preds = ("nearest", "linear", "linear_extrap", "catmull_rom", "pchip", "cubic_natural", "bspline_cubic")
    for pr in c2_preds:
        ys = [
            raw_nat / sum(r["wire_bytes"] for r in pc2 if r["preset"] in nat_p and r["stride"] == 2 and r["bit_width"] == bw and r["predictor"] == pr)
            for bw in BIT_WIDTHS
        ]
        ls = "--" if pr == "linear_extrap" else "-"
        ax2.plot(BIT_WIDTHS, ys, ls=ls, marker="o", lw=1.8, markersize=4.8,
                 color=PRED_COLORS[pr], label=PREDICTOR_INFO[pr].short_label)
    d1_nat = [
        raw_nat / sum(r["wire_bytes"] for r in pc if r["preset"] in nat_p and r["stride"] == 1 and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual")
        for bw in BIT_WIDTHS
    ]
    ax2.plot(BIT_WIDTHS, d1_nat, ":D", color="#ffffff", lw=1.5, markersize=4.5, label="d=1 in-order ref.")
    ax2.set_xticks(BIT_WIDTHS)
    ax2.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax2.set_ylabel("Naturvideo TCP-rate (264 bilder) [×]", fontsize=8.4)
    ax2.set_title("B. Naturvideo ved d=2 (1 gap):\nSplines vs. lineær vs. in-order over 8–64b", fontsize=9.0, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", fontsize=5.8, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel C: Målt topp reorder-buffer [bilder] og latens [s @ 15 FPS] vs. avstand d!
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    for bw in BIT_WIDTHS:
        ys = [
            float(np.mean([r["peak_reorder_frames"] for r in pc if r["stride"] == d and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual"]))
            for d in strides
        ]
        ax3.plot(strides, ys, "-o", lw=1.9, markersize=4.6, color=BIT_COLORS[bw], label=f"{bw}-bit (k={bw//8})")
    ax3.axhline(15.0, color=C_16, lw=1.0, ls="--", label="1,0 s @ 15 FPS (15f)")
    ax3.axhline(30.0, color=C_YEL, lw=1.0, ls="--", label="2,0 s @ 15 FPS (30f)")
    ax3.axhline(88.0, color=C_64, lw=0.9, ls=":", label="Hele klippet (88f)")
    ax3.set_xticks(strides)
    ax3.set_xlabel("Anker-avstand d  (gap = d − 1 bilder)", fontsize=8.4)
    ax3.set_ylabel("Topp reorder-buffer [bilder i RAM]", fontsize=8.4)
    ax3.set_title("C. Ekte målt out-of-order bufferkostnad\n(Hvorfor d må begrenses for 32/64-bit!)", fontsize=9.0, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", fontsize=6.0, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Out-of-Order Strided Batching (8 / 16 / 32 / 64 bit) vs. Anker-Avstand d og Reorder-Latens",
        fontsize=12.6, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "03_ooo_batch_vs_distance.png"), bbox_inches="tight")
    plt.close(fig)


def plot_04_drop_gap_and_tol2(data: dict) -> None:
    """Lossy drop-gap Rate-Distortion (kun ankre sendt!) + nær-tapsfri tol=±2."""
    pd = data["part_d_drop_gap"]
    pe = data["part_e_tol2"]
    fig = plt.figure(figsize=(15.8, 5.7))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Rate-Distortion (PSNR vs. TCP-rate) på Solnedgang (drop-gap, 16-bit, 2×2-matrise)
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    combo_specs = [
        ("raw_flat",     "#64748b", "o", "--", "Ingen (rå flat ankre)"),
        ("raw_qt",       C_AMBER,   "s", "--", "Kun QT (rå ankre)"),
        ("huff_flat",    C_8,       "^", "-",  "Kun Huffman (ankre)"),
        ("huff_qt_dual", C_16,      "D", "-",  "Huff + QT-Dual (ankre)"),
    ]
    d_list = sorted(set(r["stride"] for r in pd if r["tag"] == "drop_gap_matrix"))
    for ck, col, mk, ls, lbl in combo_specs:
        rows = [
            [r for r in pd if r["tag"] == "drop_gap_matrix" and r["preset"] == "natur_solnedgang"
             and r["stride"] == d and r["bit_width"] == 16 and r["codec_combo"] == ck][0]
            for d in d_list
        ]
        xs = [r["ratio_wire"] for r in rows]
        ys = [r["recon_psnr_db"] for r in rows]
        ax1.plot(xs, ys, ls=ls, marker=mk, lw=1.9, markersize=4.8, color=col, label=lbl)
        if ck == "huff_qt_dual":
            for r in rows:
                if r["stride"] in (2, 4, 8, 16):
                    ax1.text(r["ratio_wire"], r["recon_psnr_db"] + 0.45, f"d={r['stride']}",
                             fontsize=6.1, color=C_16, fontweight="bold", ha="center")
    ax1.axhline(30.0, color=C_YEL, lw=0.9, ls=":")
    ax1.set_xlabel("Total TCP kompresjonsrate (drop-gap) [×]", fontsize=8.4)
    ax1.set_ylabel("Slutt-PSNR (alle 88 bilder) [dB]", fontsize=8.4)
    ax1.set_title("A. Solnedgang: Lossy Drop-Gap (R-D)\n2×2-matrise, 16-bit, lineær (d = 2..24)", fontsize=9.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.2, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Drop-gap på Rolig for 8/16/32/64-bit (huff_qt_dual, d=2..24)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    for bw in BIT_WIDTHS:
        rows = [
            [r for r in pd if r["tag"] == "drop_gap_matrix" and r["preset"] == "rolig"
             and r["stride"] == d and r["bit_width"] == bw and r["codec_combo"] == "huff_qt_dual"][0]
            for d in d_list
        ]
        ax2.plot(d_list, [r["ratio_wire"] for r in rows], "-o", lw=1.9, markersize=4.6,
                 color=BIT_COLORS[bw], label=f"{bw}-bit (k={bw//8})")
    ax2.set_xticks(d_list)
    ax2.set_xlabel("Anker-avstand d  (gap = d − 1 droppede bilder)", fontsize=8.4)
    ax2.set_ylabel("Total TCP kompresjonsrate [×]", fontsize=8.4)
    ax2.set_title("B. Rolig: Drop-Gap TCP-rate vs. d\n(8/16/32/64-bit, Huff + QT-Dual)", fontsize=9.0, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=6.5, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Nær-tapsfri tol = ±2 (raw_qt vs huff_qt_skip, snitt 3 naturvideoer, 16-bit)
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    nat_p = ("natur_nordlys", "natur_fossefall", "natur_solnedgang")
    ds_e = [1, 2, 4, 8]
    for pred, col, mk in [("linear", C_16, "o"), ("bspline_cubic", C_YEL, "s"), ("pchip", C_CYAN, "^"), ("nearest", "#60a5fa", "v")]:
        ys_h = []
        ys_r = []
        for d in ds_e:
            pr_key = "linear" if d == 1 else pred
            ys_h.append(float(np.mean([r["ratio_wire"] for r in pe if r["preset"] in nat_p and r["stride"] == d and r["predictor"] == pr_key and r["codec_combo"] == "huff_qt_skip"])))
            ys_r.append(float(np.mean([r["ratio_wire"] for r in pe if r["preset"] in nat_p and r["stride"] == d and r["predictor"] == pr_key and r["codec_combo"] == "raw_qt"])))
        ax3.plot(ds_e, ys_h, "-", marker=mk, lw=1.85, color=col, label=f"Huff+QT: {PREDICTOR_INFO[pred].short_label}")
        if pred == "linear":
            ax3.plot(ds_e, ys_r, "--o", lw=1.5, color=C_AMBER, label="Kun QT (rå): Lineær")
    ax3.set_xticks(ds_e)
    ax3.set_xticklabels(["d=1\n(in-order)", "d=2\n(1 gap)", "d=4\n(3 gap)", "d=8\n(7 gap)"], fontsize=7.9)
    ax3.set_ylabel("Snitt TCP-rate (3 naturvideoer) [×]", fontsize=8.4)
    ax3.set_title("C. Nær-tapsfri tol=±2 (null drift!)\nAnkre tapsfrie, |e| ≤ 2 på alle gap-bilder", fontsize=9.0, fontweight="bold", pad=10)
    ax3.legend(loc="best", fontsize=5.9, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Lossy Drop-Gap (Kun ankerbilder sendt) og Lukket-Sløyfe Nær-Tapsfri (tol = ±2) over Live TCP",
        fontsize=12.6, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "04_drop_gap_rd_and_tol2.png"), bbox_inches="tight")
    plt.close(fig)


def plot_05_visual_predictions() -> None:
    """Viser ekte prediksjoner & feilkart |F - P| for 4 prediktorer ved d=4 på Solnedgang og Nordlys."""
    w, h, ch = 128, 96, 3
    src = create_preset_source("natur_solnedgang", w, h, ch)
    src.reset()
    frames = [src.next_frame()[0] for _ in range(60)]
    d = 4
    anchors, _ = build_anchor_schedule(60, d, pin_last=True)
    anc_frames = [frames[a] for a in anchors]
    t_show = 22  # Midt mellom anker 20 og 24 (u = 0.50!)
    orig_u8 = np.frombuffer(frames[t_show], dtype=np.uint8).reshape(h, w, ch)

    preds_show = ("nearest", "linear", "pchip", "bspline_cubic", "linear_extrap")
    fig = plt.figure(figsize=(15.8, 5.8))
    gs = gridspec.GridSpec(2, 6, wspace=0.07, hspace=0.22,
                           left=0.015, right=0.985, top=0.84, bottom=0.05)

    # Kolonne 0: Original (oppe) + diff mot anker 20 (nede)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(orig_u8, interpolation="nearest")
    ax0.set_title(f"Original\nSolnedgang t={t_show}", fontsize=8.0, fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])

    ax0b = fig.add_subplot(gs[1, 0])
    hm0 = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], frames[20], w, h, ch, zoom=2, gain=5.0))
    st0 = compute_residual_stats(orig_u8, np.frombuffer(frames[20], dtype=np.uint8).reshape(h, w, ch))
    ax0b.imshow(hm0, interpolation="nearest")
    ax0b.set_title(f"|F_22 − F_20| (hold)\nPSNR={st0['psnr_db']:.1f} dB", fontsize=7.5, color=FG_MUTED)
    ax0b.set_xticks([]); ax0b.set_yticks([])

    for ci, pr in enumerate(preds_show, start=1):
        pm = predict_gap_frames(anchors, anc_frames, [t_show], pr, (h, w, ch))[t_show]
        st = compute_residual_stats(orig_u8, pm)
        ax_t = fig.add_subplot(gs[0, ci])
        ax_t.imshow(pm, interpolation="nearest")
        ax_t.set_title(f"{PREDICTOR_INFO[pr].short_label}\n(u=0.5, d={d})", fontsize=8.0, fontweight="bold", color=PRED_COLORS[pr])
        ax_t.set_xticks([]); ax_t.set_yticks([])

        ax_b = fig.add_subplot(gs[1, ci])
        hm = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], pm.tobytes(), w, h, ch, zoom=2, gain=5.0))
        ax_b.imshow(hm, interpolation="nearest")
        ax_b.set_title(f"PSNR={st['psnr_db']:.1f} dB | MAE={st['mae']:.2f}\nH₀={st['entropy_h0_bpb']:.2f} b/B", fontsize=7.2, color=FG_TEXT)
        ax_b.set_xticks([]); ax_b.set_yticks([])

    for ax in fig.axes:
        for sp in ax.spines.values():
            sp.set_color(BORDER)
            sp.set_linewidth(1.0)

    fig.suptitle(
        "Visuell sammenligning av predikert bilde (øverst) og feilkart |F − P| ×5 (nederst) — Solnedgang t=22 (ankre 20 og 24, d=4)",
        fontsize=12.0, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "05_visual_predictions_errors.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    plot_01_distance_and_dmax(data)
    plot_02_factorial_2x2(data)
    plot_03_ooo_batch_vs_distance(data)
    plot_04_drop_gap_and_tol2(data)
    plot_05_visual_predictions()
    print("Lagret 5 norske prediksjons-diagrammer i:", CHART_DIR)


if __name__ == "__main__":
    main()
