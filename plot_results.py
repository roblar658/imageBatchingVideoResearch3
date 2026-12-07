#!/usr/bin/env python3
"""
Genererer 10 mørke norske analysediagrammer (195 DPI) i results/charts/ fra
results/experiment_results.json og de 6 testvideoene:

  01_predictor_distance_dmax.png             — PSNR & H0-entropi vs. avstand d (2..24) + d_max-grenser
  02_factorial_2x2_predictors.png            — 2×2 kodek-matrise (med/uten Huff × QT) × alle 9 prediktorer
  03_ooo_batch_vs_distance.png               — Out-of-order 8/16/32/64-bit vs. avstand d (tapsfri + buffer)
  04_drop_gap_rd_and_tol2.png                — Rate-Distortion (lossy drop-gap) + nær-tapsfri tol=±2
  05_visual_predictions_errors.png           — Ekte rendrede prediksjoner & feilkart (Solnedgang t=22)
  06_video_corpus_gallery.png                — Alle 6 testvideoer: original, feilkart og Quadtree-overlegg
  07_visual_nordlys_vs_dynamisk_splines.png  — Splines på natur (Nordlys) vs. ringing på syntetisk (Dynamisk)
  08_ooo_schedule_and_reorder_buffer.png     — Out-of-order sendeplan (DHVP) + Pareto PSNR vs. bufferlatens
  09_per_video_heatmap_and_wire_breakdown.png — 6×9 vinnerkart vs. d=1, anker/gap wire-bytes & live TCP FPS
  10_distance_breakdown_and_1d_splines.png   — Visuell d_max-nedbrytning (d=1..24) + ekte 1D piksel-splines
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
from codec.quadtree import (
    QT_MODE_DUAL,
    build_quadtree,
    compute_batch_max_mag,
    leaves_to_grid,
    render_frame_with_qt_overlay_ppm,
)
from network.stream_nodes import plan_out_of_order_schedule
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


# ───────────────────────────────────────────────────────────────────────────
# Figur 06: Visuelt galleri av alle 6 testvideoer (Original + Feil + Quadtree)
# ───────────────────────────────────────────────────────────────────────────

def plot_06_corpus_gallery(data: dict) -> None:
    w, h, ch = 128, 96, 3
    d = 4
    n_frames = 88
    preset_t = {
        "natur_nordlys": 22,
        "natur_fossefall": 22,
        "natur_solnedgang": 22,
        "dynamisk": 70,
        "rolig": 22,
        "stress": 22,
    }

    nice_names = {
        "natur_nordlys": "Nordlys fjord (natur)",
        "natur_fossefall": "Fossefall skog (natur)",
        "natur_solnedgang": "Solnedgang hav (natur)",
        "dynamisk": "Dynamisk (syntetisk)",
        "rolig": "Rolig (syntetisk)",
        "stress": "Stress (syntetisk)",
    }

    fig = plt.figure(figsize=(16.2, 9.2))
    outer = gridspec.GridSpec(3, 2, wspace=0.11, hspace=0.38,
                              left=0.02, right=0.98, top=0.835, bottom=0.03)

    for idx, preset in enumerate(PRESET_ORDER):
        t_show = preset_t[preset]
        r_idx, c_idx = divmod(idx, 2)
        src = create_preset_source(preset, w, h, ch)
        src.reset()
        frames = [src.next_frame()[0] for _ in range(n_frames)]
        anchors, _ = build_anchor_schedule(n_frames, d, pin_last=True)
        anc_frames = [frames[a] for a in anchors]
        orig_u8 = np.frombuffer(frames[t_show], dtype=np.uint8).reshape(h, w, ch)
        pred_u8 = predict_gap_frames(anchors, anc_frames, [t_show], "pchip", (h, w, ch))[t_show]
        st = compute_residual_stats(orig_u8, pred_u8)

        # Mod-256 residual for Quadtree (tol=2 dual)
        res_u8 = ((orig_u8.astype(np.int16) - pred_u8.astype(np.int16)) & 0xFF).astype(np.uint8)
        max_mag = compute_batch_max_mag([res_u8.tobytes()], w, h, ch)
        leaves, _, _, _, qstats = build_quadtree(max_mag, QT_MODE_DUAL, min_block=4, tol=2, calm_thresh=2)
        grid = leaves_to_grid(leaves, w, h)
        qt_rgb = _ppm_to_rgb(render_frame_with_qt_overlay_ppm(
            frames[t_show], w, h, ch, grid, prev_grid=None, zoom=2, show_grid=True, tint_changes=False
        ))
        hm_rgb = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], pred_u8.tobytes(), w, h, ch, zoom=2, gain=5.0))

        # Hent verifiserte korpus-tall fra JSON
        d1_h0 = data["d1_seq_delta_h0"][preset]
        dm_pchip = [x for x in data["dmax_summary"] if x["preset"] == preset and x["predictor"] == "pchip"][0]
        pb = [x for x in data["part_b_factorial"] if x["preset"] == preset and x["codec_combo"] == "huff_qt_dual"]
        best_pb = max(pb, key=lambda x: x["ratio_wire"])
        r1 = [x for x in data["part_c_batch_stride"]
              if x["preset"] == preset and x["stride"] == 1 and x["bit_width"] == 16 and x["codec_combo"] == "huff_qt_dual"][0]["ratio_wire"]

        inner = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[r_idx, c_idx], wspace=0.05)
        panels = [
            (orig_u8, f"Original (t={t_show})", FG_TEXT),
            (hm_rgb, f"|F − P| ×5  ({st['psnr_db']:.1f} dB)", C_CYAN),
            (qt_rgb, f"QT tol=±2 (SKIP {qstats.skip_pct:.0f}%)", C_16),
        ]
        for pi, (img, sub, col) in enumerate(panels):
            ax = fig.add_subplot(inner[0, pi])
            ax.imshow(img, interpolation="nearest")
            ax.set_title(sub, fontsize=7.6, color=col, pad=3)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(BORDER)
                sp.set_linewidth(1.0)
            if pi == 1:
                hdr_col = C_16 if best_pb["ratio_wire"] > r1 else C_AMBER
                ax.text(
                    0.5, 1.16,
                    f"{nice_names[preset]}  |  H₀(d=1)={d1_h0:.2f} b/B  •  d_max(30dB)={dm_pchip['d_max_psnr30']}  •  Best d=2: {PREDICTOR_INFO[best_pb['predictor']].short_label} {best_pb['ratio_wire']:.2f}× (d=1: {r1:.2f}×)",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color=hdr_col,
                )

    fig.suptitle(
        "Visuelt galleri over alle 6 testvideoer — Original, PCHIP-feilkart (d=4) og Temporal Quadtree-inndeling (tol=±2)",
        fontsize=12.4, fontweight="bold", y=0.965, color=FG_TEXT,
    )
    fig.text(
        0.5, 0.922,
        "128×96 RGB (36 864 B/bilde, 88 bilder/video = 18,56 MiB rått korpus)  •  Grønn tittel = d=2 slår sekvensiell d=1 tapsfritt (16-bit Huff+QT-Dual)",
        ha="center", fontsize=8.5, color=FG_MUTED,
    )
    fig.savefig(os.path.join(CHART_DIR, "06_video_corpus_gallery.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Figur 07: Splines på jevn natur (Nordlys) vs. ringing på syntetisk (Dynamisk)
# ───────────────────────────────────────────────────────────────────────────

def plot_07_nordlys_vs_dynamisk_splines() -> None:
    w, h, ch = 128, 96, 3
    d = 4
    t_show = 22
    preds_show = ["nearest", "linear", "catmull_rom", "pchip", "cubic_natural"]

    fig = plt.figure(figsize=(16.0, 9.6))
    outer = gridspec.GridSpec(2, 1, hspace=0.28, left=0.02, right=0.985, top=0.88, bottom=0.03)

    scenes = [
        ("natur_nordlys", "A. Naturvideo — Nordlys fjord (jevn bølgende bevegelse → kubiske splines gir opptil +7,2 dB over Nearest!)", C_16),
        ("dynamisk", "B. Syntetisk — Dynamisk (skarpe kanter & brå bevegelse → splines gir spøkelsesbilder og ringing!)", C_64),
    ]

    for si, (preset, heading, hcol) in enumerate(scenes):
        src = create_preset_source(preset, w, h, ch)
        src.reset()
        frames = [src.next_frame()[0] for _ in range(44)]
        anchors, _ = build_anchor_schedule(len(frames), d, pin_last=True)
        anc_frames = [frames[a] for a in anchors]
        orig_u8 = np.frombuffer(frames[t_show], dtype=np.uint8).reshape(h, w, ch)

        gs = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[si, 0], wspace=0.06, hspace=0.22)

        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(orig_u8, interpolation="nearest")
        ax0.set_title(f"Original (t={t_show})", fontsize=8.0, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        ax0b = fig.add_subplot(gs[1, 0])
        hm0 = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], frames[20], w, h, ch, zoom=2, gain=5.0))
        st0 = compute_residual_stats(orig_u8, np.frombuffer(frames[20], dtype=np.uint8).reshape(h, w, ch))
        ax0b.imshow(hm0, interpolation="nearest")
        ax0b.set_title(f"|F_22 − F_20| (hold)\nPSNR={st0['psnr_db']:.1f} dB | H₀={st0['entropy_h0_bpb']:.2f}", fontsize=7.0, color=FG_MUTED)
        ax0b.set_xticks([]); ax0b.set_yticks([])

        for ci, pr in enumerate(preds_show, start=1):
            pm = predict_gap_frames(anchors, anc_frames, [t_show], pr, (h, w, ch))[t_show]
            st = compute_residual_stats(orig_u8, pm)
            ax_t = fig.add_subplot(gs[0, ci])
            ax_t.imshow(pm, interpolation="nearest")
            ax_t.set_title(f"{PREDICTOR_INFO[pr].short_label} (d={d})", fontsize=8.0, fontweight="bold", color=PRED_COLORS[pr])
            ax_t.set_xticks([]); ax_t.set_yticks([])

            ax_b = fig.add_subplot(gs[1, ci])
            hm = _ppm_to_rgb(render_error_heatmap_ppm(frames[t_show], pm.tobytes(), w, h, ch, zoom=2, gain=5.0))
            ax_b.imshow(hm, interpolation="nearest")
            ax_b.set_title(f"PSNR={st['psnr_db']:.1f} dB | Zero={st['zero_pct']:.0f}%\nMAE={st['mae']:.2f} | H₀={st['entropy_h0_bpb']:.2f} b/B", fontsize=6.9, color=FG_TEXT)
            ax_b.set_xticks([]); ax_b.set_yticks([])

            if ci == 3:
                ax_t.text(-0.04, 1.18, heading, transform=ax_t.transAxes,
                          ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=hcol)

    for ax in fig.axes:
        for sp in ax.spines.values():
            sp.set_color(BORDER)
            sp.set_linewidth(1.0)

    fig.suptitle(
        "Kontrast: Hvorfor kubiske splines vinner på naturvideo, men straffes på skarpe syntetiske klipp (t=22, ankre 20 & 24, d=4)",
        fontsize=12.0, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "07_visual_nordlys_vs_dynamisk_splines.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Figur 08: Out-of-Order sendeplan (DHVP) + Pareto PSNR vs. Buffer-latens
# ───────────────────────────────────────────────────────────────────────────

def plot_08_ooo_schedule_and_pareto(data: dict) -> None:
    fig = plt.figure(figsize=(16.0, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22,
                           left=0.055, right=0.975, top=0.84, bottom=0.12)

    # Panel A: Ekte out-of-order pakkerekkefølge (N=24, d=4, 16-bit k=2)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, grid_axis="both")
    sub_preds = [
        ("linear", "Lineær (stencil {i, i+1})", C_16, 0.22),
        ("catmull_rom", "Catmull-Rom / PCHIP (stencil {i−1..i+2})", C_32, 0.0),
        ("cubic_natural", "Cubic Natural (global: venter på F_23!)", C_PINK, -0.22),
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

    # Referanse diagonal (in-order 16-bit)
    in_tx = [i // 2 for i in range(n_demo)]
    ax1.plot(in_tx, list(range(n_demo)), "--", color=C_SLATE, lw=1.2, alpha=0.75, label="Sekvensiell in-order (d=1)")
    ax1.scatter([], [], color=BG_PANEL, edgecolor="#ffffff", marker="s", s=58, label="Firkant = Anker-batch (PASS_ANCHOR)")

    ax1.set_xlabel("TCP-pakkeindeks (senderekkefølge på linja)", fontsize=8.8)
    ax1.set_ylabel("Visningsindeks t i ferdig video (0..23)", fontsize=8.8)
    ax1.set_title("A. Ekte out-of-order DHVP-sendeplan\n(N=24 bilder, 16-bit k=2, ankeravstand d=4)", fontsize=9.8, fontweight="bold")
    ax1.set_xlim(-0.6, 12.6)
    ax1.set_ylim(-1.2, 24.4)
    ax1.legend(fontsize=7.1, loc="lower right", facecolor=BG_PANEL, edgecolor=BORDER, framealpha=0.92)

    # Panel B: Drop-gap Pareto — PSNR vs. Reorder-Buffer-latens (3 naturklipp, 16b)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, grid_axis="both")

    strides_show = [(2, "o", "d=2 (3,93×)", C_16), (4, "D", "d=4 (6,19×)", C_32), (8, "^", "d=8 (10,50×)", C_64)]
    for s, mk, slbl, scol in strides_show:
        pts_x, pts_y = [], []
        for pr in PREDICTOR_ORDER:
            rs = [r for r in data["part_d_drop_gap"]
                  if r["stride"] == s and r["bit_width"] == 16 and r["codec_combo"] == "huff_qt_dual"
                  and r["predictor"] == pr and r["preset"].startswith("natur_")]
            # Dedupliser per preset
            by_p = {r["preset"]: r for r in rs}
            vals = list(by_p.values())
            psnr = float(np.mean([v["recon_psnr_db"] for v in vals]))
            buf = max(v["peak_reorder_frames"] for v in vals)
            lat = buf / 15.0
            pts_x.append(lat); pts_y.append(psnr)
            ax2.scatter(lat, psnr, color=PRED_COLORS[pr], marker=mk, s=72, edgecolor="#0b1120", lw=0.7, zorder=5)
            # Annoter nøkkelpunkter uten kollisjon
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
                ax2.annotate(
                    f"{PREDICTOR_INFO[pr].short_label} ({buf}f)",
                    (lat, psnr), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.9, color=PRED_COLORS[pr], ha=ha, fontweight="bold",
                )
            elif s == 2 and pr in ("pchip", "cubic_natural"):
                ax2.annotate(
                    f"{PREDICTOR_INFO[pr].short_label} ({buf}f)",
                    (lat, psnr), xytext=(6 if pr == "pchip" else -8, 5 if pr == "pchip" else -11),
                    textcoords="offset points", fontsize=6.7, color=PRED_COLORS[pr],
                    ha="left" if pr == "pchip" else "right",
                )
            elif s == 8 and pr in ("linear", "cubic_natural"):
                ax2.annotate(
                    f"{PREDICTOR_INFO[pr].short_label} ({buf}f)",
                    (lat, psnr), xytext=(6 if pr == "linear" else -8, 5),
                    textcoords="offset points", fontsize=6.7, color=PRED_COLORS[pr],
                    ha="left" if pr == "linear" else "right",
                )
        ax2.scatter([], [], color=FG_TEXT, marker=mk, s=55, label=slbl)

    # Pil som fremhever 9,7x buffer-besparelse ved d=4
    ax2.annotate(
        "9,7× mindre buffer\n(9f vs. 87f, −0,25 dB)",
        xy=(9 / 15.0 + 0.02, 32.21), xytext=(2.15, 34.4),
        arrowprops=dict(arrowstyle="->", color=C_32, lw=1.3),
        fontsize=7.6, color=C_32, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_PANEL, edgecolor=C_32, alpha=0.9),
    )

    ax2.axhline(30.0, color=C_YEL, ls=":", lw=1.0, alpha=0.75, label="30 dB kvalitetsgrense")
    ax2.set_xscale("log")
    ax2.set_xticks([0.2, 0.33, 0.6, 1.0, 2.0, 4.0, 6.0])
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xticklabels(["0,20s\n(3f)", "0,33s\n(5f)", "0,60s\n(9f)", "1,0s\n(15f)", "2,0s\n(30f)", "4,0s\n(60f)", "6,0s\n(90f)"], fontsize=7.5)
    ax2.set_xlabel("Topp reorder-buffer-latens ved 15 FPS (log-skala)", fontsize=8.8)
    ax2.set_ylabel("Snitt slutt-PSNR på 3 naturvideoer [dB]", fontsize=8.8)
    ax2.set_title("B. Lossy Drop-Gap Pareto: Kvalitet vs. Reorder-buffer\n(alle 9 prediktorer, 16-bit Huff+QT-Dual)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(20.0, 39.6)
    ax2.legend(fontsize=7.4, loc="lower left", facecolor=BG_PANEL, edgecolor=BORDER, framealpha=0.92)

    fig.suptitle(
        "Out-of-Order senderekkefølge og klient-side Reorder-Buffer-kostnad (lokal vs. global spline)",
        fontsize=12.4, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "08_ooo_schedule_and_reorder_buffer.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Figur 09: Per-video 6×9 varmekart vs. d=1, Wire-byte-oppdeling & TCP FPS
# ───────────────────────────────────────────────────────────────────────────

def plot_09_per_video_heatmap_and_wire(data: dict) -> None:
    fig = plt.figure(figsize=(16.5, 6.0))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.48, 1.0, 0.85], wspace=0.25,
                           left=0.065, right=0.98, top=0.83, bottom=0.16)

    # Panel A: 6 videoer × 9 prediktorer (% endring mot d=1 in-order, 16b huff_qt_dual)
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
            pct = mat_pct[ri, ci]
            rat = mat_rat[ri, ci]
            rgba = im.cmap(im.norm(pct))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            tcol = "#0b1120" if lum > 0.48 else "#ffffff"
            sign = "+" if pct >= 0 else ""
            ax1.text(ci, ri, f"{rat:.2f}×\n({sign}{pct:.1f}%)",
                     ha="center", va="center", fontsize=6.4, fontweight="bold" if pct > 0 else "normal", color=tcol)

    ax1.set_xticks(range(len(PREDICTOR_ORDER)))
    ax1.set_xticklabels([PREDICTOR_INFO[p].short_label for p in PREDICTOR_ORDER], rotation=32, ha="right", fontsize=7.6)
    ax1.set_yticks(range(len(PRESET_ORDER)))
    ax1.set_yticklabels([PRESET_SHORT[p].replace("\n", " ") for p in PRESET_ORDER], fontsize=7.8)
    ax1.set_title("A. Tapsfri TCP-rate per video (d=2, 16-bit)\nFarge = % endring mot sekvensiell d=1", fontsize=9.4, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.02)
    cbar.set_label("% vs. d=1", fontsize=7.5, color=FG_MUTED)
    cbar.ax.tick_params(labelsize=7.0, colors=FG_MUTED)

    # Panel B: Wire-byte-dekomponering (Anker-strøm vs. Gap-strøm + overhead-notat)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, grid_axis="y")
    combos = ["raw_flat", "raw_qt", "huff_flat", "huff_qt_skip", "huff_qt_dual"]
    clabels = ["Rå\nFlat", "Kun QT\n(rå)", "Kun\nHuff", "Huff +\nQT-Skip", "Huff +\nQT-Dual"]
    anc_mib, gap_mib, ovh_pct = [], [], []
    for cb in combos:
        rs = [x for x in data["part_b_factorial"] if x["predictor"] == "pchip" and x["codec_combo"] == cb]
        ab = sum(x["anchor_wire_bytes"] for x in rs)
        gb = sum(x["gap_wire_bytes"] for x in rs)
        wb = sum(x["wire_bytes"] for x in rs)
        ov = sum(x["header_bytes"] + x["tree_bytes"] + x["table_bytes"] for x in rs)
        anc_mib.append(ab / 1048576.0)
        gap_mib.append(gb / 1048576.0)
        ovh_pct.append(100.0 * ov / wb)

    xs = np.arange(len(combos))
    ax2.bar(xs, anc_mib, width=0.62, color=C_32, label="Anker-strøm (PASS_ANCHOR)")
    ax2.bar(xs, gap_mib, width=0.62, bottom=anc_mib, color=C_CYAN, label="Gap-strøm (PASS_GAP_RESIDUAL)")
    for i, (a, g, ov) in enumerate(zip(anc_mib, gap_mib, ovh_pct)):
        tot = a + g
        ax2.text(i, tot + 0.35, f"{tot:.2f} MiB\n(ovh {ov:.1f}%)", ha="center", va="bottom", fontsize=6.7, color=FG_TEXT)
    ax2.axhline(18.5625, color=C_SLATE, ls="--", lw=1.0, alpha=0.7, label="Rå video (18,56 MiB)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(clabels, fontsize=7.6)
    ax2.set_ylabel("Sendte TCP-bytes (hele korpuset) [MiB]", fontsize=8.4)
    ax2.set_ylim(0, 21.8)
    ax2.set_title("B. Wire-fordeling i 2×2-matrisen\n(PCHIP, d=2, 16-bit, tapsfri)", fontsize=9.4, fontweight="bold")
    ax2.legend(fontsize=7.0, loc="upper right", facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Effektiv Live TCP FPS per prediktor
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, grid_axis="x")
    fps_rows = []
    for pr in PREDICTOR_ORDER:
        rs = [x for x in data["part_b_factorial"] if x["predictor"] == pr and x["codec_combo"] == "huff_qt_dual"]
        fps_rows.append((pr, float(np.mean([x["effective_fps"] for x in rs]))))
    fps_rows.sort(key=lambda t: t[1])
    ys = np.arange(len(fps_rows))
    ax3.barh(ys, [v for _, v in fps_rows], height=0.65, color=[PRED_COLORS[p] for p, _ in fps_rows], alpha=0.92)
    for i, (_, v) in enumerate(fps_rows):
        ax3.text(v + 0.8, i, f"{v:.1f} FPS", va="center", ha="left", fontsize=7.3, color=FG_TEXT, fontweight="bold")
    ax3.axvline(15.0, color=C_YEL, ls=":", lw=1.2)
    ax3.axvline(30.0, color=C_16, ls=":", lw=1.2)
    ax3.text(15.0, len(fps_rows) - 0.36, "15 FPS", color=C_YEL, fontsize=6.6, ha="center", va="bottom", fontweight="bold")
    ax3.text(30.0, len(fps_rows) - 0.36, "30 FPS", color=C_16, fontsize=6.6, ha="center", va="bottom", fontweight="bold")
    ax3.set_yticks(ys)
    ax3.set_yticklabels([PREDICTOR_INFO[p].short_label for p, _ in fps_rows], fontsize=7.7)
    ax3.set_xlabel("Effektiv ende-til-ende TCP [FPS]", fontsize=8.3)
    ax3.set_xlim(0, 60)
    ax3.set_ylim(-0.6, len(fps_rows) + 0.15)
    ax3.set_title("C. Live TCP-hastighet\n(d=2, 16-bit, Huff+QT-Dual)", fontsize=9.4, fontweight="bold")

    fig.suptitle(
        "Per-video gevinst mot d=1, anker/gap wire-dekomponering og målt TCP-gjennomstrømning (tapsfri)",
        fontsize=12.2, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "09_per_video_heatmap_and_wire_breakdown.png"), bbox_inches="tight")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Figur 10: Visuell d_max-nedbrytning (d=1..24) + ekte 1D piksel-splines
# ───────────────────────────────────────────────────────────────────────────

def plot_10_distance_breakdown_and_1d_splines(data: dict) -> None:
    w, h, ch = 128, 96, 3
    n_frames = 88
    t_show = 37  # Oddetall: garantert ekte gap-bilde for ALLE d ∈ {2, 4, 8, 16, 24}!

    src_sol = create_preset_source("natur_solnedgang", w, h, ch)
    src_sol.reset()
    sol_frames = [src_sol.next_frame()[0] for _ in range(n_frames)]
    sol_arr = np.stack([np.frombuffer(f, dtype=np.uint8).reshape(h, w, ch) for f in sol_frames], axis=0)

    src_dyn = create_preset_source("dynamisk", w, h, ch)
    src_dyn.reset()
    dyn_frames = [src_dyn.next_frame()[0] for _ in range(n_frames)]
    dyn_arr = np.stack([np.frombuffer(f, dtype=np.uint8).reshape(h, w, ch) for f in dyn_frames], axis=0)

    fig = plt.figure(figsize=(16.2, 8.9))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.18, 1.0], hspace=0.29,
                              left=0.04, right=0.98, top=0.89, bottom=0.07)

    # Øverst: 2×6 visuell nedbrytning d=1, 2, 4, 8, 16, 24 på Solnedgang t=22 (drop-gap PCHIP)
    top_gs = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[0, 0], wspace=0.06, hspace=0.22)
    d_list = [1, 2, 4, 8, 16, 24]
    orig_u8 = sol_arr[t_show]

    for ci, d in enumerate(d_list):
        if d == 1:
            pm = orig_u8
            r_row = [x for x in data["part_c_batch_stride"]
                     if x["preset"] == "natur_solnedgang" and x["stride"] == 1 and x["bit_width"] == 16 and x["codec_combo"] == "huff_qt_dual"][0]
            rate_str = f"{r_row['ratio_wire']:.2f}× (tapsfri)"
            sub_b = "Referanse (0 feil)\nPSNR = ∞ dB"
            hm = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
            hm[:, :] = (11, 17, 32)
            tcol = FG_TEXT
        else:
            anchors, _ = build_anchor_schedule(n_frames, d, pin_last=True)
            if t_show in anchors:
                pm = orig_u8
            else:
                anc_list = [sol_frames[a] for a in anchors]
                pm = predict_gap_frames(anchors, anc_list, [t_show], "pchip", (h, w, ch))[t_show]
            st = compute_residual_stats(orig_u8, pm)
            # Anker wire-rate er identisk for alle prediktorer i drop-gap
            dg_rows = [x for x in data["part_d_drop_gap"]
                       if x["preset"] == "natur_solnedgang" and x["stride"] == d and x["bit_width"] == 16 and x["codec_combo"] == "huff_qt_dual"]
            rate = dg_rows[0]["ratio_wire"]
            rate_str = f"{rate:.2f}× (drop-gap)"
            # Finn nærmeste venstre/høyre anker rundt t=22
            a_l = max(a for a in anchors if a <= t_show)
            a_r = min(a for a in anchors if a >= t_show)
            sub_b = f"Ankre [{a_l}, {a_r}]  •  PSNR={st['psnr_db']:.1f} dB\nMAE={st['mae']:.2f}  |  H₀={st['entropy_h0_bpb']:.2f} b/B"
            hm = _ppm_to_rgb(render_error_heatmap_ppm(sol_frames[t_show], pm.tobytes(), w, h, ch, zoom=2, gain=5.0))
            tcol = C_16 if st["psnr_db"] >= 30 else (C_32 if st["psnr_db"] >= 24 else C_64)

        ax_t = fig.add_subplot(top_gs[0, ci])
        ax_t.imshow(pm, interpolation="nearest")
        ax_t.set_title(f"d={d}  (gap={d-1})\n{rate_str}", fontsize=7.9, fontweight="bold", color=tcol)
        ax_t.set_xticks([]); ax_t.set_yticks([])

        ax_b = fig.add_subplot(top_gs[1, ci])
        ax_b.imshow(hm, interpolation="nearest")
        ax_b.set_title(sub_b, fontsize=6.9, color=FG_TEXT)
        ax_b.set_xticks([]); ax_b.set_yticks([])

        for ax in (ax_t, ax_b):
            for sp in ax.spines.values():
                sp.set_color(BORDER)
                sp.set_linewidth(1.0)

    # Nederst: 1×2 ekte 1D piksel-interpolasjonskurver (t = 0..32, ankre d=4)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.16)
    t_end = 33
    ts_all = list(range(t_end))
    d_1d = 4
    anc_1d, gap_1d = build_anchor_schedule(t_end, d_1d, pin_last=True)

    # Finn en visuelt rik bølgeglimt-piksel i Solnedgang og en skarp kant-piksel i Dynamisk
    sol_sub = sol_arr[:t_end, 60:90, 48:80, 0].astype(float)  # R-kanal i solrefleksjonen
    sy, sx = np.unravel_index(np.argmax(np.std(sol_sub, axis=0)), sol_sub.shape[1:])
    sol_sig = sol_arr[:t_end, 60 + sy, 48 + sx, 0]

    dyn_sub = dyn_arr[:t_end, 20:76, 20:108, 1].astype(float)
    # Velg piksel med skarpe steg (høy maks 1-stegs endring + flere endringer)
    jumps = np.abs(np.diff(dyn_sub, axis=0))
    score = np.max(jumps, axis=0) * ((jumps > 40).sum(axis=0) >= 2) * ((jumps > 40).sum(axis=0) <= 5)
    dy, dx = np.unravel_index(np.argmax(score), score.shape)
    dyn_sig = dyn_arr[:t_end, 20 + dy, 20 + dx, 1]

    one_d_specs = [
        (sol_sig, f"A. Ekte 1D pikselkurve — Solnedgang (y={60+sy}, x={48+sx}, R-kanal, d=4)\nJevn bølgebevegelse: PCHIP/Catmull-Rom følger bølgen, Lin-Ekstrap skyter over", 0),
        (dyn_sig, f"B. Ekte 1D pikselkurve — Dynamisk (y={20+dy}, x={20+dx}, G-kanal, d=4)\nSkarpt steg: Cubic Natural/Catmull-Rom ringer og oversvinger, PCHIP er monoton", 1),
    ]
    curve_preds = [
        ("nearest", "--", 1.15),
        ("linear", "-", 1.35),
        ("catmull_rom", "-", 1.55),
        ("pchip", "-", 2.0),
        ("cubic_natural", ":", 1.65),
        ("linear_extrap", "-.", 1.15),
    ]

    for sig, title, bi in one_d_specs:
        ax = fig.add_subplot(bot_gs[0, bi])
        style_ax(ax, grid_axis="both")
        anc_set = set(anc_1d)
        anc_bytes = [bytes([int(sig[a])]) for a in anc_1d]
        ax.plot(ts_all, sig, "-", color="#ffffff", lw=2.2, alpha=0.88, label="Original F(t)", zorder=3)
        for pr, ls, lw in curve_preds:
            pm_map = predict_gap_frames(anc_1d, anc_bytes, gap_1d, pr, (1, 1, 1))
            y_curve = [int(sig[t]) if t in anc_set else int(pm_map[t][0, 0, 0]) for t in ts_all]
            ax.plot(ts_all, y_curve, ls=ls, lw=lw, color=PRED_COLORS[pr], alpha=0.9, label=PREDICTOR_INFO[pr].short_label, zorder=4)
        ax.scatter(anc_1d, [sig[a] for a in anc_1d], color=C_YEL, edgecolor="#0b1120", s=62, zorder=6, label="Ankre (d=4)")
        ax.set_xlabel("Bildeindeks t", fontsize=8.5)
        ax.set_ylabel("Pikselintensitet (0..255)", fontsize=8.5)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xlim(-0.5, t_end - 0.5)
        ax.set_ylim(-8, 305)
        ax.set_yticks([0, 50, 100, 150, 200, 255])
        ax.legend(fontsize=6.9, ncol=4, loc="upper center", facecolor=BG_PANEL, edgecolor=BORDER, framealpha=0.94)

    fig.suptitle(
        f"Hva skjer når avstanden d blir for stor? Visuell nedbrytning (Solnedgang t={t_show}, PCHIP drop-gap) og ekte 1D piksel-splines",
        fontsize=12.1, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "10_distance_breakdown_and_1d_splines.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    extra_only = "--extra-only" in sys.argv
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not extra_only:
        plot_01_distance_and_dmax(data)
        plot_02_factorial_2x2(data)
        plot_03_ooo_batch_vs_distance(data)
        plot_04_drop_gap_and_tol2(data)
        plot_05_visual_predictions()
    plot_06_corpus_gallery(data)
    plot_07_nordlys_vs_dynamisk_splines()
    plot_08_ooo_schedule_and_pareto(data)
    plot_09_per_video_heatmap_and_wire(data)
    plot_10_distance_breakdown_and_1d_splines(data)
    print("Lagret norske prediksjons-diagrammer i:", CHART_DIR)


if __name__ == "__main__":
    main()
