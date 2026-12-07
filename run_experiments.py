#!/usr/bin/env python3
"""
Komplett eksperimentpakke for Temporal Prediksjon + Out-of-Order Strided
Anker-Batching (8/16/32/64 bit) med hele 2x2 kodek-matrisen
(med/uten Huffman x med/uten Quadtree + QT-Dual).

Lagrer med automatisk per-seksjon checkpointing (results/_checkpoint.json):
  - results/experiment_results.json
  - results/summary_factorial.csv      (Part B: 9 prediktorer x 5 kodeker x 6 videoer)
  - results/summary_batch_stride.csv   (Part C: 8/16/32/64b x stride d x 2x2-matrise)
  - results/summary_drop_gap.csv       (Part D: ren lossy prediksjon, ankre alene)

Kjøring:
  python -u run_experiments.py --frames 88
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from codec.batch_huffman import SUPPORTED_BIT_WIDTHS
from codec.predictors import (
    PREDICTOR_INFO,
    PREDICTOR_ORDER,
    build_anchor_schedule,
    compute_residual_stats,
    is_stride_within_clip,
    predict_gap_frames,
    theoretical_batch_span_frames,
)
from network.stream_nodes import CODEC_COMBOS, PredBatchReport, run_pred_stream
from video.generator import SCENE_PRESETS, create_preset_source

PRESETS: Tuple[str, ...] = (
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
)
CURVE_STRIDES: Tuple[int, ...] = (2, 3, 4, 6, 8, 10, 12, 16, 20, 24)
FACTORIAL_COMBOS: Tuple[str, ...] = ("raw_flat", "raw_qt", "huff_flat", "huff_qt_skip", "huff_qt_dual")
CORE_2X2_COMBOS: Tuple[str, ...] = ("raw_flat", "raw_qt", "huff_flat", "huff_qt_dual")
BATCH_STRIDES: Tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16)
DROP_STRIDES: Tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16, 24)

RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def _safe_float(v: float, nd: int = 4) -> Optional[float]:
    if not math.isfinite(v):
        return None
    return round(float(v), nd)


def _load_corpus(num_frames: int, w: int, h: int, ch: int) -> Dict[str, Tuple[List[bytes], str]]:
    out: Dict[str, Tuple[List[bytes], str]] = {}
    for pk in PRESETS:
        src = create_preset_source(pk, w, h, ch)
        src.reset()
        frames = [src.next_frame()[0] for _ in range(num_frames)]
        out[pk] = (frames, SCENE_PRESETS[pk])
    return out


def _report_to_row(rep: PredBatchReport, tag: str = "") -> dict:
    return {
        "tag": tag,
        "preset": rep.preset_key,
        "source_name": rep.source_name,
        "codec_combo": rep.codec_combo,
        "use_huffman": rep.use_huffman,
        "qt_mode": rep.qt_mode_name,
        "predictor": rep.predictor,
        "stride": rep.stride,
        "gap": rep.gap,
        "bit_width": rep.bit_width,
        "frames_per_batch": rep.frames_per_batch,
        "tol": rep.tol,
        "drop_gap": rep.drop_gap,
        "total_frames": rep.total_frames,
        "anchor_count": len(rep.anchor_indices),
        "gap_count": len(rep.gap_indices),
        "packet_count": rep.packet_count,
        "batch_span_frames": rep.batch_span_frames,
        "stride_fits_clip": rep.stride_fits_clip,
        "peak_reorder_frames": rep.peak_reorder_buffer_frames,
        "peak_reorder_kib": round(rep.peak_reorder_buffer_kib, 1),
        "max_reorder_tx_delay": rep.max_reorder_tx_delay_frames,
        "latency_s_15fps": round(rep.peak_reorder_buffer_frames / 15.0, 3),
        "raw_bytes": rep.total_raw_bytes,
        "anchor_wire_bytes": rep.anchor_wire_bytes,
        "gap_wire_bytes": rep.gap_wire_bytes,
        "header_bytes": rep.total_header_bytes,
        "tree_bytes": rep.total_tree_bytes,
        "table_bytes": rep.total_table_bytes,
        "data_bytes": rep.total_data_bytes,
        "wire_bytes": rep.total_wire_bytes,
        "ratio_wire": round(rep.compression_ratio, 4),
        "wire_bpb": round(rep.wire_bpb, 4),
        "avg_skip_pct": round(rep.avg_skip_pct, 2),
        "avg_gap_skip_pct": round(rep.avg_gap_skip_pct, 2),
        "avg_calm_pct": round(rep.avg_calm_pct, 2),
        "avg_leaves": round(rep.avg_leaves, 1),
        "tree_share_pct": round(rep.tree_share_pct, 2),
        "table_share_pct": round(rep.table_share_pct, 2),
        "gap_pred_psnr_db": _safe_float(rep.gap_pred_psnr_db, 2),
        "gap_pred_mae": round(rep.gap_pred_mae, 4),
        "gap_pred_rmse": round(rep.gap_pred_rmse, 4),
        "gap_pred_max_err": rep.gap_pred_max_err,
        "gap_pred_zero_pct": round(rep.gap_pred_zero_pct, 2),
        "gap_pred_within2_pct": round(rep.gap_pred_within2_pct, 2),
        "gap_pred_h0_bpb": round(rep.gap_pred_h0_bpb, 4),
        "recon_psnr_db": _safe_float(rep.recon_psnr_db, 2),
        "recon_min_frame_psnr_db": _safe_float(rep.recon_min_frame_psnr_db, 2),
        "recon_mae": round(rep.recon_mae, 4),
        "recon_max_abs_err": rep.recon_max_abs_err,
        "crc_failures": rep.crc_failures,
        "display_order_crc_ok": rep.display_order_crc_ok,
        "exact_lossless": rep.exact_lossless_all,
        "pred_ms": round(rep.total_pred_ms, 2),
        "wall_ms": round(rep.wall_time_ms, 2),
        "effective_fps": round(rep.effective_fps, 2),
    }


def _seq_delta_h0(frames: Sequence[bytes]) -> float:
    """0.-ordens entropi av vanlig in-order sekvensiell delta (d = 1) over alle bilder t>=1."""
    arr = np.stack([np.frombuffer(fb, dtype=np.uint8) for fb in frames], axis=0)
    res = np.subtract(arr[1:], arr[:-1], dtype=np.uint8).ravel()
    cnt = np.bincount(res, minlength=256)
    nz = cnt[cnt > 0].astype(np.float64)
    p = nz / nz.sum()
    return float(-np.sum(p * np.log2(p)))


def run_part_a_distance_curves(
    corpus: Dict[str, Tuple[List[bytes], str]], w: int, h: int, ch: int
) -> Tuple[List[dict], Dict[str, float], List[dict]]:
    """540 vektoriserte prediksjonsevalueringer: 9 prediktorer × 10 avstander × 6 videoer."""
    print("\n=== PART A: Ren prediksjonskvalitet & d_max-grenser (9 prediktorer × 10 avstander × 6 videoer) ===")
    rows: List[dict] = []
    d1_h0: Dict[str, float] = {}
    dmax_summary: List[dict] = []
    shape = (h, w, ch)

    for pk in PRESETS:
        frames, _ = corpus[pk]
        n = len(frames)
        d1_h0[pk] = round(_seq_delta_h0(frames), 4)
        # Intra-entropi F_0 for eksakt vektet total H0
        f0 = np.frombuffer(frames[0], dtype=np.uint8)
        c0 = np.bincount(f0, minlength=256)
        p0 = c0[c0 > 0].astype(np.float64); p0 /= p0.sum()
        h0_intra = float(-np.sum(p0 * np.log2(p0)))
        d1_combined = (h0_intra + (n - 1) * d1_h0[pk]) / n

        by_pred: Dict[str, List[dict]] = {pr: [] for pr in PREDICTOR_ORDER}
        for d in CURVE_STRIDES:
            anchors, gaps = build_anchor_schedule(n, d, pin_last=True)
            anc_frames = [frames[a] for a in anchors]
            # Anker-til-anker delta-entropi (uavhengig av prediktor!)
            if len(anchors) > 1:
                a_arr = np.stack([np.frombuffer(fb, dtype=np.uint8) for fb in anc_frames], axis=0)
                a_res = np.subtract(a_arr[1:], a_arr[:-1], dtype=np.uint8).ravel()
                ac = np.bincount(a_res, minlength=256)
                ap = ac[ac > 0].astype(np.float64); ap /= ap.sum()
                anc_delta_h0 = float(-np.sum(ap * np.log2(ap)))
            else:
                anc_delta_h0 = h0_intra

            g_orig = np.stack([np.frombuffer(frames[g], dtype=np.uint8).reshape(shape) for g in gaps], axis=0)
            for pred in PREDICTOR_ORDER:
                tp0 = time.perf_counter()
                pmap = predict_gap_frames(anchors, anc_frames, gaps, pred, shape)
                pms = (time.perf_counter() - tp0) * 1000.0
                g_pred = np.stack([pmap[g] for g in gaps], axis=0)
                st = compute_residual_stats(g_orig, g_pred)
                # Total-klipp PSNR når ankre er tapsfrie (mse=0 på ankre)
                all_mse = st["mse"] * (len(gaps) / n)
                all_psnr = float("inf") if all_mse == 0.0 else (10.0 * math.log10(65025.0 / all_mse))
                # Min enkeltbilde-PSNR blant gap-bildene
                per_mse = np.mean((g_orig.astype(np.float64) - g_pred.astype(np.float64)) ** 2, axis=(1, 2, 3))
                w_mse = float(per_mse.max()) if per_mse.size else 0.0
                min_psnr = float("inf") if w_mse == 0.0 else (10.0 * math.log10(65025.0 / w_mse))
                comb_h0 = (h0_intra + max(0, len(anchors) - 1) * anc_delta_h0 + len(gaps) * st["entropy_h0_bpb"]) / n

                row = {
                    "preset": pk,
                    "predictor": pred,
                    "stride": d,
                    "gap": d - 1,
                    "anchor_count": len(anchors),
                    "gap_count": len(gaps),
                    "raw_drop_ratio": round(n / len(anchors), 4),
                    "gap_psnr_db": _safe_float(st["psnr_db"], 2),
                    "all_psnr_db": _safe_float(all_psnr, 2),
                    "min_frame_psnr_db": _safe_float(min_psnr, 2),
                    "mae": round(st["mae"], 4),
                    "rmse": round(st["rmse"], 4),
                    "max_abs_err": st["max_abs_err"],
                    "zero_pct": round(st["zero_pct"], 2),
                    "within_2_pct": round(st["within_2_pct"], 2),
                    "gap_h0_bpb": round(st["entropy_h0_bpb"], 4),
                    "anchor_delta_h0_bpb": round(anc_delta_h0, 4),
                    "combined_h0_bpb": round(comb_h0, 4),
                    "d1_combined_h0_bpb": round(d1_combined, 4),
                    "beats_d1_h0": bool(comb_h0 <= d1_combined),
                    "pred_ms": round(pms, 2),
                }
                rows.append(row)
                by_pred[pred].append(row)

        for pred in PREDICTOR_ORDER:
            pr_rows = by_pred[pred]
            def _max_d(thr: float) -> int:
                ok = [r["stride"] for r in pr_rows if r["gap_psnr_db"] is None or r["gap_psnr_db"] >= thr]
                return max(ok) if ok else 1
            h0_ok = [r["stride"] for r in pr_rows if r["beats_d1_h0"]]
            dmax_summary.append({
                "preset": pk,
                "predictor": pred,
                "d_max_psnr40": _max_d(40.0),
                "d_max_psnr35": _max_d(35.0),
                "d_max_psnr30": _max_d(30.0),
                "d_max_psnr25": _max_d(25.0),
                "d_max_h0_beats_d1": max(h0_ok) if h0_ok else 1,
                "psnr_at_d2": pr_rows[0]["gap_psnr_db"],
                "psnr_at_d4": [r for r in pr_rows if r["stride"] == 4][0]["gap_psnr_db"],
                "psnr_at_d8": [r for r in pr_rows if r["stride"] == 8][0]["gap_psnr_db"],
                "psnr_at_d16": [r for r in pr_rows if r["stride"] == 16][0]["gap_psnr_db"],
                "h0_d1": round(d1_combined, 4),
                "h0_d2": pr_rows[0]["combined_h0_bpb"],
            })
        print(f"  [OK] Part A {pk:<16s} | d1 H0={d1_h0[pk]:.3f} b/B | d2 linear PSNR={by_pred['linear'][0]['gap_psnr_db']} dB, bspline={by_pred['bspline_cubic'][0]['gap_psnr_db']} dB, nearest={by_pred['nearest'][0]['gap_psnr_db']} dB")
    return rows, d1_h0, dmax_summary


def _write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=88)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--min-block", type=int, default=4)
    ap.add_argument("--stability", type=float, default=0.35)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    ckpt_path = os.path.join(RES_DIR, "_checkpoint.json")
    ckpt: dict = {}
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if loaded.get("frames") == args.frames:
                ckpt = loaded
                print(f"[RESUME] Lastet checkpoint: {list(ckpt.keys())}")
        except Exception:
            ckpt = {}

    def _save_ckpt() -> None:
        ckpt["frames"] = args.frames
        with open(ckpt_path, "w", encoding="utf-8") as fh:
            json.dump(ckpt, fh)

    corpus = _load_corpus(args.frames, args.width, args.height, args.channels)

    # --- PART A: Pure distance curves (540 evals) ---
    if "part_a" in ckpt:
        part_a, d1_h0, dmax_summary = ckpt["part_a"], ckpt["d1_h0"], ckpt["dmax_summary"]
        print("[SKIP] Part A hentet fra checkpoint.")
    else:
        part_a, d1_h0, dmax_summary = run_part_a_distance_curves(corpus, args.width, args.height, args.channels)
        ckpt["part_a"] = part_a
        ckpt["d1_h0"] = d1_h0
        ckpt["dmax_summary"] = dmax_summary
        _save_ckpt()

    # --- PART B: Full 2x2 factorial x ALL 9 predictors (d=2, W=16, 100% lossless TCP = 270 runs) ---
    print("\n=== PART B: Full 2×2 kodek-matrise × ALLE 9 prediktorer (d=2, W=16, 100% tapsfri live TCP) ===")
    part_b_map: Dict[str, List[dict]] = ckpt.get("part_b_map", {})
    for pk in PRESETS:
        if pk in part_b_map:
            print(f"  [SKIP] Part B {pk} (fra checkpoint)")
            continue
        frames, sname = corpus[pk]
        p_rows: List[dict] = []
        for pred in PREDICTOR_ORDER:
            for ck in FACTORIAL_COMBOS:
                uh, qm = CODEC_COMBOS[ck]
                rep = run_pred_stream(
                    frames, args.width, args.height, args.channels,
                    bit_width=16, stride=2, predictor=pred,
                    use_huffman=uh, qt_mode=qm, min_block=args.min_block,
                    tol=0, drop_gap=False, stability=args.stability,
                    escape_singletons=True, preset_key=pk, source_name=sname,
                )
                assert rep.crc_failures == 0 and rep.exact_lossless_all, (pk, pred, ck)
                p_rows.append(_report_to_row(rep, tag="factorial_d2_16b"))
        part_b_map[pk] = p_rows
        ckpt["part_b_map"] = part_b_map
        _save_ckpt()
        best = max(p_rows, key=lambda r: r["ratio_wire"])
        print(f"  [OK] Part B {pk:<16s} (45 TCP-kjøringer) | Beste: {best['predictor']} + {best['codec_combo']} = {best['ratio_wire']:.2f}x (buf={best['peak_reorder_frames']}f)")
    part_b = [r for pk in PRESETS for r in part_b_map[pk]]

    # --- PART C: Out-of-order Batch Bit-Width (8/16/32/64) x Stride d x 2x2 Matrix (lossless TCP) ---
    # 6 videoer x 4 W x 7 d (1,2,4,6,8,12,16) x 4 kjerne-komboer (linear) = 672 TCP-kjøringer (halvparten rå, lynraske!)
    print("\n=== PART C: Out-of-Order Batch (8/16/32/64b) × Avstand d (1..16) × 2×2-matrise (tapsfri TCP, linear) ===")
    part_c_map: Dict[str, List[dict]] = ckpt.get("part_c_map", {})
    for pk in PRESETS:
        if pk in part_c_map:
            print(f"  [SKIP] Part C {pk} (fra checkpoint)")
            continue
        frames, sname = corpus[pk]
        p_rows = []
        for d in BATCH_STRIDES:
            for bw in SUPPORTED_BIT_WIDTHS:
                for ck in CORE_2X2_COMBOS:
                    uh, qm = CODEC_COMBOS[ck]
                    rep = run_pred_stream(
                        frames, args.width, args.height, args.channels,
                        bit_width=bw, stride=d, predictor="linear",
                        use_huffman=uh, qt_mode=qm, min_block=args.min_block,
                        tol=0, drop_gap=False, stability=args.stability,
                        escape_singletons=True, preset_key=pk, source_name=sname,
                    )
                    assert rep.crc_failures == 0 and rep.exact_lossless_all, (pk, d, bw, ck)
                    p_rows.append(_report_to_row(rep, tag="batch_stride_lossless"))
        part_c_map[pk] = p_rows
        ckpt["part_c_map"] = part_c_map
        _save_ckpt()
        d1_b = max([r for r in p_rows if r["stride"] == 1], key=lambda r: r["ratio_wire"])
        d2_b = max([r for r in p_rows if r["stride"] == 2], key=lambda r: r["ratio_wire"])
        d4_b = max([r for r in p_rows if r["stride"] == 4], key=lambda r: r["ratio_wire"])
        print(f"  [OK] Part C {pk:<16s} (112 TCP) | d=1: {d1_b['bit_width']}b {d1_b['ratio_wire']:.2f}x | d=2: {d2_b['bit_width']}b {d2_b['ratio_wire']:.2f}x | d=4: {d4_b['bit_width']}b {d4_b['ratio_wire']:.2f}x")
    part_c = [r for pk in PRESETS for r in part_c_map[pk]]

    # --- PART C2: Multi-predictor x 8/16/32/64b ved d=2 og d=4 (huff_qt_dual, tapsfri TCP) ---
    # Gjenbruker eksakte rader fra Part B (d=2, 16b) og Part C (linear) for å unngå duplikatkjøringer!
    print("\n=== PART C2: Prediktorer × 8/16/32/64-bit ved d=2 og d=4 (huff_qt_dual, tapsfri TCP) ===")
    c2_preds = ("nearest", "linear", "linear_extrap", "catmull_rom", "pchip", "cubic_natural", "bspline_cubic")
    pb_lookup = {(r["preset"], r["predictor"], r["stride"], r["bit_width"], r["codec_combo"]): r for r in part_b}
    pc_lookup = {(r["preset"], r["predictor"], r["stride"], r["bit_width"], r["codec_combo"]): r for r in part_c}
    part_c2_map: Dict[str, List[dict]] = ckpt.get("part_c2_map", {})
    for pk in PRESETS:
        if pk in part_c2_map:
            print(f"  [SKIP] Part C2 {pk} (fra checkpoint)")
            continue
        frames, sname = corpus[pk]
        p_rows = []
        fresh_cnt = 0
        for d in (2, 4):
            for bw in SUPPORTED_BIT_WIDTHS:
                for pred in c2_preds:
                    k_hit = (pk, pred, d, bw, "huff_qt_dual")
                    if k_hit in pb_lookup:
                        row_copy = dict(pb_lookup[k_hit]); row_copy["tag"] = "pred_bitwidth_dual"
                        p_rows.append(row_copy)
                        continue
                    if k_hit in pc_lookup:
                        row_copy = dict(pc_lookup[k_hit]); row_copy["tag"] = "pred_bitwidth_dual"
                        p_rows.append(row_copy)
                        continue
                    rep = run_pred_stream(
                        frames, args.width, args.height, args.channels,
                        bit_width=bw, stride=d, predictor=pred,
                        use_huffman=True, qt_mode="dual", min_block=args.min_block,
                        tol=0, drop_gap=False, stability=args.stability,
                        escape_singletons=True, preset_key=pk, source_name=sname,
                    )
                    assert rep.crc_failures == 0 and rep.exact_lossless_all
                    p_rows.append(_report_to_row(rep, tag="pred_bitwidth_dual"))
                    fresh_cnt += 1
        part_c2_map[pk] = p_rows
        ckpt["part_c2_map"] = part_c2_map
        _save_ckpt()
        b_all = max(p_rows, key=lambda r: r["ratio_wire"])
        print(f"  [OK] Part C2 {pk:<16s} ({fresh_cnt} nye + {len(p_rows)-fresh_cnt} gjenbrukt) | Beste: d={b_all['stride']} {b_all['bit_width']}b {b_all['predictor']} = {b_all['ratio_wire']:.2f}x")
    part_c2 = [r for pk in PRESETS for r in part_c2_map[pk]]

    # --- PART D: Lossy Drop-Gap (kun ankre over live TCP, 0 gap wire bytes! — lynrask!) ---
    print("\n=== PART D: Lossy Drop-Gap (KUN strided anker-batcher over TCP, 0 bytes for gap) ===")
    part_d_map: Dict[str, List[dict]] = ckpt.get("part_d_map", {})
    for pk in PRESETS:
        if pk in part_d_map:
            print(f"  [SKIP] Part D {pk} (fra checkpoint)")
            continue
        frames, sname = corpus[pk]
        p_rows = []
        for d in DROP_STRIDES:
            for bw in SUPPORTED_BIT_WIDTHS:
                for ck in CORE_2X2_COMBOS:
                    uh, qm = CODEC_COMBOS[ck]
                    rep = run_pred_stream(
                        frames, args.width, args.height, args.channels,
                        bit_width=bw, stride=d, predictor="linear",
                        use_huffman=uh, qt_mode=qm, min_block=args.min_block,
                        tol=0, drop_gap=True, stability=args.stability,
                        escape_singletons=True, preset_key=pk, source_name=sname,
                    )
                    assert rep.crc_failures == 0 and rep.gap_wire_bytes == 0
                    p_rows.append(_report_to_row(rep, tag="drop_gap_matrix"))
        # Også mål ekte reorder-buffer og PSNR for ALLE 9 prediktorer ved W=16, d=2,4,8
        for d in (2, 4, 8):
            for pred in PREDICTOR_ORDER:
                rep = run_pred_stream(
                    frames, args.width, args.height, args.channels,
                    bit_width=16, stride=d, predictor=pred,
                    use_huffman=True, qt_mode="dual", min_block=args.min_block,
                    tol=0, drop_gap=True, stability=args.stability,
                    escape_singletons=True, preset_key=pk, source_name=sname,
                )
                assert rep.crc_failures == 0 and rep.gap_wire_bytes == 0
                p_rows.append(_report_to_row(rep, tag="drop_gap_pred9"))
        part_d_map[pk] = p_rows
        ckpt["part_d_map"] = part_d_map
        _save_ckpt()
        r_d4 = [r for r in p_rows if r["tag"] == "drop_gap_matrix" and r["stride"] == 4 and r["bit_width"] == 16 and r["codec_combo"] == "huff_qt_dual"][0]
        print(f"  [OK] Part D {pk:<16s} (155 TCP) | d=4 16b huff_qt_dual: {r_d4['ratio_wire']:.2f}x, PSNR={r_d4['recon_psnr_db']} dB, buf={r_d4['peak_reorder_frames']}f")
    part_d = [r for pk in PRESETS for r in part_d_map[pk]]

    # --- PART E: Nær-tapsfri lukket sløyfe tol = ±2 (raw_qt vs huff_qt_skip, null drift!) ---
    print("\n=== PART E: Nær-tapsfri lukket sløyfe tol = ±2 (ankre 100% tapsfrie, |e| <= 2 garantert) ===")
    if "part_e" in ckpt:
        part_e = ckpt["part_e"]
        print("  [SKIP] Part E hentet fra checkpoint.")
    else:
        part_e = []
        for pk in PRESETS:
            frames, sname = corpus[pk]
            for d in (1, 2, 4, 8):
                preds_e = ("linear",) if d == 1 else ("nearest", "linear", "pchip", "bspline_cubic")
                for pred in preds_e:
                    for ck in ("raw_qt", "huff_qt_skip"):
                        uh, qm = CODEC_COMBOS[ck]
                        rep = run_pred_stream(
                            frames, args.width, args.height, args.channels,
                            bit_width=16, stride=d, predictor=pred,
                            use_huffman=uh, qt_mode=qm, min_block=args.min_block,
                            tol=2, drop_gap=False, stability=args.stability,
                            escape_singletons=True, preset_key=pk, source_name=sname,
                        )
                        assert rep.crc_failures == 0 and rep.recon_max_abs_err <= 2
                        part_e.append(_report_to_row(rep, tag="near_lossless_tol2"))
            print(f"  [OK] Part E {pk:<16s}")
        ckpt["part_e"] = part_e
        _save_ckpt()

    # --- PART F: Delvis 90-bilders hale-sjekk (tapsfri out-of-order 8/16/32/64b) ---
    src_t = create_preset_source("natur_solnedgang", args.width, args.height, args.channels)
    src_t.reset()
    tail_frames = [src_t.next_frame()[0] for _ in range(90)]
    tail_check = []
    for bw in SUPPORTED_BIT_WIDTHS:
        rep = run_pred_stream(
            tail_frames, args.width, args.height, args.channels,
            bit_width=bw, stride=4, predictor="pchip",
            use_huffman=True, qt_mode="dual", min_block=args.min_block,
            tol=0, drop_gap=False, stability=args.stability, escape_singletons=True,
            preset_key="natur_solnedgang", source_name=SCENE_PRESETS["natur_solnedgang"],
        )
        assert rep.crc_failures == 0 and rep.exact_lossless_all and rep.display_order_crc_ok
        tail_check.append({
            "bit_width": bw,
            "frames": 90,
            "stride": 4,
            "anchors": len(rep.anchor_indices),
            "gaps": len(rep.gap_indices),
            "packets": rep.packet_count,
            "peak_reorder_frames": rep.peak_reorder_buffer_frames,
            "ratio_wire": round(rep.compression_ratio, 4),
            "crc_failures": rep.crc_failures,
            "exact_lossless": rep.exact_lossless_all,
        })

    all_tcp = part_b + part_c + part_c2 + part_d + part_e
    total_tcp_runs = len(all_tcp) + len(tail_check)
    total_crc_err = sum(r["crc_failures"] for r in all_tcp) + sum(r["crc_failures"] for r in tail_check)
    elapsed = time.perf_counter() - t_all0

    payload = {
        "meta": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "frames": args.frames,
            "width": args.width,
            "height": args.height,
            "channels": args.channels,
            "bytes_per_frame": args.width * args.height * args.channels,
            "min_block": args.min_block,
            "stability": args.stability,
            "predictors": list(PREDICTOR_ORDER),
            "total_curve_evals": len(part_a),
            "total_tcp_runs": total_tcp_runs,
            "counts": {
                "part_a_curves": len(part_a),
                "part_b_factorial": len(part_b),
                "part_c_batch_stride": len(part_c),
                "part_c2_pred_bitwidth": len(part_c2),
                "part_d_drop_gap": len(part_d),
                "part_e_tol2": len(part_e),
                "part_f_tail90": len(tail_check),
            },
            "total_crc_failures": total_crc_err,
            "total_elapsed_s": round(elapsed, 2),
        },
        "d1_seq_delta_h0": d1_h0,
        "dmax_summary": dmax_summary,
        "part_a_curves": part_a,
        "part_b_factorial": part_b,
        "part_c_batch_stride": part_c,
        "part_c2_pred_bitwidth": part_c2,
        "part_d_drop_gap": part_d,
        "part_e_tol2": part_e,
        "tail_check_90": tail_check,
    }

    jpath = os.path.join(RES_DIR, "experiment_results.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    _write_csv(os.path.join(RES_DIR, "summary_factorial.csv"), part_b)
    _write_csv(os.path.join(RES_DIR, "summary_batch_stride.csv"), part_c)
    _write_csv(os.path.join(RES_DIR, "summary_drop_gap.csv"), part_d)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(
        f"\nFERDIG på {elapsed:.1f} s! "
        f"{total_tcp_runs} live TCP-kjøringer + {len(part_a)} prediksjonskurver. "
        f"Totalt {total_crc_err} CRC32-feil."
    )
    print("Lagret:", jpath)


if __name__ == "__main__":
    main()
