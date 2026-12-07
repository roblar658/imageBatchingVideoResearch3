#!/usr/bin/env python3
"""
Temporal Prediksjon + Out-of-Order Batch-DCH + Quadtree Video Studio
(8-, 16-, 32- og 64-bits strided bilde-batches med 9 prediktorer og 2x2 kodek-matrise).

Eksempler:
  python main.py
  python main.py --preset natur_solnedgang --bits 16 --stride 2 --predictor linear --huffman --qt-mode dual
  python main.py --preset rolig --bits 32 --stride 4 --predictor catmull_rom --drop-gap
  python main.py --preset natur_fossefall --bits 16 --stride 4 --predictor bspline_cubic --no-huffman --qt-mode skip
  python main.py --no-gui --preset natur_nordlys --bits 16 --stride 2 --predictor pchip --matrix
  python main.py --no-gui --preset dynamisk --bits 32 --predictor cubic_natural --sweep-stride
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.batch_huffman import SUPPORTED_BIT_WIDTHS
from codec.predictors import PREDICTOR_ORDER, is_stride_within_clip, theoretical_batch_span_frames
from codec.quadtree import DEFAULT_CALM_THRESH, QT_MODE_FROM_NAME, SUPPORTED_MIN_BLOCKS
from network.stream_nodes import CODEC_COMBOS, CODEC_COMBO_LABELS, run_pred_stream
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kjør Temporal Prediksjon + Out-of-Order Batching (8/16/32/64 bit) med/uten Huffman og Quadtree."
    )
    p.add_argument("--preset", choices=list(SCENE_PRESETS.keys()), default=DEFAULT_PRESET)
    p.add_argument("--video", type=str, default=None, help="Egen videofil (.dhclip/.mp4/.gif) eller bildemappe.")
    p.add_argument("--bits", type=int, choices=list(SUPPORTED_BIT_WIDTHS), default=16)
    p.add_argument("--stride", type=int, default=2, help="Avstand d mellom ankerbilder (1=ingen gap, 2=1 gap, 4=3 gap...).")
    p.add_argument("--predictor", choices=list(PREDICTOR_ORDER), default="linear")
    p.add_argument("--huffman", action="store_true", help="Aktiver adaptiv kanonisk Huffman-koding.")
    p.add_argument("--no-huffman", action="store_true", help="Deaktiver Huffman (rå ukomprimerte bytes).")
    p.add_argument("--qt-mode", choices=list(QT_MODE_FROM_NAME.keys()), default="dual")
    p.add_argument("--min-block", type=int, choices=list(SUPPORTED_MIN_BLOCKS), default=4)
    p.add_argument("--calm-thresh", type=int, default=DEFAULT_CALM_THRESH)
    p.add_argument("--tol", type=int, default=0, help="0 = 100 % tapsfri; >0 = lukket-sløyfe terskel på gap-blader.")
    p.add_argument("--drop-gap", action="store_true", help="Send KUN ankerbilder (0 bytes for gap -> ren prediksjon!).")
    p.add_argument("--escape", action="store_true", help="Hybrid singleton-escape (standard på).")
    p.add_argument("--no-escape", action="store_true", help="Deaktiver singleton-escape.")
    p.add_argument("--stability", type=float, default=0.35)
    p.add_argument("--frames", type=int, default=88)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--height", type=int, default=96)
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--gray", action="store_true")
    p.add_argument("--no-gui", action="store_true")
    p.add_argument("--matrix", action="store_true", help="Med --no-gui: kjør hele 2×2-matrisen (med/uten Huff × QT).")
    p.add_argument("--compare-predictors", action="store_true", help="Med --no-gui: sammenlign alle 9 prediktorer.")
    p.add_argument("--sweep-stride", action="store_true", help="Med --no-gui: test avstand d = 1,2,3,4,6,8,12,16,24.")
    return p


def _fmt_psnr(v: float) -> str:
    return "   INF" if not math.isfinite(v) else f"{v:6.2f}"


def _run_cli(args: argparse.Namespace, channels: int, use_huff: bool, escape: bool) -> None:
    src: VideoSource
    if args.video:
        src = FileVideoSource(args.video, args.width, args.height, channels)
        sname = f"Fil: {os.path.basename(args.video)}"
        pkey = "custom_file"
    else:
        pkey = args.preset
        src = create_preset_source(pkey, args.width, args.height, channels)
        sname = SCENE_PRESETS[pkey]
    nframes = args.frames if args.frames > 0 else src.suggested_frame_count(88)
    src.reset()
    frames: List[bytes] = [src.next_frame()[0] for _ in range(nframes)]

    if args.matrix:
        print(f"=== 2x2 KODEK-MATRISE ({sname}, {nframes}f, {args.bits}b, d={args.stride}, pred={args.predictor}, drop={args.drop_gap}, tol={args.tol}) ===")
        print(f"{'Kodek':<20} | {'Rate':>7} | {'b/B':>5} | {'Wire KiB':>8} | {'Skip%':>5} | {'PredPSNR':>8} | {'SluttPSNR':>9} | {'Buf':>3} | {'FPS':>5} | CRC")
        print("-" * 106)
        for ck in ("raw_flat", "raw_qt", "huff_flat", "huff_qt_skip", "huff_qt_dual", "huff_qt_hybrid"):
            uh, qm = CODEC_COMBOS[ck]
            r = run_pred_stream(
                frames, src.width, src.height, src.channels,
                bit_width=args.bits, stride=args.stride, predictor=args.predictor,
                use_huffman=uh, qt_mode=qm, min_block=args.min_block,
                calm_thresh=args.calm_thresh, tol=args.tol, drop_gap=args.drop_gap,
                stability=args.stability, escape_singletons=escape,
                preset_key=pkey, source_name=sname,
            )
            print(
                f"{CODEC_COMBO_LABELS[ck]:<20} | {r.compression_ratio:6.2f}x | {r.wire_bpb:5.2f} | "
                f"{r.total_wire_bytes/1024:8.1f} | {r.avg_skip_pct:5.1f} | {_fmt_psnr(r.gap_pred_psnr_db):>8} | "
                f"{_fmt_psnr(r.recon_psnr_db):>9} | {r.peak_reorder_buffer_frames:3d} | {r.effective_fps:5.1f} | "
                f"{'OK' if (r.crc_failures == 0 and r.display_order_crc_ok) else 'FEIL'}"
            )
        return

    if args.compare_predictors:
        print(f"=== ALLE 9 PREDIKTORER ({sname}, {nframes}f, {args.bits}b, d={args.stride}, huff={use_huff}, qt={args.qt_mode}, drop={args.drop_gap}) ===")
        print(f"{'Prediktor':<14} | {'Rate':>7} | {'b/B':>5} | {'PredPSNR':>8} | {'MAE':>5} | {'Zero%':>5} | {'H0':>4} | {'Skip%':>5} | {'Buf':>3} | CRC")
        print("-" * 92)
        for pk_name in PREDICTOR_ORDER:
            r = run_pred_stream(
                frames, src.width, src.height, src.channels,
                bit_width=args.bits, stride=args.stride, predictor=pk_name,
                use_huffman=use_huff, qt_mode=args.qt_mode, min_block=args.min_block,
                calm_thresh=args.calm_thresh, tol=args.tol, drop_gap=args.drop_gap,
                stability=args.stability, escape_singletons=escape,
                preset_key=pkey, source_name=sname,
            )
            print(
                f"{pk_name:<14} | {r.compression_ratio:6.2f}x | {r.wire_bpb:5.2f} | "
                f"{_fmt_psnr(r.gap_pred_psnr_db):>8} | {r.gap_pred_mae:5.2f} | {r.gap_pred_zero_pct:5.1f} | "
                f"{r.gap_pred_h0_bpb:4.2f} | {r.avg_skip_pct:5.1f} | {r.peak_reorder_buffer_frames:3d} | "
                f"{'OK' if r.crc_failures == 0 else 'FEIL'}"
            )
        return

    if args.sweep_stride:
        print(f"=== AVSTAND-SVEIP d_max ({sname}, {nframes}f, {args.bits}b, pred={args.predictor}, huff={use_huff}, qt={args.qt_mode}, drop={args.drop_gap}) ===")
        print(f"{'d':>3} | {'Gap':>3} | {'Ankre':>5} | {'Span':>4} | {'Pass?':>5} | {'Rate':>7} | {'b/B':>5} | {'PredPSNR':>8} | {'SluttPSNR':>9} | {'Buf':>3} | {'Lat@15':>6}")
        print("-" * 96)
        for d in (1, 2, 3, 4, 6, 8, 12, 16, 24):
            r = run_pred_stream(
                frames, src.width, src.height, src.channels,
                bit_width=args.bits, stride=d, predictor=args.predictor,
                use_huffman=use_huff, qt_mode=args.qt_mode, min_block=args.min_block,
                calm_thresh=args.calm_thresh, tol=args.tol, drop_gap=args.drop_gap,
                stability=args.stability, escape_singletons=escape,
                preset_key=pkey, source_name=sname,
            )
            span = theoretical_batch_span_frames(args.bits, d)
            ok_clip = "JA" if is_stride_within_clip(nframes, args.bits, d) else "NEI!"
            print(
                f"{d:3d} | {d-1:3d} | {len(r.anchor_indices):5d} | {span:4d} | {ok_clip:>5} | "
                f"{r.compression_ratio:6.2f}x | {r.wire_bpb:5.2f} | {_fmt_psnr(r.gap_pred_psnr_db):>8} | "
                f"{_fmt_psnr(r.recon_psnr_db):>9} | {r.peak_reorder_buffer_frames:3d} | {r.peak_reorder_buffer_frames/15.0:5.2f}s"
            )
        return

    r = run_pred_stream(
        frames, src.width, src.height, src.channels,
        bit_width=args.bits, stride=args.stride, predictor=args.predictor,
        use_huffman=use_huff, qt_mode=args.qt_mode, min_block=args.min_block,
        calm_thresh=args.calm_thresh, tol=args.tol, drop_gap=args.drop_gap,
        stability=args.stability, escape_singletons=escape,
        preset_key=pkey, source_name=sname,
    )
    print(f"=== {r.codec_combo.upper()} | {r.bit_width}b (k={r.frames_per_batch}) | d={r.stride} (gap={r.gap}) | {r.predictor} | {sname} ===")
    print(f"Wire : {r.total_wire_bytes/1024:.1f} KiB / {r.total_raw_bytes/1024:.1f} KiB ({r.compression_ratio:.2f}x, {r.wire_bpb:.3f} b/B)")
    print(f"Anker: {len(r.anchor_indices)} stk ({r.anchor_wire_bytes/1024:.1f} KiB)  |  Gap: {len(r.gap_indices)} stk ({r.gap_wire_bytes/1024:.1f} KiB)")
    print(f"Pred : PSNR={_fmt_psnr(r.gap_pred_psnr_db).strip()} dB  MAE={r.gap_pred_mae:.3f}  Zero={r.gap_pred_zero_pct:.1f}%  H0={r.gap_pred_h0_bpb:.3f} b/B")
    print(f"Buf  : Topp reorder-buffer = {r.peak_reorder_buffer_frames} bilder ({r.peak_reorder_buffer_kib:.0f} KiB)  |  Batch-spenn = {r.batch_span_frames}f")
    print(f"Slutt: {'100% TAPSFRI' if r.exact_lossless_all else f'PSNR={r.recon_psnr_db:.2f} dB, MAE={r.recon_mae:.3f}, max={r.recon_max_abs_err}'}  CRC-feil={r.crc_failures}  FPS={r.effective_fps:.1f}")


def main() -> None:
    args = build_parser().parse_args()
    channels = 1 if args.gray else 3
    use_huff = False if args.no_huffman else True
    escape = False if args.no_escape else True

    if args.no_gui:
        _run_cli(args, channels, use_huff=use_huff, escape=escape)
        return

    from gui.app import run_app

    run_app(
        preset=args.preset,
        video_path=args.video,
        bit_width=args.bits,
        stride=args.stride,
        predictor=args.predictor,
        use_huffman=use_huff,
        qt_mode=args.qt_mode,
        min_block=args.min_block,
        calm_thresh=args.calm_thresh,
        tol=args.tol,
        drop_gap=bool(args.drop_gap),
        escape_singletons=escape,
        stability=args.stability,
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        channels=channels,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()
