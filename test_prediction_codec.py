#!/usr/bin/env python3
"""
Ende-til-ende verifikasjon for Temporal Prediksjon + Out-of-Order Batch-DCH + Quadtree:
  1. Kryssverifisering av rene NumPy-splines (cubic_natural, pchip, akima) mot scipy.interpolate
  2. Prefix-/stensil-invarians for out-of-order minimums-latens planlegging
  3. Alle 9 prediktorer × 4 kjerne-kodeker (2×2-matrise) + dual/hybrid = 100 % tapsfri TCP (0 CRC-feil)
  4. 8-, 16-, 32- og 64-bit med delvise slutt-batches (N=25) og ekstrem avstand d > N/(k-1)
  5. Nær-tapsfri lukket-sløyfe feilgrense |orig - recon| <= tol (garantert null drift!)
  6. Ren prediksjon (drop_gap=True -> 0 gap wire bytes!) + reell naturvideo + PPM varmekart
"""

from __future__ import annotations

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.predictors import (
    PREDICTOR_ORDER,
    build_anchor_schedule,
    predict_gap_frames,
    render_error_heatmap_ppm,
    required_anchor_index_for_gap,
)
from codec.protocol import HEADER_SIZE, PASS_ANCHOR, PredBatchPacket, pack_pred_packet, unpack_pred_packet
from network.stream_nodes import CODEC_COMBOS, run_pred_stream
from video.generator import create_preset_source


def test_scipy_spline_equivalence() -> None:
    from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

    rng = np.random.default_rng(42)
    # Test både uniformt og ikke-uniformt sluttintervall (N=26, d=4 -> [0,4,8,12,16,20,24,25])
    anchors, gaps = build_anchor_schedule(26, stride=4, pin_last=True)
    assert anchors == [0, 4, 8, 12, 16, 20, 24, 25], anchors
    h, w, c = 8, 10, 3
    anc_arr = rng.integers(0, 256, size=(len(anchors), h, w, c), dtype=np.uint8)
    anc_bytes = [anc_arr[i].tobytes() for i in range(len(anchors))]
    t_a = np.asarray(anchors, dtype=np.float64)
    y_a = anc_arr.reshape(len(anchors), -1).astype(np.float64)
    t_q = np.asarray(gaps, dtype=np.float64)

    def _q_u8(x: np.ndarray) -> np.ndarray:
        return np.clip(np.floor(x + 0.5), 0.0, 255.0).astype(np.uint8)

    ref_nat = _q_u8(CubicSpline(t_a, y_a, axis=0, bc_type="natural")(t_q))
    ref_pch = _q_u8(PchipInterpolator(t_a, y_a, axis=0)(t_q))
    ref_aki = _q_u8(Akima1DInterpolator(t_a, y_a, axis=0, method="akima")(t_q))

    for name, ref in (("cubic_natural", ref_nat), ("pchip", ref_pch), ("akima", ref_aki)):
        got = predict_gap_frames(anchors, anc_bytes, gaps, name, (h, w, c))
        max_diff = 0
        for qi, gt in enumerate(gaps):
            d = int(np.max(np.abs(got[gt].ravel().astype(np.int16) - ref[qi].astype(np.int16))))
            if d > max_diff:
                max_diff = d
        assert max_diff == 0, f"{name} avvek fra SciPy med max_diff={max_diff}!"
    print("[OK] test_scipy_spline_equivalence (cubic_natural, pchip, akima == scipy max_diff=0!)")


def test_prefix_stencil_invariance() -> None:
    """Sjekker at lokal prediksjon på anker-prefiks A[0..req] == prediksjon på hele A[0..M-1]."""
    rng = np.random.default_rng(7)
    anchors, gaps = build_anchor_schedule(33, stride=4, pin_last=True)
    h, w, c = 6, 8, 3
    anc_bytes = [rng.integers(0, 256, size=(h, w, c), dtype=np.uint8).tobytes() for _ in anchors]

    for pred in PREDICTOR_ORDER:
        if pred == "cubic_natural":
            continue  # Global spline trenger alle ankre (required_anchor_index == M-1)
        full = predict_gap_frames(anchors, anc_bytes, gaps, pred, (h, w, c))
        for gt in gaps:
            req = required_anchor_index_for_gap(gt, anchors, pred)
            pref = predict_gap_frames(anchors[: req + 1], anc_bytes[: req + 1], [gt], pred, (h, w, c))
            assert np.array_equal(full[gt], pref[gt]), f"Stensil-avvik for {pred} ved t={gt}, req={req}"
    print("[OK] test_prefix_stencil_invariance (alle 8 lokale prediktorer 100% eksakte på prefiks)")


def test_protocol_roundtrip() -> None:
    assert HEADER_SIZE == 56
    pkt = PredBatchPacket(
        packet_id=3, width=128, height=96, channels=3, bit_width=32,
        actual_frames=4, pass_type=PASS_ANCHOR, predictor_id=5, stride=4,
        qt_mode=2, min_block=4, tol=0, act_update_mode=1, calm_update_mode=0,
        tree_ser_mode=2, use_huffman=True, escape_singletons=True,
        total_clip_frames=88, recon_crc32=0xDEADBEEF,
        frame_ids=(0, 4, 8, 12), tree_payload=b"\x01\x02",
        calm_tbl_payload=b"\x03", calm_bit_count=8, calm_data=b"\x04",
        act_tbl_payload=b"\x05\x06", act_bit_count=16, act_data=b"\x07\x08",
    )
    raw = pack_pred_packet(pkt)
    assert len(raw) == 56 + 8 + 2 + 1 + 1 + 2 + 2
    back = unpack_pred_packet(raw)
    assert back == pkt
    print("[OK] test_protocol_roundtrip (56-byte DHVP header + frame_ids eksakt)")


def test_all_predictors_and_2x2_lossless_tcp() -> None:
    src = create_preset_source("dynamisk", 64, 48, 3)
    src.reset()
    frames = [src.next_frame()[0] for _ in range(25)]  # Odde lengde -> delvis slutt-batch!

    # Test alle 9 prediktorer gjennom huff_qt_dual på 16b, stride=3
    for pred in PREDICTOR_ORDER:
        rep = run_pred_stream(
            frames, 64, 48, 3, bit_width=16, stride=3, predictor=pred,
            use_huffman=True, qt_mode="dual", min_block=4, tol=0, drop_gap=False,
        )
        assert rep.crc_failures == 0 and rep.display_order_crc_ok and rep.exact_lossless_all, pred
        assert math.isinf(rep.recon_psnr_db)

    # Test alle 6 kodek-kombinasjoner (2×2-matrise + dual + hybrid) × 4 bitbredder (8/16/32/64)
    for ck, (uh, qm) in CODEC_COMBOS.items():
        for bw in (8, 16, 32, 64):
            rep = run_pred_stream(
                frames, 64, 48, 3, bit_width=bw, stride=4, predictor="catmull_rom",
                use_huffman=uh, qt_mode=qm, min_block=4, tol=0, drop_gap=False,
            )
            assert rep.crc_failures == 0 and rep.display_order_crc_ok and rep.exact_lossless_all, (ck, bw)
            if not uh:
                assert rep.total_table_bytes == 0
    print("[OK] test_all_predictors_and_2x2_lossless_tcp (9 prediktorer + 24 kodek×bit-komboer = 100% tapsfri)")


def test_extreme_stride_and_d1_baseline() -> None:
    src = create_preset_source("rolig", 64, 48, 3)
    src.reset()
    frames = [src.next_frame()[0] for _ in range(20)]
    # d=1 (in-order, ingen gap) og d=16/24 (større enn klipp-spenn for 64-bit!)
    for d in (1, 16, 24):
        for bw in (8, 32, 64):
            rep = run_pred_stream(
                frames, 64, 48, 3, bit_width=bw, stride=d, predictor="pchip",
                use_huffman=True, qt_mode="skip", tol=0,
            )
            assert rep.exact_lossless_all and rep.crc_failures == 0
            if d == 1:
                assert len(rep.gap_indices) == 0
            if bw == 64 and d == 16:
                assert not rep.stride_fits_clip
    print("[OK] test_extreme_stride_and_d1_baseline (d=1, 16, 24 & span>N flagg OK)")


def test_near_lossless_and_drop_gap_and_nature() -> None:
    src = create_preset_source("natur_solnedgang", 128, 96, 3)
    src.reset()
    frames = [src.next_frame()[0] for _ in range(20)]

    # 1. Nær-tapsfri lukket sløyfe tol=2 og tol=4 (med og uten Huffman!)
    for uh in (False, True):
        for tol in (2, 4):
            rep = run_pred_stream(
                frames, 128, 96, 3, bit_width=16, stride=4, predictor="linear",
                use_huffman=uh, qt_mode="skip", tol=tol, drop_gap=False, keep_visuals=True,
            )
            assert rep.crc_failures == 0
            assert rep.recon_max_abs_err <= tol, f"Feilgrense brutt: {rep.recon_max_abs_err} > {tol}"
            # Alle ankre skal være 100 % tapsfrie når stride > 1!
            assert rep.recon_frames is not None
            for ai in rep.anchor_indices:
                assert rep.recon_frames[ai] == frames[ai], f"Anker {ai} ikke tapsfritt!"

    # 2. Lossy drop-gap (0 bytes for gap-bilder!)
    rep_drop = run_pred_stream(
        frames, 128, 96, 3, bit_width=32, stride=4, predictor="bspline_cubic",
        use_huffman=True, qt_mode="dual", drop_gap=True, keep_visuals=True,
    )
    assert rep_drop.crc_failures == 0
    assert rep_drop.gap_wire_bytes == 0
    assert rep_drop.compression_ratio > 3.5, f"Fikk {rep_drop.compression_ratio:.2f}x"
    assert rep_drop.recon_psnr_db > 25.0
    assert rep_drop.pred_frames is not None
    ppm = render_error_heatmap_ppm(frames[2], rep_drop.pred_frames[2], 128, 96, 3, zoom=2)
    assert ppm.startswith(b"P6\n256 192\n255\n")
    print(f"[OK] test_near_lossless_and_drop_gap_and_nature (tol<=garantert, drop_gap={rep_drop.compression_ratio:.2f}x, PSNR={rep_drop.recon_psnr_db:.2f} dB, PPM OK)")


def main() -> None:
    test_protocol_roundtrip()
    test_scipy_spline_equivalence()
    test_prefix_stencil_invariance()
    test_all_predictors_and_2x2_lossless_tcp()
    test_extreme_stride_and_d1_baseline()
    test_near_lossless_and_drop_gap_and_nature()
    print("\nALLE PREDIKSJONS- OG OUT-OF-ORDER BATCH-TESTER BESTÅTT!")


if __name__ == "__main__":
    main()
