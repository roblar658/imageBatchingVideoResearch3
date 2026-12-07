"""
Live lokal loopback TCP (127.0.0.1, TCP_NODELAY) server <-> klient for
out-of-order strided anker-batching (8/16/32/64 bit) og temporal gap-prediksjon.

Støtter hele 2×2-matrisen (med/uten Huffman × med/uten Quadtree + dual/hybrid):
  - raw_flat       : Huffman=AV, Quadtree=AV  (rå bytes — ren baseline)
  - raw_qt         : Huffman=AV, Quadtree=PÅ  (SKIP/ACTIVE-tre + rå aktive bytes)
  - huff_flat      : Huffman=PÅ, Quadtree=AV  (W-bit kanonisk Huffman uten QT)
  - huff_qt_skip   : Huffman=PÅ, Quadtree=PÅ  (2-klasses SKIP/ACTIVE + W-bit Huffman)
  - huff_qt_dual   : Huffman=PÅ, Quadtree=PÅ  (3-klasses SKIP/CALM/ACTIVE + 2×W-bit Huffman)
  - huff_qt_hybrid : Huffman=PÅ, Quadtree=PÅ  (3-klasses CALM=W-bit, ACTIVE=8-bit Huffman)

Sender ankerbilder med mellomrom `stride = d` (gap = d - 1) pakket i W-bit
byte-lanes [F_0, F_d, F_{2d}, ...] FØRST (out of display order!), og sender
mellombilde-residualer (eller dropper dem ved `drop_gap=True`) så snart
nødvendige ankerbilder i prediktorens stensil er dekodet på klienten.
Klienten vedlikeholder en ekte visnings-reorder-buffer og måler nøyaktig
topp bufferstørrelse (bilder og KiB) samt forsinkelse i antall bilder!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from codec.batch_huffman import (
    BatchDeltaHuffmanDecoder,
    BatchDeltaHuffmanEncoder,
    MODE_KEEP_PREV,
    SUPPORTED_BIT_WIDTHS,
)
from codec.predictors import (
    PRED_FROM_NAME,
    PRED_TO_NAME,
    build_anchor_schedule,
    compute_residual_stats,
    is_stride_within_clip,
    predict_gap_frames,
    required_anchor_index_for_gap,
    theoretical_batch_span_frames,
)
from codec.protocol import (
    PASS_ANCHOR,
    PASS_GAP_DROP,
    PASS_GAP_RESIDUAL,
    PredBatchPacket,
    compute_crc32,
    pack_pred_packet,
    recv_framed_message,
    send_framed_message,
    unpack_pred_packet,
)
from codec.quadtree import (
    DEFAULT_CALM_THRESH,
    DEFAULT_ROOT_SIZE,
    LEAF_ACTIVE,
    LEAF_CALM,
    LEAF_SKIP,
    QT_MODE_DUAL,
    QT_MODE_FLAT,
    QT_MODE_FROM_NAME,
    QT_MODE_HYBRID,
    QT_MODE_SKIP,
    QuadLeaf,
    QuadtreeGrid,
    QuadtreeStats,
    TREE_SER_KEEP,
    build_quadtree,
    compare_quadtree_grids,
    compute_psnr_mae,
    decode_quadtree,
    deserialize_tree_with_delta,
    leaves_to_grid,
    signed_residual_magnitude,
)

# 2×2 faktoriell matrise + dual & hybrid kombinasjoner
CODEC_COMBOS: Dict[str, Tuple[bool, str]] = {
    "raw_flat": (False, "flat"),
    "raw_qt": (False, "skip"),
    "huff_flat": (True, "flat"),
    "huff_qt_skip": (True, "skip"),
    "huff_qt_dual": (True, "dual"),
    "huff_qt_hybrid": (True, "hybrid"),
}

CODEC_COMBO_LABELS: Dict[str, str] = {
    "raw_flat": "Ingen (rå flat)",
    "raw_qt": "Kun Quadtree (rå)",
    "huff_flat": "Kun Huffman (flat)",
    "huff_qt_skip": "Huffman + QT-Skip",
    "huff_qt_dual": "Huffman + QT-Dual",
    "huff_qt_hybrid": "Huffman + QT-Hybrid",
}


def _pack_words_from_lanes(
    lanes_4d: np.ndarray,
    leaves: List[QuadLeaf],
    target_cls: int,
    bit_width: int,
    flat_8bit: bool,
) -> List[int]:
    """Samler subpiksler i blader av klasse `target_cls` til little-endian W-bit ord."""
    m = lanes_4d.shape[0]
    if flat_8bit or bit_width == 8:
        chunks = [
            lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :].ravel()
            for lf in leaves if lf.cls == target_cls
        ]
        if not chunks:
            return []
        return np.concatenate(chunks).tolist()

    if bit_width == 16:
        dt = np.uint16
    elif bit_width == 32:
        dt = np.uint32
    else:
        dt = np.uint64

    chunks_w = []
    for lf in leaves:
        if lf.cls != target_cls:
            continue
        sub = lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :]
        acc = sub[0].astype(dt)
        for j in range(1, m):
            acc |= sub[j].astype(dt) << dt(8 * j)
        chunks_w.append(acc.ravel())
    if not chunks_w:
        return []
    return np.concatenate(chunks_w).tolist()


def _scatter_words_to_lanes(
    lanes_4d: np.ndarray,
    leaves: List[QuadLeaf],
    target_cls: int,
    words: Sequence[int],
    bit_width: int,
    flat_8bit: bool,
) -> None:
    """Skriver dekodede ord tilbake inn i `lanes_4d[0..m-1, y, x, c]`."""
    m, _, _, ch = lanes_4d.shape
    if not words:
        return
    if flat_8bit or bit_width == 8:
        arr = np.asarray(words, dtype=np.uint8)
        pos = 0
        for lf in leaves:
            if lf.cls != target_cls:
                continue
            cnt = m * lf.h * lf.w * ch
            lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :] = (
                arr[pos : pos + cnt].reshape(m, lf.h, lf.w, ch)
            )
            pos += cnt
        return

    dt = np.uint16 if bit_width == 16 else (np.uint32 if bit_width == 32 else np.uint64)
    mask = dt(0xFF)
    arr = np.asarray(words, dtype=dt)
    pos = 0
    for lf in leaves:
        if lf.cls != target_cls:
            continue
        cnt = lf.h * lf.w * ch
        patch = arr[pos : pos + cnt].reshape(lf.h, lf.w, ch)
        pos += cnt
        for j in range(m):
            lanes_4d[j, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :] = (
                (patch >> dt(8 * j)) & mask
            ).astype(np.uint8)


def _pack_raw_class_bytes(
    lanes_4d: np.ndarray, leaves: List[QuadLeaf], target_cls: int
) -> bytes:
    """Pakker rå ukomprimerte 8-bits residual-bytes (når use_huffman=False)."""
    parts = [
        lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :].tobytes()
        for lf in leaves if lf.cls == target_cls
    ]
    return b"".join(parts)


def _scatter_raw_class_bytes(
    lanes_4d: np.ndarray, leaves: List[QuadLeaf], target_cls: int, raw: bytes
) -> None:
    m, _, _, ch = lanes_4d.shape
    if not raw:
        return
    arr = np.frombuffer(raw, dtype=np.uint8)
    pos = 0
    for lf in leaves:
        if lf.cls != target_cls:
            continue
        cnt = m * lf.h * lf.w * ch
        lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :] = (
            arr[pos : pos + cnt].reshape(m, lf.h, lf.w, ch)
        )
        pos += cnt


def plan_out_of_order_schedule(
    num_frames: int,
    bit_width: int,
    stride: int,
    predictor: str,
    drop_gap: bool = False,
    pin_last: bool = True,
) -> Tuple[List[int], List[int], List[Tuple[int, Tuple[int, ...]]]]:
    """
    Planlegger ekte minimums-latens out-of-order TCP-senderekkefølge!
    Returnerer (anchors, gaps, schedule) der hvert element i `schedule` er
    `(pass_type, frame_ids_tuple)`.

    - Ankerbilder [0, d, 2d, ..., N-1] pakkes i batcher på k = bit_width // 8.
    - Etter hver anker-batch slippes alle mellombilder som nå har fått hele
      sin nødvendige høyre-stensil av ankerbilder dekodet på mottakeren!
    - Ved `drop_gap=True` sendes 0 residual-bytes for mellombilder (kun anker-
      batcher over TCP; klienten syntetiserer mellombildene lokalt).
    """
    k = bit_width // 8
    anchors, gaps = build_anchor_schedule(num_frames, stride, pin_last=pin_last)
    if not gaps:
        sched = [
            (PASS_ANCHOR, tuple(anchors[i : i + k]))
            for i in range(0, len(anchors), k)
        ]
        return anchors, gaps, sched

    # Forhåndsberegn siste anker-indeks (0..M-1) hvert mellombilde trenger
    gap_req = {gt: required_anchor_index_for_gap(gt, anchors, predictor) for gt in gaps}
    pending_gaps = list(gaps)
    ready_gaps: List[int] = []
    schedule: List[Tuple[int, Tuple[int, ...]]] = []

    num_a = len(anchors)
    for ai in range(0, num_a, k):
        ab = tuple(anchors[ai : ai + k])
        schedule.append((PASS_ANCHOR, ab))
        max_a_idx = min(num_a - 1, ai + len(ab) - 1)
        is_last_anchor_batch = (max_a_idx == num_a - 1)

        if not drop_gap:
            still_pending: List[int] = []
            for gt in pending_gaps:
                if gap_req[gt] <= max_a_idx:
                    ready_gaps.append(gt)
                else:
                    still_pending.append(gt)
            pending_gaps = still_pending

            while len(ready_gaps) >= k:
                gb = tuple(ready_gaps[:k])
                del ready_gaps[:k]
                schedule.append((PASS_GAP_RESIDUAL, gb))
            if is_last_anchor_batch and ready_gaps:
                schedule.append((PASS_GAP_RESIDUAL, tuple(ready_gaps)))
                ready_gaps.clear()

    return anchors, gaps, schedule


@dataclass
class PacketTelemetry:
    packet_id: int
    pass_type: int
    frame_ids: Tuple[int, ...]
    actual_frames: int
    raw_bytes: int
    header_bytes: int
    tree_bytes: int
    table_bytes: int
    data_bytes: int
    wire_bytes: int
    tree_ser_mode: int
    act_update_mode: int
    unique_symbols: int
    singleton_count: int
    entropy_bpb: float
    code_len_bpb: float
    qt_stats: QuadtreeStats
    reorder_buf_after: int
    released_count: int
    enc_ms: float
    dec_ms: float
    pred_ms: float
    crc_ok: bool
    exact_lossless: bool
    psnr_db: float
    mae: float

    @property
    def is_anchor(self) -> bool:
        return self.pass_type == PASS_ANCHOR

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.wire_bytes)


@dataclass
class FrameRecord:
    display_idx: int
    is_anchor: bool
    tx_packet_id: int       # -1 hvis syntetisert lokalt uten gap-pakke
    pred_psnr_db: float     # Kvalitet på ren prediksjon (før residual); inf for anker
    pred_mae: float
    pred_zero_pct: float
    pred_h0_bpb: float
    recon_psnr_db: float    # Sluttkvalitet etter dekoding (inf når tapsfri!)
    recon_mae: float
    approx_wire_bytes: float
    skip_pct: float
    calm_pct: float
    active_pct: float
    leaf_count: int


@dataclass
class PredBatchReport:
    preset_key: str
    source_name: str
    codec_combo: str
    use_huffman: bool
    qt_mode_name: str
    predictor: str
    stride: int
    gap: int
    bit_width: int
    frames_per_batch: int
    min_block: int
    calm_thresh: int
    tol: int
    drop_gap: bool
    escape_singletons: bool
    stability: float
    width: int
    height: int
    channels: int
    total_frames: int
    anchor_indices: List[int]
    gap_indices: List[int]
    batch_span_frames: int
    stride_fits_clip: bool
    packets: List[PacketTelemetry]
    frame_records: List[FrameRecord]
    peak_reorder_buffer_frames: int
    peak_reorder_buffer_kib: float
    max_reorder_tx_delay_frames: int
    wall_time_ms: float
    total_pred_ms: float
    total_encode_ms: float
    total_decode_ms: float
    total_raw_bytes: int
    anchor_wire_bytes: int
    gap_wire_bytes: int
    total_header_bytes: int
    total_tree_bytes: int
    total_table_bytes: int
    total_data_bytes: int
    total_wire_bytes: int
    crc_failures: int
    display_order_crc_ok: bool
    exact_lossless_all: bool
    # Ren prediksjonskvalitet (over gap-bilder)
    gap_pred_psnr_db: float
    gap_pred_mae: float
    gap_pred_rmse: float
    gap_pred_max_err: int
    gap_pred_zero_pct: float
    gap_pred_within2_pct: float
    gap_pred_h0_bpb: float
    # Endelig rekonstruksjonskvalitet (over ALLE N bilder i visningsrekkefølge)
    recon_psnr_db: float
    recon_min_frame_psnr_db: float
    recon_mae: float
    recon_rmse: float
    recon_max_abs_err: int
    # Valgfrie visuelle buffere (kun når keep_visuals=True for GUI / figurer)
    orig_frames: Optional[List[bytes]] = None
    pred_frames: Optional[List[bytes]] = None
    recon_frames: Optional[List[bytes]] = None
    frame_grids: Optional[List[Optional[QuadtreeGrid]]] = None
    prev_frame_grids: Optional[List[Optional[QuadtreeGrid]]] = None

    @property
    def packet_count(self) -> int:
        return len(self.packets)

    @property
    def compression_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_wire_bytes)

    @property
    def wire_bpb(self) -> float:
        return (self.total_wire_bytes * 8.0) / max(1, self.total_raw_bytes)

    @property
    def effective_fps(self) -> float:
        return (self.total_frames / (self.wall_time_ms / 1000.0)) if self.wall_time_ms > 0 else 0.0

    @property
    def avg_skip_pct(self) -> float:
        if not self.frame_records:
            return 0.0
        return sum(fr.skip_pct for fr in self.frame_records) / len(self.frame_records)

    @property
    def avg_gap_skip_pct(self) -> float:
        gs = [fr.skip_pct for fr in self.frame_records if not fr.is_anchor]
        return (sum(gs) / len(gs)) if gs else 0.0

    @property
    def avg_calm_pct(self) -> float:
        if not self.frame_records:
            return 0.0
        return sum(fr.calm_pct for fr in self.frame_records) / len(self.frame_records)

    @property
    def avg_leaves(self) -> float:
        if not self.packets:
            return 0.0
        return sum(p.qt_stats.leaf_count for p in self.packets) / len(self.packets)

    @property
    def tree_share_pct(self) -> float:
        return 100.0 * self.total_tree_bytes / max(1, self.total_wire_bytes)

    @property
    def table_share_pct(self) -> float:
        return 100.0 * self.total_table_bytes / max(1, self.total_wire_bytes)


class PredBatchStreamSession:
    """
    Live lokal loopback TCP-sesjon (127.0.0.1, TCP_NODELAY) uten SO_REUSEADDR
    på efemær port 0 (unngår Windows port-kollisjoner ved rask åpne/lukke-syklus).
    """

    def __init__(
        self,
        width: int,
        height: int,
        channels: int,
        total_clip_frames: int,
        bit_width: int = 16,
        stride: int = 2,
        predictor: str = "linear",
        use_huffman: bool = True,
        qt_mode: str = "dual",
        min_block: int = 4,
        root_size: int = DEFAULT_ROOT_SIZE,
        calm_thresh: int = DEFAULT_CALM_THRESH,
        tol: int = 0,
        drop_gap: bool = False,
        stability: float = 0.35,
        escape_singletons: bool = True,
    ) -> None:
        if bit_width not in SUPPORTED_BIT_WIDTHS:
            raise ValueError(f"Ustøttet bit_width={bit_width}")
        if predictor not in PRED_FROM_NAME:
            raise ValueError(f"Ukjent predictor={predictor!r}")
        if qt_mode not in QT_MODE_FROM_NAME:
            raise ValueError(f"Ukjent qt_mode={qt_mode!r}")

        self.width = width
        self.height = height
        self.channels = channels
        self.shape = (height, width, channels)
        self.bytes_per_frame = width * height * channels
        self.total_clip_frames = total_clip_frames
        self.bit_width = bit_width
        self.frames_per_batch = bit_width // 8
        self.stride = max(1, int(stride))
        self.predictor = predictor
        self.predictor_id = PRED_FROM_NAME[predictor]
        self.use_huffman = bool(use_huffman)
        # Uten Huffman har dual/hybrid ingen effekt (ingen kodebok) -> bruk skip
        eff_qt = qt_mode if (use_huffman or qt_mode in ("flat", "skip")) else "skip"
        self.qt_mode_name = eff_qt
        self.qt_mode = QT_MODE_FROM_NAME[eff_qt]
        self.min_block = min_block
        self.root_size = root_size
        self.calm_thresh = calm_thresh
        self.tol = max(0, int(tol))
        self.drop_gap = bool(drop_gap)
        self.stability = stability
        self.escape_singletons = bool(escape_singletons)

        act_bw = 8 if self.qt_mode == QT_MODE_HYBRID else bit_width
        # Separate adaptive Huffman-tilstander for ANCHOR vs GAP (ulike fordelinger!)
        self.srv_anc_act = BatchDeltaHuffmanEncoder(act_bw, stability, escape_singletons)
        self.srv_anc_calm = BatchDeltaHuffmanEncoder(bit_width, stability, escape_singletons)
        self.srv_gap_act = BatchDeltaHuffmanEncoder(act_bw, stability, escape_singletons)
        self.srv_gap_calm = BatchDeltaHuffmanEncoder(bit_width, stability, escape_singletons)

        self.cli_anc_act = BatchDeltaHuffmanDecoder(act_bw, escape_singletons=escape_singletons)
        self.cli_anc_calm = BatchDeltaHuffmanDecoder(bit_width, escape_singletons=escape_singletons)
        self.cli_gap_act = BatchDeltaHuffmanDecoder(act_bw, escape_singletons=escape_singletons)
        self.cli_gap_calm = BatchDeltaHuffmanDecoder(bit_width, escape_singletons=escape_singletons)

        # Tre-historikk og anker-buffere (identisk på server og klient!)
        self._prev_srv_anc_tree: Optional[bytes] = None
        self._prev_srv_gap_tree: Optional[bytes] = None
        self._prev_cli_anc_tree: Optional[bytes] = None
        self._prev_cli_gap_tree: Optional[bytes] = None

        self._prev_srv_anc_recon: Optional[np.ndarray] = None
        self._prev_cli_anc_recon: Optional[np.ndarray] = None
        self._prev_srv_grid: Optional[QuadtreeGrid] = None

        self._srv_anchor_ids: List[int] = []
        self._srv_anchor_frames: List[bytes] = []
        self._cli_anchor_ids: List[int] = []
        self._cli_anchor_frames: List[bytes] = []

        # Ekte klient-reorder-buffer i visningsrekkefølge 0..N-1
        self.cli_display_frames: Dict[int, bytes] = {}
        self._cli_waiting_buf: Dict[int, bytes] = {}
        self._cli_next_display = 0
        self.peak_reorder_frames = 0
        self.max_reorder_tx_delay = 0
        self._frames_rx_total = 0

        self._packet_id = 0
        self._listen_sock: Optional[socket.socket] = None
        self._srv_conn: Optional[socket.socket] = None
        self._cli_sock: Optional[socket.socket] = None
        self._cli_thread: Optional[threading.Thread] = None
        self._running = False
        self._decoded_evt = threading.Event()
        self._last_cli: Optional[Tuple[List[bytes], float, bool, int, int]] = None
        self._cli_err: Optional[str] = None

    def start(self) -> None:
        ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # Ingen SO_REUSEADDR på efemær port 0 (hindrer Windows loopback port-kollisjon)
        ls.bind(("127.0.0.1", 0))
        ls.listen(1)
        port = ls.getsockname()[1]
        self._listen_sock = ls

        cs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cs.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        cs.connect(("127.0.0.1", port))
        conn, _ = ls.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._srv_conn = conn
        self._cli_sock = cs
        self._running = True

        self._cli_thread = threading.Thread(target=self._client_loop, daemon=True)
        self._cli_thread.start()

    def _register_client_frames(self, frame_ids: Sequence[int], recon_list: Sequence[bytes]) -> Tuple[int, int]:
        """Legger mottatte (out-of-order) bilder i reorder-buffer og frigir klare visningsbilder."""
        for fid, fb in zip(frame_ids, recon_list):
            self._frames_rx_total += 1
            self.cli_display_frames[fid] = fb
            self._cli_waiting_buf[fid] = fb

        if len(self._cli_waiting_buf) > self.peak_reorder_frames:
            self.peak_reorder_frames = len(self._cli_waiting_buf)

        released = 0
        while self._cli_next_display in self._cli_waiting_buf:
            t_rel = self._cli_next_display
            del self._cli_waiting_buf[t_rel]
            delay = max(0, (self._frames_rx_total - 1) - t_rel)
            if delay > self.max_reorder_tx_delay:
                self.max_reorder_tx_delay = delay
            self._cli_next_display += 1
            released += 1
        return len(self._cli_waiting_buf), released

    def _client_loop(self) -> None:
        assert self._cli_sock is not None
        while self._running:
            try:
                raw = recv_framed_message(self._cli_sock)
                if raw is None:
                    if self._running:
                        self._cli_err = "EOFError: TCP-tilkoblingen ble lukket uventet"
                        self._decoded_evt.set()
                    break

                t0 = time.perf_counter()
                pkt = unpack_pred_packet(raw)
                m = pkt.actual_frames
                h, w, ch = pkt.height, pkt.width, pkt.channels
                is_anc = pkt.pass_type == PASS_ANCHOR

                if pkt.qt_mode == QT_MODE_FLAT:
                    raw_tree = b""
                else:
                    prev_t = self._prev_cli_anc_tree if is_anc else self._prev_cli_gap_tree
                    raw_tree = deserialize_tree_with_delta(pkt.tree_ser_mode, pkt.tree_payload, prev_t)
                    if is_anc:
                        self._prev_cli_anc_tree = raw_tree
                    else:
                        self._prev_cli_gap_tree = raw_tree

                leaves = decode_quadtree(raw_tree, w, h, pkt.qt_mode, pkt.min_block, self.root_size)
                lanes_4d = np.zeros((m, h, w, ch), dtype=np.uint8)

                if pkt.use_huffman:
                    use_calm = pkt.qt_mode in (QT_MODE_DUAL, QT_MODE_HYBRID)
                    act_bw = 8 if pkt.qt_mode == QT_MODE_HYBRID else pkt.bit_width
                    act_flat_8 = pkt.qt_mode == QT_MODE_HYBRID and pkt.bit_width > 8
                    calm_dec = self.cli_anc_calm if is_anc else self.cli_gap_calm
                    act_dec = self.cli_anc_act if is_anc else self.cli_gap_act

                    calm_pos = sum(lf.h * lf.w * ch for lf in leaves if lf.cls == LEAF_CALM) if use_calm else 0
                    act_pos = sum(lf.h * lf.w * ch for lf in leaves if lf.cls == LEAF_ACTIVE)
                    act_expected = (act_pos * m) if act_flat_8 else act_pos

                    if calm_pos > 0:
                        cdec = calm_dec.decode_words(
                            pkt.calm_update_mode, pkt.calm_tbl_payload,
                            pkt.calm_data, pkt.calm_bit_count, calm_pos,
                        )
                        _scatter_words_to_lanes(lanes_4d, leaves, LEAF_CALM, cdec.words, pkt.bit_width, False)
                    if act_expected > 0:
                        adec = act_dec.decode_words(
                            pkt.act_update_mode, pkt.act_tbl_payload,
                            pkt.act_data, pkt.act_bit_count, act_expected,
                        )
                        _scatter_words_to_lanes(lanes_4d, leaves, LEAF_ACTIVE, adec.words, act_bw, act_flat_8)
                else:
                    # Uten Huffman: rå ukomprimerte residual-bytes for ACTIVE-blader
                    _scatter_raw_class_bytes(lanes_4d, leaves, LEAF_ACTIVE, pkt.act_data)

                recon_frames: List[bytes] = []
                if is_anc:
                    prev = self._prev_cli_anc_recon
                    for j in range(m):
                        if prev is not None:
                            rf = np.add(prev, lanes_4d[j], dtype=np.uint8)
                        else:
                            rf = lanes_4d[j].copy()
                        prev = rf
                        fb = rf.tobytes()
                        recon_frames.append(fb)
                        self._cli_anchor_ids.append(pkt.frame_ids[j])
                        self._cli_anchor_frames.append(fb)
                    self._prev_cli_anc_recon = prev
                else:
                    pred_name = PRED_TO_NAME[pkt.predictor_id]
                    preds = predict_gap_frames(
                        self._cli_anchor_ids,
                        self._cli_anchor_frames,
                        pkt.frame_ids,
                        pred_name,
                        (h, w, ch),
                    )
                    for j, fid in enumerate(pkt.frame_ids):
                        rf = np.add(preds[fid], lanes_4d[j], dtype=np.uint8)
                        recon_frames.append(rf.tobytes())

                buf_after, released = self._register_client_frames(pkt.frame_ids, recon_frames)
                dec_ms = (time.perf_counter() - t0) * 1000.0
                crc_ok = compute_crc32(b"".join(recon_frames)) == pkt.recon_crc32
                self._last_cli = (recon_frames, dec_ms, crc_ok, buf_after, released)
                self._cli_err = None
                self._decoded_evt.set()
            except Exception as exc:
                if self._running:
                    self._cli_err = f"{type(exc).__name__}: {exc}"
                    self._decoded_evt.set()
                break

    def send_batch(
        self,
        pass_type: int,
        frame_ids: Tuple[int, ...],
        orig_frames_bytes: Sequence[bytes],
    ) -> Tuple[PacketTelemetry, List[bytes], Dict[int, np.ndarray], QuadtreeGrid]:
        """Koder og sender én anker- eller gap-batch over lokal TCP og venter på klient-dekoding."""
        assert self._srv_conn is not None
        m = len(frame_ids)
        h, w, ch = self.height, self.width, self.channels
        is_anc = pass_type == PASS_ANCHOR
        pid = self._packet_id
        self._packet_id += 1

        orig_4d = np.stack(
            [np.frombuffer(fb, dtype=np.uint8).reshape(h, w, ch) for fb in orig_frames_bytes],
            axis=0,
        )
        raw_bytes = int(orig_4d.size)

        t_enc0 = time.perf_counter()
        pred_ms = 0.0
        preds_u8: Dict[int, np.ndarray] = {}

        if is_anc:
            # Når stride > 1 holdes ankre 100 % tapsfrie (null prediksjonsdrift!).
            # Når stride == 1 (ingen gap) brukes lukket-sløyfe tol direkte som før.
            eff_tol = self.tol if (self.stride == 1 and self._prev_srv_anc_recon is not None) else 0
            lanes_4d = np.empty_like(orig_4d)
            prev_step = self._prev_srv_anc_recon
            for j in range(m):
                if prev_step is not None:
                    lanes_4d[j] = np.subtract(orig_4d[j], prev_step, dtype=np.uint8)
                else:
                    lanes_4d[j] = orig_4d[j]
                prev_step = orig_4d[j]

            if self.qt_mode == QT_MODE_FLAT:
                tree_mag = np.zeros((h, w), dtype=np.uint8)
            elif self._prev_srv_anc_recon is None:
                step_mag = signed_residual_magnitude(lanes_4d)
                tree_mag = step_mag.max(axis=(0, 3)) if ch > 1 else step_mag[:, :, :, 0].max(axis=0)
                if eff_tol > 0:
                    tree_mag = np.where(orig_4d[0].max(axis=2) > 0, np.maximum(tree_mag, self.calm_thresh + 1), tree_mag)
            else:
                drift = np.abs(orig_4d.astype(np.int16) - self._prev_srv_anc_recon[None, :, :, :].astype(np.int16))
                drift_max = drift.max(axis=(0, 3)).astype(np.uint8)
                step_mag = signed_residual_magnitude(lanes_4d)
                step_max = step_mag.max(axis=(0, 3)) if ch > 1 else step_mag[:, :, :, 0].max(axis=0)
                if eff_tol == 0:
                    tree_mag = np.where(drift_max == 0, 0, np.maximum(1, step_max)).astype(np.uint8)
                else:
                    tree_mag = np.where(drift_max <= eff_tol, 0, np.maximum(eff_tol + 1, step_max)).astype(np.uint8)
        else:
            # Mellombilder: prediker deterministisk fra nøyaktig de hittil sendte ankerbildene!
            eff_tol = self.tol
            tp0 = time.perf_counter()
            preds_u8 = predict_gap_frames(
                self._srv_anchor_ids,
                self._srv_anchor_frames,
                frame_ids,
                self.predictor,
                self.shape,
            )
            pred_ms = (time.perf_counter() - tp0) * 1000.0
            pred_4d = np.stack([preds_u8[fid] for fid in frame_ids], axis=0)
            lanes_4d = np.subtract(orig_4d, pred_4d, dtype=np.uint8)

            if self.qt_mode == QT_MODE_FLAT:
                tree_mag = np.zeros((h, w), dtype=np.uint8)
            else:
                abs_err = np.abs(orig_4d.astype(np.int16) - pred_4d.astype(np.int16))
                err_max = abs_err.max(axis=(0, 3)).astype(np.uint8)
                step_mag = signed_residual_magnitude(lanes_4d)
                step_max = step_mag.max(axis=(0, 3)) if ch > 1 else step_mag[:, :, :, 0].max(axis=0)
                if eff_tol == 0:
                    tree_mag = np.where(err_max == 0, 0, np.maximum(1, step_max)).astype(np.uint8)
                else:
                    tree_mag = np.where(err_max <= eff_tol, 0, np.maximum(eff_tol + 1, step_max)).astype(np.uint8)

        prev_t = self._prev_srv_anc_tree if is_anc else self._prev_srv_gap_tree
        leaves, raw_tree, tree_ser_mode, wire_tree, qt_stats = build_quadtree(
            max_mag=tree_mag,
            qt_mode=self.qt_mode,
            min_block=self.min_block,
            root_size=self.root_size,
            tol=eff_tol,
            calm_thresh=self.calm_thresh,
            prev_raw_tree=prev_t if self.qt_mode != QT_MODE_FLAT else None,
        )
        if self.qt_mode != QT_MODE_FLAT:
            if is_anc:
                self._prev_srv_anc_tree = raw_tree
            else:
                self._prev_srv_gap_tree = raw_tree

        grid = leaves_to_grid(leaves, w, h)
        compare_quadtree_grids(grid, self._prev_srv_grid, stats=qt_stats)
        self._prev_srv_grid = grid

        # Eksakt server-side lukket-sløyfe rekonstruksjon (nullstiller SKIP-blader ved tol > 0)
        if eff_tol > 0:
            skip_mask = grid.class_map == LEAF_SKIP
            if np.any(skip_mask):
                lanes_4d[:, skip_mask, :] = 0
                srv_recon_4d = orig_4d.copy()
                if is_anc:
                    assert self._prev_srv_anc_recon is not None
                    srv_recon_4d[:, skip_mask, :] = self._prev_srv_anc_recon[None, skip_mask, :]
                else:
                    pred_4d = np.stack([preds_u8[fid] for fid in frame_ids], axis=0)
                    srv_recon_4d[:, skip_mask, :] = pred_4d[:, skip_mask, :]
            else:
                srv_recon_4d = orig_4d
        else:
            srv_recon_4d = orig_4d

        if is_anc:
            self._prev_srv_anc_recon = srv_recon_4d[-1].copy()
            for j, fid in enumerate(frame_ids):
                self._srv_anchor_ids.append(fid)
                self._srv_anchor_frames.append(srv_recon_4d[j].tobytes())

        recon_crc = compute_crc32(b"".join(srv_recon_4d[j].tobytes() for j in range(m)))

        # Kode payload: med eller uten Huffman!
        calm_mode = MODE_KEEP_PREV
        act_mode = MODE_KEEP_PREV
        calm_tbl = b""
        calm_data = b""
        calm_bits = 0
        act_tbl = b""
        act_data = b""
        act_bits = 0
        uniq_syms = 0
        sing_cnt = 0
        ent_bits = 0.0

        if self.use_huffman:
            use_calm = self.qt_mode in (QT_MODE_DUAL, QT_MODE_HYBRID)
            act_bw = 8 if self.qt_mode == QT_MODE_HYBRID else self.bit_width
            act_flat_8 = self.qt_mode == QT_MODE_HYBRID and self.bit_width > 8
            calm_enc = self.srv_anc_calm if is_anc else self.srv_gap_calm
            act_enc = self.srv_anc_act if is_anc else self.srv_gap_act

            if use_calm:
                c_words = _pack_words_from_lanes(lanes_4d, leaves, LEAF_CALM, self.bit_width, False)
                if c_words:
                    cres = calm_enc.encode_words(c_words, actual_raw_bytes=len(c_words) * m, compute_baseline=False)
                    calm_mode = cres.update_mode
                    calm_tbl = cres.delta_payload
                    calm_data = cres.compressed_data
                    calm_bits = cres.bit_count
                    uniq_syms += cres.unique_symbols
                    sing_cnt += cres.singleton_count
                    ent_bits += cres.entropy_bits_per_word * cres.word_count

            a_words = _pack_words_from_lanes(lanes_4d, leaves, LEAF_ACTIVE, act_bw, act_flat_8)
            if a_words:
                a_raw = len(a_words) if act_flat_8 else (len(a_words) * m)
                ares = act_enc.encode_words(a_words, actual_raw_bytes=a_raw, compute_baseline=False)
                act_mode = ares.update_mode
                act_tbl = ares.delta_payload
                act_data = ares.compressed_data
                act_bits = ares.bit_count
                uniq_syms += ares.unique_symbols
                sing_cnt += ares.singleton_count
                ent_bits += ares.entropy_bits_per_word * ares.word_count
        else:
            # Uten Huffman: rå ukomprimerte residual-bytes for ACTIVE-blader
            act_data = _pack_raw_class_bytes(lanes_4d, leaves, LEAF_ACTIVE)
            act_bits = len(act_data) * 8
            if act_data:
                cnts = np.bincount(np.frombuffer(act_data, dtype=np.uint8), minlength=256)
                nz = cnts[cnts > 0].astype(np.float64)
                p = nz / nz.sum()
                ent_bits = float(-np.sum(p * np.log2(p))) * len(act_data)
                uniq_syms = int(nz.size)
                sing_cnt = int(np.count_nonzero(cnts == 1))

        enc_ms = (time.perf_counter() - t_enc0) * 1000.0

        pkt = PredBatchPacket(
            packet_id=pid,
            width=w,
            height=h,
            channels=ch,
            bit_width=self.bit_width,
            actual_frames=m,
            pass_type=pass_type,
            predictor_id=self.predictor_id,
            stride=min(255, self.stride),
            qt_mode=self.qt_mode,
            min_block=self.min_block,
            tol=eff_tol,
            act_update_mode=act_mode,
            calm_update_mode=calm_mode,
            tree_ser_mode=tree_ser_mode,
            use_huffman=self.use_huffman,
            escape_singletons=self.escape_singletons,
            total_clip_frames=self.total_clip_frames,
            recon_crc32=recon_crc,
            frame_ids=frame_ids,
            tree_payload=wire_tree,
            calm_tbl_payload=calm_tbl,
            calm_bit_count=calm_bits,
            calm_data=calm_data,
            act_tbl_payload=act_tbl,
            act_bit_count=act_bits,
            act_data=act_data,
        )
        wire = pack_pred_packet(pkt)

        self._decoded_evt.clear()
        send_framed_message(self._srv_conn, wire)
        if not self._decoded_evt.wait(timeout=30.0):
            raise TimeoutError("Tidsavbrudd ved venting på TCP-klientens prediksjons-dekoding")
        if self._cli_err:
            raise RuntimeError(f"Klientfeil: {self._cli_err}")
        assert self._last_cli is not None
        cli_recon, dec_ms, crc_ok, buf_after, released = self._last_cli

        orig_concat = b"".join(orig_frames_bytes)
        cli_concat = b"".join(cli_recon)
        exact_ll = orig_concat == cli_concat
        psnr_db, mae = compute_psnr_mae(orig_concat, cli_concat)

        tel = PacketTelemetry(
            packet_id=pid,
            pass_type=pass_type,
            frame_ids=frame_ids,
            actual_frames=m,
            raw_bytes=raw_bytes,
            header_bytes=pkt.header_bytes,
            tree_bytes=len(wire_tree),
            table_bytes=pkt.total_table_bytes,
            data_bytes=pkt.total_data_bytes,
            wire_bytes=len(wire),
            tree_ser_mode=tree_ser_mode,
            act_update_mode=act_mode,
            unique_symbols=uniq_syms,
            singleton_count=sing_cnt,
            entropy_bpb=ent_bits / max(1, raw_bytes),
            code_len_bpb=(calm_bits + act_bits) / max(1, raw_bytes),
            qt_stats=qt_stats,
            reorder_buf_after=buf_after,
            released_count=released,
            enc_ms=enc_ms,
            dec_ms=dec_ms,
            pred_ms=pred_ms,
            crc_ok=crc_ok,
            exact_lossless=exact_ll,
            psnr_db=psnr_db,
            mae=mae,
        )
        return tel, cli_recon, preds_u8, grid

    def synthesize_dropped_gaps_on_client(self, gap_indices: Sequence[int]) -> Tuple[Dict[int, bytes], float]:
        """Når drop_gap=True: klienten syntetiserer alle mellombilder lokalt (0 wire-bytes!)."""
        if not gap_indices:
            return {}, 0.0
        t0 = time.perf_counter()
        preds = predict_gap_frames(
            self._cli_anchor_ids,
            self._cli_anchor_frames,
            gap_indices,
            self.predictor,
            self.shape,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        out: Dict[int, bytes] = {}
        ids_sorted = sorted(int(g) for g in gap_indices)
        bufs = []
        for g in ids_sorted:
            fb = preds[g].tobytes()
            out[g] = fb
            bufs.append(fb)
        self._register_client_frames(ids_sorted, bufs)
        return out, ms

    def close(self) -> None:
        self._running = False
        for s in (self._srv_conn, self._cli_sock, self._listen_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._srv_conn = None
        self._cli_sock = None
        self._listen_sock = None
        if self._cli_thread is not None and self._cli_thread.is_alive():
            self._cli_thread.join(timeout=0.5)
        self._cli_thread = None


def _combo_name(use_huffman: bool, qt_mode: str) -> str:
    if not use_huffman:
        return "raw_flat" if qt_mode == "flat" else "raw_qt"
    if qt_mode == "flat":
        return "huff_flat"
    if qt_mode == "skip":
        return "huff_qt_skip"
    if qt_mode == "dual":
        return "huff_qt_dual"
    return "huff_qt_hybrid"


def run_pred_stream(
    frames: Sequence[bytes],
    width: int,
    height: int,
    channels: int,
    bit_width: int = 16,
    stride: int = 2,
    predictor: str = "linear",
    use_huffman: bool = True,
    qt_mode: str = "dual",
    min_block: int = 4,
    calm_thresh: int = DEFAULT_CALM_THRESH,
    tol: int = 0,
    drop_gap: bool = False,
    stability: float = 0.35,
    escape_singletons: bool = True,
    preset_key: str = "custom",
    source_name: str = "Video",
    keep_visuals: bool = False,
    on_packet: Optional[Callable[[PacketTelemetry, List[bytes], QuadtreeGrid], None]] = None,
) -> PredBatchReport:
    """
    Kjører komplett out-of-order TCP-strømming for en videosekvens, reorderer alle
    dekodede bilder tilbake til 0..N-1 og returnerer komplett PredBatchReport.
    """
    n_frames = len(frames)
    bpf = width * height * channels
    eff_qt = qt_mode if (use_huffman or qt_mode in ("flat", "skip")) else "skip"
    combo = _combo_name(use_huffman, eff_qt)

    anchors, gaps, schedule = plan_out_of_order_schedule(
        n_frames, bit_width, stride, predictor, drop_gap=drop_gap, pin_last=True,
    )
    anchor_set = set(anchors)

    session = PredBatchStreamSession(
        width=width,
        height=height,
        channels=channels,
        total_clip_frames=n_frames,
        bit_width=bit_width,
        stride=stride,
        predictor=predictor,
        use_huffman=use_huffman,
        qt_mode=eff_qt,
        min_block=min_block,
        calm_thresh=calm_thresh,
        tol=tol,
        drop_gap=drop_gap,
        stability=stability,
        escape_singletons=escape_singletons,
    )

    packets: List[PacketTelemetry] = []
    pred_bytes_map: Dict[int, bytes] = {}
    frame_grid_map: Dict[int, QuadtreeGrid] = {}
    prev_grid_map: Dict[int, Optional[QuadtreeGrid]] = {}
    last_grid: Optional[QuadtreeGrid] = None
    frame_pkt_map: Dict[int, PacketTelemetry] = {}
    extra_pred_ms = 0.0

    t_wall0 = time.perf_counter()
    gap_req = {gt: required_anchor_index_for_gap(gt, anchors, predictor) for gt in gaps} if (drop_gap and gaps) else {}
    pending_drop = list(gaps) if drop_gap else []
    anc_received_cnt = 0

    session.start()
    try:
        for pass_type, fids in schedule:
            orig_batch = [frames[t] for t in fids]
            tel, cli_recon, preds_u8, grid = session.send_batch(pass_type, fids, orig_batch)
            packets.append(tel)
            for fid in fids:
                frame_pkt_map[fid] = tel
                frame_grid_map[fid] = grid
                prev_grid_map[fid] = last_grid
                if fid in preds_u8:
                    pred_bytes_map[fid] = preds_u8[fid].tobytes()
                else:
                    pred_bytes_map[fid] = frames[fid]
            last_grid = grid
            if pass_type == PASS_ANCHOR:
                anc_received_cnt += len(fids)
                if drop_gap and pending_drop:
                    max_a_idx = anc_received_cnt - 1
                    ready_now = [g for g in pending_drop if gap_req[g] <= max_a_idx]
                    if ready_now:
                        pending_drop = [g for g in pending_drop if gap_req[g] > max_a_idx]
                        syn_map, syn_ms = session.synthesize_dropped_gaps_on_client(ready_now)
                        extra_pred_ms += syn_ms
                        for g, fb in syn_map.items():
                            pred_bytes_map[g] = fb
            if on_packet is not None:
                on_packet(tel, cli_recon, grid)

        if drop_gap and pending_drop:
            syn_map, syn_ms = session.synthesize_dropped_gaps_on_client(pending_drop)
            extra_pred_ms += syn_ms
            for g, fb in syn_map.items():
                pred_bytes_map[g] = fb
    finally:
        session.close()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    # Sjekk komplett display-order rekonstruksjon 0..N-1
    recon_ordered = [session.cli_display_frames[t] for t in range(n_frames)]
    orig_all = b"".join(frames)
    recon_all = b"".join(recon_ordered)
    exact_lossless_all = orig_all == recon_all
    crc_failures = sum(0 if p.crc_ok else 1 for p in packets)
    display_crc_ok = (compute_crc32(orig_all) == compute_crc32(recon_all)) if (tol == 0 and not drop_gap) else (crc_failures == 0 and len(recon_ordered) == n_frames)

    # Aggreger prediksjonsstatistikk (over alle gap-bilder)
    if gaps:
        g_orig = np.stack([np.frombuffer(frames[g], dtype=np.uint8) for g in gaps], axis=0)
        g_pred = np.stack([np.frombuffer(pred_bytes_map[g], dtype=np.uint8) for g in gaps], axis=0)
        gs = compute_residual_stats(g_orig, g_pred)
        gp_psnr, gp_mae, gp_rmse = gs["psnr_db"], gs["mae"], gs["rmse"]
        gp_max, gp_zero, gp_le2, gp_h0 = gs["max_abs_err"], gs["zero_pct"], gs["within_2_pct"], gs["entropy_h0_bpb"]
    else:
        gp_psnr, gp_mae, gp_rmse = float("inf"), 0.0, 0.0
        gp_max, gp_zero, gp_le2, gp_h0 = 0, 100.0, 100.0, 0.0

    # Sluttkvalitet over ALLE N bilder i visningsrekkefølge
    if exact_lossless_all:
        r_psnr, r_min_psnr, r_mae, r_rmse, r_max = float("inf"), float("inf"), 0.0, 0.0, 0
    else:
        o_arr = np.frombuffer(orig_all, dtype=np.uint8).astype(np.int16)
        r_arr = np.frombuffer(recon_all, dtype=np.uint8).astype(np.int16)
        diff = np.abs(o_arr - r_arr)
        mse = float(np.mean(diff.astype(np.float64) ** 2))
        r_psnr = float("inf") if mse == 0.0 else (10.0 * math.log10(65025.0 / mse))
        r_mae = float(np.mean(diff))
        r_rmse = math.sqrt(mse)
        r_max = int(diff.max()) if diff.size else 0
        r_min_psnr = float("inf")

    # Per-frame telemetri i visningsrekkefølge 0..N-1 (for GUI-spoling og grafer)
    frame_records: List[FrameRecord] = []
    for t in range(n_frames):
        is_a = t in anchor_set
        if is_a:
            p_psnr, p_mae, p_zero, p_h0 = float("inf"), 0.0, 100.0, 0.0
        else:
            st = compute_residual_stats(
                np.frombuffer(frames[t], dtype=np.uint8),
                np.frombuffer(pred_bytes_map[t], dtype=np.uint8),
            )
            p_psnr, p_mae, p_zero, p_h0 = st["psnr_db"], st["mae"], st["zero_pct"], st["entropy_h0_bpb"]

        if frames[t] == recon_ordered[t]:
            f_psnr, f_mae = float("inf"), 0.0
        else:
            f_psnr, f_mae = compute_psnr_mae(frames[t], recon_ordered[t])
            if f_psnr < r_min_psnr:
                r_min_psnr = f_psnr

        pkt_t = frame_pkt_map.get(t)
        if pkt_t is not None:
            frame_records.append(FrameRecord(
                display_idx=t,
                is_anchor=is_a,
                tx_packet_id=pkt_t.packet_id,
                pred_psnr_db=p_psnr,
                pred_mae=p_mae,
                pred_zero_pct=p_zero,
                pred_h0_bpb=p_h0,
                recon_psnr_db=f_psnr,
                recon_mae=f_mae,
                approx_wire_bytes=pkt_t.wire_bytes / max(1, pkt_t.actual_frames),
                skip_pct=pkt_t.qt_stats.skip_pct,
                calm_pct=pkt_t.qt_stats.calm_pct,
                active_pct=pkt_t.qt_stats.active_pct,
                leaf_count=pkt_t.qt_stats.leaf_count,
            ))
        else:
            frame_records.append(FrameRecord(
                display_idx=t,
                is_anchor=False,
                tx_packet_id=-1,
                pred_psnr_db=p_psnr,
                pred_mae=p_mae,
                pred_zero_pct=p_zero,
                pred_h0_bpb=p_h0,
                recon_psnr_db=f_psnr,
                recon_mae=f_mae,
                approx_wire_bytes=0.0,
                skip_pct=100.0,
                calm_pct=0.0,
                active_pct=0.0,
                leaf_count=0,
            ))

    anc_wire = sum(p.wire_bytes for p in packets if p.is_anchor)
    gap_wire = sum(p.wire_bytes for p in packets if not p.is_anchor)
    tot_hdr = sum(p.header_bytes for p in packets)
    tot_tree = sum(p.tree_bytes for p in packets)
    tot_tbl = sum(p.table_bytes for p in packets)
    tot_data = sum(p.data_bytes for p in packets)
    tot_wire = sum(p.wire_bytes for p in packets)
    peak_buf = session.peak_reorder_frames

    return PredBatchReport(
        preset_key=preset_key,
        source_name=source_name,
        codec_combo=combo,
        use_huffman=use_huffman,
        qt_mode_name=eff_qt,
        predictor=predictor,
        stride=max(1, int(stride)),
        gap=max(0, int(stride) - 1),
        bit_width=bit_width,
        frames_per_batch=bit_width // 8,
        min_block=min_block,
        calm_thresh=calm_thresh,
        tol=tol,
        drop_gap=drop_gap,
        escape_singletons=escape_singletons,
        stability=stability,
        width=width,
        height=height,
        channels=channels,
        total_frames=n_frames,
        anchor_indices=anchors,
        gap_indices=gaps,
        batch_span_frames=theoretical_batch_span_frames(bit_width, stride),
        stride_fits_clip=is_stride_within_clip(n_frames, bit_width, stride),
        packets=packets,
        frame_records=frame_records,
        peak_reorder_buffer_frames=peak_buf,
        peak_reorder_buffer_kib=peak_buf * bpf / 1024.0,
        max_reorder_tx_delay_frames=session.max_reorder_tx_delay,
        wall_time_ms=wall_ms,
        total_pred_ms=sum(p.pred_ms for p in packets) + extra_pred_ms,
        total_encode_ms=sum(p.enc_ms for p in packets),
        total_decode_ms=sum(p.dec_ms for p in packets),
        total_raw_bytes=n_frames * bpf,
        anchor_wire_bytes=anc_wire,
        gap_wire_bytes=gap_wire,
        total_header_bytes=tot_hdr,
        total_tree_bytes=tot_tree,
        total_table_bytes=tot_tbl,
        total_data_bytes=tot_data,
        total_wire_bytes=tot_wire,
        crc_failures=crc_failures,
        display_order_crc_ok=display_crc_ok,
        exact_lossless_all=exact_lossless_all,
        gap_pred_psnr_db=gp_psnr,
        gap_pred_mae=gp_mae,
        gap_pred_rmse=gp_rmse,
        gap_pred_max_err=gp_max,
        gap_pred_zero_pct=gp_zero,
        gap_pred_within2_pct=gp_le2,
        gap_pred_h0_bpb=gp_h0,
        recon_psnr_db=r_psnr,
        recon_min_frame_psnr_db=r_min_psnr,
        recon_mae=r_mae,
        recon_rmse=r_rmse,
        recon_max_abs_err=r_max,
        orig_frames=list(frames) if keep_visuals else None,
        pred_frames=[pred_bytes_map[t] for t in range(n_frames)] if keep_visuals else None,
        recon_frames=recon_ordered if keep_visuals else None,
        frame_grids=[frame_grid_map.get(t) for t in range(n_frames)] if keep_visuals else None,
        prev_frame_grids=[prev_grid_map.get(t) for t in range(n_frames)] if keep_visuals else None,
    )
