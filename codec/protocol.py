"""
Binær TCP-protokoll (DHVP — Delta Huffman Video Prediction) for out-of-order
strided anker-batching (8/16/32/64 bit) og temporal gap-prediksjon.

Fast 56-byte big-endian header (`>4sIHHBBBBBBBBBBHIIIIIIII`) + `actual_frames * 2 B`
uint16 `frame_ids` (eksakte visningsindekser for out-of-order reorder-buffer!).

  Offset  Størrelse  Felt
  0       4 B        magic: b"DHVP"
  4       4 B        packet_id (uint32, overføringsrekkefølge tx_seq)
  8       2 B        width (uint16)
  10      2 B        height (uint16)
  12      1 B        channels (uint8: 1 eller 3)
  13      1 B        bit_width (uint8: 8, 16, 32, 64)
  14      1 B        actual_frames (uint8: 1..bit_width//8)
  15      1 B        pass_type (uint8: 0=ANCHOR, 1=GAP_RESIDUAL, 2=GAP_DROP_MARKER)
  16      1 B        predictor_id (uint8: 0..8)
  17      1 B        stride (uint8: 1..255, gap = stride - 1)
  18      1 B        qt_mode (uint8: 0=flat, 1=skip, 2=dual, 3=hybrid)
  19      1 B        min_block (uint8: 2, 4, 8, 16)
  20      1 B        tol (uint8: 0=100% tapsfri, >0=lukket-sløyfe gap-terskel)
  21      1 B        flags:
                       bits 0..1 = act_update_mode (0=KEEP, 1=DELTA, 2=FULL)
                       bits 2..3 = calm_update_mode (0=KEEP, 1=DELTA, 2=FULL)
                       bits 4..5 = tree_ser_mode (0=KEEP, 1=RAW, 2=XOR_RLE)
                       bit 6     = use_huffman (1=Huffman på, 0=rå bytes)
                       bit 7     = escape_singletons
  22      2 B        total_clip_frames (uint16)
  24      4 B        recon_crc32 (uint32: CRC32 over rekonstruerte bilder i denne pakken)
  28      4 B        tree_len (uint32)
  32      4 B        calm_tbl_len (uint32)
  36      4 B        calm_bit_count (uint32)
  40      4 B        calm_data_len (uint32)
  44      4 B        act_tbl_len (uint32)
  48      4 B        act_bit_count (uint32)
  52      4 B        act_data_len (uint32)
  ---------------------------------------------------------------
  Fast header: 56 bytes (+ 2 * actual_frames bytes frame_ids)
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
import struct
from typing import Optional, Tuple
import zlib

MAGIC = b"DHVP"
HEADER_FMT = ">4sIHHBBBBBBBBBBHIIIIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 56 bytes
assert HEADER_SIZE == 56, f"Forventet 56 B DHVP-header, fikk {HEADER_SIZE}"

PASS_ANCHOR = 0
PASS_GAP_RESIDUAL = 1
PASS_GAP_DROP = 2

FLAG_USE_HUFFMAN = 0x40
FLAG_ESCAPE_SINGLETONS = 0x80


@dataclass
class PredBatchPacket:
    packet_id: int
    width: int
    height: int
    channels: int
    bit_width: int
    actual_frames: int
    pass_type: int
    predictor_id: int
    stride: int
    qt_mode: int
    min_block: int
    tol: int
    act_update_mode: int
    calm_update_mode: int
    tree_ser_mode: int
    use_huffman: bool
    escape_singletons: bool
    total_clip_frames: int
    recon_crc32: int
    frame_ids: Tuple[int, ...]
    tree_payload: bytes
    calm_tbl_payload: bytes
    calm_bit_count: int
    calm_data: bytes
    act_tbl_payload: bytes
    act_bit_count: int
    act_data: bytes

    @property
    def header_bytes(self) -> int:
        return HEADER_SIZE + 2 * len(self.frame_ids)

    @property
    def total_table_bytes(self) -> int:
        return len(self.calm_tbl_payload) + len(self.act_tbl_payload)

    @property
    def total_data_bytes(self) -> int:
        return len(self.calm_data) + len(self.act_data)

    @property
    def total_wire_bytes(self) -> int:
        return (
            self.header_bytes
            + len(self.tree_payload)
            + len(self.calm_tbl_payload)
            + len(self.calm_data)
            + len(self.act_tbl_payload)
            + len(self.act_data)
        )


def compute_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def pack_pred_packet(pkt: PredBatchPacket) -> bytes:
    if len(pkt.frame_ids) != pkt.actual_frames:
        raise ValueError("len(frame_ids) != actual_frames")
    flags = (
        (pkt.act_update_mode & 0x03)
        | ((pkt.calm_update_mode & 0x03) << 2)
        | ((pkt.tree_ser_mode & 0x03) << 4)
        | (FLAG_USE_HUFFMAN if pkt.use_huffman else 0)
        | (FLAG_ESCAPE_SINGLETONS if pkt.escape_singletons else 0)
    )
    hdr = struct.pack(
        HEADER_FMT,
        MAGIC,
        pkt.packet_id,
        pkt.width,
        pkt.height,
        pkt.channels,
        pkt.bit_width,
        pkt.actual_frames,
        pkt.pass_type,
        pkt.predictor_id,
        pkt.stride,
        pkt.qt_mode,
        pkt.min_block,
        pkt.tol,
        flags,
        pkt.total_clip_frames,
        pkt.recon_crc32,
        len(pkt.tree_payload),
        len(pkt.calm_tbl_payload),
        pkt.calm_bit_count,
        len(pkt.calm_data),
        len(pkt.act_tbl_payload),
        pkt.act_bit_count,
        len(pkt.act_data),
    )
    fids = struct.pack(f">{pkt.actual_frames}H", *pkt.frame_ids)
    return b"".join((
        hdr,
        fids,
        pkt.tree_payload,
        pkt.calm_tbl_payload,
        pkt.calm_data,
        pkt.act_tbl_payload,
        pkt.act_data,
    ))


def unpack_pred_packet(raw: bytes) -> PredBatchPacket:
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"DHVP-pakke for kort: {len(raw)} < {HEADER_SIZE}")
    vals = struct.unpack_from(HEADER_FMT, raw, 0)
    (
        magic, pid, w, h, ch, bw, m, pass_type, pred_id, stride,
        qt_mode, min_block, tol, flags, total_frames, recon_crc,
        tree_len, c_tbl_len, c_bits, c_data_len,
        a_tbl_len, a_bits, a_data_len,
    ) = vals
    if magic != MAGIC:
        raise ValueError(f"Ugyldig DHVP magic: {magic!r}")
    pos = HEADER_SIZE
    fids_len = 2 * m
    fids = struct.unpack_from(f">{m}H", raw, pos)
    pos += fids_len
    expected = pos + tree_len + c_tbl_len + c_data_len + a_tbl_len + a_data_len
    if len(raw) != expected:
        raise ValueError(f"DHVP lengdefeil: fikk {len(raw)}, forventet {expected}")
    tree_payload = raw[pos : pos + tree_len]; pos += tree_len
    calm_tbl = raw[pos : pos + c_tbl_len]; pos += c_tbl_len
    calm_data = raw[pos : pos + c_data_len]; pos += c_data_len
    act_tbl = raw[pos : pos + a_tbl_len]; pos += a_tbl_len
    act_data = raw[pos : pos + a_data_len]
    return PredBatchPacket(
        packet_id=pid,
        width=w,
        height=h,
        channels=ch,
        bit_width=bw,
        actual_frames=m,
        pass_type=pass_type,
        predictor_id=pred_id,
        stride=stride,
        qt_mode=qt_mode,
        min_block=min_block,
        tol=tol,
        act_update_mode=flags & 0x03,
        calm_update_mode=(flags >> 2) & 0x03,
        tree_ser_mode=(flags >> 4) & 0x03,
        use_huffman=bool(flags & FLAG_USE_HUFFMAN),
        escape_singletons=bool(flags & FLAG_ESCAPE_SINGLETONS),
        total_clip_frames=total_frames,
        recon_crc32=recon_crc,
        frame_ids=fids,
        tree_payload=tree_payload,
        calm_tbl_payload=calm_tbl,
        calm_bit_count=c_bits,
        calm_data=calm_data,
        act_tbl_payload=act_tbl,
        act_bit_count=a_bits,
        act_data=act_data,
    )


def send_framed_message(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            return None
        c_len = len(chunk)
        mv[got : got + c_len] = chunk
        got += c_len
    return bytes(buf)


def recv_framed_message(sock: socket.socket) -> Optional[bytes]:
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    length = struct.unpack(">I", hdr)[0]
    return _recv_exact(sock, length)
