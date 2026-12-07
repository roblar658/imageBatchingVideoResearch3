"""
Batch-pakket Delta-Kanonisk Huffman-kode (DCH) for 8-, 16-, 32- og 64-bits symboler.

Kjerneidé (identisk med delta_huffman_video_natur, men nå i batches på k = bit_width // 8 bilder):
  - 8-bit  (k=1): word[i] = F0[i]
  - 16-bit (k=2): word[i] = F0[i] | (F1[i] << 8)
  - 32-bit (k=4): word[i] = F0[i] | (F1[i] << 8) | (F2[i] << 16) | (F3[i] << 24)
  - 64-bit (k=8): word[i] = sum_{j=0}^{7} (Fj[i] << (8 * j))

Støtter:
  - Lengdebegrenset kanonisk Huffman med eksakt heltalls-Kraft-budsjett:
      * 8-bit:  maks L_max = 15 bit (4-bit lengdefelt, kompakt 128 B full tabell)
      * 16/32/64-bit: maks L_max = 20 bit (5-bit lengdefelt, nødvendig fordi
        antall unike symboler i 128x96x3 = 36 864 > 2^15 = 32 768!)
  - Eksponentialglattet histogramminne (EMA) med dempet hukommelse (0.25 * ema >= 2).
  - Kostnadsstyrt 3-veis modusvalg per batch:
      * MODE_KEEP_PREV (0):    0 B tabell-payload hvis eksisterende kodebok dekker alt og er billigst.
      * MODE_DELTA_UPDATE (1): Sender kun endrede/nye/slettede symboler (varint-gap + prefiks-delta).
      * MODE_FULL_TABLE (2):   Full tabell (128 B tett for 8-bit; kompakt varint-gap/rå for 16/32/64-bit).
  - Valgfri hybrid escape-koding (escape_singletons=True):
      * Symboler som kun opptrer 1 gang (count == 1) legges IKKE i kodeboken,
        men sendes som ESCAPE-kodeord + rå k-byte verdi for å unngå ordbok-eksplosjon.
  - Rask direkte oppslagstabell (LUT) + kanonisk fallback som starter rett ved LUT_BITS.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

SUPPORTED_BIT_WIDTHS = (8, 16, 32, 64)

MODE_KEEP_PREV = 0
MODE_DELTA_UPDATE = 1
MODE_FULL_TABLE = 2

MODE_NAMES = {
    MODE_KEEP_PREV: "BEHOLDT (0 B)",
    MODE_DELTA_UPDATE: "DELTA-OPPDATERING",
    MODE_FULL_TABLE: "FULL TABELL (KEY)",
}

# Sentinel-symbol for singleton escape (alltid utenfor [0, 2^64 - 1])
ESCAPE_SYMBOL = -1


def max_code_bits_for_width(bit_width: int) -> int:
    return 15 if bit_width == 8 else 20


def len_field_bits_for_width(bit_width: int) -> int:
    return 4 if bit_width == 8 else 5


def lut_bits_for_width(bit_width: int) -> int:
    # 8-bit beholder eksakt 10-bit LUT; bredere ord bruker 12-bit LUT for rask dekoding
    return 10 if bit_width == 8 else 12


# =====================================================================
# Bit-pakking og utpakking av k 8-bits bilder til 8k-bits heltall
# =====================================================================

def pack_frames_to_words(frames: Sequence[bytes], bit_width: int) -> List[int]:
    """
    Pakker k = bit_width // 8 påfølgende 8-bits bilder til én liste av 8k-bits heltall.
    Bilde 0 ligger i bit [0..7], bilde 1 i bit [8..15], ..., bilde j i bit [8j..8j+7].
    Dersom len(frames) < k (siste del-batch), fylles øvre byte-baner med 0.
    """
    if bit_width not in SUPPORTED_BIT_WIDTHS:
        raise ValueError(f"Ustøttet bit_width={bit_width}, forventet en av {SUPPORTED_BIT_WIDTHS}")
    if not frames:
        return []
    k = bit_width // 8
    if len(frames) > k:
        raise ValueError(f"For mange bilder ({len(frames)}) for {bit_width}-bit batch (maks {k})")
    n = len(frames[0])
    for f in frames:
        if len(f) != n:
            raise ValueError("Alle bilder i en batch må ha identisk bytelengde")

    if k == 1:
        return list(frames[0])

    if _HAS_NUMPY:
        dtype_map = {16: np.uint16, 32: np.uint32, 64: np.uint64}
        dt = dtype_map[bit_width]
        acc = np.zeros(n, dtype=dt)
        for j, fb in enumerate(frames):
            lane = np.frombuffer(fb, dtype=np.uint8).astype(dt)
            if j == 0:
                acc |= lane
            else:
                acc |= np.left_shift(lane, dt(8 * j))
        return acc.tolist()

    # Ren Python fallback
    out = [0] * n
    for j, fb in enumerate(frames):
        shift = 8 * j
        if shift == 0:
            for i in range(n):
                out[i] = fb[i]
        else:
            for i in range(n):
                out[i] |= fb[i] << shift
    return out


def unpack_words_to_frames(
    words: Sequence[int], bit_width: int, actual_frames: Optional[int] = None
) -> List[bytes]:
    """
    Pakker ut 8k-bits heltall tilbake til actual_frames (standard k = bit_width // 8)
    tapsfrie 8-bits bilder.
    """
    if bit_width not in SUPPORTED_BIT_WIDTHS:
        raise ValueError(f"Ustøttet bit_width={bit_width}")
    k = bit_width // 8
    count = k if actual_frames is None else actual_frames
    if not (0 <= count <= k):
        raise ValueError(f"Ugyldig actual_frames={count} for {bit_width}-bit (maks {k})")
    if count == 0:
        return []
    n = len(words)
    if k == 1:
        return [bytes(words)]

    if _HAS_NUMPY:
        dtype_map = {16: np.uint16, 32: np.uint32, 64: np.uint64}
        dt = dtype_map[bit_width]
        arr = np.array(words, dtype=dt)
        res: List[bytes] = []
        for j in range(count):
            if j == 0:
                lane = (arr & dt(0xFF)).astype(np.uint8)
            else:
                lane = (np.right_shift(arr, dt(8 * j)) & dt(0xFF)).astype(np.uint8)
            res.append(lane.tobytes())
        return res

    res = []
    for j in range(count):
        shift = 8 * j
        buf = bytearray(n)
        if shift == 0:
            for i, w in enumerate(words):
                buf[i] = w & 0xFF
        else:
            for i, w in enumerate(words):
                buf[i] = (w >> shift) & 0xFF
        res.append(bytes(buf))
    return res


def compute_sparse_histogram(words: Sequence[int], bit_width: int) -> Dict[int, int]:
    """Beregner eksakt glissent histogram {symbol: frekvens}."""
    if not words:
        return {}
    if _HAS_NUMPY and bit_width in (16, 32, 64):
        dtype_map = {16: np.uint16, 32: np.uint32, 64: np.uint64}
        arr = np.asarray(words, dtype=dtype_map[bit_width])
        uniq, cnts = np.unique(arr, return_counts=True)
        return dict(zip(uniq.tolist(), cnts.tolist()))
    return dict(Counter(words))


def compute_entropy_sparse(hist: Dict[int, int]) -> float:
    """Beregner Shannon-entropi H(X) i bit per (8k-bits) symbol."""
    total = sum(hist.values())
    if total == 0:
        return 0.0
    inv = 1.0 / total
    h = 0.0
    for c in hist.values():
        if c > 0:
            p = c * inv
            h -= p * math.log2(p)
    return h


def kraft_sum_sparse(lengths: Dict[int, int]) -> float:
    """Beregner Kraft-McMillan-summen sum(2^-L_s) for alle aktive symboler."""
    total = 0.0
    for l in lengths.values():
        if l > 0:
            total += math.ldexp(1.0, -l)
    return total


def build_length_limited_lengths_sparse(
    weights: Dict[int, int], max_bits: int
) -> Dict[int, int]:
    """
    Bygger lengdebegrensede Huffman-kodelengder (1..max_bits) for alle symboler
    med vekt > 0, ved bruk av eksakt heltalls-Kraft-budsjett W = 2^max_bits.
    """
    active = [(w, s) for s, w in weights.items() if w > 0]
    k = len(active)
    if k == 0:
        return {}
    if k == 1:
        return {active[0][1]: 1}
    if k > (1 << max_bits):
        raise ValueError(
            f"Kan ikke bygge prefikskode: {k} unike symboler > 2^{max_bits} = {1 << max_bits}"
        )

    # Sorter deterministisk og tilordne kompakte node-indekser 0..k-1
    active.sort(key=lambda t: t[1])  # stigende symbol-ID
    syms = [s for _, s in active]
    heap: List[Tuple[int, int, int]] = [(w, 0, idx) for idx, (w, _) in enumerate(active)]
    heapq.heapify(heap)

    left_child: List[int] = []
    right_child: List[int] = []
    next_node = k

    while len(heap) > 1:
        w1, h1, n1 = heapq.heappop(heap)
        w2, h2, n2 = heapq.heappop(heap)
        left_child.append(n1)
        right_child.append(n2)
        h = (h1 if h1 > h2 else h2) + 1
        heapq.heappush(heap, (w1 + w2, h, next_node))
        next_node += 1

    root = heap[0][2]
    node_lens = [0] * k
    stack = [(root, 0)]
    max_depth = 0
    while stack:
        node, depth = stack.pop()
        if node < k:
            node_lens[node] = depth
            if depth > max_depth:
                max_depth = depth
        else:
            off = node - k
            stack.append((left_child[off], depth + 1))
            stack.append((right_child[off], depth + 1))

    if max_depth <= max_bits:
        return {syms[i]: node_lens[i] for i in range(k)}

    # Eksakt heltalls-Kraft-budsjett W = 2^max_bits
    budget = 1 << max_bits
    kraft_int = 0
    for i in range(k):
        if node_lens[i] > max_bits:
            node_lens[i] = max_bits
        kraft_int += 1 << (max_bits - node_lens[i])

    # Sorter etter stigende (vekt, symbol) for deterministisk justering
    order_asc = sorted(range(k), key=lambda i: (active[i][0], syms[i]))

    # Steg 1: Fjern Kraft-overløp ved å forlenge sjeldneste symboler
    while kraft_int > budget:
        changed = False
        for i in order_asc:
            l = node_lens[i]
            if l < max_bits:
                node_lens[i] = l + 1
                kraft_int -= 1 << (max_bits - (l + 1))
                changed = True
                if kraft_int <= budget:
                    break
        if not changed:
            break

    # Steg 2: Fyll opp ledig Kraft-kapasitet ved å forkorte hyppigste symboler
    order_desc = order_asc[::-1]
    while kraft_int < budget:
        improved = False
        for i in order_desc:
            l = node_lens[i]
            if l > 1:
                add_cost = 1 << (max_bits - l)
                if kraft_int + add_cost <= budget:
                    node_lens[i] = l - 1
                    kraft_int += add_cost
                    improved = True
                    if kraft_int == budget:
                        break
        if not improved:
            break

    return {syms[i]: node_lens[i] for i in range(k)}


# =====================================================================
# Kanonisk kodebok for glisne 8/16/32/64-bits alfabeter
# =====================================================================

class SparseCanonicalCodebook:
    """
    Deterministisk kanonisk Huffman-kodebok fra glissent lengdekart {sym: len}.
    Støtter ESCAPE_SYMBOL (-1) i hybrid singleton-escape-modus.
    """

    __slots__ = (
        "bit_width",
        "max_bits",
        "lut_bits",
        "lut_size",
        "lut_mask",
        "lengths",
        "codes",
        "max_len",
        "active_count",
        "lut_sym",
        "lut_len",
        "first_code",
        "first_index",
        "ordered_syms",
        "has_escape",
    )

    def __init__(self, lengths: Dict[int, int], bit_width: int) -> None:
        self.bit_width = bit_width
        self.max_bits = max_code_bits_for_width(bit_width)
        self.lut_bits = lut_bits_for_width(bit_width)
        self.lut_size = 1 << self.lut_bits
        self.lut_mask = self.lut_size - 1
        self.lengths: Dict[int, int] = {s: l for s, l in lengths.items() if l > 0}
        self.codes: Dict[int, int] = {}
        self.max_len = 0
        self.active_count = len(self.lengths)
        self.lut_sym: List[int] = [0] * self.lut_size
        self.lut_len: List[int] = [0] * self.lut_size
        self.first_code: List[int] = [0] * (self.max_bits + 2)
        self.first_index: List[int] = [0] * (self.max_bits + 2)
        self.ordered_syms: List[int] = []
        self.has_escape = ESCAPE_SYMBOL in self.lengths
        self._build()

    def _build(self) -> None:
        if self.active_count == 0:
            return
        max_b = self.max_bits
        lut_b = self.lut_bits
        bl_count = [0] * (max_b + 1)
        max_len = 0
        sorted_items = sorted(self.lengths.items(), key=lambda kv: kv[0])
        for _, l in sorted_items:
            bl_count[l] += 1
            if l > max_len:
                max_len = l
        self.max_len = max_len

        next_code = [0] * (max_b + 2)
        code = 0
        for bits in range(1, max_b + 1):
            code = (code + bl_count[bits - 1]) << 1
            next_code[bits] = code
            self.first_code[bits] = code

        offsets = [0] * (max_b + 2)
        idx = 0
        for bits in range(1, max_b + 1):
            self.first_index[bits] = idx
            offsets[bits] = idx
            idx += bl_count[bits]
        self.first_index[max_b + 1] = idx

        ordered = [0] * self.active_count
        codes = self.codes
        lut_sym = self.lut_sym
        lut_len = self.lut_len

        for sym, l in sorted_items:
            c = next_code[l]
            next_code[l] = c + 1
            codes[sym] = c
            o = offsets[l]
            ordered[o] = sym
            offsets[l] = o + 1
            if l <= lut_b:
                shift = lut_b - l
                start = c << shift
                span = 1 << shift
                lut_sym[start : start + span] = [sym] * span
                lut_len[start : start + span] = [l] * span

        self.ordered_syms = ordered

    def can_encode_histogram(self, hist: Dict[int, int]) -> bool:
        if self.has_escape:
            return True
        lengths = self.lengths
        for s, c in hist.items():
            if c > 0 and s not in lengths:
                return False
        return True

    def bit_cost_for_histogram(self, hist: Dict[int, int]) -> int:
        lengths = self.lengths
        esc_len = lengths.get(ESCAPE_SYMBOL, 0)
        bw = self.bit_width
        total = 0
        for s, c in hist.items():
            if c <= 0:
                continue
            l = lengths.get(s, 0)
            if l > 0:
                total += c * l
            elif esc_len > 0:
                total += c * (esc_len + bw)
            else:
                return -1
        return total

    def encode(self, words: Sequence[int]) -> Tuple[bytes, int]:
        codes = self.codes
        lengths = self.lengths
        bw = self.bit_width
        has_esc = self.has_escape
        esc_code = codes.get(ESCAPE_SYMBOL, 0)
        esc_len = lengths.get(ESCAPE_SYMBOL, 0)

        out = bytearray()
        buf = 0
        nbits = 0
        total_bits = 0

        if not has_esc:
            for w in words:
                l = lengths[w]
                buf = (buf << l) | codes[w]
                nbits += l
                total_bits += l
                if nbits >= 32:
                    nbits -= 32
                    val = (buf >> nbits) & 0xFFFFFFFF
                    out.append((val >> 24) & 0xFF)
                    out.append((val >> 16) & 0xFF)
                    out.append((val >> 8) & 0xFF)
                    out.append(val & 0xFF)
                    buf &= (1 << nbits) - 1
        else:
            mask_w = (1 << bw) - 1
            for w in words:
                l = lengths.get(w, 0)
                if l > 0:
                    buf = (buf << l) | codes[w]
                    nbits += l
                    total_bits += l
                else:
                    buf = (buf << esc_len) | esc_code
                    buf = (buf << bw) | (w & mask_w)
                    add = esc_len + bw
                    nbits += add
                    total_bits += add
                while nbits >= 32:
                    nbits -= 32
                    val = (buf >> nbits) & 0xFFFFFFFF
                    out.append((val >> 24) & 0xFF)
                    out.append((val >> 16) & 0xFF)
                    out.append((val >> 8) & 0xFF)
                    out.append(val & 0xFF)
                    buf &= (1 << nbits) - 1

        while nbits >= 8:
            nbits -= 8
            out.append((buf >> nbits) & 0xFF)
            buf &= (1 << nbits) - 1
        if nbits > 0:
            out.append((buf << (8 - nbits)) & 0xFF)
        return bytes(out), total_bits

    def decode(self, payload: bytes, bit_count: int, expected_words: int) -> List[int]:
        if expected_words == 0:
            return []

        out = [0] * expected_words
        lut_b = self.lut_bits
        lut_mask = self.lut_mask
        max_b = self.max_bits
        lut_sym = self.lut_sym
        lut_len = self.lut_len
        first_code = self.first_code
        first_index = self.first_index
        ordered_syms = self.ordered_syms
        bw = self.bit_width
        mask_w = (1 << bw) - 1
        has_esc = self.has_escape

        data_len = len(payload)
        byte_pos = 0
        buf = 0
        nbits = 0
        out_pos = 0
        refill_target = max(24, max_b)

        while out_pos < expected_words:
            while nbits < refill_target and byte_pos < data_len:
                buf = (buf << 8) | payload[byte_pos]
                byte_pos += 1
                nbits += 8

            if nbits >= lut_b:
                peek = (buf >> (nbits - lut_b)) & lut_mask
            else:
                peek = (buf << (lut_b - nbits)) & lut_mask

            l = lut_len[peek]
            if l > 0:
                sym = lut_sym[peek]
                nbits -= l
                buf &= (1 << nbits) - 1
            else:
                # Start rett etter allerede peekede lut_b bit!
                if nbits < lut_b:
                    raise ValueError("Uventet slutt på Huffman-bitstrøm")
                code = peek
                nbits -= lut_b
                buf &= (1 << nbits) - 1
                cur_len = lut_b
                sym = -2
                while cur_len < max_b:
                    if nbits == 0:
                        if byte_pos < data_len:
                            buf = payload[byte_pos]
                            byte_pos += 1
                            nbits = 8
                        else:
                            raise ValueError("Uventet slutt på Huffman-bitstrøm")
                    nbits -= 1
                    bit = (buf >> nbits) & 1
                    buf &= (1 << nbits) - 1
                    code = (code << 1) | bit
                    cur_len += 1
                    cnt = first_index[cur_len + 1] - first_index[cur_len]
                    if cnt > 0:
                        off = code - first_code[cur_len]
                        if 0 <= off < cnt:
                            sym = ordered_syms[first_index[cur_len] + off]
                            break
                if sym == -2:
                    raise ValueError("Ugyldig kanonisk Huffman-kode i bitstrøm")

            if has_esc and sym == ESCAPE_SYMBOL:
                while nbits < bw:
                    if byte_pos >= data_len:
                        raise ValueError("Uventet slutt på escape-literal i bitstrøm")
                    buf = (buf << 8) | payload[byte_pos]
                    byte_pos += 1
                    nbits += 8
                nbits -= bw
                sym = (buf >> nbits) & mask_w
                buf &= (1 << nbits) - 1

            out[out_pos] = sym
            out_pos += 1

        return out


# =====================================================================
# Bit-skriver / leser & serialisering av fulle og delta-kodede tabeller
# =====================================================================

class _BitWriter:
    __slots__ = ("_out", "_buf", "_nbits")

    def __init__(self) -> None:
        self._out = bytearray()
        self._buf = 0
        self._nbits = 0

    def write(self, value: int, bits: int) -> None:
        if bits <= 0:
            return
        self._buf = (self._buf << bits) | (value & ((1 << bits) - 1))
        self._nbits += bits
        while self._nbits >= 8:
            self._nbits -= 8
            self._out.append((self._buf >> self._nbits) & 0xFF)
            self._buf &= (1 << self._nbits) - 1

    def write_varint_uleb(self, value: int) -> None:
        """Skriver usignert heltall med 7-bit + fortsettelsesbit (LEB128)."""
        while True:
            chunk = value & 0x7F
            value >>= 7
            if value:
                self.write(chunk | 0x80, 8)
            else:
                self.write(chunk, 8)
                break

    def write_gap_8bit(self, gap: int) -> None:
        if gap < 4:
            self.write(0, 1)
            self.write(gap, 2)
        elif gap < 20:
            self.write(0b10, 2)
            self.write(gap - 4, 4)
        else:
            self.write(0b11, 2)
            self.write(gap, 8)

    def write_gap_sparse(self, gap: int) -> None:
        """Kompakt prefikskodet symbol-gap for 16/32/64-bits glisne nøkler."""
        if gap < 4:
            self.write(0, 1)
            self.write(gap, 2)
        elif gap < 20:
            self.write(0b10, 2)
            self.write(gap - 4, 4)
        elif gap < 276:
            self.write(0b110, 3)
            self.write(gap - 20, 8)
        else:
            self.write(0b111, 3)
            self.write_varint_uleb(gap - 276)

    def write_len_delta(self, diff: int, new_l: int, len_bits: int) -> None:
        if diff == 1:
            self.write(0b00, 2)
        elif diff == -1:
            self.write(0b01, 2)
        elif diff == 2:
            self.write(0b100, 3)
        elif diff == -2:
            self.write(0b101, 3)
        else:
            self.write(0b11, 2)
            self.write(new_l, len_bits)

    def finish(self) -> bytes:
        if self._nbits > 0:
            self._out.append((self._buf << (8 - self._nbits)) & 0xFF)
            self._buf = 0
            self._nbits = 0
        return bytes(self._out)


class _BitReader:
    __slots__ = ("_data", "_pos", "_buf", "_nbits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._buf = 0
        self._nbits = 0

    def read(self, bits: int) -> int:
        if bits <= 0:
            return 0
        while self._nbits < bits:
            if self._pos >= len(self._data):
                raise ValueError("Uventet slutt på tabell-payload")
            self._buf = (self._buf << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8
        self._nbits -= bits
        val = (self._buf >> self._nbits) & ((1 << bits) - 1)
        self._buf &= (1 << self._nbits) - 1
        return val

    def read_varint_uleb(self) -> int:
        val = 0
        shift = 0
        while True:
            b = self.read(8)
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val
            shift += 7

    def read_gap_8bit(self) -> int:
        if self.read(1) == 0:
            return self.read(2)
        if self.read(1) == 0:
            return self.read(4) + 4
        return self.read(8)

    def read_gap_sparse(self) -> int:
        if self.read(1) == 0:
            return self.read(2)
        if self.read(1) == 0:
            return self.read(4) + 4
        if self.read(1) == 0:
            return self.read(8) + 20
        return self.read_varint_uleb() + 276

    def read_len_delta(self, old_l: int, len_bits: int) -> int:
        tag = self.read(2)
        if tag == 0b00:
            return old_l + 1
        if tag == 0b01:
            return old_l - 1
        if tag == 0b10:
            return old_l + (2 if self.read(1) == 0 else -2)
        return self.read(len_bits)


def pack_full_table(lengths: Dict[int, int], bit_width: int) -> bytes:
    """
    Serialiserer komplett kodetabell tapsfritt:
      - 8-bit uten escape: eksakt 128 B (256 * 4 bit), identisk med original DCH.
      - 8-bit med escape:  1 B header (1-bit flag + 4-bit esc_len) + 128 B.
      - 16/32/64-bit:      velger den minste av (0) varint-gap + 5-bit lengde
                           og (1) rå bit_width-bit symbol + 5-bit lengde.
    """
    esc_len = lengths.get(ESCAPE_SYMBOL, 0)
    if bit_width == 8 and esc_len == 0:
        out = bytearray(128)
        for i in range(0, 256, 2):
            l0 = lengths.get(i, 0) & 0x0F
            l1 = lengths.get(i + 1, 0) & 0x0F
            out[i >> 1] = (l0 << 4) | l1
        return bytes(out)

    len_bits = len_field_bits_for_width(bit_width)
    items = sorted((s, l) for s, l in lengths.items() if s >= 0 and l > 0)
    count = len(items)

    # Alternativ 0: sortert gap-koding
    bw0 = _BitWriter()
    bw0.write(0, 1)  # submode 0 = gap
    bw0.write(1 if esc_len > 0 else 0, 1)
    if esc_len > 0:
        bw0.write(esc_len, len_bits)
    bw0.write_varint_uleb(count)
    prev = -1
    for s, l in items:
        gap = s - prev - 1
        prev = s
        if bit_width == 8:
            bw0.write_gap_8bit(gap)
        else:
            bw0.write_gap_sparse(gap)
        bw0.write(l, len_bits)
    b0 = bw0.finish()

    if bit_width == 8:
        # Også sammenlign mot tett 129 B for 8-bit med escape
        dense = bytearray(129)
        dense[0] = 0x80 | (esc_len & 0x0F)
        for i in range(0, 256, 2):
            dense[1 + (i >> 1)] = ((lengths.get(i, 0) & 0x0F) << 4) | (lengths.get(i + 1, 0) & 0x0F)
        return bytes(dense) if (len(dense) <= len(b0) or len(b0) == 128) else b0

    # Alternativ 1: rå fixed-width nøkkel + len_bits (slår varint når gapene er enorme 64-bit)
    raw_est_bytes = 1 + 5 + ((count * (bit_width + len_bits) + 7) >> 3)
    if len(b0) <= raw_est_bytes:
        return b0

    bw1 = _BitWriter()
    bw1.write(1, 1)  # submode 1 = rå symboler
    bw1.write(1 if esc_len > 0 else 0, 1)
    if esc_len > 0:
        bw1.write(esc_len, len_bits)
    bw1.write_varint_uleb(count)
    for s, l in items:
        bw1.write(s, bit_width)
        bw1.write(l, len_bits)
    b1 = bw1.finish()
    return b1 if len(b1) < len(b0) else b0


def unpack_full_table(payload: bytes, bit_width: int) -> Dict[int, int]:
    if bit_width == 8 and len(payload) == 128:
        out: Dict[int, int] = {}
        for i in range(128):
            b = payload[i]
            l0 = (b >> 4) & 0x0F
            l1 = b & 0x0F
            if l0:
                out[i << 1] = l0
            if l1:
                out[(i << 1) + 1] = l1
        return out

    if bit_width == 8 and len(payload) == 129 and (payload[0] & 0x80):
        out = {}
        esc_l = payload[0] & 0x0F
        if esc_l > 0:
            out[ESCAPE_SYMBOL] = esc_l
        for i in range(128):
            b = payload[1 + i]
            l0 = (b >> 4) & 0x0F
            l1 = b & 0x0F
            if l0:
                out[i << 1] = l0
            if l1:
                out[(i << 1) + 1] = l1
        return out

    len_bits = len_field_bits_for_width(bit_width)
    br = _BitReader(payload)
    submode = br.read(1)
    has_esc = br.read(1)
    out = {}
    if has_esc:
        out[ESCAPE_SYMBOL] = br.read(len_bits)
    count = br.read_varint_uleb()
    if submode == 0:
        prev = -1
        for _ in range(count):
            gap = br.read_gap_8bit() if bit_width == 8 else br.read_gap_sparse()
            sym = prev + 1 + gap
            prev = sym
            out[sym] = br.read(len_bits)
    else:
        for _ in range(count):
            sym = br.read(bit_width)
            out[sym] = br.read(len_bits)
    return out


def encode_delta_table(
    prev_lengths: Dict[int, int],
    new_lengths: Dict[int, int],
    bit_width: int,
    escape_mode: bool = False,
) -> Tuple[bytes, int]:
    """
    Koder kun endringene mellom prev_lengths og new_lengths (inkludert slettede -> 0).
    Returnerer (delta_bytes, changed_symbol_count).
    """
    len_bits = len_field_bits_for_width(bit_width)
    old_esc = prev_lengths.get(ESCAPE_SYMBOL, 0)
    new_esc = new_lengths.get(ESCAPE_SYMBOL, 0)
    esc_changed = old_esc != new_esc

    # Finn alle endrede ikke-negative symboler i stigende rekkefølge
    all_keys = set(prev_lengths.keys()) | set(new_lengths.keys())
    all_keys.discard(ESCAPE_SYMBOL)
    changes: List[Tuple[int, int, int]] = []
    for s in sorted(all_keys):
        ol = prev_lengths.get(s, 0)
        nl = new_lengths.get(s, 0)
        if ol != nl:
            changes.append((s, ol, nl))

    total_changes = len(changes) + (1 if esc_changed else 0)
    if total_changes == 0:
        return b"", 0

    if bit_width == 8 and not escape_mode:
        # Eksakt identisk bitformat som original delta_huffman_video_natur!
        bw = _BitWriter()
        bw.write(len(changes) - 1, 8)
        prev_sym = -1
        for sym, ol, nl in changes:
            bw.write_gap_8bit(sym - prev_sym - 1)
            prev_sym = sym
            bw.write_len_delta(nl - ol, nl, 4)
        return bw.finish(), total_changes

    bw = _BitWriter()
    bw.write(1 if esc_changed else 0, 1)
    if esc_changed:
        bw.write(new_esc, len_bits)
    bw.write_varint_uleb(len(changes))
    prev_sym = -1
    for sym, ol, nl in changes:
        gap = sym - prev_sym - 1
        prev_sym = sym
        if bit_width == 8:
            bw.write_gap_8bit(gap)
        else:
            bw.write_gap_sparse(gap)
        bw.write_len_delta(nl - ol, nl, len_bits)
    return bw.finish(), total_changes


def decode_delta_table(
    prev_lengths: Dict[int, int],
    delta_payload: bytes,
    bit_width: int,
    has_escape_mode: bool,
) -> Tuple[Dict[int, int], int]:
    updated = dict(prev_lengths)
    if not delta_payload:
        return updated, 0

    len_bits = len_field_bits_for_width(bit_width)
    if bit_width == 8 and not has_escape_mode:
        br = _BitReader(delta_payload)
        count = br.read(8) + 1
        prev_sym = -1
        for _ in range(count):
            sym = prev_sym + 1 + br.read_gap_8bit()
            prev_sym = sym
            ol = updated.get(sym, 0)
            nl = br.read_len_delta(ol, 4)
            if nl > 0:
                updated[sym] = nl
            else:
                updated.pop(sym, None)
        return updated, count

    br = _BitReader(delta_payload)
    esc_changed = br.read(1)
    chg_count = 0
    if esc_changed:
        new_esc = br.read(len_bits)
        if new_esc > 0:
            updated[ESCAPE_SYMBOL] = new_esc
        else:
            updated.pop(ESCAPE_SYMBOL, None)
        chg_count += 1
    count = br.read_varint_uleb()
    prev_sym = -1
    for _ in range(count):
        gap = br.read_gap_8bit() if bit_width == 8 else br.read_gap_sparse()
        sym = prev_sym + 1 + gap
        prev_sym = sym
        ol = updated.get(sym, 0)
        nl = br.read_len_delta(ol, len_bits)
        if nl > 0:
            updated[sym] = nl
        else:
            updated.pop(sym, None)
    return updated, chg_count + count


# =====================================================================
# Encoder & Decoder per batch
# =====================================================================

@dataclass
class BatchEncodeResult:
    bit_width: int
    update_mode: int
    delta_payload: bytes
    compressed_data: bytes
    bit_count: int
    word_count: int
    raw_bytes: int
    unique_symbols: int
    singleton_count: int
    escaped_occurrences: int
    entropy_bits_per_word: float
    entropy_bits_per_byte: float
    avg_len_bits_per_word: float
    avg_len_bits_per_byte: float
    full_table_bytes: int
    delta_candidate_bytes: int
    pure_single_batch_total_bytes: int
    changed_symbol_count: int
    active_symbol_count: int
    kraft_value: float


@dataclass
class BatchDecodeResult:
    words: List[int]
    update_mode: int
    changed_symbol_count: int
    active_symbol_count: int
    kraft_value: float
    avg_len_bits_per_word: float


class BatchDeltaHuffmanEncoder:
    """
    Generalisert Delta-Kanonisk Huffman-koder for 8-, 16-, 32- og 64-bits
    batch-pakkede videobilder.
    """

    def __init__(
        self,
        bit_width: int = 8,
        stability: float = 0.35,
        escape_singletons: bool = False,
        min_dict_freq: int = 2,
    ) -> None:
        if bit_width not in SUPPORTED_BIT_WIDTHS:
            raise ValueError(f"Ustøttet bit_width={bit_width}")
        self.bit_width = bit_width
        self.frames_per_batch = bit_width // 8
        self.max_bits = max_code_bits_for_width(bit_width)
        self.stability = max(0.0, min(0.95, stability))
        self.escape_singletons = escape_singletons
        self.min_dict_freq = max(2, min_dict_freq)
        self.reset()

    def reset(self) -> None:
        self.prev_lengths: Dict[int, int] = {}
        self.prev_codebook: Optional[SparseCanonicalCodebook] = None
        self.ema_hist: Dict[int, float] = {}
        self.batch_count: int = 0

    def _build_weights(self, hist: Dict[int, int]) -> Tuple[Dict[int, int], int]:
        """Oppdaterer EMA-historikk og bygger heltallsvekter (evt. med ESCAPE)."""
        alpha = self.stability
        one_minus = 1.0 - alpha

        if self.batch_count == 0 or alpha <= 0.0:
            self.ema_hist = {s: float(c) for s, c in hist.items() if c > 0}
            raw_weights = {s: c for s, c in hist.items() if c > 0}
        else:
            new_ema: Dict[int, float] = {}
            raw_weights = {}
            # Oppdater alle symboler i forrige EMA (prune svake inaktive for minne/fart)
            for s, prev_val in self.ema_hist.items():
                cur = hist.get(s, 0)
                if cur > 0:
                    ev = alpha * prev_val + one_minus * cur
                    new_ema[s] = ev
                    w = int(round(ev))
                    raw_weights[s] = w if w > 0 else 1
                else:
                    ev = alpha * prev_val
                    mem_w = int(round(ev * 0.25))
                    if mem_w >= 2:
                        new_ema[s] = ev
                        raw_weights[s] = mem_w
            # Legg til helt nye symboler i gjeldende batch
            for s, cur in hist.items():
                if cur > 0 and s not in new_ema:
                    ev = one_minus * cur
                    new_ema[s] = ev
                    w = int(round(ev))
                    raw_weights[s] = w if w > 0 else 1
            self.ema_hist = new_ema

        if not self.escape_singletons:
            return raw_weights, 0

        # Hybrid escape: flytt lavfrekvente symboler (< min_dict_freq i gjeldende batch
        # og uten sterk historikk) til ESCAPE_SYMBOL så kodeboken ikke eksploderer!
        thresh = self.min_dict_freq
        filtered: Dict[int, int] = {}
        esc_weight = 0
        escaped_occ = 0
        for s, w in raw_weights.items():
            cur = hist.get(s, 0)
            if cur >= thresh or (cur > 0 and s in self.prev_lengths) or (cur == 0 and w >= thresh * 2):
                filtered[s] = w
            elif cur > 0:
                esc_weight += cur
                escaped_occ += cur
        if esc_weight > 0:
            filtered[ESCAPE_SYMBOL] = esc_weight
        return filtered, escaped_occ

    def encode_words(
        self,
        words: Sequence[int],
        actual_raw_bytes: Optional[int] = None,
        compute_baseline: bool = True,
    ) -> BatchEncodeResult:
        bw = self.bit_width
        k = self.frames_per_batch
        word_count = len(words)
        raw_bytes = word_count * k if actual_raw_bytes is None else actual_raw_bytes

        hist = compute_sparse_histogram(words, bw)
        unique_syms = len(hist)
        singletons = sum(1 for c in hist.values() if c == 1)
        ent_word = compute_entropy_sparse(hist)
        ent_byte = (ent_word * word_count / raw_bytes) if raw_bytes > 0 else 0.0

        weights, escaped_occ = self._build_weights(hist)
        cand_lengths = build_length_limited_lengths_sparse(weights, self.max_bits)
        cand_cb = SparseCanonicalCodebook(cand_lengths, bw)
        cand_bits = cand_cb.bit_cost_for_histogram(hist)
        cand_data_bytes = (cand_bits + 7) >> 3

        full_bytes = pack_full_table(cand_lengths, bw)
        delta_bytes, changes = encode_delta_table(
            self.prev_lengths, cand_lengths, bw, escape_mode=self.escape_singletons
        )

        # Baseline: ren enkelt-batch full tabell uten EMA (kan hoppes over for 2x fart)
        if not compute_baseline or (self.stability <= 0.0 and not self.escape_singletons):
            pure_total = len(full_bytes) + cand_data_bytes
        else:
            pure_lens = build_length_limited_lengths_sparse(hist, self.max_bits)
            pure_cb = SparseCanonicalCodebook(pure_lens, bw)
            pure_bits = pure_cb.bit_cost_for_histogram(hist)
            pure_tbl = pack_full_table(pure_lens, bw)
            pure_total = len(pure_tbl) + ((pure_bits + 7) >> 3)

        can_keep = (
            self.prev_codebook is not None
            and self.prev_codebook.can_encode_histogram(hist)
        )
        cost_delta = len(delta_bytes) + cand_data_bytes
        cost_full = len(full_bytes) + cand_data_bytes

        if self.batch_count == 0:
            if len(delta_bytes) < len(full_bytes):
                mode, payload, cb, chg = MODE_DELTA_UPDATE, delta_bytes, cand_cb, changes
            else:
                mode, payload, cb, chg = MODE_FULL_TABLE, full_bytes, cand_cb, changes
        else:
            cost_keep = -1
            if can_keep and self.prev_codebook is not None:
                prev_bits = self.prev_codebook.bit_cost_for_histogram(hist)
                cost_keep = (prev_bits + 7) >> 3

            if changes == 0 and can_keep:
                mode, payload, cb, chg = MODE_KEEP_PREV, b"", self.prev_codebook, 0  # type: ignore[assignment]
            elif can_keep and cost_keep <= cost_delta and cost_keep <= cost_full:
                mode, payload, cb, chg = MODE_KEEP_PREV, b"", self.prev_codebook, 0  # type: ignore[assignment]
            elif len(delta_bytes) <= len(full_bytes):
                mode, payload, cb, chg = MODE_DELTA_UPDATE, delta_bytes, cand_cb, changes
            else:
                mode, payload, cb, chg = MODE_FULL_TABLE, full_bytes, cand_cb, changes

        compressed, bit_count = cb.encode(words)
        self.prev_lengths = dict(cb.lengths)
        self.prev_codebook = cb
        self.batch_count += 1

        avg_word = (bit_count / word_count) if word_count > 0 else 0.0
        avg_byte = (bit_count / raw_bytes) if raw_bytes > 0 else 0.0

        return BatchEncodeResult(
            bit_width=bw,
            update_mode=mode,
            delta_payload=payload,
            compressed_data=compressed,
            bit_count=bit_count,
            word_count=word_count,
            raw_bytes=raw_bytes,
            unique_symbols=unique_syms,
            singleton_count=singletons,
            escaped_occurrences=escaped_occ,
            entropy_bits_per_word=ent_word,
            entropy_bits_per_byte=ent_byte,
            avg_len_bits_per_word=avg_word,
            avg_len_bits_per_byte=avg_byte,
            full_table_bytes=len(full_bytes),
            delta_candidate_bytes=len(delta_bytes),
            pure_single_batch_total_bytes=pure_total,
            changed_symbol_count=chg,
            active_symbol_count=cb.active_count,
            kraft_value=kraft_sum_sparse(cb.lengths),
        )


class BatchDeltaHuffmanDecoder:
    """Klient-side Delta-Kanonisk Huffman-dekoder for 8/16/32/64-bits batches."""

    def __init__(self, bit_width: int = 8, escape_singletons: bool = False) -> None:
        if bit_width not in SUPPORTED_BIT_WIDTHS:
            raise ValueError(f"Ustøttet bit_width={bit_width}")
        self.bit_width = bit_width
        self.escape_singletons = escape_singletons
        self.reset()

    def reset(self) -> None:
        self.current_lengths: Dict[int, int] = {}
        self.codebook: Optional[SparseCanonicalCodebook] = None
        self.batch_count: int = 0

    def decode_words(
        self,
        update_mode: int,
        delta_payload: bytes,
        compressed_data: bytes,
        bit_count: int,
        expected_words: int,
    ) -> BatchDecodeResult:
        bw = self.bit_width
        if update_mode == MODE_KEEP_PREV:
            if self.codebook is None:
                raise RuntimeError("Mottok MODE_KEEP_PREV uten eksisterende kodebok")
            cb = self.codebook
            chg = 0
        elif update_mode == MODE_DELTA_UPDATE:
            new_lengths, chg = decode_delta_table(
                self.current_lengths, delta_payload, bw, self.escape_singletons
            )
            cb = SparseCanonicalCodebook(new_lengths, bw)
            self.current_lengths = new_lengths
            self.codebook = cb
        elif update_mode == MODE_FULL_TABLE:
            new_lengths = unpack_full_table(delta_payload, bw)
            all_k = set(new_lengths.keys()) | set(self.current_lengths.keys())
            chg = sum(1 for s in all_k if new_lengths.get(s, 0) != self.current_lengths.get(s, 0))
            cb = SparseCanonicalCodebook(new_lengths, bw)
            self.current_lengths = new_lengths
            self.codebook = cb
        else:
            raise ValueError(f"Ukjent oppdateringsmodus: {update_mode}")

        k_val = kraft_sum_sparse(self.current_lengths)
        if k_val > 1.0 + 1e-9:
            raise ValueError(f"Kraft-ulikheten brutt: {k_val:.8f} > 1.0")

        words = cb.decode(compressed_data, bit_count, expected_words)
        self.batch_count += 1
        avg_word = (bit_count / expected_words) if expected_words > 0 else 0.0

        return BatchDecodeResult(
            words=words,
            update_mode=update_mode,
            changed_symbol_count=chg,
            active_symbol_count=cb.active_count,
            kraft_value=k_val,
            avg_len_bits_per_word=avg_word,
        )
