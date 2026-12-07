"""
Temporal Quadtree-dekomponering, serialisering (med delta-tre), og visuell
ΔQuadtree-endringsanalyse for 8-, 16-, 32- og 64-bits bilde-batches.

Støtter 4 moduser:
  - "flat"   : Ingen quadtree (baseline, hele bildet sendes som én strøm).
  - "skip"   : 100 % tapsfri eksakt-null quadtree (SKIP / SPLIT / ACTIVE).
               Med tol > 0 blir den nær-tapsfri (SKIP når max|ΔF| <= tol,
               med lukket-sløyfe rekonstruksjon slik at feil aldri drifter).
  - "dual"   : 100 % tapsfri 3-klasses quadtree:
                 * SKIP   (max|ΔF| == 0, eller <= tol) -> 0 bit bildedata!
                 * CALM   (tol < max|ΔF| <= calm_thresh) -> egen kompakt kodebok
                 * ACTIVE (max|ΔF| > calm_thresh)       -> egen aktiv kodebok
  - "hybrid" : 100 % tapsfri blandet bitbredde!
                 * SKIP   -> 0 bit bildedata
                 * CALM   -> pakket som W-bit batch-ord (lite alfabet!)
                 * ACTIVE -> kodet som 8-bit residualer (ingen 32/64b singleton-eksplosjon!)

For 128×96 deler rotstørrelse 32×32 bildet eksakt i 4×3 = 12 quadtree-røtter
uten padding (32 -> 16 -> 8 -> 4 -> 2). Vilkårlige egne oppløsninger støttes
også via klipping mot (width, height).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from codec.batch_huffman import _BitReader, _BitWriter

# Quadtree-moduser (lagres i DHVQ-header)
QT_MODE_FLAT = 0
QT_MODE_SKIP = 1
QT_MODE_DUAL = 2
QT_MODE_HYBRID = 3

QT_MODE_FROM_NAME: Dict[str, int] = {
    "flat": QT_MODE_FLAT,
    "skip": QT_MODE_SKIP,
    "dual": QT_MODE_DUAL,
    "hybrid": QT_MODE_HYBRID,
}
QT_MODE_TO_NAME: Dict[int, str] = {v: k for k, v in QT_MODE_FROM_NAME.items()}
QT_MODE_LABELS: Dict[str, str] = {
    "flat": "Flat DCH (uten QT)",
    "skip": "QT-Skip (SKIP/ACTIVE)",
    "dual": "QT-Dual (SKIP/CALM/ACTIVE)",
    "hybrid": "QT-Hybrid (CALM=Wb, ACTIVE=8b)",
}

# Bladklasser (brukes både i dekoding og fargekart)
LEAF_SKIP = 0
LEAF_CALM = 1
LEAF_ACTIVE = 2

# Tre-serialiseringsmoduser (delta mellom påfølgende batch-trær)
TREE_SER_KEEP = 0      # Identisk med forrige batch-tre (0 bytes!)
TREE_SER_RAW = 1       # Rå preorder-bitstrøm
TREE_SER_XOR_RLE = 2   # Ren Python null-run RLE over (curr XOR prev)

# ΔQuadtree overgangskoder for spoling / endringskart
CHG_STAY_SKIP = 0
CHG_STAY_CALM = 1
CHG_STAY_ACTIVE = 2
CHG_NEW_SPLIT = 3      # Økt dybde (finere oppdeling enn forrige batch)
CHG_MERGED = 4         # Redusert dybde (sammenslått / roligere)
CHG_ESCALATED = 5      # Samme dybde, men mer aktiv (SKIP->CALM/ACT, CALM->ACT)
CHG_CALMED = 6         # Samme dybde, men roligere (ACT->CALM/SKIP, CALM->SKIP)

SUPPORTED_MIN_BLOCKS = (2, 4, 8, 16)
DEFAULT_ROOT_SIZE = 32
DEFAULT_CALM_THRESH = 2


@dataclass
class QuadLeaf:
    """Ett blad i quadtree-partisjonen."""

    x: int
    y: int
    w: int
    h: int
    size: int      # Nominell potens-av-2 størrelse (32, 16, 8, 4, 2)
    depth: int     # 0=32, 1=16, 2=8, 3=4, 4=2
    cls: int       # LEAF_SKIP / LEAF_CALM / LEAF_ACTIVE


@dataclass
class QuadtreeStats:
    """Nøkkeltall for ett batch-quadtree."""

    root_size: int
    min_block: int
    total_nodes: int
    split_nodes: int
    leaf_count: int
    skip_leaves: int
    calm_leaves: int
    active_leaves: int
    skip_pixels: int
    calm_pixels: int
    active_pixels: int
    total_pixels: int
    leaves_by_size: Dict[int, int]
    raw_tree_bits: int
    tree_ser_mode: int
    tree_wire_bytes: int
    # Endringer mot forrige batch-tre (fylles ut av compare_quadtrees)
    split_delta_px: int = 0       # piksler som fikk økt dybde (splittet)
    merge_delta_px: int = 0       # piksler som fikk lavere dybde (sammenslått)
    escalated_px: int = 0         # piksler som gikk opp i aktivitetsklasse
    calmed_px: int = 0            # piksler som gikk ned i aktivitetsklasse
    changed_leaf_count: int = 0   # blader med endret dybde eller klasse

    @property
    def skip_pct(self) -> float:
        return 100.0 * self.skip_pixels / max(1, self.total_pixels)

    @property
    def calm_pct(self) -> float:
        return 100.0 * self.calm_pixels / max(1, self.total_pixels)

    @property
    def active_pct(self) -> float:
        return 100.0 * self.active_pixels / max(1, self.total_pixels)

    @property
    def structural_change_pct(self) -> float:
        changed = self.split_delta_px + self.merge_delta_px + self.escalated_px + self.calmed_px
        return 100.0 * changed / max(1, self.total_pixels)


@dataclass
class QuadtreeGrid:
    """Kompakt pikselkart over dybde og bladklasse (uint8, h x w) for rask diff/overlay."""

    width: int
    height: int
    depth_map: np.ndarray  # uint8 [h, w]
    class_map: np.ndarray  # uint8 [h, w]
    leaves: List[QuadLeaf]


def signed_residual_magnitude(residuals_u8: np.ndarray) -> np.ndarray:
    """
    Beregner eksakt modulær absoluttverdi min(r, 256 - r) for uint8-residualer
    i Z_256 (slik at 255 -> -1 har magnitude 1, ikke 255).
    """
    r16 = residuals_u8.astype(np.int16)
    return np.where(r16 <= 128, r16, 256 - r16).astype(np.uint8)


def compute_batch_max_mag(
    residual_frames: Sequence[bytes], width: int, height: int, channels: int
) -> np.ndarray:
    """
    Returnerer uint8-matrise [height, width] med maks modulær residual-magnitude
    på tvers av alle m bilder i batchen og alle fargekanaler.
    """
    out = np.zeros((height, width), dtype=np.uint8)
    for fb in residual_frames:
        arr = np.frombuffer(fb, dtype=np.uint8).reshape(height, width, channels)
        mag = signed_residual_magnitude(arr)
        frame_max = mag.max(axis=2) if channels > 1 else mag[:, :, 0]
        np.maximum(out, frame_max, out=out)
    return out


# =====================================================================
# Bygging av Quadtree med bunn-opp kollaps (ingen unødvendige splitter)
# =====================================================================

class _Node:
    __slots__ = ("x", "y", "w", "h", "size", "depth", "cls", "children")

    def __init__(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        size: int,
        depth: int,
        cls: int = -1,
        children: Optional[Tuple["_Node", ...]] = None,
    ) -> None:
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.size = size
        self.depth = depth
        self.cls = cls  # -1 = internal SPLIT, ellers LEAF_*
        self.children = children


def _iter_root_tiles(width: int, height: int, root_size: int) -> List[Tuple[int, int, int, int]]:
    tiles: List[Tuple[int, int, int, int]] = []
    for y in range(0, height, root_size):
        bh = min(root_size, height - y)
        for x in range(0, width, root_size):
            bw = min(root_size, width - x)
            tiles.append((x, y, bw, bh))
    return tiles


def _child_rects(x: int, y: int, w: int, h: int, half: int) -> List[Tuple[int, int, int, int]]:
    """Returnerer eksisterende kvadranter (1..4) i rekkefølge NW, NE, SW, SE."""
    rects: List[Tuple[int, int, int, int]] = []
    for dy in (0, half):
        cy = y + dy
        if cy >= y + h:
            continue
        ch = min(half, y + h - cy)
        for dx in (0, half):
            cx = x + dx
            if cx >= x + w:
                continue
            cw = min(half, x + w - cx)
            rects.append((cx, cy, cw, ch))
    return rects


def _build_node(
    max_mag: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    size: int,
    depth: int,
    min_block: int,
    use_calm: bool,
    tol: int,
    calm_thresh: int,
) -> _Node:
    patch = max_mag[y : y + h, x : x + w]
    pmax = int(patch.max())
    if pmax <= tol:
        return _Node(x, y, w, h, size, depth, cls=LEAF_SKIP)

    if use_calm and pmax <= calm_thresh:
        # Sjekk om hele patch er CALM uten SKIP-underblokker; hvis size > min_block
        # kan den likevel inneholde store SKIP-områder, så sjekk pmin!
        if size <= min_block or int(patch.min()) > tol:
            return _Node(x, y, w, h, size, depth, cls=LEAF_CALM)

    if size <= min_block or (w <= min_block and h <= min_block):
        cls = LEAF_CALM if (use_calm and pmax <= calm_thresh) else LEAF_ACTIVE
        return _Node(x, y, w, h, size, depth, cls=cls)

    half = size >> 1
    crects = _child_rects(x, y, w, h, half)
    if len(crects) == 1:
        # Smal randflis — ikke splitt unødvendig
        cx, cy, cw, ch = crects[0]
        sub = _build_node(max_mag, cx, cy, cw, ch, half, depth + 1, min_block, use_calm, tol, calm_thresh)
        if sub.cls >= 0:
            return _Node(x, y, w, h, size, depth, cls=sub.cls)
        return _Node(x, y, w, h, size, depth, cls=-1, children=(sub,))

    children = tuple(
        _build_node(max_mag, cx, cy, cw, ch, half, depth + 1, min_block, use_calm, tol, calm_thresh)
        for cx, cy, cw, ch in crects
    )
    # Bunn-opp kollaps: hvis alle barn er blader av identisk klasse -> slå sammen!
    first_cls = children[0].cls
    if first_cls >= 0 and all(ch.cls == first_cls for ch in children):
        return _Node(x, y, w, h, size, depth, cls=first_cls)

    return _Node(x, y, w, h, size, depth, cls=-1, children=children)


def _write_node(bw: _BitWriter, node: _Node, min_block: int, use_calm: bool) -> Tuple[int, int]:
    """Returnerer (total_nodes, split_nodes) og skriver eksakt prefikskode."""
    can_split = node.size > min_block and not (node.w <= min_block and node.h <= min_block)
    if not use_calm:
        # Binær SKIP/ACTIVE:
        #   can_split: 0=SKIP, 10=SPLIT, 11=ACTIVE
        #   leaf-only: 0=SKIP, 1=ACTIVE
        if node.cls == LEAF_SKIP:
            bw.write(0, 1)
            return 1, 0
        if not can_split:
            bw.write(1, 1)
            return 1, 0
        if node.cls == -1 and node.children is not None:
            bw.write(0b10, 2)
            tot, spl = 1, 1
            for ch in node.children:
                ct, cs = _write_node(bw, ch, min_block, False)
                tot += ct
                spl += cs
            return tot, spl
        bw.write(0b11, 2)
        return 1, 0

    # 3-klasses SKIP/CALM/ACTIVE:
    #   can_split: 0=SKIP, 10=SPLIT, 110=CALM, 111=ACTIVE
    #   leaf-only: 0=SKIP, 10=CALM, 11=ACTIVE
    if node.cls == LEAF_SKIP:
        bw.write(0, 1)
        return 1, 0
    if not can_split:
        bw.write(0b10 if node.cls == LEAF_CALM else 0b11, 2)
        return 1, 0
    if node.cls == -1 and node.children is not None:
        bw.write(0b10, 2)
        tot, spl = 1, 1
        for ch in node.children:
            ct, cs = _write_node(bw, ch, min_block, True)
            tot += ct
            spl += cs
        return tot, spl
    bw.write(0b110 if node.cls == LEAF_CALM else 0b111, 3)
    return 1, 0


def _collect_leaves(node: _Node, out: List[QuadLeaf]) -> None:
    if node.cls >= 0:
        out.append(QuadLeaf(node.x, node.y, node.w, node.h, node.size, node.depth, node.cls))
    elif node.children is not None:
        for ch in node.children:
            _collect_leaves(ch, out)


def _read_node(
    br: _BitReader,
    x: int,
    y: int,
    w: int,
    h: int,
    size: int,
    depth: int,
    min_block: int,
    use_calm: bool,
    out: List[QuadLeaf],
) -> None:
    can_split = size > min_block and not (w <= min_block and h <= min_block)
    b0 = br.read(1)
    if b0 == 0:
        out.append(QuadLeaf(x, y, w, h, size, depth, LEAF_SKIP))
        return

    if not use_calm:
        if not can_split:
            out.append(QuadLeaf(x, y, w, h, size, depth, LEAF_ACTIVE))
            return
        b1 = br.read(1)
        if b1 == 1:
            out.append(QuadLeaf(x, y, w, h, size, depth, LEAF_ACTIVE))
            return
        half = size >> 1
        for cx, cy, cw, ch in _child_rects(x, y, w, h, half):
            _read_node(br, cx, cy, cw, ch, half, depth + 1, min_block, False, out)
        return

    # 3-klasses
    if not can_split:
        b1 = br.read(1)
        out.append(QuadLeaf(x, y, w, h, size, depth, LEAF_CALM if b1 == 0 else LEAF_ACTIVE))
        return
    b1 = br.read(1)
    if b1 == 0:
        half = size >> 1
        for cx, cy, cw, ch in _child_rects(x, y, w, h, half):
            _read_node(br, cx, cy, cw, ch, half, depth + 1, min_block, True, out)
        return
    b2 = br.read(1)
    out.append(QuadLeaf(x, y, w, h, size, depth, LEAF_CALM if b2 == 0 else LEAF_ACTIVE))


# =====================================================================
# Ren Python XOR-RLE delta-komprimering av tre-bitstrøm
# =====================================================================

def _rle_encode_zeros(data: bytes) -> bytes:
    """Enkel tapsfri null-run RLE: 0x00 <count 1..255>, øvrige bytes bokstavelig."""
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        b = data[i]
        if b == 0:
            run = 1
            while i + run < n and data[i + run] == 0 and run < 255:
                run += 1
            out.append(0)
            out.append(run)
            i += run
        else:
            out.append(b)
            i += 1
    return bytes(out)


def _rle_decode_zeros(data: bytes) -> bytes:
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        b = data[i]
        if b == 0:
            if i + 1 >= n:
                raise ValueError("Uventet slutt i tre-RLE")
            out.extend(b"\x00" * data[i + 1])
            i += 2
        else:
            out.append(b)
            i += 1
    return bytes(out)


def serialize_tree_with_delta(
    raw_tree: bytes, prev_raw_tree: Optional[bytes]
) -> Tuple[int, bytes]:
    """Velger billigste av KEEP (0 B), RAW, og XOR+RLE (ren Python)."""
    if prev_raw_tree is not None and raw_tree == prev_raw_tree:
        return TREE_SER_KEEP, b""
    if prev_raw_tree is not None and len(raw_tree) == len(prev_raw_tree) and len(raw_tree) > 0:
        xored = bytes(a ^ b for a, b in zip(raw_tree, prev_raw_tree))
        rle = _rle_encode_zeros(xored)
        if len(rle) < len(raw_tree):
            return TREE_SER_XOR_RLE, rle
    return TREE_SER_RAW, raw_tree


def deserialize_tree_with_delta(
    ser_mode: int, payload: bytes, prev_raw_tree: Optional[bytes]
) -> bytes:
    if ser_mode == TREE_SER_KEEP:
        if prev_raw_tree is None:
            raise RuntimeError("Mottok TREE_SER_KEEP uten forrige tre")
        return prev_raw_tree
    if ser_mode == TREE_SER_RAW:
        return payload
    if ser_mode == TREE_SER_XOR_RLE:
        if prev_raw_tree is None:
            raise RuntimeError("Mottok TREE_SER_XOR_RLE uten forrige tre")
        xored = _rle_decode_zeros(payload)
        if len(xored) != len(prev_raw_tree):
            raise ValueError(f"Tre-XOR lengdefeil: {len(xored)} != {len(prev_raw_tree)}")
        return bytes(a ^ b for a, b in zip(xored, prev_raw_tree))
    raise ValueError(f"Ukjent tre-serialiseringsmodus: {ser_mode}")


# =====================================================================
# Offentlig API: bygg, dekod, grid, diff og visuell overlay
# =====================================================================

def build_quadtree(
    max_mag: np.ndarray,
    qt_mode: int,
    min_block: int = 4,
    root_size: int = DEFAULT_ROOT_SIZE,
    tol: int = 0,
    calm_thresh: int = DEFAULT_CALM_THRESH,
    prev_raw_tree: Optional[bytes] = None,
) -> Tuple[List[QuadLeaf], bytes, int, bytes, QuadtreeStats]:
    """
    Bygger quadtree fra `max_mag` [H, W] og returnerer:
      (leaves, raw_tree_bytes, tree_ser_mode, wire_tree_bytes, stats).
    """
    height, width = max_mag.shape
    total_px = width * height

    if qt_mode == QT_MODE_FLAT:
        leaf = QuadLeaf(0, 0, width, height, max(width, height), 0, LEAF_ACTIVE)
        stats = QuadtreeStats(
            root_size=root_size,
            min_block=min_block,
            total_nodes=1,
            split_nodes=0,
            leaf_count=1,
            skip_leaves=0,
            calm_leaves=0,
            active_leaves=1,
            skip_pixels=0,
            calm_pixels=0,
            active_pixels=total_px,
            total_pixels=total_px,
            leaves_by_size={max(width, height): 1},
            raw_tree_bits=0,
            tree_ser_mode=TREE_SER_KEEP,
            tree_wire_bytes=0,
        )
        return [leaf], b"", TREE_SER_KEEP, b"", stats

    use_calm = qt_mode in (QT_MODE_DUAL, QT_MODE_HYBRID)
    eff_calm = max(calm_thresh, tol)
    bw = _BitWriter()
    leaves: List[QuadLeaf] = []
    tot_nodes = 0
    spl_nodes = 0
    for tx, ty, tw, th in _iter_root_tiles(width, height, root_size):
        root_node = _build_node(
            max_mag, tx, ty, tw, th, root_size, 0, min_block, use_calm, tol, eff_calm
        )
        nt, ns = _write_node(bw, root_node, min_block, use_calm)
        tot_nodes += nt
        spl_nodes += ns
        _collect_leaves(root_node, leaves)

    raw_bits = len(bw._out) * 8 + bw._nbits
    raw_tree = bw.finish()
    ser_mode, wire_tree = serialize_tree_with_delta(raw_tree, prev_raw_tree)

    skip_l = calm_l = act_l = 0
    skip_px = calm_px = act_px = 0
    by_size: Dict[int, int] = {32: 0, 16: 0, 8: 0, 4: 0, 2: 0}
    for lf in leaves:
        area = lf.w * lf.h
        by_size[lf.size] = by_size.get(lf.size, 0) + 1
        if lf.cls == LEAF_SKIP:
            skip_l += 1
            skip_px += area
        elif lf.cls == LEAF_CALM:
            calm_l += 1
            calm_px += area
        else:
            act_l += 1
            act_px += area

    stats = QuadtreeStats(
        root_size=root_size,
        min_block=min_block,
        total_nodes=tot_nodes,
        split_nodes=spl_nodes,
        leaf_count=len(leaves),
        skip_leaves=skip_l,
        calm_leaves=calm_l,
        active_leaves=act_l,
        skip_pixels=skip_px,
        calm_pixels=calm_px,
        active_pixels=act_px,
        total_pixels=total_px,
        leaves_by_size=by_size,
        raw_tree_bits=raw_bits,
        tree_ser_mode=ser_mode,
        tree_wire_bytes=len(wire_tree),
    )
    return leaves, raw_tree, ser_mode, wire_tree, stats


def decode_quadtree(
    raw_tree: bytes,
    width: int,
    height: int,
    qt_mode: int,
    min_block: int = 4,
    root_size: int = DEFAULT_ROOT_SIZE,
) -> List[QuadLeaf]:
    if qt_mode == QT_MODE_FLAT:
        return [QuadLeaf(0, 0, width, height, max(width, height), 0, LEAF_ACTIVE)]
    use_calm = qt_mode in (QT_MODE_DUAL, QT_MODE_HYBRID)
    br = _BitReader(raw_tree)
    leaves: List[QuadLeaf] = []
    for tx, ty, tw, th in _iter_root_tiles(width, height, root_size):
        _read_node(br, tx, ty, tw, th, root_size, 0, min_block, use_calm, leaves)
    return leaves


def leaves_to_grid(leaves: List[QuadLeaf], width: int, height: int) -> QuadtreeGrid:
    dmap = np.zeros((height, width), dtype=np.uint8)
    cmap = np.zeros((height, width), dtype=np.uint8)
    for lf in leaves:
        dmap[lf.y : lf.y + lf.h, lf.x : lf.x + lf.w] = lf.depth
        cmap[lf.y : lf.y + lf.h, lf.x : lf.x + lf.w] = lf.cls
    return QuadtreeGrid(width=width, height=height, depth_map=dmap, class_map=cmap, leaves=leaves)


def compare_quadtree_grids(
    curr: QuadtreeGrid, prev: Optional[QuadtreeGrid], stats: Optional[QuadtreeStats] = None
) -> np.ndarray:
    """
    Sammenligner gjeldende og forrige batch-quadtree og returnerer overgangskart
    `chg_map` [H, W] med CHG_*-koder. Oppdaterer `stats` dersom oppgitt.
    """
    h, w = curr.height, curr.width
    chg = np.zeros((h, w), dtype=np.uint8)
    if prev is None:
        chg[curr.class_map == LEAF_SKIP] = CHG_STAY_SKIP
        chg[curr.class_map == LEAF_CALM] = CHG_STAY_CALM
        chg[curr.class_map == LEAF_ACTIVE] = CHG_STAY_ACTIVE
        if stats is not None:
            stats.changed_leaf_count = len(curr.leaves)
        return chg

    dd = curr.depth_map.astype(np.int16) - prev.depth_map.astype(np.int16)
    dc = curr.class_map.astype(np.int16) - prev.class_map.astype(np.int16)

    chg[curr.class_map == LEAF_SKIP] = CHG_STAY_SKIP
    chg[curr.class_map == LEAF_CALM] = CHG_STAY_CALM
    chg[curr.class_map == LEAF_ACTIVE] = CHG_STAY_ACTIVE

    same_d = dd == 0
    chg[same_d & (dc > 0)] = CHG_ESCALATED
    chg[same_d & (dc < 0)] = CHG_CALMED
    chg[dd > 0] = CHG_NEW_SPLIT
    chg[dd < 0] = CHG_MERGED

    if stats is not None:
        stats.split_delta_px = int(np.sum(dd > 0))
        stats.merge_delta_px = int(np.sum(dd < 0))
        stats.escalated_px = int(np.sum(same_d & (dc > 0)))
        stats.calmed_px = int(np.sum(same_d & (dc < 0)))
        ch_leaves = 0
        for lf in curr.leaves:
            sl_d = dd[lf.y : lf.y + lf.h, lf.x : lf.x + lf.w]
            sl_c = dc[lf.y : lf.y + lf.h, lf.x : lf.x + lf.w]
            if np.any(sl_d != 0) or np.any(sl_c != 0):
                ch_leaves += 1
        stats.changed_leaf_count = ch_leaves
    return chg


# =====================================================================
# Rask NumPy-rendering til PPM P6 (for smidig 60 FPS GUI-spoling)
# =====================================================================

def _to_rgb_u8(frame_bytes: bytes, width: int, height: int, channels: int) -> np.ndarray:
    if channels == 3:
        return np.frombuffer(frame_bytes, dtype=np.uint8).reshape(height, width, 3).copy()
    g = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(height, width)
    return np.stack([g, g, g], axis=2)


def _rgb_to_ppm(rgb: np.ndarray) -> bytes:
    h, w, _ = rgb.shape
    return f"P6\n{w} {h}\n255\n".encode("ascii") + rgb.tobytes()


def render_frame_with_qt_overlay_ppm(
    frame_bytes: bytes,
    width: int,
    height: int,
    channels: int,
    grid: QuadtreeGrid,
    prev_grid: Optional[QuadtreeGrid] = None,
    zoom: int = 2,
    show_grid: bool = True,
    tint_changes: bool = True,
) -> bytes:
    """
    Tegner original/dekodet bilde oppskalert med `zoom` og skarpe 1-piksels
    quadtree-grenser fargekodet etter klasse / Δ-endring.
    """
    base = _to_rgb_u8(frame_bytes, width, height, channels)
    if zoom > 1:
        canvas = np.repeat(np.repeat(base, zoom, axis=0), zoom, axis=1)
    else:
        canvas = base

    if not show_grid or not grid.leaves:
        return _rgb_to_ppm(canvas)

    chg = compare_quadtree_grids(grid, prev_grid) if (tint_changes and prev_grid is not None) else None
    zh, zw, _ = canvas.shape

    for lf in grid.leaves:
        x0, y0 = lf.x * zoom, lf.y * zoom
        x1, y1 = min(zw, (lf.x + lf.w) * zoom), min(zh, (lf.y + lf.h) * zoom)
        if x1 <= x0 or y1 <= y0:
            continue

        # Velg kantfarge og svak fylltone
        if chg is not None:
            patch_chg = chg[lf.y : lf.y + lf.h, lf.x : lf.x + lf.w]
            if np.any(patch_chg == CHG_NEW_SPLIT):
                col = np.array([250, 204, 21], dtype=np.uint8)   # Gul: ny splitt!
                alpha = 0.22
            elif np.any(patch_chg == CHG_ESCALATED):
                col = np.array([244, 63, 94], dtype=np.uint8)    # Rødrosa: ny aktiv!
                alpha = 0.22
            elif np.any(patch_chg == CHG_MERGED):
                col = np.array([129, 140, 248], dtype=np.uint8)  # Indigo: sammenslått
                alpha = 0.16
            elif np.any(patch_chg == CHG_CALMED):
                col = np.array([16, 185, 129], dtype=np.uint8)   # Grønn: roet ned
                alpha = 0.14
            elif lf.cls == LEAF_SKIP:
                col = np.array([51, 65, 85], dtype=np.uint8)     # Dempet gråblå SKIP
                alpha = 0.0
            elif lf.cls == LEAF_CALM:
                col = np.array([34, 211, 238], dtype=np.uint8)   # Cyan CALM
                alpha = 0.05
            else:
                col = np.array([245, 158, 11], dtype=np.uint8)   # Oransje ACTIVE
                alpha = 0.08
        else:
            if lf.cls == LEAF_SKIP:
                col = np.array([51, 65, 85], dtype=np.uint8)
                alpha = 0.0
            elif lf.cls == LEAF_CALM:
                col = np.array([34, 211, 238], dtype=np.uint8)
                alpha = 0.10
            else:
                col = np.array([244, 63, 94], dtype=np.uint8)
                alpha = 0.14

        if alpha > 0.0:
            region = canvas[y0:y1, x0:x1].astype(np.float32)
            canvas[y0:y1, x0:x1] = (region * (1.0 - alpha) + col.astype(np.float32) * alpha).astype(np.uint8)

        # Skarp 1-piksels ramme (topp + venstre + ytterkanter)
        canvas[y0, x0:x1] = col
        canvas[y0:y1, x0] = col
        if x1 == zw:
            canvas[y0:y1, x1 - 1] = col
        if y1 == zh:
            canvas[y1 - 1, x0:x1] = col

    return _rgb_to_ppm(canvas)


def render_qt_change_map_ppm(
    frame_bytes: bytes,
    width: int,
    height: int,
    channels: int,
    grid: QuadtreeGrid,
    prev_grid: Optional[QuadtreeGrid],
    zoom: int = 2,
) -> bytes:
    """
    Dedikert ΔQuadtree-endringskart for spoling:
      - Mørk gråblå : Uendret SKIP
      - Mørk teal   : Uendret CALM
      - Dempet brun : Uendret ACTIVE
      - Gul         : NY SPLITT (økt dybde)
      - Rødrosa     : ESKALERT (SKIP->CALM/ACTIVE eller CALM->ACTIVE)
      - Lilla/indigo: SAMMENSLÅTT (redusert dybde)
      - Smaragdgrønn: ROET NED (ACTIVE->CALM/SKIP eller CALM->SKIP)
    """
    base = _to_rgb_u8(frame_bytes, width, height, channels).astype(np.float32) * 0.25
    chg = compare_quadtree_grids(grid, prev_grid)

    palette = np.array(
        [
            [11, 17, 32],     # 0: STAY_SKIP
            [14, 116, 144],   # 1: STAY_CALM
            [180, 83, 9],     # 2: STAY_ACTIVE
            [250, 204, 21],   # 3: NEW_SPLIT (gul)
            [129, 140, 248],  # 4: MERGED (indigo)
            [244, 63, 94],    # 5: ESCALATED (rødrosa)
            [16, 185, 129],   # 6: CALMED (smaragd)
        ],
        dtype=np.float32,
    )
    colored = palette[chg]
    blend = np.where(
        (chg[:, :, None] >= 3),
        base * 0.22 + colored * 0.78,
        base * 0.45 + colored * 0.55,
    ).astype(np.uint8)

    if zoom > 1:
        canvas = np.repeat(np.repeat(blend, zoom, axis=0), zoom, axis=1)
    else:
        canvas = blend

    zh, zw, _ = canvas.shape
    line_col = np.array([15, 23, 42], dtype=np.uint8)
    for lf in grid.leaves:
        x0, y0 = lf.x * zoom, lf.y * zoom
        x1, y1 = min(zw, (lf.x + lf.w) * zoom), min(zh, (lf.y + lf.h) * zoom)
        canvas[y0, x0:x1] = line_col
        canvas[y0:y1, x0] = line_col
    return _rgb_to_ppm(canvas)


def render_qt_depth_map_ppm(
    width: int, height: int, grid: QuadtreeGrid, zoom: int = 2
) -> bytes:
    """Visualiserer blokkstørrelse/dybde (32->mørk blå, 16->blå, 8->cyan, 4->gul, 2->rød)."""
    depth_palette = np.array(
        [
            [15, 31, 61],     # d=0 (32x32)
            [2, 132, 199],    # d=1 (16x16)
            [16, 185, 129],   # d=2 (8x8)
            [245, 158, 11],   # d=3 (4x4)
            [244, 63, 94],    # d=4 (2x2)
        ],
        dtype=np.uint8,
    )
    idx = np.clip(grid.depth_map, 0, len(depth_palette) - 1)
    rgb = depth_palette[idx].copy()
    # Gjør SKIP-områder mørkere slik at man skiller d=0 SKIP fra d=0 ACTIVE
    skip_mask = grid.class_map == LEAF_SKIP
    rgb[skip_mask] = (rgb[skip_mask].astype(np.uint16) * 2 // 5).astype(np.uint8)

    if zoom > 1:
        canvas = np.repeat(np.repeat(rgb, zoom, axis=0), zoom, axis=1)
    else:
        canvas = rgb

    zh, zw, _ = canvas.shape
    border = np.array([226, 232, 240], dtype=np.uint8)
    skip_border = np.array([51, 65, 85], dtype=np.uint8)
    for lf in grid.leaves:
        x0, y0 = lf.x * zoom, lf.y * zoom
        x1, y1 = min(zw, (lf.x + lf.w) * zoom), min(zh, (lf.y + lf.h) * zoom)
        bc = skip_border if lf.cls == LEAF_SKIP else border
        canvas[y0, x0:x1] = bc
        canvas[y0:y1, x0] = bc
    return _rgb_to_ppm(canvas)


def compute_psnr_mae(orig: bytes, recon: bytes) -> Tuple[float, float]:
    """Returnerer (PSNR_dB, MAE). Returnerer (inf, 0.0) ved eksakt tapsfri match."""
    if orig == recon:
        return float("inf"), 0.0
    a = np.frombuffer(orig, dtype=np.uint8).astype(np.float64)
    b = np.frombuffer(recon, dtype=np.uint8).astype(np.float64)
    diff = np.abs(a - b)
    mae = float(diff.mean())
    mse = float((diff * diff).mean())
    if mse <= 0.0:
        return float("inf"), 0.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse)), mae
