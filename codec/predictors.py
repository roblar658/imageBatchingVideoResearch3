"""
Vektoriserte temporale videoprediktorer for out-of-order anker-batching
med mellomrom (stride d >= 1, gap g = d - 1 mellom påfølgende ankerbilder).

Implementerer 9 matematisk distinkte, strengt bit-deterministiske prediktorer
i ren NumPy (kryssverifisert mot scipy.interpolate i test_prediction_codec.py):

  Nullte ordens:
    - prev_hold     : Kausal sample-and-hold (F_{A_a}, 0 lookahead)
    - nearest       : Nærmeste anker i tid (A_a hvis u < 0.5 ellers A_{a+1})

  Første ordens (lineær):
    - linear        : Stykkevis lineær interpolasjon (C^0)
    - linear_extrap : Kausal lineær hastighetsekstrapolasjon (0 lookahead)

  Lokale kubiske splines (C^1):
    - catmull_rom   : Kardinal kubisk Catmull-Rom-spline (tau = 0.5)
    - pchip         : Fritsch-Carlson monoton kubisk Hermite (0 overshoot!)
    - akima         : Akima kubisk spline (robust mot hopp / lynblink / kutt)

  Globale og glattende splines (C^2):
    - cubic_natural : Global naturlig kubisk spline (S''(A_0)=S''(A_{M-1})=0)
    - bspline_cubic : Uniform approksimerende kubisk B-spline (demper AI-støy)

Alle prediksjoner kvantiseres deterministisk til uint8 via
  round_u8(x) = clip(floor(x + 0.5), 0, 255)
(eller np.rint) i float64 slik at sender og mottaker alltid får
100 % identiske byte-verdier før modulær residual-addisjon/subtraksjon.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ID-koder lagret i 56-byte DHVP binær TCP-header
PRED_PREV_HOLD = 0
PRED_NEAREST = 1
PRED_LINEAR = 2
PRED_LINEAR_EXTRAP = 3
PRED_CATMULL_ROM = 4
PRED_PCHIP = 5
PRED_AKIMA = 6
PRED_CUBIC_NATURAL = 7
PRED_BSPLINE_CUBIC = 8

PREDICTOR_ORDER: Tuple[str, ...] = (
    "prev_hold",
    "nearest",
    "linear",
    "linear_extrap",
    "catmull_rom",
    "pchip",
    "akima",
    "cubic_natural",
    "bspline_cubic",
)

PRED_FROM_NAME: Dict[str, int] = {
    "prev_hold": PRED_PREV_HOLD,
    "nearest": PRED_NEAREST,
    "linear": PRED_LINEAR,
    "linear_extrap": PRED_LINEAR_EXTRAP,
    "catmull_rom": PRED_CATMULL_ROM,
    "pchip": PRED_PCHIP,
    "akima": PRED_AKIMA,
    "cubic_natural": PRED_CUBIC_NATURAL,
    "bspline_cubic": PRED_BSPLINE_CUBIC,
}
PRED_TO_NAME: Dict[int, str] = {v: k for k, v in PRED_FROM_NAME.items()}


@dataclass(frozen=True)
class PredictorInfo:
    key: str
    pred_id: int
    label: str
    short_label: str
    family: str
    smoothness: str
    stencil_left: int    # Antall ekstra ankre til venstre for A_a
    stencil_right: int   # Antall ankre til høyre for A_a (0 = kausal, -1 = global)
    causal: bool
    interpolating: bool  # True hvis P(A_a) == F_{A_a} eksakt


PREDICTOR_INFO: Dict[str, PredictorInfo] = {
    "prev_hold": PredictorInfo(
        "prev_hold", PRED_PREV_HOLD, "Forrige anker (hold, kausal)",
        "Prev-Hold", "Nullte ordens", "Diskont.", 0, 0, True, True,
    ),
    "nearest": PredictorInfo(
        "nearest", PRED_NEAREST, "Nearest Neighbour (nærmeste anker)",
        "Nearest", "Nullte ordens", "Diskont.", 0, 1, False, True,
    ),
    "linear": PredictorInfo(
        "linear", PRED_LINEAR, "Lineær interpolasjon (C0)",
        "Lineær", "Lineær", "C0", 0, 1, False, True,
    ),
    "linear_extrap": PredictorInfo(
        "linear_extrap", PRED_LINEAR_EXTRAP, "Lineær ekstrapolasjon (kausal)",
        "Lin-Ekstrap", "Lineær", "C0", 1, 0, True, True,
    ),
    "catmull_rom": PredictorInfo(
        "catmull_rom", PRED_CATMULL_ROM, "Catmull-Rom kubisk spline (C1)",
        "Catmull-Rom", "Kubisk spline", "C1", 1, 2, False, True,
    ),
    "pchip": PredictorInfo(
        "pchip", PRED_PCHIP, "PCHIP monoton kubisk Hermite (C1)",
        "PCHIP", "Kubisk spline", "C1 (monoton)", 1, 2, False, True,
    ),
    "akima": PredictorInfo(
        "akima", PRED_AKIMA, "Akima robust kubisk spline (C1)",
        "Akima", "Kubisk spline", "C1 (robust)", 2, 3, False, True,
    ),
    "cubic_natural": PredictorInfo(
        "cubic_natural", PRED_CUBIC_NATURAL, "Naturlig kubisk spline (C2, global)",
        "Nat. Kubisk", "Global spline", "C2", -1, -1, False, True,
    ),
    "bspline_cubic": PredictorInfo(
        "bspline_cubic", PRED_BSPLINE_CUBIC, "Kubisk B-spline (C2, glattende)",
        "B-Spline", "Glattende spline", "C2 (glatt)", 1, 2, False, False,
    ),
}

DEFAULT_STRIDES: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24)


def build_anchor_schedule(
    num_frames: int, stride: int, pin_last: bool = True
) -> Tuple[List[int], List[int]]:
    """
    Returnerer (anchor_indices, gap_indices) i stigende visningsrekkefølge.

    - stride == 1: alle bilder er ankre (ingen mellomrom, vanlig in-order).
    - stride >= 2: plukker [0, d, 2d, ...]. Hvis pin_last=True og (N-1) ikke
      allerede er anker, legges (N-1) til som sluttanker for å unngå ukontrollert
      ekstrapolasjon på slutten av klippet.
    """
    if num_frames <= 0:
        return [], []
    d = max(1, int(stride))
    if d == 1:
        return list(range(num_frames)), []
    anchors = list(range(0, num_frames, d))
    if pin_last and anchors[-1] != num_frames - 1:
        anchors.append(num_frames - 1)
    aset = set(anchors)
    gaps = [t for t in range(num_frames) if t not in aset]
    return anchors, gaps


def required_anchor_index_for_gap(
    gap_t: int, anchors: Sequence[int], predictor: str
) -> int:
    """
    Returnerer siste anker-indeks i `anchors` (0..M-1) som må ha ankommet
    på mottakeren før mellombildet `gap_t` kan predikeres eksakt.
    Brukes til ekte minimums-latens out-of-order TCP-planlegging!
    """
    m = len(anchors)
    if m == 0:
        return 0
    info = PREDICTOR_INFO[predictor]
    if info.stencil_right < 0:
        # Global naturlig kubisk spline trenger alle ankre i vinduet/klippet
        return m - 1
    # Finn største a slik at anchors[a] <= gap_t
    a = 0
    for i, at in enumerate(anchors):
        if at <= gap_t:
            a = i
        else:
            break
    return min(m - 1, a + info.stencil_right)


def theoretical_batch_span_frames(bit_width: int, stride: int) -> int:
    """Tidsspenn (i bildeindekser) mellom første og siste anker i én W-bit batch."""
    k = bit_width // 8
    return (k - 1) * max(1, stride)


def is_stride_within_clip(num_frames: int, bit_width: int, stride: int) -> bool:
    """True hvis minst én full k-bilders anker-batch får plass i klippet."""
    return theoretical_batch_span_frames(bit_width, stride) < num_frames


def _quantize_u8(arr_f64: np.ndarray) -> np.ndarray:
    """Deterministisk avrunding fra float64 til uint8 [0, 255]."""
    return np.clip(np.floor(arr_f64 + 0.5), 0.0, 255.0).astype(np.uint8)


def _solve_natural_cubic_second_derivs(
    t_a: np.ndarray, y_a: np.ndarray
) -> np.ndarray:
    """
    Eksakt Thomas-algoritme for global naturlig kubisk spline (S''(t_0)=S''(t_{M-1})=0)
    vektorisert over S = H*W*C subpiksler samtidig.

    t_a: shape [M], float64 strengt stigende
    y_a: shape [M, S], float64
    Returnerer c = S''(t_a) / 2? Nei, returnerer M_vec = S''(t_a) av shape [M, S].
    """
    m_cnt, n_sub = y_a.shape
    sec = np.zeros((m_cnt, n_sub), dtype=np.float64)
    if m_cnt <= 2:
        return sec

    h = np.diff(t_a)  # [M-1]
    n_int = m_cnt - 2
    # Tridiagonalt system A * sec[1:-1] = rhs
    # h[i-1]*sec[i-1] + 2*(h[i-1]+h[i])*sec[i] + h[i]*sec[i+1]
    #   = 6 * ((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
    slope = (y_a[1:] - y_a[:-1]) / h[:, None]  # [M-1, S]
    rhs = 6.0 * (slope[1:] - slope[:-1])       # [n_int, S]

    diag = 2.0 * (h[:-1] + h[1:])              # [n_int]
    sub = h[1:-1]                              # [n_int-1]
    sup = h[1:-1]                              # [n_int-1]

    # Forward sweep (Thomas, strengt diagonaldominant -> ingen pivotering nødvendig)
    c_prime = np.empty(n_int, dtype=np.float64)
    d_prime = np.empty((n_int, n_sub), dtype=np.float64)

    c_prime[0] = (sup[0] / diag[0]) if n_int > 1 else 0.0
    d_prime[0] = rhs[0] / diag[0]
    for i in range(1, n_int):
        denom = diag[i] - sub[i - 1] * c_prime[i - 1]
        c_prime[i] = (sup[i] / denom) if i < n_int - 1 else 0.0
        d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) / denom

    # Back substitution
    sec[n_int] = d_prime[n_int - 1]
    for i in range(n_int - 2, -1, -1):
        sec[i + 1] = d_prime[i] - c_prime[i] * sec[i + 2]
    return sec


def _compute_pchip_slopes(t_a: np.ndarray, y_a: np.ndarray) -> np.ndarray:
    """
    Fritsch-Carlson / Moler PCHIP (monoton stykkevis kubisk Hermite) derivater
    ved hvert ankerpunkt, identisk med scipy.interpolate.PchipInterpolator.
    Støtter vilkårlige ikke-uniforme sluttintervaller!
    """
    m_cnt, n_sub = y_a.shape
    if m_cnt == 1:
        return np.zeros_like(y_a)
    hk = np.diff(t_a)                         # [M-1]
    mk = (y_a[1:] - y_a[:-1]) / hk[:, None]   # [M-1, S]
    if m_cnt == 2:
        return np.vstack([mk[0:1], mk[0:1]])

    d = np.zeros((m_cnt, n_sub), dtype=np.float64)
    # Indre punkter k = 1..M-2: vektet harmonisk gjennomsnitt når mk[k-1] og mk[k] har samme fortegn
    m_prev = mk[:-1]
    m_next = mk[1:]
    same_sign = (m_prev * m_next) > 0.0
    h_prev = hk[:-1, None]
    h_next = hk[1:, None]
    w1 = 2.0 * h_next + h_prev
    w2 = h_next + 2.0 * h_prev
    safe_prev = np.where(same_sign, m_prev, 1.0)
    safe_next = np.where(same_sign, m_next, 1.0)
    whmean = (w1 + w2) / (w1 / safe_prev + w2 / safe_next)
    d[1:-1] = np.where(same_sign, whmean, 0.0)

    # Endepunkter: ett-sidig tre-punkts formel med monotonisitetsklipping (Moler / SciPy)
    def _edge_slope(h0: float, h1: float, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
        s = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        # Hvis fortegn avviker fra m0 -> 0
        s = np.where(np.sign(s) != np.sign(m0), 0.0, s)
        # Hvis m0 og m1 har motsatt fortegn og |s| > 3|m0| -> 3*m0
        clip_mask = (np.sign(m0) != np.sign(m1)) & (np.abs(s) > 3.0 * np.abs(m0))
        s = np.where(clip_mask, 3.0 * m0, s)
        return s

    d[0] = _edge_slope(float(hk[0]), float(hk[1]), mk[0], mk[1])
    d[-1] = _edge_slope(float(hk[-1]), float(hk[-2]), mk[-1], mk[-2])
    return d


def _compute_akima_slopes(t_a: np.ndarray, y_a: np.ndarray) -> np.ndarray:
    """
    Akima (1970) kubiske spline-derivater, vektorisert over alle subpiksler,
    identisk med scipy.interpolate.Akima1DInterpolator (method='akima').
    """
    m_cnt, n_sub = y_a.shape
    if m_cnt == 1:
        return np.zeros_like(y_a)
    hk = np.diff(t_a)
    m = (y_a[1:] - y_a[:-1]) / hk[:, None]  # [M-1, S]
    if m_cnt == 2:
        return np.vstack([m[0:1], m[0:1]])

    # Utvid m med 2 virtuelle sekanthelninger på hver side (Akima 1970)
    m_pad = np.empty((m_cnt + 3, n_sub), dtype=np.float64)
    m_pad[2:-2] = m
    m_pad[1] = 2.0 * m[0] - m[1]
    m_pad[0] = 2.0 * m_pad[1] - m[0]
    m_pad[-2] = 2.0 * m[-1] - m[-2]
    m_pad[-1] = 2.0 * m_pad[-2] - m[-1]

    dm = np.abs(np.diff(m_pad, axis=0))     # [M+2, S]
    f1 = dm[2:]                             # |m_{i+1} - m_i|
    f2 = dm[:-2]                            # |m_{i-1} - m_{i-2}|
    f12 = f1 + f2
    # Standard middelverdi der f12 == 0 (flate/lineære segmenter -> 0 ringing!)
    avg = 0.5 * (m_pad[1:-2] + m_pad[2:-1])
    nz = f12 > 1e-12
    safe_f12 = np.where(nz, f12, 1.0)
    weighted = (f1 * m_pad[1:-2] + f2 * m_pad[2:-1]) / safe_f12
    return np.where(nz, weighted, avg)


def _compute_catmull_rom_slopes(t_a: np.ndarray, y_a: np.ndarray) -> np.ndarray:
    """
    Kardinal Catmull-Rom-tangenter (tau = 0.5):
      indre: d_i = (y_{i+1} - y_{i-1}) / (t_{i+1} - t_{i-1})
      (reduseres til eksakt 0.5*(y_{i+1}-y_{i-1})/h ved uniform avstand h!)
      ender: ett-sidig sekant (y_1 - y_0)/(t_1 - t_0).
    """
    m_cnt, n_sub = y_a.shape
    if m_cnt == 1:
        return np.zeros_like(y_a)
    d = np.empty((m_cnt, n_sub), dtype=np.float64)
    d[0] = (y_a[1] - y_a[0]) / (t_a[1] - t_a[0])
    d[-1] = (y_a[-1] - y_a[-2]) / (t_a[-1] - t_a[-2])
    if m_cnt > 2:
        dt = (t_a[2:] - t_a[:-2])[:, None]
        d[1:-1] = (y_a[2:] - y_a[:-2]) / dt
    return d


def _eval_hermite_batch(
    t_a: np.ndarray,
    y_a: np.ndarray,
    slopes: np.ndarray,
    query_t: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Evaluerer stykkevis kubisk Hermite-spline for alle query_t -> dict[t] = float64[S]."""
    out: Dict[int, np.ndarray] = {}
    m_cnt = len(t_a)
    for t in query_t:
        idx = int(np.searchsorted(t_a, t, side="right")) - 1
        idx = max(0, min(m_cnt - 2, idx))
        h = t_a[idx + 1] - t_a[idx]
        u = (float(t) - t_a[idx]) / h
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = (u3 - 2.0 * u2 + u) * h
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = (u3 - u2) * h
        out[t] = (
            h00 * y_a[idx]
            + h10 * slopes[idx]
            + h01 * y_a[idx + 1]
            + h11 * slopes[idx + 1]
        )
    return out


_NAT_CACHE_MAX = 2
_NAT_CACHE: Dict[Tuple[int, Tuple[int, ...]], Tuple[Tuple[bytes, ...], np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_natural_cubic_cached(
    anchor_indices: Sequence[int],
    anchor_frames: Sequence[bytes],
    n_sub: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eksakt kollisjonsfri cache av (t_a, y_a, sec) for global naturlig kubisk spline."""
    key = (len(anchor_indices), tuple(anchor_indices))
    ftup = tuple(anchor_frames)
    hit = _NAT_CACHE.get(key)
    if hit is not None and hit[0] == ftup:
        return hit[1], hit[2], hit[3]
    m_cnt = len(anchor_indices)
    t_a = np.asarray(anchor_indices, dtype=np.float64)
    y_a = np.empty((m_cnt, n_sub), dtype=np.float64)
    for i, fb in enumerate(ftup):
        y_a[i] = np.frombuffer(fb, dtype=np.uint8)
    sec = _solve_natural_cubic_second_derivs(t_a, y_a)
    if len(_NAT_CACHE) >= _NAT_CACHE_MAX:
        _NAT_CACHE.pop(next(iter(_NAT_CACHE)))
    _NAT_CACHE[key] = (ftup, t_a, y_a, sec)
    return t_a, y_a, sec


def predict_gap_frames(
    anchor_indices: Sequence[int],
    anchor_frames: Sequence[bytes],
    query_indices: Sequence[int],
    predictor: str,
    shape: Tuple[int, int, int],
) -> Dict[int, np.ndarray]:
    """
    Predikerer alle `query_indices` fra de dekodede `anchor_frames` ved hjelp av
    `predictor`. Returnerer `dict[t] -> np.ndarray(shape=(H, W, C), dtype=uint8)`.

    Bruker eksakt lokal stensil-slicing for alle lokale prediktorer (og cachet
    Thomas-løser for global `cubic_natural`), 100 % bit-identisk og ~10-40x raskere!
    """
    if predictor not in PRED_FROM_NAME:
        raise ValueError(f"Ukjent prediktor: {predictor!r}")
    if not query_indices:
        return {}
    if not anchor_indices or len(anchor_indices) != len(anchor_frames):
        raise ValueError("anchor_indices og anchor_frames må være ikke-tomme og like lange")

    h_px, w_px, ch = shape
    n_sub = h_px * w_px * ch
    m_cnt = len(anchor_indices)
    t_a_full = np.asarray(anchor_indices, dtype=np.float64)

    # Hvis kun 1 anker finnes: alle prediktorer returnerer kopi av dette ankeret
    if m_cnt == 1:
        a0 = np.frombuffer(anchor_frames[0], dtype=np.uint8).reshape(h_px, w_px, ch).copy()
        return {int(t): a0.copy() for t in query_indices}

    q_list = [int(t) for t in query_indices]

    # Rask sti for prev_hold og nearest (ingen float64 nødvendig!)
    if predictor == "prev_hold":
        out_u8: Dict[int, np.ndarray] = {}
        for ti in q_list:
            a = int(np.searchsorted(t_a_full, ti, side="right")) - 1
            a = max(0, min(m_cnt - 1, a))
            out_u8[ti] = np.frombuffer(anchor_frames[a], dtype=np.uint8).reshape(h_px, w_px, ch).copy()
        return out_u8

    if predictor == "nearest":
        out_u8 = {}
        for ti in q_list:
            a = int(np.searchsorted(t_a_full, ti, side="right")) - 1
            a = max(0, min(m_cnt - 2, a))
            dl = ti - anchor_indices[a]
            dr = anchor_indices[a + 1] - ti
            pick = a if dl <= dr else (a + 1)
            out_u8[ti] = np.frombuffer(anchor_frames[pick], dtype=np.uint8).reshape(h_px, w_px, ch).copy()
        return out_u8

    # Global naturlig kubisk spline (cachet Thomas-løsning per anker-sett)
    if predictor == "cubic_natural":
        t_a, y_a, sec = _get_natural_cubic_cached(anchor_indices, anchor_frames, n_sub)
        pred_f64: Dict[int, np.ndarray] = {}
        for t in q_list:
            a = max(0, min(m_cnt - 2, int(np.searchsorted(t_a, t, side="right")) - 1))
            h = t_a[a + 1] - t_a[a]
            alpha = (t_a[a + 1] - float(t)) / h
            beta = (float(t) - t_a[a]) / h
            h2_6 = (h * h) / 6.0
            pred_f64[t] = (
                alpha * y_a[a]
                + beta * y_a[a + 1]
                + ((alpha * alpha * alpha - alpha) * sec[a]
                   + (beta * beta * beta - beta) * sec[a + 1]) * h2_6
            )
        return {t: _quantize_u8(arr).reshape(h_px, w_px, ch) for t, arr in pred_f64.items()}

    # Eksakt lokal stensil-slicing (kopierer kun de 2..7 ankerbildene rundt q_list!)
    a_min = max(0, min(m_cnt - 2, int(np.searchsorted(t_a_full, min(q_list), side="right")) - 1))
    a_max = max(0, min(m_cnt - 2, int(np.searchsorted(t_a_full, max(q_list), side="right")) - 1))
    pad_l, pad_r = {
        "linear": (0, 1),
        "linear_extrap": (1, 1),
        "catmull_rom": (1, 2),
        "bspline_cubic": (1, 2),
        "pchip": (2, 3),
        "akima": (3, 4),
    }[predictor]
    lo = max(0, a_min - pad_l)
    hi = min(m_cnt, a_max + pad_r + 1)
    t_a = t_a_full[lo:hi]
    sub_m = hi - lo
    y_a = np.empty((sub_m, n_sub), dtype=np.float64)
    for i in range(sub_m):
        y_a[i] = np.frombuffer(anchor_frames[lo + i], dtype=np.uint8)

    pred_f64 = {}

    if predictor == "linear":
        for t in q_list:
            a = max(0, min(sub_m - 2, int(np.searchsorted(t_a, t, side="right")) - 1))
            u = (float(t) - t_a[a]) / (t_a[a + 1] - t_a[a])
            pred_f64[t] = (1.0 - u) * y_a[a] + u * y_a[a + 1]

    elif predictor == "linear_extrap":
        for t in q_list:
            a = max(0, min(sub_m - 1, int(np.searchsorted(t_a, t, side="right")) - 1))
            if lo + a == 0:
                pred_f64[t] = y_a[0]
            else:
                dt_prev = t_a[a] - t_a[a - 1]
                ratio = (float(t) - t_a[a]) / dt_prev
                pred_f64[t] = y_a[a] + ratio * (y_a[a] - y_a[a - 1])

    elif predictor == "catmull_rom":
        slopes = _compute_catmull_rom_slopes(t_a, y_a)
        pred_f64 = _eval_hermite_batch(t_a, y_a, slopes, q_list)

    elif predictor == "pchip":
        slopes = _compute_pchip_slopes(t_a, y_a)
        pred_f64 = _eval_hermite_batch(t_a, y_a, slopes, q_list)

    elif predictor == "akima":
        slopes = _compute_akima_slopes(t_a, y_a)
        pred_f64 = _eval_hermite_batch(t_a, y_a, slopes, q_list)

    elif predictor == "bspline_cubic":
        for t in q_list:
            a = max(0, min(sub_m - 2, int(np.searchsorted(t_a, t, side="right")) - 1))
            p0 = y_a[max(0, a - 1)]
            p1 = y_a[a]
            p2 = y_a[min(sub_m - 1, a + 1)]
            p3 = y_a[min(sub_m - 1, a + 2)]
            u = (float(t) - t_a[a]) / (t_a[a + 1] - t_a[a])
            u2 = u * u
            u3 = u2 * u
            omu = 1.0 - u
            b0 = (omu * omu * omu) / 6.0
            b1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
            b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
            b3 = u3 / 6.0
            pred_f64[t] = b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3

    return {t: _quantize_u8(arr).reshape(h_px, w_px, ch) for t, arr in pred_f64.items()}


def compute_residual_stats(orig_u8: np.ndarray, pred_u8: np.ndarray) -> dict:
    """Beregner eksakte feil-, PSNR-, null-andel- og 0.-ordens entropimål."""
    diff_i16 = orig_u8.astype(np.int16) - pred_u8.astype(np.int16)
    abs_err = np.abs(diff_i16)
    n = max(1, diff_i16.size)
    mse = float(np.mean(diff_i16.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0.0 else (10.0 * math.log10((255.0 * 255.0) / mse))
    mae = float(np.mean(abs_err))
    rmse = math.sqrt(mse)
    max_err = int(abs_err.max()) if abs_err.size else 0
    zero_pct = 100.0 * float(np.count_nonzero(abs_err == 0)) / n
    le2_pct = 100.0 * float(np.count_nonzero(abs_err <= 2)) / n

    mod_res = np.subtract(orig_u8, pred_u8, dtype=np.uint8).ravel()
    counts = np.bincount(mod_res, minlength=256)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / nz.sum()
    h0 = float(-np.sum(probs * np.log2(probs)))
    return {
        "mse": mse,
        "psnr_db": psnr,
        "mae": mae,
        "rmse": rmse,
        "max_abs_err": max_err,
        "zero_pct": zero_pct,
        "within_2_pct": le2_pct,
        "entropy_h0_bpb": h0,
    }


def render_error_heatmap_ppm(
    orig_bytes: bytes,
    pred_bytes: bytes,
    width: int,
    height: int,
    channels: int,
    zoom: int = 2,
    gain: float = 4.5,
) -> bytes:
    """Tegner visuelt varmekart av |F_t - P_t| som binær PPM P6 (for rask GUI-spoling)."""
    o = np.frombuffer(orig_bytes, dtype=np.uint8).reshape(height, width, channels).astype(np.float32)
    p = np.frombuffer(pred_bytes, dtype=np.uint8).reshape(height, width, channels).astype(np.float32)
    err = np.abs(o - p).max(axis=2) if channels > 1 else np.abs(o[:, :, 0] - p[:, :, 0])
    norm = np.clip((err * gain) / 255.0, 0.0, 1.0)

    # Mørk blå (0) -> cyan -> gul -> rødrosa (stor feil)
    r = np.clip(np.where(norm < 0.45, 11 + norm * 120, 65 + (norm - 0.45) * 345), 0, 255)
    g = np.clip(np.where(norm < 0.35, 17 + norm * 420,
                np.where(norm < 0.72, 164 + (norm - 0.35) * 210, 242 - (norm - 0.72) * 650)), 0, 255)
    b = np.clip(np.where(norm < 0.30, 32 + norm * 520,
                np.where(norm < 0.65, 188 - (norm - 0.30) * 480, 20 + (norm - 0.65) * 200)), 0, 255)
    rgb = np.stack([r, g, b], axis=2).astype(np.uint8)
    if zoom > 1:
        rgb = np.repeat(np.repeat(rgb, zoom, axis=0), zoom, axis=1)
    zh, zw, _ = rgb.shape
    return f"P6\n{zw} {zh}\n255\n".encode("ascii") + rgb.tobytes()
