"""
Videokilder for Delta-Huffman visualisering.

Støtter:
1. 3 ferdiggenererte AI-naturvideoer i `videos/` (både standard `.mp4` og
   tapsfri `.dhclip` som kjører direkte i ren Python 3 uten eksterne pakker):
   - Natur 1: Nordlys over norsk fjord (`01_nordlys_fjord`)
   - Natur 2: Fossefall i granskog (`02_fossefall_skog`)
   - Natur 3: Solnedgang & stormsky over hav (`03_solnedgang_hav`)
2. 3 innebygde prosedyrelle testscener i ren Python 3.
3. Valgfri innlasting av egne videofiler (.mp4, .avi, .mkv, .mov via OpenCV
   hvis installert, .dhclip i ren Python, eller .gif/.png/.jpg-mappe via Pillow).
"""

from __future__ import annotations
import math
import os
import struct
import zlib
from typing import Dict, List, Optional, Tuple

_VIDEOS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos"
)

BUILTIN_VIDEO_CLIPS: Dict[str, Tuple[str, str]] = {
    "natur_nordlys": (
        "Natur 1: Nordlys over norsk fjord (AI)",
        os.path.join(_VIDEOS_DIR, "01_nordlys_fjord.dhclip"),
    ),
    "natur_fossefall": (
        "Natur 2: Fossefall i granskog (AI)",
        os.path.join(_VIDEOS_DIR, "02_fossefall_skog.dhclip"),
    ),
    "natur_solnedgang": (
        "Natur 3: Solnedgang & stormsky over hav (AI)",
        os.path.join(_VIDEOS_DIR, "03_solnedgang_hav.dhclip"),
    ),
}

SCENE_PRESETS: Dict[str, str] = {
    "natur_nordlys": BUILTIN_VIDEO_CLIPS["natur_nordlys"][0],
    "natur_fossefall": BUILTIN_VIDEO_CLIPS["natur_fossefall"][0],
    "natur_solnedgang": BUILTIN_VIDEO_CLIPS["natur_solnedgang"][0],
    "dynamisk": "Testscene: Dynamiske scener + sceneskift",
    "rolig": "Testscene: Rolig bevegelse (Maks delta)",
    "stress": "Testscene: Høy entropi & hyppige sceneskift",
}

DEFAULT_PRESET = "natur_nordlys"


def frames_to_ppm(data: bytes, width: int, height: int, channels: int) -> bytes:
    """
    Konverterer rå gråtone (1 kanal) eller RGB (3 kanaler) bytes til
    binær PPM (P6) som Tkinter PhotoImage støtter direkte uten Pillow.
    """
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    if channels == 3:
        return header + data
    rgb = bytearray(width * height * 3)
    rgb[0::3] = data
    rgb[1::3] = data
    rgb[2::3] = data
    return header + bytes(rgb)


def frames_diff_to_ppm(
    curr: bytes, prev: Optional[bytes], width: int, height: int, channels: int
) -> bytes:
    """
    Lager et visuelt endringskart (PPM P6) mellom forrige bilde og gjeldende bilde,
    slik at man tydelig ser hvor i bildet endringen/komprimeringen skjedde.
    """
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    if prev is None or len(prev) != len(curr):
        return frames_to_ppm(curr, width, height, channels)

    rgb = bytearray(width * height * 3)
    if channels == 3:
        for i in range(width * height):
            o = i * 3
            dr = abs(curr[o] - prev[o])
            dg = abs(curr[o + 1] - prev[o + 1])
            db = abs(curr[o + 2] - prev[o + 2])
            d = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
            if d == 0:
                rgb[o] = curr[o] >> 3
                rgb[o + 1] = curr[o + 1] >> 3
                rgb[o + 2] = curr[o + 2] >> 3
            else:
                amp = min(255, 64 + d * 3)
                rgb[o] = amp
                rgb[o + 1] = min(255, d * 2)
                rgb[o + 2] = 28
    else:
        for i in range(width * height):
            d = abs(curr[i] - prev[i])
            o = i * 3
            if d == 0:
                v = curr[i] >> 3
                rgb[o] = v
                rgb[o + 1] = v
                rgb[o + 2] = v
            else:
                rgb[o] = min(255, 64 + d * 3)
                rgb[o + 1] = min(255, d * 2)
                rgb[o + 2] = 28
    return header + bytes(rgb)


def _rgb_to_gray(rgb_bytes: bytes, n_pixels: int) -> bytes:
    gray = bytearray(n_pixels)
    for i in range(n_pixels):
        o = i * 3
        gray[i] = (rgb_bytes[o] * 77 + rgb_bytes[o + 1] * 150 + rgb_bytes[o + 2] * 29) >> 8
    return bytes(gray)


def _resize_nearest(
    data: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int, channels: int
) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return data
    out = bytearray(dst_w * dst_h * channels)
    x_map = [(x * src_w) // dst_w for x in range(dst_w)]
    for y in range(dst_h):
        sy = (y * src_h) // dst_h
        s_row = sy * src_w * channels
        d_row = y * dst_w * channels
        if channels == 3:
            for x in range(dst_w):
                so = s_row + x_map[x] * 3
                do = d_row + x * 3
                out[do] = data[so]
                out[do + 1] = data[so + 1]
                out[do + 2] = data[so + 2]
        else:
            for x in range(dst_w):
                out[d_row + x] = data[s_row + x_map[x]]
    return bytes(out)


class VideoSource:
    """Abstrakt baseklasse for videokilder."""

    def __init__(self, width: int = 128, height: int = 96, channels: int = 3) -> None:
        self.width = width
        self.height = height
        self.channels = channels
        self.frame_index = 0
        self.scene_label = "Ukjent"

    def reset(self) -> None:
        self.frame_index = 0

    def suggested_frame_count(self, default: int = 90) -> int:
        return default

    def next_frame(self) -> Tuple[bytes, str]:
        raise NotImplementedError


class DhClipVideoSource(VideoSource):
    """
    Leser tapsfrie `.dhclip`-videoklipp (zlib-pakket inter-frame delta) i ren Python 3
    uten noen eksterne pakker. Brukes for de 3 innebygde AI-naturvideoene.
    """

    HEADER_FMT = ">4sHHHHI"
    HEADER_SIZE = struct.calcsize(HEADER_FMT)

    def __init__(
        self,
        path: str,
        title: Optional[str] = None,
        width: int = 128,
        height: int = 96,
        channels: int = 3,
    ) -> None:
        super().__init__(width, height, channels)
        self.path = path
        self.title = title or os.path.basename(path)
        self.frames: List[bytes] = []
        self._load_dhclip()

    def _load_dhclip(self) -> None:
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Fant ikke videoklipp: {self.path}")
        with open(self.path, "rb") as f:
            raw = f.read()
        if len(raw) < self.HEADER_SIZE:
            raise ValueError(f"Ugyldig .dhclip-fil: {self.path}")
        magic, w, h, ch, _fps, n_frames = struct.unpack(self.HEADER_FMT, raw[: self.HEADER_SIZE])
        if magic != b"DHCL":
            raise ValueError(f"Ugyldig .dhclip-magic: {magic!r}")

        decompressed = zlib.decompress(raw[self.HEADER_SIZE :])
        frame_len = w * h * ch
        if len(decompressed) < frame_len * n_frames:
            raise ValueError("Dekodet .dhclip-strøm er kortere enn forventet")

        prev: Optional[bytes] = None
        for i in range(n_frames):
            chunk = decompressed[i * frame_len : (i + 1) * frame_len]
            if prev is None:
                rgb_fr = chunk
            else:
                rgb_fr = bytes((a + b) & 0xFF for a, b in zip(prev, chunk))
            prev = rgb_fr

            fr = rgb_fr
            if w != self.width or h != self.height:
                fr = _resize_nearest(fr, w, h, self.width, self.height, ch)
            if self.channels == 1 and ch == 3:
                fr = _rgb_to_gray(fr, self.width * self.height)
            self.frames.append(fr)

    def suggested_frame_count(self, default: int = 90) -> int:
        return len(self.frames) if self.frames else default

    def next_frame(self) -> Tuple[bytes, str]:
        idx = self.frame_index % len(self.frames)
        self.frame_index += 1
        self.scene_label = self.title
        return self.frames[idx], f"{self.title} ({idx + 1}/{len(self.frames)})"


class ProceduralVideoSource(VideoSource):
    """
    Rask prosedyrell videogenerator i ren Python for syntetiske testscener.
    """

    def __init__(
        self,
        preset: str = "dynamisk",
        width: int = 128,
        height: int = 96,
        channels: int = 3,
    ) -> None:
        super().__init__(width, height, channels)
        self.preset = preset if preset in ("dynamisk", "rolig", "stress") else "dynamisk"
        self._sin_lut = [int(127.5 + 127.5 * math.sin(i * 2.0 * math.pi / 256.0)) for i in range(256)]

    def set_preset(self, preset: str) -> None:
        if preset in ("dynamisk", "rolig", "stress"):
            self.preset = preset

    def set_channels(self, channels: int) -> None:
        self.channels = 1 if channels == 1 else 3

    def _fill_rect_rgb(
        self, buf: bytearray, x0: int, y0: int, rw: int, rh: int, r: int, g: int, b: int
    ) -> None:
        w = self.width
        h = self.height
        x1 = min(w, max(0, x0 + rw))
        y1 = min(h, max(0, y0 + rh))
        x0 = max(0, min(w, x0))
        y0 = max(0, min(h, y0))
        if x1 <= x0 or y1 <= y0:
            return
        row_bytes = bytes([r, g, b]) * (x1 - x0)
        span = (x1 - x0) * 3
        for y in range(y0, y1):
            off = (y * w + x0) * 3
            buf[off : off + span] = row_bytes

    def _fill_circle_rgb(
        self, buf: bytearray, cx: int, cy: int, radius: int, r: int, g: int, b: int
    ) -> None:
        w = self.width
        h = self.height
        r2 = radius * radius
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)
        pixel = bytes([r, g, b])
        for y in range(y0, y1):
            dy = y - cy
            dx_max = int(math.isqrt(max(0, r2 - dy * dy)))
            x0 = max(0, cx - dx_max)
            x1 = min(w, cx + dx_max + 1)
            if x1 > x0:
                off = (y * w + x0) * 3
                buf[off : off + (x1 - x0) * 3] = pixel * (x1 - x0)

    def _render_scene_calm_orb(self, t: int) -> Tuple[bytearray, str]:
        w, h = self.width, self.height
        buf = bytearray(w * h * 3)
        shift = (t * 2) & 255
        lut = self._sin_lut
        for y in range(h):
            v = ((y * 180) // h + (lut[(shift + y) & 255] >> 4)) & 255
            r = (v >> 3) << 3
            g = ((24 + (v >> 1)) >> 3) << 3
            b = ((64 + (v >> 2)) >> 3) << 3
            buf[y * w * 3 : (y + 1) * w * 3] = bytes([r, g, b]) * w

        cx = int(w * 0.5 + math.cos(t * 0.09) * (w * 0.30))
        cy = int(h * 0.5 + math.sin(t * 0.13) * (h * 0.25))
        self._fill_circle_rgb(buf, cx, cy, 16, 240, 184, 48)
        self._fill_circle_rgb(buf, cx - 4, cy - 4, 6, 255, 240, 192)
        bx = (t * 3) % max(1, w - 24)
        self._fill_rect_rgb(buf, bx, h - 14, 24, 8, 56, 216, 200)
        return buf, "Scene A: Rolig bevegelse"

    def _render_scene_checker_blocks(self, t: int) -> Tuple[bytearray, str]:
        w, h = self.width, self.height
        buf = bytearray(w * h * 3)
        cell = 16
        c1 = bytes([24, 32, 48]) * cell
        c2 = bytes([40, 56, 80]) * cell
        tiles_x = (w + cell - 1) // cell
        row_a = ((c1 + c2) * ((tiles_x // 2) + 1))[: w * 3]
        row_b = ((c2 + c1) * ((tiles_x // 2) + 1))[: w * 3]

        for y in range(h):
            off = y * w * 3
            buf[off : off + w * 3] = row_a if ((y // cell) & 1) == 0 else row_b

        for i, (col, sx, sy) in enumerate([
            ((232, 72, 85), 5, 3),
            ((64, 208, 136), 4, 5),
            ((248, 200, 56), 6, 4),
        ]):
            px = abs(((t * sx + i * 31) % (2 * (w - 22))) - (w - 22))
            py = abs(((t * sy + i * 19) % (2 * (h - 22))) - (h - 22))
            self._fill_rect_rgb(buf, px, py, 20, 20, col[0], col[1], col[2])
        return buf, "Scene B: Kontrast & Blokker"

    def _render_scene_radar_bars(self, t: int) -> Tuple[bytearray, str]:
        w, h = self.width, self.height
        buf = bytearray(w * h * 3)
        bg_row = bytes([36, 20, 28]) * w
        for y in range(h):
            buf[y * w * 3 : (y + 1) * w * 3] = bg_row

        n_bars = 8
        bw = max(6, (w - 16) // n_bars)
        lut = self._sin_lut
        for i in range(n_bars):
            phase = (t * 6 + i * 29) & 255
            bh = 12 + ((lut[phase] * (h - 24)) >> 8)
            x0 = 8 + i * bw
            y0 = h - 8 - bh
            r = 160 + ((i * 11) & 95)
            g = 72 + ((lut[(phase + 64) & 255]) >> 1)
            b = 96 + ((i * 17) & 127)
            self._fill_rect_rgb(buf, x0, y0, bw - 3, bh, r & 248, g & 248, b & 248)

        sy = (t * 2) % h
        self._fill_rect_rgb(buf, 0, sy, w, 2, 248, 248, 248)
        return buf, "Scene C: Frekvensstolper"

    def _render_scene_entropy_burst(self, t: int) -> Tuple[bytearray, str]:
        w, h = self.width, self.height
        buf = bytearray(w * h * 3)
        lut = self._sin_lut
        phase = t * 5
        for y in range(h):
            row_off = y * w * 3
            yv = lut[(y * 3 + phase) & 255]
            for x in range(w):
                xv = lut[(x * 4 - phase) & 255]
                mix = (xv + yv + ((x ^ y) << 1)) & 255
                off = row_off + x * 3
                buf[off] = mix
                buf[off + 1] = lut[(mix + 85) & 255]
                buf[off + 2] = lut[(mix + 170) & 255]
        return buf, "Scene D: Tekstur & Høy entropi"

    def next_frame(self) -> Tuple[bytes, str]:
        t = self.frame_index
        self.frame_index += 1

        if self.preset == "rolig":
            rgb_buf, label = self._render_scene_calm_orb(t)
        elif self.preset == "stress":
            phase = (t // 15) % 4
            if phase == 0:
                rgb_buf, label = self._render_scene_checker_blocks(t)
            elif phase == 1:
                rgb_buf, label = self._render_scene_entropy_burst(t)
            elif phase == 2:
                rgb_buf, label = self._render_scene_radar_bars(t)
            else:
                rgb_buf, label = self._render_scene_calm_orb(t)
        else:
            phase = (t // 30) % 4
            if phase == 0:
                rgb_buf, label = self._render_scene_calm_orb(t)
            elif phase == 1:
                rgb_buf, label = self._render_scene_checker_blocks(t)
            elif phase == 2:
                rgb_buf, label = self._render_scene_radar_bars(t)
            else:
                rgb_buf, label = self._render_scene_entropy_burst(t)

        if self.channels == 1:
            self.scene_label = label
            return _rgb_to_gray(bytes(rgb_buf), self.width * self.height), label

        self.scene_label = label
        return bytes(rgb_buf), label


class FileVideoSource(VideoSource):
    """
    Laster egen videofil (.mp4, .avi, .mkv, .mov via OpenCV hvis installert,
    .dhclip i ren Python 3, eller animert .gif / bildemappe via Pillow).
    """

    def __init__(
        self,
        path: str,
        width: int = 128,
        height: int = 96,
        channels: int = 3,
    ) -> None:
        super().__init__(width, height, channels)
        self.path = path
        self.frames: List[bytes] = []
        self._load_frames()

    def _load_frames(self) -> None:
        ext = os.path.splitext(self.path)[1].lower()

        if ext == ".dhclip":
            clip = DhClipVideoSource(self.path, width=self.width, height=self.height, channels=self.channels)
            self.frames = clip.frames
            return

        if ext in (".mp4", ".avi", ".mkv", ".mov", ".webm"):
            try:
                import cv2  # type: ignore

                cap = cv2.VideoCapture(self.path)
                if not cap.isOpened():
                    raise RuntimeError(f"Kunne ikke åpne videofil: {self.path}")
                max_frames = 300
                while len(self.frames) < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    resized = cv2.resize(frame, (self.width, self.height))
                    if self.channels == 1:
                        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                        self.frames.append(gray.tobytes())
                    else:
                        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                        self.frames.append(rgb.tobytes())
                cap.release()
                if self.frames:
                    return
            except ImportError as exc:
                # Fallback til matchende .dhclip hvis brukeren åpnet en av de medfølgende .mp4-filene
                sibling_dh = os.path.splitext(self.path)[0] + ".dhclip"
                if os.path.exists(sibling_dh):
                    clip = DhClipVideoSource(
                        sibling_dh, width=self.width, height=self.height, channels=self.channels
                    )
                    self.frames = clip.frames
                    return
                raise RuntimeError(
                    "OpenCV (opencv-python) er ikke installert. "
                    "Installer med 'pip install opencv-python' for eksterne MP4/AVI, "
                    "eller velg en av de 3 innebygde AI-naturvideoene."
                ) from exc

        try:
            from PIL import Image, ImageSequence  # type: ignore

            if os.path.isdir(self.path):
                files = sorted(
                    f
                    for f in os.listdir(self.path)
                    if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp", ".ppm")
                )
                for fn in files[:300]:
                    im = Image.open(os.path.join(self.path, fn))
                    im = im.resize((self.width, self.height))
                    im = im.convert("L" if self.channels == 1 else "RGB")
                    self.frames.append(im.tobytes())
            else:
                im = Image.open(self.path)
                for frame in ImageSequence.Iterator(im):
                    fr = frame.resize((self.width, self.height))
                    fr = fr.convert("L" if self.channels == 1 else "RGB")
                    self.frames.append(fr.tobytes())
                    if len(self.frames) >= 300:
                        break
        except ImportError as exc:
            raise RuntimeError(
                "Pillow er ikke installert for bilde-/GIF-innlasting. "
                "Bruk innebygde AI-naturvideoer eller installer 'pip install pillow'."
            ) from exc

        if not self.frames:
            raise RuntimeError(f"Fant ingen lesbare videobilder i: {self.path}")

    def suggested_frame_count(self, default: int = 90) -> int:
        return len(self.frames) if self.frames else default

    def next_frame(self) -> Tuple[bytes, str]:
        data = self.frames[self.frame_index % len(self.frames)]
        self.frame_index += 1
        name = os.path.basename(self.path)
        return data, f"Fil: {name} ({(self.frame_index - 1) % len(self.frames) + 1}/{len(self.frames)})"


def create_preset_source(
    preset: str,
    width: int = 128,
    height: int = 96,
    channels: int = 3,
) -> VideoSource:
    """Oppretter videokilde fra preset-nøkkel (AI-naturvideo eller prosedyrell testscene)."""
    if preset in BUILTIN_VIDEO_CLIPS:
        title, path = BUILTIN_VIDEO_CLIPS[preset]
        return DhClipVideoSource(
            path=path, title=title, width=width, height=height, channels=channels
        )
    return ProceduralVideoSource(
        preset=preset, width=width, height=height, channels=channels
    )
