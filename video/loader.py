"""
Laster de 6 videokildene (3 AI-naturvideoer + 3 prosedyrelle testscener).
Bruker lokal `video/generator.py` (og `videos/*.dhclip`) som standard slik at
repoet kan kjøres 100 % frittstående uten eksterne stier, med valgfri overstyring
via miljøvariabelen `DH_VIDEO_SOURCE_REPO`.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Dict, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENV_REPO = os.environ.get("DH_VIDEO_SOURCE_REPO")

if _ENV_REPO and os.path.exists(os.path.join(_ENV_REPO, "video", "generator.py")):
    _gen_path = os.path.join(_ENV_REPO, "video", "generator.py")
    _spec = importlib.util.spec_from_file_location("_ext_video_generator", _gen_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
else:
    from video import generator as _mod  # type: ignore[no-redef]

DEFAULT_PRESET: str = _mod.DEFAULT_PRESET
SCENE_PRESETS: Dict[str, str] = dict(_mod.SCENE_PRESETS)
PRESET_KEYS: List[str] = [
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
]


def load_preset_frames(
    preset_key: str,
    num_frames: int = 88,
    width: int = 128,
    height: int = 96,
    channels: int = 3,
) -> Tuple[List[bytes], str]:
    """Returnerer (liste_av_rå_bildedata, kildenavn)."""
    src = _mod.create_preset_source(preset_key, width, height, channels)
    src.reset()
    frames: List[bytes] = []
    for _ in range(num_frames):
        fb, _label = src.next_frame()
        frames.append(fb)
    return frames, SCENE_PRESETS[preset_key]
