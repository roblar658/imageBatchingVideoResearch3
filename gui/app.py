"""
To-fase Tkinter GUI studio for Temporal Prediksjon + Out-of-Order Strided
Anker-Batching (8/16/32/64 bit) med og uten Huffman og Quadtree.

Alle bakgrunnstråder kommuniserer strengt trådsikkert via `queue.Queue`
pollet fra Tkinter-hovedtråden (`after(30, ...)`).
"""

from __future__ import annotations

import math
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

from codec.batch_huffman import SUPPORTED_BIT_WIDTHS
from codec.predictors import (
    PREDICTOR_INFO,
    PREDICTOR_ORDER,
    is_stride_within_clip,
    render_error_heatmap_ppm,
    theoretical_batch_span_frames,
)
from codec.quadtree import (
    DEFAULT_CALM_THRESH,
    QuadtreeGrid,
    SUPPORTED_MIN_BLOCKS,
    render_frame_with_qt_overlay_ppm,
    render_qt_change_map_ppm,
    render_qt_depth_map_ppm,
)
from network.stream_nodes import (
    CODEC_COMBOS,
    CODEC_COMBO_LABELS,
    PacketTelemetry,
    PredBatchReport,
    run_pred_stream,
)
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    create_preset_source,
)

# Mørk konsistent fargepalett
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"
C_BLUE = "#38bdf8"
C_GREEN = "#10b981"
C_AMBER = "#f59e0b"
C_ROSE = "#f43f5e"
C_PURP = "#a78bfa"
C_CYAN = "#22d3ee"
C_YEL = "#facc15"

STRIDE_CHOICES = ("1", "2", "3", "4", "6", "8", "12", "16", "24")
QT_CHOICES = ("flat", "skip", "dual", "hybrid")
RUN_MODES = (
    "Tapsfri (residual)",
    "Nær-tapsfri (tol=2)",
    "Kun prediksjon (drop-gap)",
)
RIGHT_VIEWS = (
    "Predikert (uten residual)",
    "Feilkart |F - P| (×4.5)",
    "ΔQuadtree-kart",
    "Dybdekart (32→4)",
    "Dekodet (CRC32)",
)


def _raw_to_ppm(frame_bytes: bytes, w: int, h: int, ch: int, zoom: int = 3) -> bytes:
    import numpy as np
    if ch == 3:
        arr = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(h, w, 3)
    else:
        g = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(h, w)
        arr = np.stack([g, g, g], axis=2)
    if zoom > 1:
        arr = np.repeat(np.repeat(arr, zoom, axis=0), zoom, axis=1)
    zh, zw, _ = arr.shape
    return f"P6\n{zw} {zh}\n255\n".encode("ascii") + arr.tobytes()


def _fmt_psnr(val: float) -> str:
    return "∞ dB" if not math.isfinite(val) else f"{val:.2f} dB"


class PredictionVideoStudioApp:
    def __init__(
        self,
        root: tk.Tk,
        preset: str = DEFAULT_PRESET,
        video_path: Optional[str] = None,
        bit_width: int = 16,
        stride: int = 2,
        predictor: str = "linear",
        use_huffman: bool = True,
        qt_mode: str = "dual",
        min_block: int = 4,
        calm_thresh: int = DEFAULT_CALM_THRESH,
        tol: int = 0,
        drop_gap: bool = False,
        escape_singletons: bool = True,
        stability: float = 0.35,
        num_frames: int = 88,
        width: int = 128,
        height: int = 96,
        channels: int = 3,
        target_fps: float = 15.0,
    ) -> None:
        self.root = root
        self.root.title("Temporal Prediksjon & Out-of-Order Batch-DCH Studio (8/16/32/64 bit)")
        self.root.configure(bg=BG_ROOT)
        self.root.geometry("1420x910")
        self.root.minsize(1180, 740)

        self.video_path = video_path
        self.width = width
        self.height = height
        self.channels = channels
        self.min_block = min_block
        self.calm_thresh = calm_thresh
        self.stability = stability
        self.target_fps = target_fps

        self._preset_labels = {v: k for k, v in SCENE_PRESETS.items()}
        self._pred_labels = {PREDICTOR_INFO[k].short_label: k for k in PREDICTOR_ORDER}

        self.var_scene = tk.StringVar(value=SCENE_PRESETS.get(preset, SCENE_PRESETS[DEFAULT_PRESET]))
        self.var_pred = tk.StringVar(value=PREDICTOR_INFO[predictor].short_label)
        self.var_stride = tk.StringVar(value=str(stride if str(stride) in STRIDE_CHOICES else 2))
        self.var_bits = tk.StringVar(value=f"{bit_width}")
        self.var_huff = tk.BooleanVar(value=use_huffman)
        self.var_qt = tk.StringVar(value=qt_mode)
        self.var_esc = tk.BooleanVar(value=escape_singletons)
        init_mode = RUN_MODES[2] if drop_gap else (RUN_MODES[1] if tol > 0 else RUN_MODES[0])
        self.var_mode = tk.StringVar(value=init_mode)
        self.var_frames = tk.StringVar(value=str(num_frames))
        self.var_overlay = tk.BooleanVar(value=True)
        self.var_rview = tk.StringVar(value=RIGHT_VIEWS[1])
        self.var_speed = tk.StringVar(value="1.0×")

        self._running = False
        self._playing = False
        self._play_after_id: Optional[str] = None
        self._report: Optional[PredBatchReport] = None
        self._selected_idx = 0
        self._stream_q: queue.Queue = queue.Queue()
        self._photo_left: Optional[tk.PhotoImage] = None
        self._photo_right: Optional[tk.PhotoImage] = None
        self._live_frames_buf: List[Tuple[str, bytes]] = []

        self._configure_ttk()
        self._build_ui()
        self._bind_keys()
        self._start_stream()

    def _configure_ttk(self) -> None:
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("TCombobox", fieldbackground=BG_PANEL, background=BG_PANEL,
                     foreground=FG_TEXT, arrowcolor=C_BLUE, bordercolor=BORDER)
        st.map("TCombobox", fieldbackground=[("readonly", BG_PANEL)],
               foreground=[("readonly", FG_TEXT)])

    def _build_ui(self) -> None:
        # --- Toppkontrollrad 1: Scene, prediktor, stride, bit-bredde, knapper ---
        top = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="x", padx=8, pady=(8, 4))

        r1 = tk.Frame(top, bg=BG_CARD)
        r1.pack(fill="x", padx=8, pady=(6, 3))

        def _lbl(parent: tk.Widget, txt: str) -> None:
            tk.Label(parent, text=txt, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(side="left", padx=(6, 2))

        _lbl(r1, "Scene:")
        cmb_s = ttk.Combobox(r1, textvariable=self.var_scene, values=list(SCENE_PRESETS.values()),
                             state="readonly", width=21)
        cmb_s.pack(side="left", padx=2)
        cmb_s.bind("<<ComboboxSelected>>", lambda _e: setattr(self, "video_path", None))

        tk.Button(r1, text="📂 Fil", command=self._pick_file, bg=BG_PANEL, fg=FG_TEXT,
                  relief="flat", font=("Segoe UI", 8), padx=6).pack(side="left", padx=(2, 6))

        _lbl(r1, "Prediktor:")
        ttk.Combobox(r1, textvariable=self.var_pred,
                     values=[PREDICTOR_INFO[k].short_label for k in PREDICTOR_ORDER],
                     state="readonly", width=13).pack(side="left", padx=2)

        _lbl(r1, "Avstand d:")
        ttk.Combobox(r1, textvariable=self.var_stride, values=list(STRIDE_CHOICES),
                     state="readonly", width=4).pack(side="left", padx=2)

        _lbl(r1, "Bit W:")
        ttk.Combobox(r1, textvariable=self.var_bits, values=[str(b) for b in SUPPORTED_BIT_WIDTHS],
                     state="readonly", width=4).pack(side="left", padx=2)

        _lbl(r1, "Bilder:")
        tk.Entry(r1, textvariable=self.var_frames, width=4, bg=BG_PANEL, fg=FG_TEXT,
                 insertbackground=FG_TEXT, relief="flat", justify="center",
                 font=("Segoe UI", 8)).pack(side="left", padx=2)

        self.btn_run = tk.Button(r1, text="▶ Kjør TCP", command=self._start_stream,
                                 bg=C_GREEN, fg="#04150e", font=("Segoe UI", 8, "bold"),
                                 relief="flat", padx=10, pady=2)
        self.btn_run.pack(side="right", padx=3)

        tk.Button(r1, text="📏 Avstand d_max", command=self._open_stride_dialog,
                  bg=C_AMBER, fg="#1c1100", font=("Segoe UI", 8, "bold"),
                  relief="flat", padx=8, pady=2).pack(side="right", padx=3)

        tk.Button(r1, text="🔍 9 Prediktorer", command=self._open_pred_dialog,
                  bg=C_PURP, fg="#140c29", font=("Segoe UI", 8, "bold"),
                  relief="flat", padx=8, pady=2).pack(side="right", padx=3)

        tk.Button(r1, text="⚡ 2×2 Matrise", command=self._open_matrix_dialog,
                  bg=C_BLUE, fg="#051924", font=("Segoe UI", 8, "bold"),
                  relief="flat", padx=8, pady=2).pack(side="right", padx=3)

        # --- Toppkontrollrad 2: 2×2 kodek-brytere (Huffman × Quadtree) + modus ---
        r2 = tk.Frame(top, bg=BG_CARD)
        r2.pack(fill="x", padx=8, pady=(2, 6))

        tk.Checkbutton(r2, text="Huffman", variable=self.var_huff, bg=BG_CARD, fg=C_CYAN,
                       selectcolor=BG_PANEL, activebackground=BG_CARD, activeforeground=C_CYAN,
                       font=("Segoe UI", 8, "bold")).pack(side="left", padx=(4, 8))

        _lbl(r2, "Quadtree:")
        ttk.Combobox(r2, textvariable=self.var_qt, values=list(QT_CHOICES),
                     state="readonly", width=7).pack(side="left", padx=2)

        tk.Checkbutton(r2, text="Escape (cnt<2)", variable=self.var_esc, bg=BG_CARD, fg=FG_TEXT,
                       selectcolor=BG_PANEL, activebackground=BG_CARD,
                       font=("Segoe UI", 8)).pack(side="left", padx=8)

        _lbl(r2, "Modus:")
        ttk.Combobox(r2, textvariable=self.var_mode, values=list(RUN_MODES),
                     state="readonly", width=23).pack(side="left", padx=2)

        tk.Checkbutton(r2, text="Vis QT-rutenett", variable=self.var_overlay,
                       command=self._refresh_selected_frame, bg=BG_CARD, fg=FG_TEXT,
                       selectcolor=BG_PANEL, activebackground=BG_CARD,
                       font=("Segoe UI", 8)).pack(side="left", padx=10)

        self.lbl_status = tk.Label(r2, text="Klar.", bg=BG_CARD, fg=C_YEL,
                                   font=("Consolas", 8, "bold"), anchor="e")
        self.lbl_status.pack(side="right", padx=6)

        # --- KPI-kort ---
        kpi_bar = tk.Frame(self.root, bg=BG_ROOT)
        kpi_bar.pack(fill="x", padx=8, pady=3)
        self._kpi_vals: Dict[str, tk.Label] = {}
        self._kpi_subs: Dict[str, tk.Label] = {}
        cards = [
            ("rate", "TCP RATE", C_GREEN),
            ("recon", "SLUTT-KVALITET", C_BLUE),
            ("pred", "GAP-PREDIKSJON", C_CYAN),
            ("buf", "REORDER-BUFFER", C_AMBER),
            ("split", "ANKER / GAP WIRE", C_PURP),
            ("crc", "CRC32 / FPS", C_YEL),
        ]
        for key, title, col in cards:
            cf = tk.Frame(kpi_bar, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
            cf.pack(side="left", fill="x", expand=True, padx=3)
            tk.Label(cf, text=title, bg=BG_CARD, fg=FG_MUTED,
                     font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=8, pady=(4, 0))
            vl = tk.Label(cf, text="—", bg=BG_CARD, fg=col,
                          font=("Consolas", 11, "bold"))
            vl.pack(anchor="w", padx=8)
            sl = tk.Label(cf, text="venter...", bg=BG_CARD, fg=FG_MUTED,
                          font=("Consolas", 7))
            sl.pack(anchor="w", padx=8, pady=(0, 4))
            self._kpi_vals[key] = vl
            self._kpi_subs[key] = sl

        # --- Hovedområde: Venstre & høyre bilde ---
        mid = tk.Frame(self.root, bg=BG_ROOT)
        mid.pack(fill="both", expand=True, padx=8, pady=3)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)
        mid.rowconfigure(0, weight=1)

        lf = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        lf.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        lh = tk.Frame(lf, bg=BG_CARD)
        lh.pack(fill="x", padx=8, pady=4)
        self.lbl_left_title = tk.Label(lh, text="Venstre: Original + Quadtree",
                                       bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold"))
        self.lbl_left_title.pack(side="left")
        self.lbl_left_badge = tk.Label(lh, text="", bg=BG_PANEL, fg=C_CYAN,
                                       font=("Consolas", 8, "bold"), padx=6, pady=1)
        self.lbl_left_badge.pack(side="right")
        self.canvas_left = tk.Canvas(lf, bg="#070c17", highlightthickness=0, height=300)
        self.canvas_left.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        rf = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        rf.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        rh = tk.Frame(rf, bg=BG_CARD)
        rh.pack(fill="x", padx=8, pady=4)
        tk.Label(rh, text="Høyre:", bg=BG_CARD, fg=FG_TEXT,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        cmb_rv = ttk.Combobox(rh, textvariable=self.var_rview, values=list(RIGHT_VIEWS),
                              state="readonly", width=24)
        cmb_rv.pack(side="left", padx=6)
        cmb_rv.bind("<<ComboboxSelected>>", lambda _e: self._refresh_selected_frame())
        self.lbl_right_badge = tk.Label(rh, text="", bg=BG_PANEL, fg=C_AMBER,
                                        font=("Consolas", 8, "bold"), padx=6, pady=1)
        self.lbl_right_badge.pack(side="right")
        self.canvas_right = tk.Canvas(rf, bg="#070c17", highlightthickness=0, height=300)
        self.canvas_right.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # --- Spoler (scrubber) + Out-of-order anker/gap-stripe ---
        scrub = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        scrub.pack(fill="x", padx=8, pady=3)

        self.canvas_strip = tk.Canvas(scrub, bg="#09101f", height=18, highlightthickness=0)
        self.canvas_strip.pack(fill="x", padx=10, pady=(6, 0))
        self.canvas_strip.bind("<Button-1>", self._on_strip_click)

        sr = tk.Frame(scrub, bg=BG_CARD)
        sr.pack(fill="x", padx=8, pady=(2, 6))

        tk.Button(sr, text="◀", command=lambda: self._select_frame(self._selected_idx - 1),
                  bg=BG_PANEL, fg=FG_TEXT, relief="flat", width=3).pack(side="left", padx=2)
        self.btn_play = tk.Button(sr, text="▶ Spill", command=self._toggle_play,
                                  bg=C_BLUE, fg="#041522", font=("Segoe UI", 8, "bold"),
                                  relief="flat", width=8)
        self.btn_play.pack(side="left", padx=2)
        tk.Button(sr, text="▶", command=lambda: self._select_frame(self._selected_idx + 1),
                  bg=BG_PANEL, fg=FG_TEXT, relief="flat", width=3).pack(side="left", padx=2)

        ttk.Combobox(sr, textvariable=self.var_speed, values=("0.25×", "0.5×", "1.0×", "1.5×", "2.0×"),
                     state="readonly", width=6).pack(side="left", padx=(6, 4))

        tk.Button(sr, text="⚠ Verste feil", command=self._jump_worst_pred,
                  bg=BG_PANEL, fg=C_ROSE, relief="flat", font=("Segoe UI", 8, "bold"),
                  padx=6).pack(side="left", padx=2)

        self.scale_t = tk.Scale(sr, from_=0, to=87, orient="horizontal", showvalue=False,
                                bg=BG_CARD, fg=FG_TEXT, troughcolor=BG_PANEL,
                                activebackground=C_BLUE, highlightthickness=0,
                                command=self._on_scale_move)
        self.scale_t.pack(side="left", fill="x", expand=True, padx=8)

        self.lbl_frame_info = tk.Label(sr, text="t = 0 / 0", bg=BG_CARD, fg=FG_TEXT,
                                       font=("Consolas", 8, "bold"), width=42, anchor="e")
        self.lbl_frame_info.pack(side="right", padx=4)

        # --- 3 klikkbare bunngrafer ---
        bot = tk.Frame(self.root, bg=BG_ROOT)
        bot.pack(fill="x", padx=8, pady=(2, 8))
        self._charts: Dict[str, tk.Canvas] = {}
        chart_defs = [
            ("wire", "1. Wire/bilde [KiB]  (cyan=ANKER, oransje=GAP)"),
            ("psnr", "2. Ren gap-prediksjons PSNR [dB]  (linjer: 35 / 30 dB)"),
            ("skip", "3. Quadtree SKIP % (grønn) & H0-entropi [b/B] (lilla)"),
        ]
        for ck, title in chart_defs:
            cf = tk.Frame(bot, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
            cf.pack(side="left", fill="both", expand=True, padx=3)
            tk.Label(cf, text=title, bg=BG_CARD, fg=FG_MUTED,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=6, pady=(3, 0))
            cv = tk.Canvas(cf, bg="#09101f", height=120, highlightthickness=0)
            cv.pack(fill="x", padx=4, pady=(2, 4))
            cv.bind("<Configure>", lambda _e: self._draw_bottom_charts())
            cv.bind("<Button-1>", lambda e, k=ck: self._on_chart_click(e.x, k))
            self._charts[ck] = cv

    def _bind_keys(self) -> None:
        self.root.bind("<Left>", lambda _e: self._select_frame(self._selected_idx - 1) if self._report and not self._running else None)
        self.root.bind("<Right>", lambda _e: self._select_frame(self._selected_idx + 1) if self._report and not self._running else None)
        self.root.bind("<space>", lambda _e: self._toggle_play() if self._report and not self._running else None)

    def _pick_file(self) -> None:
        fp = filedialog.askopenfilename(
            title="Velg videofil (.dhclip, .mp4, .gif)",
            filetypes=[("Video / klipp", "*.dhclip *.mp4 *.gif *.avi *.mov"), ("Alle filer", "*.*")],
        )
        if fp:
            self.video_path = fp
            self.var_scene.set(f"Fil: {os.path.basename(fp)}")

    def _get_params(self) -> dict:
        pkey = self._preset_labels.get(self.var_scene.get(), DEFAULT_PRESET)
        pred = self._pred_labels.get(self.var_pred.get(), "linear")
        stride = max(1, int(self.var_stride.get()))
        bits = int(self.var_bits.get())
        try:
            nf = max(4, min(600, int(self.var_frames.get())))
        except ValueError:
            nf = 88
        mode_s = self.var_mode.get()
        drop_gap = (mode_s == RUN_MODES[2])
        tol = 2 if (mode_s == RUN_MODES[1]) else 0
        return dict(
            preset_key=pkey,
            video_path=self.video_path,
            predictor=pred,
            stride=stride,
            bit_width=bits,
            use_huffman=bool(self.var_huff.get()),
            qt_mode=self.var_qt.get(),
            escape=bool(self.var_esc.get()),
            tol=tol,
            drop_gap=drop_gap,
            num_frames=nf,
        )

    def _load_frames(self, params: dict) -> Tuple[List[bytes], int, int, int, str, str]:
        if params["video_path"]:
            src = FileVideoSource(params["video_path"], self.width, self.height, self.channels)
            sname = f"Fil: {os.path.basename(params['video_path'])}"
            pkey = "custom_file"
        else:
            pkey = params["preset_key"]
            src = create_preset_source(pkey, self.width, self.height, self.channels)
            sname = SCENE_PRESETS[pkey]
        src.reset()
        frames = [src.next_frame()[0] for _ in range(params["num_frames"])]
        return frames, src.width, src.height, src.channels, pkey, sname

    def _start_stream(self) -> None:
        if self._running:
            return
        self._stop_play()
        self._running = True
        self.btn_run.config(state="disabled", text="⏳ Strømmer...")
        params = self._get_params()
        span = theoretical_batch_span_frames(params["bit_width"], params["stride"])
        warn = "" if is_stride_within_clip(params["num_frames"], params["bit_width"], params["stride"]) else " [⚠ span >= N!]"
        self.lbl_status.config(
            text=f"FASE 1 — Live out-of-order TCP ({params['bit_width']}b, d={params['stride']}, {params['predictor']}){warn}",
            fg=C_CYAN,
        )
        while not self._stream_q.empty():
            try:
                self._stream_q.get_nowait()
            except queue.Empty:
                break

        def _worker() -> None:
            try:
                frames, w, h, ch, pkey, sname = self._load_frames(params)
                def _on_pkt(tel: PacketTelemetry, recon_list: List[bytes], grid: QuadtreeGrid) -> None:
                    tag = "ANKER" if tel.is_anchor else "GAP"
                    self._stream_q.put(("pkt", tel.packet_id, tag, tel.frame_ids,
                                        tel.reorder_buf_after, tel.wire_bytes,
                                        recon_list[-1], w, h, ch))

                rep = run_pred_stream(
                    frames=frames, width=w, height=h, channels=ch,
                    bit_width=params["bit_width"], stride=params["stride"],
                    predictor=params["predictor"], use_huffman=params["use_huffman"],
                    qt_mode=params["qt_mode"], min_block=self.min_block,
                    calm_thresh=self.calm_thresh, tol=params["tol"],
                    drop_gap=params["drop_gap"], stability=self.stability,
                    escape_singletons=params["escape"], preset_key=pkey,
                    source_name=sname, keep_visuals=True, on_packet=_on_pkt,
                )
                self._stream_q.put(("done", rep))
            except Exception as exc:
                self._stream_q.put(("err", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()
        self.root.after(25, self._poll_stream_q)

    def _poll_stream_q(self) -> None:
        last_pkt = None
        finished = False
        while True:
            try:
                item = self._stream_q.get_nowait()
            except queue.Empty:
                break
            kind = item[0]
            if kind == "pkt":
                last_pkt = item
            elif kind == "done":
                self._finish_stream(item[1])
                finished = True
            elif kind == "err":
                self._running = False
                self.btn_run.config(state="normal", text="▶ Kjør TCP")
                self.lbl_status.config(text=f"Feil: {item[1]}", fg=C_ROSE)
                messagebox.showerror("Strømmefeil", item[1])
                finished = True

        if last_pkt is not None and not finished:
            _, pid, tag, fids, buf_sz, wb, fb, w, h, ch = last_pkt
            self.lbl_status.config(
                text=f"FASE 1 — pkt #{pid} [{tag}] bilder={list(fids)} | {wb/1024:.1f} KiB | reorder-buf={buf_sz}f",
                fg=C_CYAN if tag == "ANKER" else C_AMBER,
            )
            ppm = _raw_to_ppm(fb, w, h, ch, zoom=3)
            self._show_ppm(self.canvas_left, ppm, left=True)

        if not finished and self._running:
            self.root.after(25, self._poll_stream_q)

    def _finish_stream(self, rep: PredBatchReport) -> None:
        self._running = False
        self._report = rep
        self.btn_run.config(state="normal", text="▶ Kjør TCP")
        self.scale_t.config(from_=0, to=max(0, rep.total_frames - 1))

        # Oppdater KPI-kort
        self._kpi_vals["rate"].config(text=f"{rep.compression_ratio:.2f}×  ({rep.wire_bpb:.2f} b/B)")
        self._kpi_subs["rate"].config(
            text=f"{rep.total_wire_bytes/1024:.1f} / {rep.total_raw_bytes/1024:.0f} KiB | {CODEC_COMBO_LABELS.get(rep.codec_combo, rep.codec_combo)}"
        )
        if rep.exact_lossless_all:
            self._kpi_vals["recon"].config(text="100% TAPSFRI", fg=C_GREEN)
            self._kpi_subs["recon"].config(text="PSNR = ∞ dB  |  MAE = 0.000  |  max = 0")
        else:
            self._kpi_vals["recon"].config(text=f"{rep.recon_psnr_db:.2f} dB", fg=C_BLUE if rep.recon_psnr_db >= 35 else C_ROSE)
            self._kpi_subs["recon"].config(text=f"min={rep.recon_min_frame_psnr_db:.1f} dB | MAE={rep.recon_mae:.2f} | max={rep.recon_max_abs_err}")

        if rep.gap_indices:
            self._kpi_vals["pred"].config(text=_fmt_psnr(rep.gap_pred_psnr_db))
            self._kpi_subs["pred"].config(
                text=f"MAE={rep.gap_pred_mae:.2f} | 0={rep.gap_pred_zero_pct:.1f}% | H0={rep.gap_pred_h0_bpb:.2f} b/B"
            )
        else:
            self._kpi_vals["pred"].config(text="d = 1 (ingen gap)")
            self._kpi_subs["pred"].config(text="Alle bilder er ankre (in-order delta)")

        fit_txt = "OK" if rep.stride_fits_clip else "⚠ > N!"
        self._kpi_vals["buf"].config(text=f"{rep.peak_reorder_buffer_frames} bilder ({rep.peak_reorder_buffer_frames/15.0:.2f}s)")
        self._kpi_subs["buf"].config(text=f"{rep.peak_reorder_buffer_kib:.0f} KiB RAM | spenn={rep.batch_span_frames}f ({fit_txt})")

        self._kpi_vals["split"].config(text=f"{len(rep.anchor_indices)}A / {len(rep.gap_indices)}G")
        self._kpi_subs["split"].config(
            text=f"A:{rep.anchor_wire_bytes/1024:.1f} KiB | G:{rep.gap_wire_bytes/1024:.1f} KiB | Tre:{rep.tree_share_pct:.1f}%"
        )

        crc_ok = rep.crc_failures == 0 and rep.display_order_crc_ok
        self._kpi_vals["crc"].config(text=f"{'0 FEIL' if crc_ok else f'{rep.crc_failures} FEIL'} | {rep.effective_fps:.1f} FPS",
                                     fg=C_GREEN if crc_ok else C_ROSE)
        self._kpi_subs["crc"].config(text=f"{rep.packet_count} pkt | pred={rep.total_pred_ms:.0f}ms | tot={rep.wall_time_ms:.0f}ms")

        pinfo = PREDICTOR_INFO[rep.predictor]
        self.lbl_status.config(
            text=f"FASE 2 — Ferdig! {pinfo.short_label} | d={rep.stride} (gap={rep.gap}) | {rep.bit_width}-bit | Bruk slider/Space for å spole.",
            fg=C_GREEN,
        )
        # Velg første gap-bilde hvis mulig så brukeren ser prediksjonen med én gang!
        init_t = rep.gap_indices[0] if rep.gap_indices else 0
        self._select_frame(init_t)
        self._draw_strip()
        self._draw_bottom_charts()

    def _show_ppm(self, canvas: tk.Canvas, ppm: bytes, left: bool) -> None:
        img = tk.PhotoImage(data=ppm)
        if left:
            self._photo_left = img
        else:
            self._photo_right = img
        canvas.delete("all")
        cw = max(1, canvas.winfo_width())
        ch = max(1, canvas.winfo_height())
        if cw <= 10 or ch <= 10:
            cw, ch = img.width(), img.height()
        canvas.create_image(cw // 2, ch // 2, image=img, anchor="center")

    def _select_frame(self, idx: int) -> None:
        if self._report is None:
            return
        idx = max(0, min(self._report.total_frames - 1, int(idx)))
        self._selected_idx = idx
        self.scale_t.set(idx)
        self._refresh_selected_frame()
        self._draw_strip()
        self._draw_bottom_charts()

    def _on_scale_move(self, val: str) -> None:
        if self._report is None or self._running:
            return
        idx = int(float(val))
        if idx != self._selected_idx:
            self._selected_idx = idx
            self._refresh_selected_frame()
            self._draw_strip()
            self._draw_bottom_charts()

    def _refresh_selected_frame(self) -> None:
        rep = self._report
        if rep is None or rep.orig_frames is None or rep.pred_frames is None or rep.recon_frames is None:
            return
        t = self._selected_idx
        fr = rep.frame_records[t]
        w, h, ch = rep.width, rep.height, rep.channels
        orig = rep.orig_frames[t]
        pred = rep.pred_frames[t]
        recon = rep.recon_frames[t]
        grid = rep.frame_grids[t] if rep.frame_grids else None
        pgrid = rep.prev_frame_grids[t] if rep.prev_frame_grids else None

        # Venstre panel: Original / Rekonstruert + valgfritt quadtree-rutenett
        if self.var_overlay.get() and grid is not None and rep.qt_mode_name != "flat":
            l_ppm = render_frame_with_qt_overlay_ppm(orig, w, h, ch, grid, pgrid, zoom=3)
        else:
            l_ppm = _raw_to_ppm(orig, w, h, ch, zoom=3)
        self._show_ppm(self.canvas_left, l_ppm, left=True)

        role = "ANKER [KEY]" if fr.is_anchor else f"GAP [PRED d={rep.stride}]"
        tx_s = f"pkt #{fr.tx_packet_id}" if fr.tx_packet_id >= 0 else "DROPPET (0 B)"
        self.lbl_left_badge.config(text=f"{role} • {tx_s}", fg=C_CYAN if fr.is_anchor else C_AMBER)

        # Høyre panel
        rv = self.var_rview.get()
        if rv == RIGHT_VIEWS[0]:
            r_ppm = _raw_to_ppm(pred, w, h, ch, zoom=3)
            self.lbl_right_badge.config(text=f"Pred PSNR: {_fmt_psnr(fr.pred_psnr_db)} | MAE={fr.pred_mae:.2f}", fg=C_CYAN)
        elif rv == RIGHT_VIEWS[1]:
            r_ppm = render_error_heatmap_ppm(orig, pred, w, h, ch, zoom=3, gain=4.5)
            self.lbl_right_badge.config(text=f"|F-P| H0={fr.pred_h0_bpb:.2f} b/B | 0={fr.pred_zero_pct:.1f}%", fg=C_ROSE)
        elif rv == RIGHT_VIEWS[2] and grid is not None:
            r_ppm = render_qt_change_map_ppm(orig, w, h, ch, grid, pgrid, zoom=3)
            self.lbl_right_badge.config(text=f"SKIP={fr.skip_pct:.1f}% | Blader={fr.leaf_count}", fg=C_YEL)
        elif rv == RIGHT_VIEWS[3] and grid is not None:
            r_ppm = render_qt_depth_map_ppm(w, h, grid, zoom=3)
            self.lbl_right_badge.config(text=f"Blader={fr.leaf_count} | min={rep.min_block}×{rep.min_block}", fg=C_GREEN)
        else:
            r_ppm = _raw_to_ppm(recon, w, h, ch, zoom=3)
            self.lbl_right_badge.config(text=f"Dekodet: {_fmt_psnr(fr.recon_psnr_db)} (CRC OK)", fg=C_GREEN)
        self._show_ppm(self.canvas_right, r_ppm, left=False)

        self.lbl_frame_info.config(
            text=f"t={t:02d}/{rep.total_frames-1:02d} | {role[:5]} | ~{fr.approx_wire_bytes/1024:.1f} KiB | SKIP={fr.skip_pct:.0f}%"
        )

    def _draw_strip(self) -> None:
        cv = self.canvas_strip
        cv.delete("all")
        rep = self._report
        if rep is None or rep.total_frames == 0:
            return
        cw = max(10, cv.winfo_width())
        ch = max(10, cv.winfo_height())
        n = rep.total_frames
        dx = cw / n
        aset = set(rep.anchor_indices)
        for t in range(n):
            x0 = t * dx
            col = C_CYAN if t in aset else ("#475569" if not rep.drop_gap else "#7c2d12")
            cv.create_rectangle(x0, 3, max(x0 + 1, x0 + dx - 1), ch - 3, fill=col, outline="")
        sx = (self._selected_idx + 0.5) * dx
        cv.create_line(sx, 0, sx, ch, fill=C_YEL, width=2)

    def _on_strip_click(self, ev: tk.Event) -> None:
        if self._report is None:
            return
        cw = max(1, self.canvas_strip.winfo_width())
        t = int((ev.x / cw) * self._report.total_frames)
        self._select_frame(t)

    def _draw_bottom_charts(self) -> None:
        rep = self._report
        if rep is None or not rep.frame_records:
            return
        n = len(rep.frame_records)
        # 1. Wire/bilde
        cv_w = self._charts["wire"]
        cv_w.delete("all")
        cw, ch = max(20, cv_w.winfo_width()), max(20, cv_w.winfo_height())
        vals = [fr.approx_wire_bytes / 1024.0 for fr in rep.frame_records]
        vmax = max(1.0, max(vals) * 1.15)
        bw = cw / n
        for i, (fr, v) in enumerate(zip(rep.frame_records, vals)):
            x0 = i * bw
            y0 = ch - 8 - (v / vmax) * (ch - 18)
            col = C_CYAN if fr.is_anchor else C_AMBER
            cv_w.create_rectangle(x0, y0, max(x0 + 1, x0 + bw - 0.5), ch - 8, fill=col, outline="")
        cv_w.create_text(5, 8, text=f"maks {vmax/1.15:.1f} KiB/f", anchor="w", fill=FG_MUTED, font=("Consolas", 7))
        sx = (self._selected_idx + 0.5) * bw
        cv_w.create_line(sx, 0, sx, ch, fill=C_YEL, width=1.5)

        # 2. Gap prediksjons-PSNR
        cv_p = self._charts["psnr"]
        cv_p.delete("all")
        cw, ch = max(20, cv_p.winfo_width()), max(20, cv_p.winfo_height())
        pmax = 60.0
        for ref, col in ((35.0, C_GREEN), (30.0, C_ROSE)):
            ry = ch - 8 - (ref / pmax) * (ch - 18)
            cv_p.create_line(0, ry, cw, ry, fill=col, dash=(3, 3))
            cv_p.create_text(cw - 4, ry - 6, text=f"{ref:.0f}dB", anchor="e", fill=col, font=("Consolas", 7))
        pts: List[float] = []
        for i, fr in enumerate(rep.frame_records):
            if fr.is_anchor:
                continue
            pv = pmax if not math.isfinite(fr.pred_psnr_db) else min(pmax, max(0.0, fr.pred_psnr_db))
            x = (i + 0.5) * (cw / n)
            y = ch - 8 - (pv / pmax) * (ch - 18)
            pts.extend([x, y])
        if len(pts) >= 4:
            cv_p.create_line(*pts, fill=C_BLUE, width=1.6)
        sx = (self._selected_idx + 0.5) * (cw / n)
        cv_p.create_line(sx, 0, sx, ch, fill=C_YEL, width=1.5)

        # 3. SKIP % & H0-entropi
        cv_s = self._charts["skip"]
        cv_s.delete("all")
        cw, ch = max(20, cv_s.winfo_width()), max(20, cv_s.winfo_height())
        ps_sk: List[float] = []
        ps_h0: List[float] = []
        for i, fr in enumerate(rep.frame_records):
            x = (i + 0.5) * (cw / n)
            ps_sk.extend([x, ch - 8 - (fr.skip_pct / 100.0) * (ch - 18)])
            ps_h0.extend([x, ch - 8 - (min(8.0, fr.pred_h0_bpb) / 8.0) * (ch - 18)])
        if len(ps_sk) >= 4:
            cv_s.create_line(*ps_sk, fill=C_GREEN, width=1.6)
        if len(ps_h0) >= 4:
            cv_s.create_line(*ps_h0, fill=C_PURP, width=1.3)
        sx = (self._selected_idx + 0.5) * (cw / n)
        cv_s.create_line(sx, 0, sx, ch, fill=C_YEL, width=1.5)

    def _on_chart_click(self, x: int, key: str) -> None:
        if self._report is None:
            return
        cw = max(1, self._charts[key].winfo_width())
        self._select_frame(int((x / cw) * self._report.total_frames))

    def _jump_worst_pred(self) -> None:
        if self._report is None or not self._report.gap_indices:
            return
        worst = min(self._report.gap_indices, key=lambda g: self._report.frame_records[g].pred_psnr_db)
        self._select_frame(worst)

    def _toggle_play(self) -> None:
        if self._report is None or self._running:
            return
        if self._playing:
            self._stop_play()
        else:
            self._playing = True
            self.btn_play.config(text="⏸ Pause", bg=C_AMBER)
            self._tick_play()

    def _stop_play(self) -> None:
        self._playing = False
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except tk.TclError:
                pass
            self._play_after_id = None
        self.btn_play.config(text="▶ Spill", bg=C_BLUE)

    def _tick_play(self) -> None:
        if not self._playing or self._report is None:
            return
        nxt = (self._selected_idx + 1) % self._report.total_frames
        self._select_frame(nxt)
        try:
            spd = float(self.var_speed.get().replace("×", ""))
        except ValueError:
            spd = 1.0
        delay_ms = max(20, int(1000.0 / max(1.0, self.target_fps * spd)))
        self._play_after_id = self.root.after(delay_ms, self._tick_play)

    # ------------------------------------------------------------------
    # Popup 1: Live 2×2 kodek-matrise (med/uten Huffman × med/uten QT)
    # ------------------------------------------------------------------
    def _open_matrix_dialog(self) -> None:
        params = self._get_params()
        win = tk.Toplevel(self.root)
        win.title("2×2 Kodek-Matrise (Huffman × Quadtree)")
        win.configure(bg=BG_ROOT)
        win.geometry("820x400")
        lbl = tk.Label(win, text="Kjører alle 6 kodek-kombinasjoner over live TCP...",
                       bg=BG_ROOT, fg=C_CYAN, font=("Segoe UI", 10, "bold"))
        lbl.pack(pady=8)
        txt = tk.Text(win, bg=BG_CARD, fg=FG_TEXT, font=("Consolas", 9),
                      relief="flat", padx=10, pady=8, height=16)
        txt.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        q: queue.Queue = queue.Queue()

        def _worker() -> None:
            try:
                frames, w, h, ch, pkey, sname = self._load_frames(params)
                rows = []
                for ck in ("raw_flat", "raw_qt", "huff_flat", "huff_qt_skip", "huff_qt_dual", "huff_qt_hybrid"):
                    uh, qm = CODEC_COMBOS[ck]
                    r = run_pred_stream(
                        frames, w, h, ch, bit_width=params["bit_width"], stride=params["stride"],
                        predictor=params["predictor"], use_huffman=uh, qt_mode=qm,
                        min_block=self.min_block, tol=params["tol"], drop_gap=params["drop_gap"],
                        escape_singletons=params["escape"], preset_key=pkey, source_name=sname,
                    )
                    rows.append((ck, r))
                    q.put(("row", ck, r))
                q.put(("done", sname, rows))
            except Exception as exc:
                q.put(("err", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()
        header = f"{'Kombinasjon':<22} {'Huff':<4} {'QT':<6} {'Rate':>7} {'b/B':>6} {'KiB':>8} {'Skip%':>6} {'PSNR':>8} {'FPS':>5} {'CRC'}\n"
        txt.insert("end", header + "-" * 86 + "\n")

        def _poll() -> None:
            if not win.winfo_exists():
                return
            done = False
            while True:
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    break
                if it[0] == "row":
                    ck, r = it[1], it[2]
                    txt.insert("end",
                        f"{CODEC_COMBO_LABELS[ck]:<22} {'PÅ' if r.use_huffman else 'AV':<4} {r.qt_mode_name:<6} "
                        f"{r.compression_ratio:6.2f}× {r.wire_bpb:6.3f} {r.total_wire_bytes/1024:8.1f} "
                        f"{r.avg_skip_pct:6.1f} {_fmt_psnr(r.recon_psnr_db):>8} {r.effective_fps:5.1f} "
                        f"{'OK' if r.crc_failures == 0 else 'FEIL'}\n"
                    )
                elif it[0] == "done":
                    best_ck, best_r = max(it[2], key=lambda x: x[1].compression_ratio)
                    lbl.config(
                        text=f"Ferdig ({it[1]}, {params['bits'] if 'bits' in params else params['bit_width']}b, d={params['stride']}, {params['predictor']}) — Vinner: {CODEC_COMBO_LABELS[best_ck]} ({best_r.compression_ratio:.2f}×)",
                        fg=C_GREEN,
                    )
                    done = True
                elif it[0] == "err":
                    lbl.config(text=f"Feil: {it[1]}", fg=C_ROSE)
                    done = True
            if not done and win.winfo_exists():
                win.after(30, _poll)

        win.after(30, _poll)

    # ------------------------------------------------------------------
    # Popup 2: Alle 9 prediktorer side-om-side
    # ------------------------------------------------------------------
    def _open_pred_dialog(self) -> None:
        params = self._get_params()
        win = tk.Toplevel(self.root)
        win.title("Sammenlign alle 9 prediktorer (live TCP)")
        win.configure(bg=BG_ROOT)
        win.geometry("880x440")
        lbl = tk.Label(win, text="Kjører alle 9 prediktorer over live TCP...",
                       bg=BG_ROOT, fg=C_PURP, font=("Segoe UI", 10, "bold"))
        lbl.pack(pady=8)
        txt = tk.Text(win, bg=BG_CARD, fg=FG_TEXT, font=("Consolas", 9),
                      relief="flat", padx=10, pady=8)
        txt.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        q: queue.Queue = queue.Queue()

        def _worker() -> None:
            try:
                frames, w, h, ch, pkey, sname = self._load_frames(params)
                rows = []
                for pk_name in PREDICTOR_ORDER:
                    r = run_pred_stream(
                        frames, w, h, ch, bit_width=params["bit_width"], stride=max(2, params["stride"]),
                        predictor=pk_name, use_huffman=params["use_huffman"], qt_mode=params["qt_mode"],
                        min_block=self.min_block, tol=params["tol"], drop_gap=params["drop_gap"],
                        escape_singletons=params["escape"], preset_key=pkey, source_name=sname,
                    )
                    rows.append((pk_name, r))
                    q.put(("row", pk_name, r))
                q.put(("done", sname, rows))
            except Exception as exc:
                q.put(("err", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()
        eff_d = max(2, params["stride"])
        hdr = f"{'Prediktor':<14} {'Familie':<16} {'Rate':>7} {'b/B':>5} {'PredPSNR':>9} {'MAE':>6} {'Zero%':>6} {'H0':>5} {'Buf':>4} {'CRC'}\n"
        txt.insert("end", hdr + "-" * 90 + "\n")

        def _poll() -> None:
            if not win.winfo_exists():
                return
            done = False
            while True:
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    break
                if it[0] == "row":
                    pk_name, r = it[1], it[2]
                    info = PREDICTOR_INFO[pk_name]
                    txt.insert("end",
                        f"{info.short_label:<14} {info.family:<16} {r.compression_ratio:6.2f}× "
                        f"{r.wire_bpb:5.2f} {_fmt_psnr(r.gap_pred_psnr_db):>9} {r.gap_pred_mae:6.2f} "
                        f"{r.gap_pred_zero_pct:6.1f} {r.gap_pred_h0_bpb:5.2f} {r.peak_reorder_buffer_frames:4d} "
                        f"{'OK' if r.crc_failures == 0 else 'FEIL'}\n"
                    )
                elif it[0] == "done":
                    best_p, best_r = max(it[2], key=lambda x: x[1].gap_pred_psnr_db if math.isfinite(x[1].gap_pred_psnr_db) else 999.0)
                    best_c, best_cr = max(it[2], key=lambda x: x[1].compression_ratio)
                    lbl.config(
                        text=f"Ferdig ({it[1]}, d={eff_d}, {params['bit_width']}b) — Høyest PSNR: {best_p} ({_fmt_psnr(best_r.gap_pred_psnr_db)}) | Høyest rate: {best_c} ({best_cr.compression_ratio:.2f}×)",
                        fg=C_GREEN,
                    )
                    done = True
                elif it[0] == "err":
                    lbl.config(text=f"Feil: {it[1]}", fg=C_ROSE)
                    done = True
            if not done and win.winfo_exists():
                win.after(30, _poll)

        win.after(30, _poll)

    # ------------------------------------------------------------------
    # Popup 3: Avstand-test (finn maks nyttig avstand d_max!)
    # ------------------------------------------------------------------
    def _open_stride_dialog(self) -> None:
        params = self._get_params()
        win = tk.Toplevel(self.root)
        win.title("Maks avstand-test (d_max & reorder-buffer)")
        win.configure(bg=BG_ROOT)
        win.geometry("860x420")
        lbl = tk.Label(win, text="Tester avstand d = 1, 2, 3, 4, 6, 8, 12, 16, 24 over live TCP...",
                       bg=BG_ROOT, fg=C_AMBER, font=("Segoe UI", 10, "bold"))
        lbl.pack(pady=8)
        txt = tk.Text(win, bg=BG_CARD, fg=FG_TEXT, font=("Consolas", 9),
                      relief="flat", padx=10, pady=8)
        txt.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        q: queue.Queue = queue.Queue()

        def _worker() -> None:
            try:
                frames, w, h, ch, pkey, sname = self._load_frames(params)
                rows = []
                for d in (1, 2, 3, 4, 6, 8, 12, 16, 24):
                    r = run_pred_stream(
                        frames, w, h, ch, bit_width=params["bit_width"], stride=d,
                        predictor=params["predictor"], use_huffman=params["use_huffman"],
                        qt_mode=params["qt_mode"], min_block=self.min_block,
                        tol=params["tol"], drop_gap=params["drop_gap"],
                        escape_singletons=params["escape"], preset_key=pkey, source_name=sname,
                    )
                    rows.append((d, r))
                    q.put(("row", d, r))
                q.put(("done", sname, rows))
            except Exception as exc:
                q.put(("err", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()
        hdr = f"{'d':>3} {'Gap':>3} {'Ankre':>5} {'Spenn':>5} {'I klipp':>7} {'Rate':>7} {'b/B':>5} {'PredPSNR':>9} {'H0':>5} {'Buf':>4} {'Lat@15':>7}\n"
        txt.insert("end", hdr + "-" * 80 + "\n")

        def _poll() -> None:
            if not win.winfo_exists():
                return
            done = False
            while True:
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    break
                if it[0] == "row":
                    d, r = it[1], it[2]
                    ok_s = "JA" if r.stride_fits_clip else "NEI!"
                    txt.insert("end",
                        f"{d:3d} {d-1:3d} {len(r.anchor_indices):5d} {r.batch_span_frames:5d} {ok_s:>7} "
                        f"{r.compression_ratio:6.2f}× {r.wire_bpb:5.2f} {_fmt_psnr(r.gap_pred_psnr_db):>9} "
                        f"{r.gap_pred_h0_bpb:5.2f} {r.peak_reorder_buffer_frames:4d} {r.peak_reorder_buffer_frames/15.0:6.2f}s\n"
                    )
                elif it[0] == "done":
                    d35 = max([d for d, r in it[2] if d == 1 or r.gap_pred_psnr_db >= 35.0], default=1)
                    d30 = max([d for d, r in it[2] if d == 1 or r.gap_pred_psnr_db >= 30.0], default=1)
                    r1 = it[2][0][1].compression_ratio
                    dll = max([d for d, r in it[2] if r.compression_ratio >= r1], default=1)
                    lbl.config(
                        text=f"Ferdig ({it[1]}, {params['bit_width']}b, {params['predictor']}) — d_max(≥35dB)={d35} | d_max(≥30dB)={d30} | d_max(≥d1 rate)={dll}",
                        fg=C_GREEN,
                    )
                    done = True
                elif it[0] == "err":
                    lbl.config(text=f"Feil: {it[1]}", fg=C_ROSE)
                    done = True
            if not done and win.winfo_exists():
                win.after(30, _poll)

        win.after(30, _poll)


def run_app(**kwargs) -> None:
    root = tk.Tk()
    PredictionVideoStudioApp(root, **kwargs)
    root.mainloop()
