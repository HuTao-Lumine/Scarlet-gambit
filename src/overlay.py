"""Always-on-top Silver Palace / Scarlet Gambit Overlay Deck Tracker & Hand Calculator."""

import ctypes
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mss
except ImportError:
    mss = None

from .advisor import DiscardOption, StrategicAdvice, compute_strategic_advice
from .config import (
    Card,
    DEFAULT_HAND_SCORES,
    HAND_DISPLAY_VI,
    HAND_PRIORITY,
    RANKS,
    SUITS,
    SUIT_INFO,
)
from .deck_tracker import DeckTracker
from .detector import CardDetector
from .evaluator import HandAnalysis, PlayOption, analyze_hand, evaluate_subset
from .hud_reader import HudReader, HudState

try:
    from pynput import keyboard as pynput_keyboard
except ImportError:
    pynput_keyboard = None


# Silver Palace Dark Crimson & Antique Gold Theme
THEME = {
    "bg": "#111016",
    "panel": "#1A1823",
    "panel_alt": "#221F2E",
    "card_dark": "#262334",
    "border": "#3A334A",
    "gold": "#E0BE6F",
    "gold_dim": "#9E844B",
    "crimson": "#C94A5A",
    "crimson_bg": "#3A161D",
    "green": "#52C48A",
    "amber": "#E6A94C",
    "text": "#F2EDE4",
    "text_muted": "#9C94A8",
    "dim_cell_bg": "#15131C",
    "dim_cell_fg": "#474157",
}


class ScarletGambitOverlay:
    """Always-on-top overlay application for Silver Palace - Scarlet Gambit."""

    def __init__(
        self,
        templates_dir: str,
        scan_interval: float = 0.15,
        test_image_path: Optional[str] = None,
        enable_ocr: bool = True,
    ):
        self.detector = CardDetector(templates_dir)
        self.tracker = DeckTracker()
        self.hud_reader = HudReader(lazy_load=True) if enable_ocr else None
        self.hud_state = HudState()
        self.scan_interval = scan_interval
        self.test_image_path = test_image_path

        self.scanning_enabled = (test_image_path is None)
        self.compact_mode = False
        self.overlay_visible = True
        self.capture_shield = False  # Default OFF so NVIDIA ShadowPlay / screen recorders are NEVER blocked!
        self.suggest_junk_dump = True
        self.play_view_mode = "category"  # "category" | "top" | "discard" | "outs"
        self.last_scan_ms = 0.0

        # Cached strategic advice to avoid recomputing when only switching UI tabs
        self._advice_cache_key: Optional[tuple] = None
        self._cached_advice: Optional[StrategicAdvice] = None

        self._stop_event = threading.Event()
        self._manual_scan_event = threading.Event()
        self._levelup_event = threading.Event()
        self._hud_frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        # Thread-safe queue of completed Level-Up episodes: (recent_final_frames_list, pre_flash_title_frame)
        self._levelup_queue: "queue.Queue[Tuple[List[np.ndarray], Optional[np.ndarray]]]" = queue.Queue()
        self._ui_queue: "queue.Queue[Tuple[str, object]]" = queue.Queue()

        self._drag_x = 0
        self._drag_y = 0
        self._resize_x = 0
        self._resize_y = 0
        self._resize_w = 0
        self._resize_h = 0

        # Build main Tkinter window
        self.root = tk.Tk()
        self.root.title("Scarlet Gambit Tracker")
        self.root.configure(bg=THEME["bg"])
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.93)
        self.root.overrideredirect(True)  # Sleek frameless overlay

        # Auto-fit default height safely to screen height (handles 125%/150% DPI scaling cleanly)
        scr_h = self.root.winfo_screenheight()
        init_h = min(820, max(620, scr_h - 80))
        self._expanded_w = 530
        self._expanded_h = init_h
        self.root.geometry(f"{self._expanded_w}x{self._expanded_h}+20+30")

        # Keep track of dynamic widgets
        self._deck_cells: Dict[Tuple[str, str], tk.Label] = {}
        self._suit_count_labels: Dict[str, tk.Label] = {}
        self._rank_count_labels: Dict[str, tk.Label] = {}
        self._editor_window: Optional[tk.Toplevel] = None
        self._scores_window: Optional[tk.Toplevel] = None
        self._hud_window: Optional[tk.Toplevel] = None

        self._build_ui()
        # Keep WDA_NONE by default so screen recording (NVIDIA ShadowPlay / OBS / Game Bar) works freely!
        self._start_hotkeys()

        if self.test_image_path:
            self._load_test_image(self.test_image_path)
        else:
            self._scan_thread = threading.Thread(target=self._scan_loop, daemon=True)
            self._scan_thread.start()
            if self.hud_reader is not None:
                self._hud_thread = threading.Thread(target=self._hud_loop, daemon=True)
                self._hud_thread.start()

        self._refresh_ui()
        self.root.after(80, self._poll_queue)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # Outer gold-accent border frame
        outer = tk.Frame(self.root, bg=THEME["gold_dim"], padx=1, pady=1)
        outer.pack(fill="both", expand=True)

        self.main_frame = tk.Frame(outer, bg=THEME["bg"])
        self.main_frame.pack(fill="both", expand=True)

        # ---- Title / Drag Bar ----
        header = tk.Frame(self.main_frame, bg=THEME["panel"], padx=8, pady=6)
        header.pack(fill="x")
        header.bind("<Button-1>", self._start_drag)
        header.bind("<B1-Motion>", self._do_drag)

        title_lbl = tk.Label(
            header,
            text="♦ SCARLET GAMBIT",
            bg=THEME["panel"],
            fg=THEME["gold"],
            font=("Segoe UI", 10, "bold"),
        )
        title_lbl.pack(side="left")
        title_lbl.bind("<Button-1>", self._start_drag)
        title_lbl.bind("<B1-Motion>", self._do_drag)

        self.status_badge = tk.Label(
            header,
            text="● QUÉT",
            bg="#153226",
            fg=THEME["green"],
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=1,
        )
        self.status_badge.pack(side="left", padx=(8, 4))

        self.round_badge = tk.Label(
            header,
            text="Lượt 1  |  52/52",
            bg=THEME["panel_alt"],
            fg=THEME["text"],
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=1,
        )
        self.round_badge.pack(side="left", padx=2)

        # Window buttons on right
        btn_close = tk.Button(
            header, text="✕", command=self.close,
            bg=THEME["panel"], fg=THEME["text_muted"],
            activebackground=THEME["crimson_bg"], activeforeground=THEME["text"],
            bd=0, font=("Segoe UI", 9, "bold"), padx=5, cursor="hand2",
        )
        btn_close.pack(side="right")

        self.btn_compact = tk.Button(
            header, text="—", command=self.toggle_compact,
            bg=THEME["panel"], fg=THEME["text_muted"],
            activebackground=THEME["panel_alt"], activeforeground=THEME["gold"],
            bd=0, font=("Segoe UI", 9, "bold"), padx=5, cursor="hand2",
        )
        self.btn_compact.pack(side="right")

        # Opacity slider
        self.alpha_var = tk.DoubleVar(value=0.93)
        alpha_scale = tk.Scale(
            header,
            from_=0.55, to=1.0, resolution=0.05,
            orient="horizontal", variable=self.alpha_var,
            command=lambda v: self.root.attributes("-alpha", float(v)),
            bg=THEME["panel"], fg=THEME["text_muted"],
            troughcolor=THEME["bg"], highlightthickness=0,
            showvalue=False, length=52, sliderlength=10,
        )
        alpha_scale.pack(side="right", padx=(2, 6))

        # ---- Action Toolbar ----
        toolbar = tk.Frame(self.main_frame, bg=THEME["bg"], padx=8, pady=5)
        toolbar.pack(fill="x")

        self._make_btn(toolbar, "Lượt mới (F9)", self.on_new_round, bg="#382E18", fg=THEME["gold"]).pack(side="left", padx=(0, 4))
        self._make_btn(toolbar, "Ván mới", self.on_new_run, bg=THEME["crimson_bg"], fg="#F28A97").pack(side="left", padx=(0, 4))
        self.btn_auto_reset = self._make_btn(toolbar, "Tự reset: BẬT", self.toggle_auto_reset, bg="#153226", fg=THEME["green"])
        self.btn_auto_reset.pack(side="left", padx=(0, 4))
        self.btn_scan_toggle = self._make_btn(toolbar, "Dừng (F10)", self.toggle_scan, bg=THEME["panel_alt"], fg=THEME["text"])
        self.btn_scan_toggle.pack(side="left", padx=(0, 4))
        self._make_btn(toolbar, "Sửa Bộ", self.open_deck_editor, bg=THEME["panel_alt"], fg=THEME["gold"]).pack(side="right", padx=(4, 0))
        self.btn_scores = self._make_btn(toolbar, "Điểm", self.open_scores_editor, bg=THEME["panel_alt"], fg=THEME["gold"])
        self.btn_scores.pack(side="right")

        # ---- Match HUD Strip (You / Opponent / Play / Discard + Junk Dump Toggle) ----
        hud_bar = tk.Frame(self.main_frame, bg=THEME["panel"], padx=8, pady=4)
        hud_bar.pack(fill="x", padx=8, pady=(0, 5))

        self.hud_info_lbl = tk.Label(
            hud_bar,
            text="Đang nạp OCR điểm...",
            bg=THEME["panel"],
            fg=THEME["text"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.hud_info_lbl.pack(side="left", fill="x", expand=True)

        self._make_btn(hud_bar, "Sửa số", self.open_hud_editor, bg=THEME["panel_alt"], fg=THEME["text_muted"]).pack(side="right", padx=(4, 0))
        self.btn_shield_toggle = self._make_btn(hud_bar, "Quay MH: OK", self.toggle_capture_shield, bg="#153226", fg=THEME["green"])
        self.btn_shield_toggle.pack(side="right", padx=(4, 0))
        self.btn_junk_toggle = self._make_btn(hud_bar, "Kẹp rác: BẬT", self.toggle_junk_dump, bg="#153226", fg=THEME["green"])
        self.btn_junk_toggle.pack(side="right")

        # ---- Footer Status Bar (packed at bottom first so it is NEVER clipped!) ----
        footer = tk.Frame(self.main_frame, bg=THEME["panel_alt"], padx=8, pady=4)
        footer.pack(side="bottom", fill="x")

        self.footer_event_lbl = tk.Label(
            footer, text=self.tracker.last_event,
            bg=THEME["panel_alt"], fg=THEME["text_muted"],
            font=("Segoe UI", 8), anchor="w",
        )
        self.footer_event_lbl.pack(side="left", fill="x", expand=True)

        # Bottom-right resize grip so user can freely resize overlay height/width
        resize_grip = tk.Label(
            footer, text="◢", bg=THEME["panel_alt"], fg=THEME["gold_dim"],
            font=("Segoe UI", 9), cursor="size_nw_se", padx=2,
        )
        resize_grip.pack(side="right", padx=(4, 0))
        resize_grip.bind("<Button-1>", self._start_resize)
        resize_grip.bind("<B1-Motion>", self._do_resize)

        self.footer_perf_lbl = tk.Label(
            footer, text="F11: Ẩn/Hiện",
            bg=THEME["panel_alt"], fg=THEME["gold_dim"],
            font=("Segoe UI", 7),
        )
        self.footer_perf_lbl.pack(side="right")

        # ---- Collapsible Content Container ----
        self.body_frame = tk.Frame(self.main_frame, bg=THEME["bg"])
        self.body_frame.pack(fill="both", expand=True)

        # ---- Section 1: Current Hand (Top) ----
        hand_sec = tk.Frame(self.body_frame, bg=THEME["panel"], padx=8, pady=6)
        hand_sec.pack(side="top", fill="x", padx=8, pady=(0, 6))

        hand_hdr = tk.Frame(hand_sec, bg=THEME["panel"])
        hand_hdr.pack(fill="x")
        tk.Label(
            hand_hdr,
            text="BÀI ĐANG CẦM TRÊN TAY",
            bg=THEME["panel"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")

        self.selected_info_lbl = tk.Label(
            hand_hdr,
            text="",
            bg=THEME["panel"],
            fg=THEME["gold"],
            font=("Segoe UI", 8, "bold"),
        )
        self.selected_info_lbl.pack(side="right")

        self.hand_cards_frame = tk.Frame(hand_sec, bg=THEME["panel"])
        self.hand_cards_frame.pack(fill="x", pady=(4, 0))

        # ---- Section 3: Remaining Deck Matrix (Packed at bottom BEFORE scrollable plays so all 4 suits NEVER clip!) ----
        deck_sec = tk.Frame(self.body_frame, bg=THEME["panel"], padx=8, pady=6)
        deck_sec.pack(side="bottom", fill="x", padx=8, pady=(0, 6))

        deck_hdr = tk.Frame(deck_sec, bg=THEME["panel"])
        deck_hdr.pack(fill="x", pady=(0, 4))
        tk.Label(
            deck_hdr, text="CÁC LÁ CÒN LẠI TRONG BỘ (Click để đánh dấu tay)",
            bg=THEME["panel"], fg=THEME["text_muted"], font=("Segoe UI", 8, "bold"),
        ).pack(side="left")

        grid_frame = tk.Frame(deck_sec, bg=THEME["panel"])
        grid_frame.pack(fill="x")

        # Suit rows
        for r_idx, suit in enumerate(SUITS):
            info = SUIT_INFO[suit]
            suit_lbl = tk.Label(
                grid_frame,
                text=f"{info['symbol']} 13",
                bg=THEME["panel"],
                fg=info["color"],
                font=("Segoe UI", 9, "bold"),
                width=5,
                anchor="w",
            )
            suit_lbl.grid(row=r_idx, column=0, padx=(0, 4), pady=2, sticky="w")
            self._suit_count_labels[suit] = suit_lbl

            for c_idx, rank in enumerate(RANKS):
                card = Card(rank=rank, suit=suit)
                cell = tk.Label(
                    grid_frame,
                    text=rank,
                    bg=info["bg"],
                    fg=info["color"],
                    font=("Segoe UI", 8, "bold"),
                    width=3,
                    pady=3,
                    cursor="hand2",
                    relief="flat",
                )
                cell.grid(row=r_idx, column=c_idx + 1, padx=1, pady=2, sticky="nsew")
                cell.bind("<Button-1>", lambda e, c=card: self.on_cell_click(c))
                self._deck_cells[(suit, rank)] = cell

        # Bottom rank totals row
        tk.Label(
            grid_frame, text="Còn", bg=THEME["panel"], fg=THEME["text_muted"],
            font=("Segoe UI", 7, "bold"), width=5, anchor="w",
        ).grid(row=4, column=0, padx=(0, 4), pady=(3, 0), sticky="w")

        for c_idx, rank in enumerate(RANKS):
            rlbl = tk.Label(
                grid_frame, text="4", bg=THEME["panel"], fg=THEME["text_muted"],
                font=("Segoe UI", 7, "bold"), width=3,
            )
            rlbl.grid(row=4, column=c_idx + 1, padx=1, pady=(3, 0))
            self._rank_count_labels[rank] = rlbl

        for c_idx in range(1, 14):
            grid_frame.grid_columnconfigure(c_idx, weight=1)

        # ---- Section 2: Strategic AI Advisor & Scrollable Options ----
        play_sec = tk.Frame(self.body_frame, bg=THEME["panel"], padx=8, pady=6)
        play_sec.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 6))

        # Dynamic Color-Coded AI Advisor Box
        self.best_box = tk.Frame(
            play_sec, bg="#262015",
            highlightbackground=THEME["gold_dim"], highlightthickness=1,
            padx=8, pady=6,
        )
        self.best_box.pack(fill="x")

        self.best_top = tk.Frame(self.best_box, bg="#262015")
        self.best_top.pack(fill="x")
        self.best_headline_lbl = tk.Label(
            self.best_top, text="★ AI CHIẾN THUẬT",
            bg="#262015", fg=THEME["gold"], font=("Segoe UI", 9, "bold"),
        )
        self.best_headline_lbl.pack(side="left")

        self.best_score_lbl = tk.Label(
            self.best_top, text="—",
            bg="#262015", fg=THEME["gold"], font=("Segoe UI", 10, "bold"),
        )
        self.best_score_lbl.pack(side="right")

        self.best_detail_lbl = tk.Label(
            self.best_box, text="Chưa phát hiện bài trên màn hình...",
            bg="#262015", fg=THEME["text"], font=("Segoe UI", 8),
            anchor="w", justify="left", wraplength=485,
        )
        self.best_detail_lbl.pack(fill="x", pady=(2, 0))

        self.best_cards_row = tk.Frame(self.best_box, bg="#262015")
        self.best_cards_row.pack(fill="x", pady=(4, 0))

        self.best_sub_row = tk.Frame(self.best_box, bg="#262015")
        self.best_sub_row.pack(fill="x", pady=(3, 0))

        # View Mode Tabs
        tab_bar = tk.Frame(play_sec, bg=THEME["panel"])
        tab_bar.pack(fill="x", pady=(6, 4))

        self.tab_buttons: Dict[str, tk.Button] = {}
        for mode_id, label in [
            ("category", "Mọi loại bài"),
            ("discard", "Phương án Discard"),
            ("top", "Top tổ hợp"),
            ("outs", "Outs"),
        ]:
            b = tk.Button(
                tab_bar, text=label,
                command=lambda m=mode_id: self.set_play_view(m),
                bg=THEME["panel_alt"], fg=THEME["text_muted"],
                activebackground=THEME["card_dark"], activeforeground=THEME["gold"],
                bd=0, font=("Segoe UI", 8, "bold"), padx=7, pady=3, cursor="hand2",
            )
            b.pack(side="left", padx=(0, 4))
            self.tab_buttons[mode_id] = b

        tk.Label(
            tab_bar, text="↕ Lăn", bg=THEME["panel"], fg=THEME["text_muted"],
            font=("Segoe UI", 7),
        ).pack(side="right")

        # Scrollable list of plays / outs
        list_wrap = tk.Frame(play_sec, bg=THEME["bg"])
        list_wrap.pack(fill="both", expand=True)

        self.plays_canvas = tk.Canvas(list_wrap, bg=THEME["bg"], highlightthickness=0)
        plays_scroll = tk.Scrollbar(list_wrap, orient="vertical", command=self.plays_canvas.yview)
        self.plays_inner = tk.Frame(self.plays_canvas, bg=THEME["bg"])
        self.plays_inner.bind(
            "<Configure>",
            lambda e: self.plays_canvas.configure(scrollregion=self.plays_canvas.bbox("all")),
        )
        self.plays_canvas_win = self.plays_canvas.create_window((0, 0), window=self.plays_inner, anchor="nw")
        self.plays_canvas.bind(
            "<Configure>",
            lambda e: self.plays_canvas.itemconfig(self.plays_canvas_win, width=e.width),
        )
        self.plays_canvas.configure(yscrollcommand=plays_scroll.set)
        self.plays_canvas.pack(side="left", fill="both", expand=True)
        plays_scroll.pack(side="right", fill="y")

        # Bind mouse wheel cleanly across the entire overlay window (zero dead zones on child widgets!)
        def _on_mousewheel(event):
            if self.compact_mode:
                return
            # Only scroll if content exceeds visible area
            top_frac, bot_frac = self.plays_canvas.yview()
            if top_frac <= 0.0 and bot_frac >= 1.0:
                return
            if event.delta:
                step = -1 if event.delta > 0 else 1
                self.plays_canvas.yview_scroll(step * 2, "units")
            elif event.num == 4:
                self.plays_canvas.yview_scroll(-2, "units")
            elif event.num == 5:
                self.plays_canvas.yview_scroll(2, "units")

        self.root.bind_all("<MouseWheel>", _on_mousewheel)
        self.root.bind_all("<Button-4>", _on_mousewheel)
        self.root.bind_all("<Button-5>", _on_mousewheel)

    def _make_btn(self, parent, text, cmd, bg, fg):
        return tk.Button(
            parent, text=text, command=cmd,
            bg=bg, fg=fg,
            activebackground=THEME["border"], activeforeground=THEME["text"],
            bd=0, font=("Segoe UI", 8, "bold"), padx=7, pady=3, cursor="hand2",
        )

    def _make_card_badge(
        self,
        parent,
        card: Card,
        large: bool = False,
        selected: bool = False,
        danger: bool = False,
        muted: bool = False,
    ) -> tk.Label:
        info = SUIT_INFO[card.suit]
        font = ("Segoe UI", 10, "bold") if large else ("Segoe UI", 8, "bold")
        px = 6 if large else 4
        py = 3 if large else 1
        text = f"▲{card.short}" if selected else card.short
        if danger:
            bg, fg, border_col, border_w = "#3B151D", "#FF8A9A", "#E05A6D", 1
        elif muted:
            bg, fg, border_col, border_w = "#242130", "#B8B0C7", "#5A526B", 1
        elif selected:
            bg, fg, border_col, border_w = info["bg"], THEME["gold"], THEME["gold"], 2
        else:
            bg, fg, border_col, border_w = info["bg"], info["color"], info["border"], 1
        return tk.Label(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            highlightbackground=border_col,
            highlightthickness=border_w,
            font=font,
            padx=px,
            pady=py,
        )

    # ------------------------------------------------------------------
    # Dragging & Window Controls
    # ------------------------------------------------------------------
    def _start_drag(self, event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_drag(self, event) -> None:
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{x}+{y}")

    def _start_resize(self, event) -> None:
        self._resize_x = event.x_root
        self._resize_y = event.y_root
        self._resize_w = self.root.winfo_width()
        self._resize_h = self.root.winfo_height()

    def _do_resize(self, event) -> None:
        if self.compact_mode:
            return
        new_w = max(440, self._resize_w + (event.x_root - self._resize_x))
        new_h = max(560, self._resize_h + (event.y_root - self._resize_y))
        self._expanded_w = new_w
        self._expanded_h = new_h
        self.root.geometry(f"{new_w}x{new_h}+{self.root.winfo_x()}+{self.root.winfo_y()}")

    def toggle_compact(self) -> None:
        self.compact_mode = not self.compact_mode
        if self.compact_mode:
            self._expanded_w = self.root.winfo_width()
            self._expanded_h = self.root.winfo_height()
            self.body_frame.pack_forget()
            self.root.geometry(f"{self._expanded_w}x92+{self.root.winfo_x()}+{self.root.winfo_y()}")
            self.btn_compact.config(text="□")
        else:
            self.body_frame.pack(fill="both", expand=True)
            self.root.geometry(f"{self._expanded_w}x{self._expanded_h}+{self.root.winfo_x()}+{self.root.winfo_y()}")
            self.btn_compact.config(text="—")

    @staticmethod
    def _set_capture_exclusion(window: tk.Misc, exclude: bool) -> bool:
        """Enable or disable Windows WDA_EXCLUDEFROMCAPTURE on a Tk top-level window.

        - exclude=False (default): WDA_NONE (0x00) -> NVIDIA ShadowPlay / screen recorders work normally!
        - exclude=True: WDA_EXCLUDEFROMCAPTURE (0x11) -> mss sees through overlay, but DRM-aware recorders block capture.
        """
        if sys.platform != "win32":
            return False
        try:
            WDA_NONE = 0x00000000
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            GA_ROOT = 2
            window.update_idletasks()
            hwnd = ctypes.windll.user32.GetAncestor(window.winfo_id(), GA_ROOT)
            if not hwnd:
                hwnd = window.winfo_id()
            flag = WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE
            res = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, flag)
            return bool(res)
        except Exception:
            return False

    def _apply_capture_shield_all(self) -> None:
        """Apply current capture_shield setting to main overlay and any open modal windows."""
        for win in (self.root, self._editor_window, self._scores_window, self._hud_window):
            if win is not None:
                try:
                    if win.winfo_exists():
                        self._set_capture_exclusion(win, self.capture_shield)
                except Exception:
                    pass

    def toggle_capture_shield(self) -> None:
        self.capture_shield = not self.capture_shield
        self._apply_capture_shield_all()
        self.tracker.last_event = (
            "Đã BẬT Chống che (nhìn xuyên Overlay, nhưng sẽ chặn phần mềm quay màn hình)"
            if self.capture_shield
            else "Đã mở khóa Quay màn hình (tránh kéo Overlay đè lên vùng bài phía dưới)"
        )
        self._refresh_ui()

    def toggle_visibility(self) -> None:
        self.overlay_visible = not self.overlay_visible
        if self.overlay_visible:
            self.root.deiconify()
            self.root.attributes("-topmost", True)
            if self.capture_shield:
                self.root.after(50, self._apply_capture_shield_all)
        else:
            self.root.withdraw()

    def set_play_view(self, mode: str) -> None:
        self.play_view_mode = mode
        self.plays_canvas.yview_moveto(0.0)
        self._refresh_ui()

    # ------------------------------------------------------------------
    # Global Hotkeys & Background Scanner
    # ------------------------------------------------------------------
    def _start_hotkeys(self) -> None:
        if pynput_keyboard is None:
            return
        try:
            self._hotkey_listener = pynput_keyboard.GlobalHotKeys(
                {
                    "<f8>": lambda: self._ui_queue.put(("manual_scan", None)),
                    "<f9>": lambda: self._ui_queue.put(("new_round", None)),
                    "<f10>": lambda: self._ui_queue.put(("toggle_scan", None)),
                    "<f11>": lambda: self._ui_queue.put(("toggle_vis", None)),
                }
            )
            self._hotkey_listener.daemon = True
            self._hotkey_listener.start()
        except Exception:
            self._hotkey_listener = None

    def _scan_loop(self) -> None:
        """Fast (~6-7 Hz) background scan loop.

        - Reuses a single persistent `mss` handle (zero per-frame GDI overhead).
        - Checks Round Start / Success banners on EVERY tick (~1-2ms) so fast clicks are caught.
        - Uses a <1ms hand-region fingerprint diff to skip heavy card matching when screen is static,
          keeping CPU usage very low while responding ~3x faster!
        """
        sct = mss.mss() if mss is not None else None
        prev_fp: Optional[np.ndarray] = None
        last_cards: List[Card] = []
        last_sel_flags: List[bool] = []
        idle_ticks = 0

        # Episode tracker for between-round Hand Level-Up animations (~1.9s total:
        # ~0.7s Before -> ~0.7s golden flash -> ~0.4s After -> disappears).
        # We wait until the animation finishes (has_levelup_bar goes False for 2 ticks or after gap)
        # and enqueue the LAST clean frame so EasyOCR runs ONCE on the guaranteed final upgraded numbers!
        lvl_active = False
        lvl_first_frame: Optional[np.ndarray] = None
        lvl_recent_frames: List[np.ndarray] = []
        lvl_miss_ticks = 0

        try:
            while not self._stop_event.is_set():
                manual = self._manual_scan_event.is_set()
                if manual:
                    self._manual_scan_event.clear()

                if self.scanning_enabled or manual:
                    t0 = time.perf_counter()
                    try:
                        frame = self.detector.capture_screen(prefer_game_window=True, sct_instance=sct)
                        banner = self.detector.detect_round_banner(frame)
                        has_lvl = (banner is None) and self.detector.has_levelup_bar(frame)

                        if has_lvl:
                            if not lvl_active:
                                lvl_active = True
                                lvl_first_frame = frame.copy()
                                lvl_recent_frames = [frame.copy()]
                            else:
                                lvl_recent_frames.append(frame.copy())
                                if len(lvl_recent_frames) > 4:
                                    lvl_recent_frames.pop(0)
                            lvl_miss_ticks = 0
                        elif lvl_active:
                            lvl_miss_ticks += 1
                            # Because has_levelup_bar is now continuous across the golden flash,
                            # 3 consecutive miss ticks (~0.18s at 16fps burst) confirms animation ended!
                            if lvl_miss_ticks >= 3 or banner is not None:
                                self._levelup_queue.put((list(lvl_recent_frames), lvl_first_frame))
                                self._levelup_event.set()
                                lvl_active = False
                                lvl_first_frame = None
                                lvl_recent_frames = []
                                lvl_miss_ticks = 0

                        if banner is not None:
                            prev_fp = None
                            idle_ticks = 0
                            with self._hud_frame_lock:
                                self._latest_frame = None
                            ms = (time.perf_counter() - t0) * 1000.0
                            self._ui_queue.put(("banner_detected", (banner, ms)))
                        elif has_lvl:
                            pass  # Level-Up popup active; skip card detection on this tick
                        else:
                            # Share latest gameplay frame with the async EasyOCR HUD thread
                            with self._hud_frame_lock:
                                self._latest_frame = frame
                            fp = self.detector.extract_hand_fingerprint(frame)
                            changed_pixels = (
                                999.0
                                if prev_fp is None
                                else float(np.mean(cv2.absdiff(fp, prev_fp)))
                            )
                            # Re-run full card detection if manual, screen changed, stability still pending, or periodic refresh
                            need_full_scan = (
                                manual
                                or changed_pixels >= 1.2
                                or idle_ticks >= 10
                                or (len(last_cards) > 0 and idle_ticks < 2)
                            )

                            if need_full_scan:
                                detected = self.detector.detect_cards(frame)
                                last_cards = [d.card for d in detected]
                                last_sel_flags = [d.is_selected for d in detected]
                                prev_fp = fp
                                idle_ticks = 1 if changed_pixels >= 1.2 else 2
                                ms = (time.perf_counter() - t0) * 1000.0
                                self._ui_queue.put(("scan_result", (last_cards, last_sel_flags, manual, ms)))
                            else:
                                idle_ticks += 1
                    except Exception as exc:
                        self._ui_queue.put(("scan_error", str(exc)))

                # Boost polling to 16 FPS (0.06s) while a Level-Up buff animation is playing
                # so even 2.0x speed animations yield 5+ crisp post-upgrade frames!
                wait_sec = 0.06 if lvl_active else self.scan_interval
                deadline = time.time() + wait_sec
                while time.time() < deadline and not self._stop_event.is_set():
                    if self._manual_scan_event.is_set():
                        break
                    time.sleep(0.02)
        finally:
            if sct is not None:
                try:
                    sct.close()
                except Exception:
                    pass

    def _hud_loop(self) -> None:
        """Dedicated background thread for EasyOCR HUD reading (never blocks fast card scan)."""
        last_ready = False
        while not self._stop_event.is_set():
            if self.hud_reader is None:
                return

            if not self.hud_reader.is_ready:
                time.sleep(0.30)
                continue
            elif not last_ready:
                last_ready = True
                self._ui_queue.put(("ocr_ready", None))

            if self.scanning_enabled:
                # 1. Priority: drain ALL completed Hand Level-Up buff episodes (never drops back-to-back buffs!)
                processed_lvl = False
                while True:
                    try:
                        recent_frames, pre_frame = self._levelup_queue.get_nowait()
                    except queue.Empty:
                        break
                    processed_lvl = True
                    try:
                        # Try newest frames first (skipping a partially faded final tick if needed!)
                        parsed = None
                        for cand_frame in reversed(recent_frames):
                            parsed = self.hud_reader.read_levelup_bar(cand_frame, fallback_title_frame=pre_frame)
                            if parsed is not None:
                                break
                        if parsed is not None:
                            self._ui_queue.put(("hand_levelup", parsed))
                    except Exception:
                        pass
                if processed_lvl:
                    self._levelup_event.clear()
                    continue

                # 2. Normal gameplay HUD check (You / Opponent / Play / Discard)
                frame = None
                with self._hud_frame_lock:
                    if self._latest_frame is not None:
                        frame = self._latest_frame.copy()
                if frame is not None:
                    try:
                        st, changed = self.hud_reader.read_hud(frame, force=False)
                        if changed:
                            self._ui_queue.put(
                                (
                                    "hud_update",
                                    HudState(
                                        you_score=st.you_score,
                                        opponent_score=st.opponent_score,
                                        plays_left=st.plays_left,
                                        discards_left=st.discards_left,
                                    ),
                                )
                            )
                    except Exception:
                        pass

            # Wait up to 0.25s, or wake instantly when a Level-Up popup arrives
            self._levelup_event.wait(timeout=0.25)

    def _load_test_image(self, path: str) -> None:
        if not path or not os.path.exists(path):
            return
        img = cv2.imread(path)
        if img is not None:
            t0 = time.perf_counter()
            detected = self.detector.detect_cards(img)
            self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
            cards = [d.card for d in detected]
            sel_flags = [d.is_selected for d in detected]
            self.tracker.update_from_detection(cards, bypass_stability=True, selected_flags=sel_flags)
            self.tracker.last_event = f"[Test Mode] Đọc {len(cards)} lá ({sum(sel_flags)} đang chọn) từ {os.path.basename(path)}"
            if self.hud_reader is not None:
                def _bg_test_hud():
                    while not self.hud_reader.is_ready and not self._stop_event.is_set():
                        time.sleep(0.2)
                    if not self._stop_event.is_set() and self.hud_reader.is_ready:
                        st, _ = self.hud_reader.read_hud(img, force=True)
                        self._ui_queue.put(("hud_update", st))
                threading.Thread(target=_bg_test_hud, daemon=True).start()

    def _poll_queue(self) -> None:
        if self._stop_event.is_set():
            return
        dirty = False
        while True:
            try:
                msg_type, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if msg_type == "banner_detected":
                banner, ms = payload
                self.last_scan_ms = ms
                if self.tracker.handle_banner(banner):
                    if self.hud_reader is not None:
                        self.hud_reader.reset_cache()
                    self.hud_state = HudState()
                    self._advice_cache_key = None
                    dirty = True
                self.footer_perf_lbl.config(text=f"{ms:.0f}ms | F8:Quét | F11:Ẩn")
            elif msg_type == "hand_levelup":
                h_type, new_c, new_i, lvl = payload
                if self.tracker.apply_hand_levelup(h_type, new_c, new_i, level=lvl):
                    self._advice_cache_key = None
                    dirty = True
            elif msg_type == "hud_update":
                self.hud_state = payload
                self._advice_cache_key = None
                dirty = True
            elif msg_type == "ocr_ready":
                dirty = True
            elif msg_type == "scan_result":
                cards, sel_flags, manual, ms = payload
                self.last_scan_ms = ms
                changed = self.tracker.update_from_detection(cards, bypass_stability=manual, selected_flags=sel_flags)
                if changed or manual:
                    if manual and not cards:
                        self.tracker.last_event = "Không tìm thấy lá bài nào trên màn hình"
                    dirty = True
                self.footer_perf_lbl.config(text=f"{ms:.0f}ms | F8:Quét | F11:Ẩn")
            elif msg_type == "scan_error":
                self.tracker.last_event = f"Lỗi chụp màn hình: {payload}"
                dirty = True
            elif msg_type == "manual_scan":
                self.trigger_manual_scan()
            elif msg_type == "new_round":
                self.on_new_round()
            elif msg_type == "toggle_scan":
                self.toggle_scan()
            elif msg_type == "toggle_vis":
                self.toggle_visibility()

        if dirty:
            self._refresh_ui()

        self.root.after(80, self._poll_queue)

    # ------------------------------------------------------------------
    # User Actions
    # ------------------------------------------------------------------
    def on_new_round(self) -> None:
        self.tracker.new_round()
        if self.hud_reader is not None:
            self.hud_reader.reset_cache()
        self.hud_state = HudState()
        self._advice_cache_key = None
        self._refresh_ui()

    def on_new_run(self) -> None:
        self.tracker.new_run()
        if self.hud_reader is not None:
            self.hud_reader.reset_cache()
        self.hud_state = HudState()
        self._advice_cache_key = None
        self._refresh_ui()

    def toggle_junk_dump(self) -> None:
        self.suggest_junk_dump = not self.suggest_junk_dump
        self._advice_cache_key = None
        self.tracker.last_event = (
            "Đã BẬT gợi ý kẹp xả bài rác khi đánh <5 lá"
            if self.suggest_junk_dump
            else "Đã TẮT gợi ý kẹp xả bài rác (chỉ hiện lá ghi điểm)"
        )
        self._refresh_ui()

    def open_hud_editor(self) -> None:
        if self._hud_window and self._hud_window.winfo_exists():
            self._hud_window.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Sửa nhanh Điểm & Lượt (You / Opponent / Play / Discard)")
        win.configure(bg=THEME["bg"])
        win.attributes("-topmost", True)
        win.geometry("330x220+560+100")
        self._hud_window = win
        if self.capture_shield:
            win.after(50, lambda w=win: self._set_capture_exclusion(w, True))

        tk.Label(
            win, text="CHỈNH NHANH THÔNG SỐ TRẬN (Tự đọc lại khi đổi)",
            bg=THEME["bg"], fg=THEME["gold"], font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 6))

        frm = tk.Frame(win, bg=THEME["panel"], padx=10, pady=8)
        frm.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        fields = [
            ("Điểm của bạn (You):", self.hud_state.you_score if self.hud_state.you_score is not None else 0),
            ("Điểm đối thủ (Opponent):", self.hud_state.opponent_score if self.hud_state.opponent_score is not None else 300),
            ("Lượt đánh còn (Play):", self.hud_state.plays_left if self.hud_state.plays_left is not None else 4),
            ("Lượt đổi còn (Discard):", self.hud_state.discards_left if self.hud_state.discards_left is not None else 4),
        ]
        entries = []
        for idx, (lbl, val) in enumerate(fields):
            tk.Label(frm, text=lbl, bg=THEME["panel"], fg=THEME["text"], font=("Segoe UI", 8)).grid(row=idx, column=0, sticky="w", pady=3)
            e = tk.Entry(frm, width=10, bg=THEME["bg"], fg=THEME["text"], insertbackground=THEME["text"], justify="center")
            e.insert(0, str(val))
            e.grid(row=idx, column=1, padx=8, pady=3)
            entries.append(e)

        def apply_hud():
            try:
                self.hud_state = HudState(
                    you_score=max(0, int(entries[0].get().strip())),
                    opponent_score=max(1, int(entries[1].get().strip())),
                    plays_left=max(0, int(entries[2].get().strip())),
                    discards_left=max(0, int(entries[3].get().strip())),
                )
                if self.hud_reader is not None:
                    self.hud_reader.state = self.hud_state
                self._advice_cache_key = None
                self.tracker.last_event = "Đã cập nhật thủ công Điểm & Lượt Play/Discard"
                self._refresh_ui()
                win.destroy()
            except ValueError:
                pass

        bot = tk.Frame(win, bg=THEME["bg"], padx=10, pady=6)
        bot.pack(fill="x")
        self._make_btn(bot, "Hủy", win.destroy, THEME["panel_alt"], THEME["text_muted"]).pack(side="left")
        self._make_btn(bot, "Áp dụng", apply_hud, "#382E18", THEME["gold"]).pack(side="right")

    def toggle_auto_reset(self) -> None:
        self.tracker.auto_reset_enabled = not self.tracker.auto_reset_enabled
        self.tracker.last_event = (
            "Đã BẬT tự làm mới lượt (Round Start / Success)"
            if self.tracker.auto_reset_enabled
            else "Đã TẮT tự làm mới lượt (dùng F9 thủ công)"
        )
        self._refresh_ui()

    def toggle_scan(self) -> None:
        self.scanning_enabled = not self.scanning_enabled
        self.tracker.last_event = "Đã bật tự động quét" if self.scanning_enabled else "Đã tạm dừng tự động quét"
        self._refresh_ui()

    def trigger_manual_scan(self) -> None:
        if self.test_image_path:
            self._load_test_image(self.test_image_path)
            self._refresh_ui()
        else:
            self._manual_scan_event.set()

    def on_cell_click(self, card: Card) -> None:
        self.tracker.toggle_seen_manual(card)
        self._refresh_ui()

    # ------------------------------------------------------------------
    # Modals: Permanent Deck Editor & Hand Score Upgrades
    # ------------------------------------------------------------------
    def open_deck_editor(self) -> None:
        if self._editor_window and self._editor_window.winfo_exists():
            self._editor_window.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Chỉnh sửa Bộ bài Vĩnh viễn (Wax Seals / Table Service)")
        win.configure(bg=THEME["bg"])
        win.attributes("-topmost", True)
        win.geometry("560x290+520+80")
        self._editor_window = win
        if self.capture_shield:
            win.after(50, lambda w=win: self._set_capture_exclusion(w, True))

        tk.Label(
            win,
            text="CHỈNH BỘ BÀI VĨNH VIỄN (Giữ nguyên qua các Lượt cho đến khi Ván mới)",
            bg=THEME["bg"], fg=THEME["gold"], font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 2))
        tk.Label(
            win,
            text="Chuột trái: +1 bản sao (Thêm lá)   |   Chuột phải: -1 bản sao (Xóa lá)",
            bg=THEME["bg"], fg=THEME["text_muted"], font=("Segoe UI", 8),
        ).pack(anchor="w", padx=10, pady=(0, 8))

        grid = tk.Frame(win, bg=THEME["panel"], padx=8, pady=8)
        grid.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        cell_labels: Dict[Card, tk.Label] = {}

        def refresh_editor_grid():
            for c, lbl in cell_labels.items():
                cnt = self.tracker.run_deck.get(c, 0)
                info = SUIT_INFO[c.suit]
                if cnt == 0:
                    lbl.config(text=f"{c.rank}\n0", bg=THEME["dim_cell_bg"], fg=THEME["dim_cell_fg"])
                elif cnt == 1:
                    lbl.config(text=f"{c.rank}\n1", bg=info["bg"], fg=info["color"])
                else:
                    lbl.config(text=f"{c.rank}\n×{cnt}", bg=info["bg"], fg=THEME["gold"])
            total_lbl.config(text=f"Tổng số lá bộ hiện tại: {self.tracker.total_run_cards} lá")

        def modify(c: Card, delta: int):
            self.tracker.modify_run_deck(c, delta)
            refresh_editor_grid()
            self._refresh_ui()

        for r_idx, suit in enumerate(SUITS):
            info = SUIT_INFO[suit]
            tk.Label(
                grid, text=f"{info['symbol']} {suit}", bg=THEME["panel"],
                fg=info["color"], font=("Segoe UI", 8, "bold"), width=11, anchor="w",
            ).grid(row=r_idx, column=0, padx=(0, 6), pady=3, sticky="w")

            for c_idx, rank in enumerate(RANKS):
                card = Card(rank=rank, suit=suit)
                lbl = tk.Label(
                    grid, text=f"{rank}\n1", bg=info["bg"], fg=info["color"],
                    font=("Segoe UI", 8, "bold"), width=4, pady=3, cursor="hand2",
                )
                lbl.grid(row=r_idx, column=c_idx + 1, padx=1, pady=2, sticky="nsew")
                lbl.bind("<Button-1>", lambda e, c=card: modify(c, +1))
                lbl.bind("<Button-3>", lambda e, c=card: modify(c, -1))
                cell_labels[card] = lbl

        bot = tk.Frame(win, bg=THEME["bg"], padx=10, pady=6)
        bot.pack(fill="x")
        total_lbl = tk.Label(bot, text="", bg=THEME["bg"], fg=THEME["text"], font=("Segoe UI", 9, "bold"))
        total_lbl.pack(side="left")

        self._make_btn(bot, "Đóng", win.destroy, THEME["panel_alt"], THEME["text"]).pack(side="right")
        refresh_editor_grid()

    def open_scores_editor(self) -> None:
        if self._scores_window and self._scores_window.winfo_exists():
            self._scores_window.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Cập nhật Điểm & Cấp độ Tay Bài (Level / Chips × Integrity)")
        win.configure(bg=THEME["bg"])
        win.attributes("-topmost", True)
        win.geometry("465x400+520+120")
        self._scores_window = win
        if self.capture_shield:
            win.after(50, lambda w=win: self._set_capture_exclusion(w, True))

        tk.Label(
            win,
            text="CẤP ĐỘ & ĐIỂM CƠ BẢN CÁC TAY BÀI (Tự cập nhật khi chọn Buff)",
            bg=THEME["bg"], fg=THEME["gold"], font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 6))

        tbl = tk.Frame(win, bg=THEME["panel"], padx=10, pady=8)
        tbl.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        tk.Label(tbl, text="Lv", bg=THEME["panel"], fg=THEME["gold"], font=("Segoe UI", 8, "bold")).grid(row=0, column=0, padx=(0, 6))
        tk.Label(tbl, text="Tay bài", bg=THEME["panel"], fg=THEME["text_muted"], font=("Segoe UI", 8, "bold")).grid(row=0, column=1, sticky="w")
        tk.Label(tbl, text="Chips", bg=THEME["panel"], fg="#7FA8E8", font=("Segoe UI", 8, "bold")).grid(row=0, column=2, padx=8)
        tk.Label(tbl, text="Integrity", bg=THEME["panel"], fg="#E06D7E", font=("Segoe UI", 8, "bold")).grid(row=0, column=3, padx=8)

        entries: Dict[str, Tuple[tk.Entry, tk.Entry, tk.Entry]] = {}
        for idx, hname in enumerate(HAND_PRIORITY, start=1):
            chips, integ = self.tracker.hand_scores[hname]
            lvl = self.tracker.hand_levels.get(hname, 1)
            is_up = (lvl > 1) or ((chips, integ) != DEFAULT_HAND_SCORES[hname])

            e_l = tk.Entry(
                tbl, width=4,
                bg="#2C2414" if is_up else THEME["bg"],
                fg=THEME["gold"] if is_up else THEME["text_muted"],
                insertbackground=THEME["text"], justify="center",
                font=("Segoe UI", 8, "bold" if is_up else "normal"),
            )
            e_l.insert(0, str(lvl))
            e_l.grid(row=idx, column=0, padx=(0, 6), pady=3)

            tk.Label(
                tbl, text=f"{hname} ({HAND_DISPLAY_VI[hname]})",
                bg=THEME["panel"],
                fg=THEME["gold"] if is_up else THEME["text"],
                font=("Segoe UI", 8, "bold" if is_up else "normal"),
            ).grid(row=idx, column=1, sticky="w", pady=3)

            e_c = tk.Entry(tbl, width=7, bg=THEME["bg"], fg=THEME["text"], insertbackground=THEME["text"], justify="center")
            e_c.insert(0, str(chips))
            e_c.grid(row=idx, column=2, padx=8, pady=3)

            e_i = tk.Entry(tbl, width=7, bg=THEME["bg"], fg=THEME["text"], insertbackground=THEME["text"], justify="center")
            e_i.insert(0, str(integ))
            e_i.grid(row=idx, column=3, padx=8, pady=3)
            entries[hname] = (e_l, e_c, e_i)

        def save_scores():
            for hname, (el, ec, ei) in entries.items():
                try:
                    l_val = int(el.get().strip())
                    c_val = int(ec.get().strip())
                    i_val = int(ei.get().strip())
                    self.tracker.update_hand_score(hname, c_val, i_val, level=l_val)
                except ValueError:
                    pass
            self._advice_cache_key = None
            self._refresh_ui()
            win.destroy()

        def reset_lvl1():
            for hname, (el, ec, ei) in entries.items():
                c0, i0 = DEFAULT_HAND_SCORES[hname]
                el.delete(0, tk.END)
                el.insert(0, "1")
                ec.delete(0, tk.END)
                ec.insert(0, str(c0))
                ei.delete(0, tk.END)
                ei.insert(0, str(i0))

        bot = tk.Frame(win, bg=THEME["bg"], padx=10, pady=6)
        bot.pack(fill="x")
        self._make_btn(bot, "Về Level 1", reset_lvl1, THEME["panel_alt"], THEME["text_muted"]).pack(side="left")
        self._make_btn(bot, "Lưu & Tính lại", save_scores, "#382E18", THEME["gold"]).pack(side="right")

    # ------------------------------------------------------------------
    # Refresh Full Overlay UI
    # ------------------------------------------------------------------
    def _refresh_ui(self) -> None:
        # 1. Header badges
        if self.scanning_enabled:
            self.status_badge.config(text="● QUÉT", bg="#153226", fg=THEME["green"])
            self.btn_scan_toggle.config(text="Dừng (F10)")
        else:
            self.status_badge.config(text="⏸ DỪNG", bg="#362812", fg=THEME["amber"])
            self.btn_scan_toggle.config(text="Quét (F10)")

        if self.tracker.auto_reset_enabled:
            self.btn_auto_reset.config(text="Tự reset: BẬT", bg="#153226", fg=THEME["green"])
        else:
            self.btn_auto_reset.config(text="Tự reset: TẮT", bg=THEME["panel_alt"], fg=THEME["text_muted"])

        if self.capture_shield:
            self.btn_shield_toggle.config(text="Xuyên: BẬT", bg="#362812", fg=THEME["amber"])
        else:
            self.btn_shield_toggle.config(text="Quay MH: OK", bg="#153226", fg=THEME["green"])

        if self.suggest_junk_dump:
            self.btn_junk_toggle.config(text="Kẹp rác: BẬT", bg="#153226", fg=THEME["green"])
        else:
            self.btn_junk_toggle.config(text="Kẹp rác: TẮT", bg=THEME["panel_alt"], fg=THEME["text_muted"])

        up_cnt = self.tracker.upgraded_hands_count
        if up_cnt > 0:
            self.btn_scores.config(text=f"Điểm ({up_cnt}⬆)", bg="#382E18", fg=THEME["gold"])
        else:
            self.btn_scores.config(text="Điểm", bg=THEME["panel_alt"], fg=THEME["gold"])

        # Update HUD Strip text
        hs = self.hud_state
        if hs.opponent_score is not None:
            you_v = hs.you_score if hs.you_score is not None else 0
            need_v = hs.needed_score if hs.needed_score is not None else 0
            p_v = hs.plays_left if hs.plays_left is not None else "?"
            d_v = hs.discards_left if hs.discards_left is not None else "?"
            self.hud_info_lbl.config(
                text=f"Cần: {need_v:,}đ ({you_v:,}/{hs.opponent_score:,})   •   Play: {p_v}  |  Discard: {d_v}",
                fg=THEME["gold"] if need_v > 0 else THEME["green"],
            )
        elif self.hud_reader is not None and not self.hud_reader.is_ready:
            self.hud_info_lbl.config(text=f"OCR: {self.hud_reader.status_text}...", fg=THEME["text_muted"])
        else:
            self.hud_info_lbl.config(text="Chờ đọc điểm You / Opponent / Play / Discard...", fg=THEME["text_muted"])

        rem_total = self.tracker.total_remaining_cards
        run_total = self.tracker.total_run_cards
        self.round_badge.config(text=f"Lượt {self.tracker.round_number}  |  {rem_total}/{run_total}")
        self.footer_event_lbl.config(text=self.tracker.last_event)

        # 2. Current Hand badges
        for w in self.hand_cards_frame.winfo_children():
            w.destroy()

        if self.tracker.current_hand:
            sel_flags = self.tracker.selected_flags
            if len(sel_flags) != len(self.tracker.current_hand):
                sel_flags = [False] * len(self.tracker.current_hand)
            for card, is_sel in zip(self.tracker.current_hand, sel_flags):
                self._make_card_badge(self.hand_cards_frame, card, large=True, selected=is_sel).pack(side="left", padx=(0, 4))

            sel_cards = self.tracker.selected_cards
            if 1 <= len(sel_cards) <= 5:
                sel_eval = evaluate_subset(tuple(sel_cards), hand_scores=self.tracker.hand_scores)
                self.selected_info_lbl.config(
                    text=f"▲ Đang chọn ({len(sel_cards)}): {sel_eval.hand_type} = {sel_eval.total_score:,}đ"
                )
            elif len(sel_cards) > 5:
                self.selected_info_lbl.config(text=f"▲ Đang chọn {len(sel_cards)} lá")
            else:
                self.selected_info_lbl.config(text="")
        else:
            self.selected_info_lbl.config(text="")
            tk.Label(
                self.hand_cards_frame,
                text="Đang chờ nhận diện lá bài trên màn hình game (1920x1080 / 16:9)...",
                bg=THEME["panel"], fg=THEME["text_muted"], font=("Segoe UI", 8, "italic"),
            ).pack(anchor="w")

        # 3. Hand Analysis + Cached 4-Tier Strategic Advice
        rem_deck = self.tracker.remaining_deck
        analysis: HandAnalysis = analyze_hand(
            self.tracker.current_hand,
            hand_scores=self.tracker.hand_scores,
            remaining_deck=rem_deck,
            top_n=14,
        )

        adv_key = (
            tuple(sorted(c.id for c in self.tracker.current_hand)),
            tuple(sorted((c.id, cnt) for c, cnt in rem_deck.items())),
            tuple(sorted(self.tracker.hand_scores.items())),
            hs.needed_score,
            hs.plays_left,
            hs.discards_left,
            self.suggest_junk_dump,
        )
        if adv_key != self._advice_cache_key or self._cached_advice is None:
            self._cached_advice = compute_strategic_advice(
                hand=self.tracker.current_hand,
                remaining_deck=rem_deck,
                hand_scores=self.tracker.hand_scores,
                needed_score=hs.needed_score,
                plays_left=hs.plays_left,
                discards_left=hs.discards_left,
                suggest_junk_dump=self.suggest_junk_dump,
            )
            self._advice_cache_key = adv_key
        advice = self._cached_advice

        # Style Advisor Box according to recommended action
        box_styles = {
            "WIN_NOW":  ("#122B20", THEME["green"],   THEME["green"]),
            "DISCARD":  ("#2B2112", THEME["amber"],   THEME["amber"]),
            "PLAY_NOW": ("#152236", "#7AA6F0",        "#8CB4FF"),
            "WAIT":     ("#262015", THEME["gold_dim"], THEME["gold"]),
        }
        b_bg, b_border, b_accent = box_styles.get(advice.action, box_styles["WAIT"])
        self.best_box.config(bg=b_bg, highlightbackground=b_border)
        self.best_top.config(bg=b_bg)
        self.best_headline_lbl.config(bg=b_bg, fg=b_accent, text=advice.headline)
        self.best_score_lbl.config(bg=b_bg, fg=b_accent)
        self.best_detail_lbl.config(bg=b_bg, text=advice.explanation)
        self.best_cards_row.config(bg=b_bg)
        self.best_sub_row.config(bg=b_bg)

        for w in self.best_cards_row.winfo_children():
            w.destroy()
        for w in self.best_sub_row.winfo_children():
            w.destroy()

        if advice.action == "WIN_NOW" and advice.best_play is not None:
            bp = advice.best_play
            self.best_score_lbl.config(text=f"{bp.total_score:,}đ")
            tk.Label(self.best_cards_row, text="Đánh:", bg=b_bg, fg=THEME["green"], font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 5))
            for card in bp.scoring_cards:
                self._make_card_badge(self.best_cards_row, card, large=False).pack(side="left", padx=(0, 4))
        elif advice.action == "DISCARD" and advice.best_discard is not None:
            bd = advice.best_discard
            if advice.needed_score is not None:
                self.best_score_lbl.config(text=f"Thắng: {bd.win_prob * 100:.0f}%")
            else:
                self.best_score_lbl.config(text=f"EV {bd.ev_score:.0f}đ")
            tk.Label(self.best_cards_row, text="Bỏ:", bg=b_bg, fg="#FF8A9A", font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 5))
            for card in bd.discard_cards:
                self._make_card_badge(self.best_cards_row, card, large=False).pack(side="left", padx=(0, 4))
            if advice.best_play is not None:
                bp = advice.best_play
                tk.Label(
                    self.best_sub_row,
                    text=f"Hoặc đánh luôn: {bp.hand_type} [{bp.cards_str}] = {bp.total_score:,}đ",
                    bg=b_bg, fg=THEME["text_muted"], font=("Segoe UI", 8), anchor="w",
                ).pack(side="left")
        elif advice.action == "PLAY_NOW" and advice.best_play is not None:
            bp = advice.best_play
            self.best_score_lbl.config(text=f"{bp.total_score:,}đ")
            tk.Label(self.best_cards_row, text="Đánh:", bg=b_bg, fg="#8CB4FF", font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 5))
            for card in bp.scoring_cards:
                self._make_card_badge(self.best_cards_row, card, large=False).pack(side="left", padx=(0, 4))
            if self.suggest_junk_dump and advice.junk_dump_cards:
                tk.Label(self.best_sub_row, text="+ Kẹp xả rác:", bg=b_bg, fg=THEME["amber"], font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 5))
                for jc in advice.junk_dump_cards:
                    self._make_card_badge(self.best_sub_row, jc, large=False).pack(side="left", padx=(0, 4))
        else:
            self.best_score_lbl.config(text="—")

        # Update active tab styling
        for mode_id, btn in self.tab_buttons.items():
            if mode_id == self.play_view_mode:
                btn.config(bg="#382E18", fg=THEME["gold"])
            else:
                btn.config(bg=THEME["panel_alt"], fg=THEME["text_muted"])

        # Populate scrollable plays / discards / outs list
        for w in self.plays_inner.winfo_children():
            w.destroy()

        if self.play_view_mode == "discard":
            if advice.top_discard_options:
                for idx, dopt in enumerate(advice.top_discard_options):
                    is_top = (idx == 0)
                    rbg = "#272018" if is_top else THEME["panel_alt"]
                    row = tk.Frame(self.plays_inner, bg=rbg, padx=6, pady=4)
                    row.pack(fill="x", pady=(0, 3))

                    left = tk.Frame(row, bg=rbg)
                    left.pack(side="left", fill="x", expand=True)

                    hit_vi = HAND_DISPLAY_VI.get(dopt.top_hit_hand, dopt.top_hit_hand)
                    tk.Label(
                        left,
                        text=f"Bỏ {len(dopt.discard_cards)} lá • {dopt.reason} ({dopt.top_hit_prob * 100:.0f}% {hit_vi})",
                        bg=rbg, fg=THEME["amber"] if is_top else THEME["text"],
                        font=("Segoe UI", 8, "bold"), anchor="w",
                    ).pack(anchor="w")

                    cards_row = tk.Frame(left, bg=rbg)
                    cards_row.pack(anchor="w", pady=(2, 0))
                    for c in dopt.discard_cards:
                        self._make_card_badge(cards_row, c, large=False).pack(side="left", padx=(0, 3))

                    right = tk.Frame(row, bg=rbg)
                    right.pack(side="right", padx=(6, 0))
                    if advice.needed_score is not None:
                        tk.Label(
                            right, text=f"{dopt.win_prob * 100:.0f}%",
                            bg=rbg, fg=THEME["green"] if dopt.win_prob >= 0.4 else THEME["gold"],
                            font=("Segoe UI", 10, "bold"), anchor="e",
                        ).pack(anchor="e")
                        tk.Label(
                            right, text=f"EV {dopt.ev_score:.0f}đ",
                            bg=rbg, fg=THEME["text_muted"], font=("Segoe UI", 7), anchor="e",
                        ).pack(anchor="e")
                    else:
                        tk.Label(
                            right, text=f"{dopt.ev_score:.0f}đ",
                            bg=rbg, fg=THEME["gold"], font=("Segoe UI", 10, "bold"), anchor="e",
                        ).pack(anchor="e")
            else:
                msg = "Đã hết lượt Discard hoặc tay bài đủ thắng ngay!" if self.tracker.current_hand else "Chưa có dữ liệu tay bài."
                tk.Label(
                    self.plays_inner, text=msg,
                    bg=THEME["bg"], fg=THEME["text_muted"], font=("Segoe UI", 8, "italic"), pady=10,
                ).pack(anchor="w", padx=6)
        elif self.play_view_mode == "outs":
            if analysis.draw_hints:
                for h in analysis.draw_hints:
                    row = tk.Frame(self.plays_inner, bg=THEME["panel_alt"], padx=8, pady=5)
                    row.pack(fill="x", pady=(0, 3))
                    tk.Label(
                        row, text=h.title, bg=THEME["panel_alt"], fg=THEME["gold"],
                        font=("Segoe UI", 8, "bold"), anchor="w",
                    ).pack(fill="x")
                    tk.Label(
                        row, text=h.detail, bg=THEME["panel_alt"], fg=THEME["text"],
                        font=("Segoe UI", 8), anchor="w",
                    ).pack(fill="x")
            else:
                tk.Label(
                    self.plays_inner,
                    text="Hiện chưa có thế bài chờ 1 lá (Thùng 4 lá / Sảnh 4 lá / Sám chờ Tứ quý).",
                    bg=THEME["bg"], fg=THEME["text_muted"], font=("Segoe UI", 8, "italic"),
                    pady=10,
                ).pack(anchor="w", padx=6)
        else:
            options = analysis.best_by_category if self.play_view_mode == "category" else analysis.top_plays
            if options:
                for idx, opt in enumerate(options):
                    is_best = (idx == 0)
                    rbg = "#25202F" if is_best else THEME["panel_alt"]
                    row = tk.Frame(self.plays_inner, bg=rbg, padx=6, pady=4)
                    row.pack(fill="x", pady=(0, 3))

                    left = tk.Frame(row, bg=rbg)
                    left.pack(side="left", fill="x", expand=True)

                    lvl = self.tracker.hand_levels.get(opt.hand_type, 1)
                    name_txt = f"{opt.hand_type} ({opt.hand_type_vi})  •  Lv.{lvl}"
                    tk.Label(
                        left, text=name_txt, bg=rbg,
                        fg=THEME["gold"] if is_best else THEME["text"],
                        font=("Segoe UI", 8, "bold"), anchor="w",
                    ).pack(anchor="w")

                    cards_row = tk.Frame(left, bg=rbg)
                    cards_row.pack(anchor="w", pady=(2, 0))
                    for c in opt.scoring_cards:
                        self._make_card_badge(cards_row, c, large=False).pack(side="left", padx=(0, 3))

                    right = tk.Frame(row, bg=rbg)
                    right.pack(side="right", padx=(6, 0))
                    tk.Label(
                        right, text=f"{opt.total_score:,}",
                        bg=rbg, fg=THEME["gold"] if is_best else THEME["green"],
                        font=("Segoe UI", 10, "bold"), anchor="e",
                    ).pack(anchor="e")
                    tk.Label(
                        right, text=f"{opt.total_chips}×{opt.integrity}",
                        bg=rbg, fg=THEME["text_muted"], font=("Segoe UI", 7), anchor="e",
                    ).pack(anchor="e")
            else:
                tk.Label(
                    self.plays_inner,
                    text="Chưa có tay bài nào để tính toán.",
                    bg=THEME["bg"], fg=THEME["text_muted"], font=("Segoe UI", 8, "italic"),
                    pady=10,
                ).pack(anchor="w", padx=6)

        # Update scrollregion immediately so mouse wheel works right after repopulating items
        self.plays_inner.update_idletasks()
        self.plays_canvas.configure(scrollregion=self.plays_canvas.bbox("all"))

        # 4. Remaining Deck Matrix
        suit_counts = self.tracker.suit_remaining_counts()
        rank_counts = self.tracker.rank_remaining_counts()

        for suit in SUITS:
            info = SUIT_INFO[suit]
            self._suit_count_labels[suit].config(text=f"{info['symbol']} {suit_counts[suit]:>2}")
            for rank in RANKS:
                card = Card(rank=rank, suit=suit)
                cell = self._deck_cells[(suit, rank)]
                total_in_run = self.tracker.run_deck.get(card, 0)
                rem_cnt = rem_deck.get(card, 0)

                if total_in_run == 0:
                    cell.config(text="·", bg=THEME["bg"], fg="#2E2A3A")
                elif rem_cnt == 0:
                    cell.config(text=rank, bg=THEME["dim_cell_bg"], fg=THEME["dim_cell_fg"])
                elif rem_cnt == 1:
                    cell.config(text=rank, bg=info["bg"], fg=info["color"])
                else:
                    cell.config(text=f"{rank}×{rem_cnt}", bg=info["bg"], fg=THEME["gold"])

        for rank in RANKS:
            rc = rank_counts[rank]
            self._rank_count_labels[rank].config(
                text=str(rc),
                fg=THEME["gold"] if rc >= 4 else (THEME["text"] if rc > 0 else THEME["dim_cell_fg"]),
            )

    def close(self) -> None:
        self._stop_event.set()
        try:
            if getattr(self, "_hotkey_listener", None):
                self._hotkey_listener.stop()
        except Exception:
            pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
