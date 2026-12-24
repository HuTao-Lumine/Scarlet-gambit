"""Screen capture and dynamic computer-vision card detector for Scarlet Gambit."""

import os
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    Card,
    RANKS,
    SUITS,
    REF_WIDTH,
    REF_HEIGHT,
    REF_CARD_W,
    REF_CARD_H,
    RANK_CROP,
    SMALL_SUIT_CROP,
    CENTER_SUIT_CROP,
    SEARCH_BAND_1080P,
)

try:
    import mss
except ImportError:
    mss = None

try:
    import win32gui
except ImportError:
    win32gui = None


@dataclass
class DetectedCard:
    card: Card
    rank_score: float
    suit_score: float
    x: int
    y: int
    w: int
    h: int
    is_selected: bool = False


def circular_hue_similarity(hue_a: float, hue_b: float) -> float:
    """Return similarity in [0, 1] between two OpenCV hues (0..180)."""
    diff = abs(hue_a - hue_b)
    diff = min(diff, 180.0 - diff)
    # 0 deg -> 1.0, 30 deg -> 0.0
    return max(0.0, 1.0 - diff / 30.0)


def find_game_window_rect(title_keywords: Tuple[str, ...] = ("Silver Palace",)) -> Optional[Tuple[int, int, int, int]]:
    """Find client rect (left, top, width, height) of the Silver Palace game window if visible."""
    if win32gui is None:
        return None

    found: List[Tuple[int, int, int, int]] = []

    def enum_cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd) or ""
        for kw in title_keywords:
            if kw.lower() in title.lower():
                try:
                    # Prefer client area so title bars don't shift coordinates
                    cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
                    w, h = cr - cl, cb - ct
                    if w >= 640 and h >= 360:
                        left, top = win32gui.ClientToScreen(hwnd, (0, 0))
                        found.append((left, top, w, h))
                except Exception:
                    pass

    try:
        win32gui.EnumWindows(enum_cb, None)
    except Exception:
        return None

    return found[0] if found else None


class CardDetector:
    """Detects Scarlet Vine cards in hand from 1920x1080 (or any scaled 16:9) game frames."""

    def __init__(self, templates_dir: str, rank_threshold: float = 0.80):
        self.templates_dir = templates_dir
        self.rank_threshold = rank_threshold
        self.selected_scale = 1.15

        self.rank_templates: Dict[str, np.ndarray] = {}
        self.rank_templates_selected: Dict[str, np.ndarray] = {}
        self.suit_small_templates: Dict[str, np.ndarray] = {}
        self.suit_center_templates: Dict[str, np.ndarray] = {}
        self.suit_hues: Dict[str, float] = {}
        self.banner_templates: Dict[str, np.ndarray] = {}

        self._load_templates()

    def _load_templates(self) -> None:
        meta_path = os.path.join(self.templates_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Templates not found at {meta_path}. Run `python -m src.extract_templates` first."
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        for rank in RANKS:
            p = os.path.join(self.templates_dir, "ranks", f"{rank}.png")
            if os.path.exists(p):
                tmpl = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if tmpl is not None:
                    self.rank_templates[rank] = tmpl
                    sw = int(round(tmpl.shape[1] * self.selected_scale))
                    sh = int(round(tmpl.shape[0] * self.selected_scale))
                    self.rank_templates_selected[rank] = cv2.resize(
                        tmpl, (sw, sh), interpolation=cv2.INTER_CUBIC
                    )

        for suit in SUITS:
            ps = os.path.join(self.templates_dir, "suits", f"{suit}_small.png")
            pc = os.path.join(self.templates_dir, "suits", f"{suit}_center.png")
            if os.path.exists(ps):
                self.suit_small_templates[suit] = cv2.imread(ps, cv2.IMREAD_COLOR)
            if os.path.exists(pc):
                self.suit_center_templates[suit] = cv2.imread(pc, cv2.IMREAD_COLOR)
            if suit in meta.get("suit_profiles", {}):
                self.suit_hues[suit] = float(meta["suit_profiles"][suit]["mean_hue"])

        if len(self.rank_templates) < 13 or len(self.suit_small_templates) < 4:
            raise RuntimeError(
                f"Incomplete templates: {len(self.rank_templates)}/13 ranks, "
                f"{len(self.suit_small_templates)}/4 suits."
            )

        # Load optional Round Start / Success banner templates for automatic round reset
        banners_dir = os.path.join(self.templates_dir, "banners")
        for bname in ("round_start", "success", "press_continue"):
            bp = os.path.join(banners_dir, f"{bname}.png")
            if os.path.exists(bp):
                bt = cv2.imread(bp, cv2.IMREAD_GRAYSCALE)
                if bt is not None:
                    self.banner_templates[bname] = bt

    def detect_round_banner(self, frame_bgr: np.ndarray) -> Optional[str]:
        """Detect 'Round Start' or 'Success' full-width banners for automatic round reset.

        Returns 'round_start', 'round_end', or None. Runs in ~1-2ms at 960x540.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        if "round_start" not in self.banner_templates and "success" not in self.banner_templates:
            return None

        half = cv2.resize(frame_bgr, (960, 540), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)

        # Optional secondary confirmation: 'Press anywhere to continue' at bottom center
        s_pc = 0.0
        if "press_continue" in self.banner_templates:
            res_pc = cv2.matchTemplate(gray[466:504, 400:560], self.banner_templates["press_continue"], cv2.TM_CCOEFF_NORMED)
            s_pc = float(np.max(res_pc))

        # Banner left-side background color (burgundy for Round Start, gold for Success)
        bg_hsv = cv2.cvtColor(half[225:310, 35:125], cv2.COLOR_BGR2HSV).mean(axis=(0, 1))
        hue, sat, val = float(bg_hsv[0]), float(bg_hsv[1]), float(bg_hsv[2])

        # Check 'Round Start' banner
        if "round_start" in self.banner_templates:
            res_rs = cv2.matchTemplate(gray[240:290, 160:290], self.banner_templates["round_start"], cv2.TM_CCOEFF_NORMED)
            s_rs = float(np.max(res_rs))
            is_burgundy = (130.0 <= hue <= 178.0) and (sat >= 70.0)
            if s_rs >= 0.72 and (s_pc >= 0.68 or is_burgundy):
                return "round_start"

        # Check 'Success' (round end) banner
        if "success" in self.banner_templates:
            res_re = cv2.matchTemplate(gray[240:290, 180:275], self.banner_templates["success"], cv2.TM_CCOEFF_NORMED)
            s_re = float(np.max(res_re))
            is_gold = (10.0 <= hue <= 32.0) and (sat >= 110.0) and (val >= 55.0)
            if s_re >= 0.72 and (s_pc >= 0.68 or is_gold):
                return "round_end"

        return None

    def has_levelup_bar(self, frame_bgr: np.ndarray) -> bool:
        """Fast (<0.5ms) wrap-safe pixel check for the between-round Hand Level-Up popup bar at y=248..330.

        Uses per-pixel hue/saturation ratios (instead of arithmetic hue mean, which breaks when red
        wraps across 0/180 deg during the golden flash) so detection stays continuous from start to finish!
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return False
        norm = self.normalize_frame(frame_bgr)

        # Sample outer interiors of blue Chips box and crimson Integrity box (away from center flash & corner trim)
        blue_hsv = cv2.cvtColor(norm[290:326, 775:905], cv2.COLOR_BGR2HSV)
        red_hsv = cv2.cvtColor(norm[290:326, 1015:1145], cv2.COLOR_BGR2HSV)
        title_gray = float(cv2.cvtColor(norm[250:282, 810:1110], cv2.COLOR_BGR2GRAY).mean())

        bh, bs, bv = blue_hsv[:, :, 0], blue_hsv[:, :, 1], blue_hsv[:, :, 2]
        rh, rs, rv = red_hsv[:, :, 0], red_hsv[:, :, 1], red_hsv[:, :, 2]

        blue_ratio = float(np.mean((bh >= 88) & (bh <= 122) & (bs >= 45) & (bv >= 50)))
        red_ratio = float(np.mean(((rh >= 150) | (rh <= 15)) & (rs >= 70) & (rv >= 55)))
        is_ivory = title_gray >= 105.0

        return bool(blue_ratio >= 0.50 and red_ratio >= 0.50 and is_ivory)

    def normalize_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize any frame to 1920x1080 reference space if needed."""
        h, w = frame_bgr.shape[:2]
        if w == REF_WIDTH and h == REF_HEIGHT:
            return frame_bgr
        interp = cv2.INTER_AREA if w > REF_WIDTH else cv2.INTER_LINEAR
        return cv2.resize(frame_bgr, (REF_WIDTH, REF_HEIGHT), interpolation=interp)

    def _extract_normalized_card(
        self, frame_bgr: np.ndarray, cx: int, cy: int, scale: float
    ) -> Optional[np.ndarray]:
        """Extract a card patch at (cx, cy) with given scale, validate white card body, and normalize to 110x170."""
        h, w = frame_bgr.shape[:2]
        cw = int(round(REF_CARD_W * scale))
        ch = int(round(REF_CARD_H * scale))
        if cx < 0 or cy < 0 or cx + cw > w or cy + ch > h:
            return None

        raw_card = frame_bgr[cy:cy + ch, cx:cx + cw]
        std_w = int(round(REF_CARD_W))
        std_h = REF_CARD_H
        card_norm = (
            raw_card
            if scale == 1.0
            else cv2.resize(raw_card, (std_w, std_h), interpolation=cv2.INTER_AREA)
        )

        gray = cv2.cvtColor(card_norm, cv2.COLOR_BGR2GRAY)

        # 1. White paper ratio across the card body
        white_ratio = float(np.mean(gray > 190))
        if white_ratio < 0.42:
            return None

        # 2. Check clean white interior near top-middle/top-right and lower-left
        # (use x=42..80 at top so slight right-edge overlap from adjacent 1.15x cards never breaks validation!)
        top_mid_mean = float(np.mean(gray[12:38, 42:82]))
        bot_left_mean = float(np.mean(gray[std_h - 42:std_h - 14, 10:36]))
        if top_mid_mean < 185 or bot_left_mean < 185:
            return None

        return card_norm

    def _classify_suit(self, card_bgr: np.ndarray, rank: str) -> Tuple[str, float]:
        """Classify suit using small icon template, center icon template, and chromatic hue."""
        sx1, sy1, sx2, sy2 = SMALL_SUIT_CROP
        cx1, cy1, cx2, cy2 = CENTER_SUIT_CROP

        # Small crop with +/-2px search margin so slight subpixel shifts still match cleanly
        small_search = card_bgr[max(0, sy1 - 2):sy2 + 2, max(0, sx1 - 2):sx2 + 2]
        center_search = card_bgr[max(0, cy1 - 3):cy2 + 3, max(0, cx1 - 3):cx2 + 3]

        # Extract dominant chromatic hue from center (and fallback to small icon)
        hsv_c = cv2.cvtColor(card_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
        sat_mask = (hsv_c[:, :, 1] > 42) & (hsv_c[:, :, 2] > 35) & (hsv_c[:, :, 2] < 245)
        if np.sum(sat_mask) < 25:
            hsv_s = cv2.cvtColor(card_bgr[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV)
            sat_mask_s = (hsv_s[:, :, 1] > 35) & (hsv_s[:, :, 2] > 30) & (hsv_s[:, :, 2] < 245)
            hues = hsv_s[:, :, 0][sat_mask_s] if np.any(sat_mask_s) else np.array([])
        else:
            hues = hsv_c[:, :, 0][sat_mask]

        obs_hue: Optional[float] = None
        if len(hues) > 0:
            angles = hues.astype(np.float64) * (2.0 * np.pi / 180.0)
            obs_hue = float((np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))) * 180.0 / (2.0 * np.pi)) % 180.0)

        best_suit = "Rose"
        best_score = -1.0

        is_face = rank in ("J", "Q", "K")
        w_small = 0.50 if is_face else 0.40
        w_center = 0.15 if is_face else 0.30
        w_hue = 0.35 if is_face else 0.30

        for suit in SUITS:
            # BGR multi-channel correlation on small suit icon
            s_tmpl = self.suit_small_templates[suit]
            s_res = cv2.matchTemplate(small_search, s_tmpl, cv2.TM_CCOEFF_NORMED)
            s_score = float(np.max(s_res))

            # BGR multi-channel correlation on center suit icon
            c_tmpl = self.suit_center_templates[suit]
            c_res = cv2.matchTemplate(center_search, c_tmpl, cv2.TM_CCOEFF_NORMED)
            c_score = float(np.max(c_res))

            # Hue similarity
            if obs_hue is not None and suit in self.suit_hues:
                h_score = circular_hue_similarity(obs_hue, self.suit_hues[suit])
            else:
                h_score = 0.5

            total = w_small * s_score + w_center * c_score + w_hue * h_score
            if total > best_score:
                best_score = total
                best_suit = suit

        return best_suit, best_score

    def detect_cards(self, frame_bgr: np.ndarray) -> List[DetectedCard]:
        """Detect all Scarlet Vine cards currently visible in hand (both unselected 1.0x and selected 1.15x raised)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        norm = self.normalize_frame(frame_bgr)
        bx1, by1, bx2, by2 = SEARCH_BAND_1080P

        # Fast pre-check: locate horizontal span containing bright white card bodies
        # Returns instantly (<2ms) on menus, shops, or non-table screens!
        body_band = cv2.cvtColor(norm[by1:min(REF_HEIGHT, by2 + 120), bx1:bx2], cv2.COLOR_BGR2GRAY)
        col_white = np.mean(body_band > 200, axis=0)
        white_cols = np.where(col_white > 0.25)[0]
        if len(white_cols) < 55:
            return []

        sub_x1 = max(bx1, bx1 + int(white_cols[0]) - 12)
        sub_x2 = min(bx2, bx1 + int(white_cols[-1]) + 12)

        rx1, ry1, _, _ = RANK_CROP

        # Scan TWO specialized bands:
        # 1) Normal unselected cards (scale 1.00, rank top-left around y=812 -> band y=785..865)
        # 2) Selected raised cards  (scale 1.15, rank top-left around y=746 -> band y=710..798)
        scan_passes = [
            (False, 1.0, self.rank_templates, 785, 865, self.rank_threshold),
            (True, self.selected_scale, self.rank_templates_selected, 710, 798, min(self.rank_threshold, 0.76)),
        ]

        # Candidate tuple: (score, rank, abs_rx, abs_ry, scale, is_selected)
        candidates: List[Tuple[float, str, int, int, float, bool]] = []
        kernel = np.ones((7, 7), np.uint8)

        for is_sel, scale, tmpl_map, band_y1, band_y2, thresh in scan_passes:
            band_gray = cv2.cvtColor(norm[band_y1:band_y2, sub_x1:sub_x2], cv2.COLOR_BGR2GRAY)
            for rank, tmpl in tmpl_map.items():
                if band_gray.shape[1] < tmpl.shape[1] or band_gray.shape[0] < tmpl.shape[0]:
                    continue
                res = cv2.matchTemplate(band_gray, tmpl, cv2.TM_CCOEFF_NORMED)
                dilated = cv2.dilate(res, kernel)
                loc_mask = (res == dilated) & (res >= thresh)
                ys, xs = np.where(loc_mask)
                for y, x in zip(ys, xs):
                    score = float(res[y, x])
                    abs_rx = sub_x1 + int(x)
                    abs_ry = band_y1 + int(y)
                    candidates.append((score, rank, abs_rx, abs_ry, scale, is_sel))

        # Sort highest correlation first and apply global NMS across both scales
        candidates.sort(key=lambda item: item[0], reverse=True)

        accepted: List[DetectedCard] = []
        for score, rank, abs_rx, abs_ry, scale, is_sel in candidates:
            cx = int(round(abs_rx - rx1 * scale))
            cy = int(round(abs_ry - ry1 * scale))
            cw = int(round(REF_CARD_W * scale))
            ch = int(round(REF_CARD_H * scale))

            # Skip if horizontally too close to an already-accepted card (cards sit ~110.5px apart)
            if any(abs(cx - det.x) < 62 for det in accepted):
                continue

            # Validate white vertical card body and normalize to 110x170 for suit classification
            card_norm = self._extract_normalized_card(norm, cx, cy, scale)
            if card_norm is None:
                continue

            suit, suit_score = self._classify_suit(card_norm, rank)
            if suit_score < 0.45:
                continue

            accepted.append(
                DetectedCard(
                    card=Card(rank=rank, suit=suit),
                    rank_score=score,
                    suit_score=suit_score,
                    x=cx,
                    y=cy,
                    w=cw,
                    h=ch,
                    is_selected=is_sel,
                )
            )

        # Sort left to right as shown in hand
        accepted.sort(key=lambda d: d.x)
        return accepted

    def capture_screen(self, prefer_game_window: bool = True, sct_instance=None) -> Optional[np.ndarray]:
        """Capture current game window (or primary monitor) as a BGR numpy array.

        Pass a persistent `sct_instance` from a background loop to avoid per-frame GDI overhead.
        """
        if mss is None:
            raise RuntimeError("`mss` is required for screen capture.")

        def _grab(sct) -> np.ndarray:
            rect = find_game_window_rect() if prefer_game_window else None
            if rect is not None:
                left, top, width, height = rect
                monitor = {"left": left, "top": top, "width": width, "height": height}
            else:
                monitor = sct.monitors[1]

            raw = sct.grab(monitor)
            frame = np.array(raw, dtype=np.uint8)
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        if sct_instance is not None:
            return _grab(sct_instance)

        with mss.mss() as sct:
            return _grab(sct)

    @staticmethod
    def extract_hand_fingerprint(frame_bgr: np.ndarray) -> np.ndarray:
        """Fast downscaled grayscale thumbnail of the hand region for <1ms frame-diff checks."""
        h, w = frame_bgr.shape[:2]
        y1, y2 = int(h * 0.66), int(h * 0.92)
        x1, x2 = int(w * 0.22), int(w * 0.80)
        crop = frame_bgr[y1:y2, x1:x2]
        small = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
