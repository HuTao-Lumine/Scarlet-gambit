"""EasyOCR-powered HUD Reader for Silver Palace - Scarlet Gambit.

Reads `You` score, `Opponent` target score, `Play (P)` remaining, and `Discard (D)` remaining
directly from 1920x1080 (or any scaled 16:9) game frames.

Features:
- Lazy async initialization so the Overlay UI opens instantly.
- Per-region pixel-diff caching so OCR ONLY runs when numbers actually change (0% idle CPU).
- Handles both dark (unselected) and bright ivory (selected) Play/Discard button states.
"""

import difflib
import re
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .config import HAND_PRIORITY, REF_HEIGHT, REF_WIDTH


@dataclass
class HudState:
    you_score: Optional[int] = None
    opponent_score: Optional[int] = None
    plays_left: Optional[int] = None
    discards_left: Optional[int] = None

    @property
    def needed_score(self) -> Optional[int]:
        if self.opponent_score is None:
            return None
        you = self.you_score if self.you_score is not None else 0
        return max(0, self.opponent_score - you)


# Reference 1920x1080 crop boxes: (x1, y1, x2, y2)
HUD_CROPS_1080P: Dict[str, Tuple[int, int, int, int]] = {
    # Top-right score bar under portraits: "You: 147" and "Opponent: 300"
    "you": (1530, 144, 1680, 174),
    "opponent": (1725, 144, 1905, 174),
    # Buttons directly above hand: "Discard (4)" and "Play (4)"
    "discard": (595, 668, 795, 720),
    "play": (1125, 668, 1325, 720),
}

# Between-round Hand Level-Up popup crops at 1920x1080 (from Table Service drink/buff animation)
LEVELUP_CROPS_1080P: Dict[str, Tuple[int, int, int, int]] = {
    "title": (740, 244, 1180, 286),      # wide enough for "Straight Flush Level 12" / "Three of a Kind Level 12"
    "chips": (785, 288, 920, 328),       # solid blue interior (excludes corner checkerboard trim!)
    "integrity": (1000, 288, 1135, 328), # solid crimson interior (excludes corner checkerboard trim!)
}

# Space-stripped compact alias map (ordered longest/most-specific first!)
# Handles merged words like "Fourofa Kind", "Four ofa Kind", "Threeofa Kind", "StraightFlush", etc.
HAND_COMPACT_ALIASES = [
    ("straightflush", "Straight Flush"),
    ("fourofakind", "Four of a Kind"),
    ("fourofkind", "Four of a Kind"),
    ("threeofakind", "Three of a Kind"),
    ("threeofkind", "Three of a Kind"),
    ("fullhouse", "Full House"),
    ("twopairs", "Two Pair"),
    ("twopair", "Two Pair"),
    ("onepair", "One Pair"),
    ("highcard", "High Card"),
    ("straight", "Straight"),
    ("flush", "Flush"),
    ("pair", "One Pair"),
]


def parse_hand_levelup_title(texts: list) -> Tuple[Optional[str], Optional[int]]:
    """Parse hand type name and optional level number from Level-Up title OCR.

    Space-insensitive and typo-tolerant (handles 'Four ofa Kind', 'Fourofa Kind', 'Threeofa Kind', etc.).
    """
    if not texts:
        return None, None
    joined = " ".join(str(t) for t in texts).strip()
    low = re.sub(r"\s+", " ", joined.lower())

    lvl: Optional[int] = None
    m = re.search(r"level\s*(\d+)", low)
    if m:
        try:
            lvl = int(m.group(1))
        except ValueError:
            lvl = None

    # Strip "level N" suffix and all spaces/punctuation for robust matching
    before_lvl = re.split(r"level", low)[0]
    compact = re.sub(r"[^a-z]", "", before_lvl)
    compact_all = re.sub(r"[^a-z]", "", low)

    # 1. Exact full-name match or multi-word substring match (longest first)
    canonical_map = {re.sub(r"[^a-z]", "", h.lower()): h for h in HAND_PRIORITY}
    if compact in canonical_map:
        return canonical_map[compact], lvl

    for alias, canonical in HAND_COMPACT_ALIASES:
        if alias in ("straight", "flush", "pair"):
            continue
        if alias in compact or alias in compact_all:
            return canonical, lvl

    # 2. Keyword pair fallback (handles partial flash occlusion like "Four ... Kind" or "Straigh Flush")
    if "four" in compact and "kind" in compact:
        return "Four of a Kind", lvl
    if "three" in compact and "kind" in compact:
        return "Three of a Kind", lvl
    if ("straig" in compact or "traight" in compact) and "flush" in compact:
        return "Straight Flush", lvl

    # 3. Fuzzy match on compact text before "level" (runs BEFORE short single-word substrings!)
    if len(compact) >= 4:
        matches = difflib.get_close_matches(compact, list(canonical_map.keys()), n=1, cutoff=0.72)
        if matches:
            return canonical_map[matches[0]], lvl

    # 4. Final single-word substring fallback
    for alias, canonical in (("straight", "Straight"), ("flush", "Flush"), ("pair", "One Pair")):
        if alias in compact or alias in compact_all:
            return canonical, lvl

    return None, lvl


def _preprocess_for_ocr(crop_bgr: np.ndarray, scale: int = 3) -> np.ndarray:
    """Enhance contrast and upscale small HUD text for high-accuracy EasyOCR reading.

    Automatically handles dark-on-light (selected Play/Discard button) and light-on-dark
    (normal buttons & score bars) by normalizing to crisp dark text on white background.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, (gray.shape[1] * scale, gray.shape[0] * scale), interpolation=cv2.INTER_CUBIC)

    # Check if background is bright (selected Play button is bright ivory, median > 140)
    if float(np.median(up)) > 140.0:
        # Already dark text on light background -> stretch contrast
        p_lo, p_hi = np.percentile(up, [5, 95])
        if p_hi > p_lo + 10:
            norm = np.clip((up.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).astype(np.uint8)
        else:
            norm = up
        return norm

    # Light text on dark background -> stretch contrast then invert to dark-on-white
    p_lo, p_hi = np.percentile(up, [15, 99.5])
    if p_hi > p_lo + 10:
        norm = np.clip((up.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).astype(np.uint8)
    else:
        norm = up
    return 255 - norm


def _parse_int_from_ocr(
    results: list,
    min_val: int = 0,
    max_val: int = 99999999,
    after_colon: bool = False,
    button_keywords: Optional[Tuple[str, ...]] = None,
) -> Optional[int]:
    """Extract a validated integer from EasyOCR text output.

    - For `Play (X)` / `Discard (X)` buttons (`button_keywords` set):
      Requires BOTH the button label AND a strict single-digit parenthesized `(X)` match.
      This rejects `(` misread as `1` (e.g. `Play 14)`) and flying cards (`10`, `8`, `7`).
    - For `You: X` / `Opponent: Y` score bars (`after_colon=True`):
      Requires a colon `:` so non-gameplay / shop screens cannot corrupt scores.
    """
    if not results:
        return None
    joined = " ".join(str(r) for r in results).strip()
    if not joined:
        return None

    if button_keywords is not None:
        low = joined.lower()
        if not any(kw in low for kw in button_keywords):
            return None
        # Fix O/o -> 0 inside parentheses only, then require strict single-digit `(X)`
        m = re.search(r"\(\s*([0-9Oo])\s*\)", joined)
        if not m:
            return None
        digit_ch = m.group(1).replace("O", "0").replace("o", "0")
        val = int(digit_ch)
        return val if min_val <= val <= max_val else None

    if after_colon:
        if ":" not in joined:
            return None
        tail = joined.split(":")[-1]
        # Fix common serif OCR confusion between O/o and 0 after the label colon
        tail = tail.replace("O", "0").replace("o", "0")
        joined = tail

    # Remove thousands commas inside numbers like "1,200"
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", joined)
    nums = re.findall(r"\d+", cleaned)
    if not nums:
        return None
    try:
        val = int(nums[-1])
    except ValueError:
        return None
    if min_val <= val <= max_val:
        return val
    return None


class HudReader:
    """Reads Scarlet Gambit scores and Play/Discard counters using EasyOCR with diff caching."""

    def __init__(self, lazy_load: bool = True):
        self._reader = None
        self._loading = False
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()

        # Cached values & grayscale fingerprints per region so OCR only runs on actual changes
        self._last_fps: Dict[str, np.ndarray] = {}
        # Pending upward-jump confirmation for Play/Discard (prevents 1-frame spike glitches)
        self._pending_up: Dict[str, Tuple[int, int]] = {}
        self.state = HudState()

        if lazy_load:
            threading.Thread(target=self._init_reader, daemon=True).start()
        else:
            self._init_reader()

    @property
    def is_ready(self) -> bool:
        return self._reader is not None

    @property
    def status_text(self) -> str:
        if self._reader is not None:
            return "OCR sẵn sàng"
        if self._load_error:
            return f"Lỗi OCR: {self._load_error}"
        return "Đang nạp OCR..."

    def _init_reader(self) -> None:
        with self._lock:
            if self._reader is not None or self._loading:
                return
            self._loading = True
        try:
            import easyocr  # Lazy import so Overlay window opens in <0.5s!
            reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            with self._lock:
                self._reader = reader
                self._loading = False
        except Exception as exc:
            with self._lock:
                self._load_error = str(exc)
                self._loading = False

    def reset_cache(self) -> None:
        """Clear cached fingerprints and round-specific values on New Round."""
        self._last_fps.clear()
        self._pending_up.clear()
        self.state = HudState()

    def _normalize_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if w == REF_WIDTH and h == REF_HEIGHT:
            return frame_bgr
        interp = cv2.INTER_AREA if w > REF_WIDTH else cv2.INTER_LINEAR
        return cv2.resize(frame_bgr, (REF_WIDTH, REF_HEIGHT), interpolation=interp)

    def _read_crop_int(
        self,
        crop_bgr: np.ndarray,
        allowlist: str,
        min_val: int,
        max_val: int,
        after_colon: bool = False,
        button_keywords: Optional[Tuple[str, ...]] = None,
    ) -> Optional[int]:
        if self._reader is None:
            return None
        proc = _preprocess_for_ocr(crop_bgr, scale=3)
        res = self._reader.readtext(
            proc,
            detail=0,
            paragraph=False,
            allowlist=allowlist,
        )
        return _parse_int_from_ocr(
            res,
            min_val=min_val,
            max_val=max_val,
            after_colon=after_colon,
            button_keywords=button_keywords,
        )

    def read_hud(self, frame_bgr: np.ndarray, force: bool = False) -> Tuple[HudState, bool]:
        """Read HUD counters from a gameplay frame. Returns (state, changed)."""
        if self._reader is None or frame_bgr is None or frame_bgr.size == 0:
            return self.state, False

        norm = self._normalize_frame(frame_bgr)
        changed = False

        # Config per HUD field:
        # (key, attr_name, allowlist, min_val, max_val, diff_thresh, after_colon, button_keywords)
        specs = [
            ("you", "you_score", "You:0123456789, ", 0, 99999999, 2.5, True, None),
            ("opponent", "opponent_score", "Opponent:0123456789, ", 1, 99999999, 2.5, True, None),
            ("discard", "discards_left", "Discard()0123456789 ", 0, 9, 4.0, False, ("disc", "ard", "sca")),
            ("play", "plays_left", "Play()0123456789 ", 0, 9, 4.0, False, ("play", "lay", "pla")),
        ]

        for key, attr, allowlist, min_v, max_v, diff_th, after_col, btn_kws in specs:
            x1, y1, x2, y2 = HUD_CROPS_1080P[key]
            crop = norm[y1:y2, x1:x2]
            fp = cv2.cvtColor(cv2.resize(crop, (64, 16), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

            prev_fp = self._last_fps.get(key)
            cur_val = getattr(self.state, attr)
            if not force and prev_fp is not None:
                diff = float(np.mean(cv2.absdiff(fp, prev_fp)))
                if diff < diff_th and cur_val is not None:
                    continue

            val = self._read_crop_int(
                crop,
                allowlist=allowlist,
                min_val=min_v,
                max_val=max_v,
                after_colon=after_col,
                button_keywords=btn_kws,
            )
            self._last_fps[key] = fp

            if val is None or val == cur_val:
                self._pending_up.pop(key, None)
                continue

            # For Play / Discard buttons: decreasing or first read applies immediately;
            # any unexpected upward jump mid-round requires 2 consecutive identical reads!
            if btn_kws is not None and cur_val is not None and val > cur_val and not force:
                pend_val, pend_cnt = self._pending_up.get(key, (-1, 0))
                if pend_val == val:
                    pend_cnt += 1
                else:
                    pend_val, pend_cnt = val, 1
                self._pending_up[key] = (pend_val, pend_cnt)
                if pend_cnt < 2:
                    # Force re-check next tick by clearing fingerprint cache
                    self._last_fps.pop(key, None)
                    continue
                self._pending_up.pop(key, None)

            setattr(self.state, attr, val)
            changed = True

        return self.state, changed

    def read_levelup_bar(
        self,
        frame_bgr: np.ndarray,
        fallback_title_frame: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[str, int, int, Optional[int]]]:
        """Read (hand_type, chips, integrity, level) from the between-round Hand Level-Up popup bar.

        If the title on `frame_bgr` is partially obscured by the golden upgrade flash,
        falls back to reading the hand name from `fallback_title_frame` (the crisp pre-flash frame).
        """
        if self._reader is None or frame_bgr is None or frame_bgr.size == 0:
            return None

        norm = self._normalize_frame(frame_bgr)
        tx1, ty1, tx2, ty2 = LEVELUP_CROPS_1080P["title"]
        cx1, cy1, cx2, cy2 = LEVELUP_CROPS_1080P["chips"]
        ix1, iy1, ix2, iy2 = LEVELUP_CROPS_1080P["integrity"]

        t_proc = _preprocess_for_ocr(norm[ty1:ty2, tx1:tx2], scale=2)
        t_res = self._reader.readtext(t_proc, detail=0, paragraph=False)
        hand_type, level = parse_hand_levelup_title(t_res)

        if hand_type is None and fallback_title_frame is not None:
            fb_norm = self._normalize_frame(fallback_title_frame)
            fb_proc = _preprocess_for_ocr(fb_norm[ty1:ty2, tx1:tx2], scale=2)
            fb_res = self._reader.readtext(fb_proc, detail=0, paragraph=False)
            hand_type, _ = parse_hand_levelup_title(fb_res)

        if hand_type is None:
            return None

        c_proc = _preprocess_for_ocr(norm[cy1:cy2, cx1:cx2], scale=3)
        c_res = self._reader.readtext(
            c_proc,
            detail=0,
            paragraph=False,
            allowlist="0123456789",
            min_size=5,
            text_threshold=0.4,
            low_text=0.25,
        )
        chips = _parse_int_from_ocr(c_res, min_val=10, max_val=99999)

        i_proc = _preprocess_for_ocr(norm[iy1:iy2, ix1:ix2], scale=3)
        i_res = self._reader.readtext(
            i_proc,
            detail=0,
            paragraph=False,
            allowlist="0123456789",
            min_size=5,
            text_threshold=0.4,
            low_text=0.25,
        )
        integ = _parse_int_from_ocr(i_res, min_val=1, max_val=999)

        if chips is None or integ is None:
            return None

        return (hand_type, chips, integ, level)
