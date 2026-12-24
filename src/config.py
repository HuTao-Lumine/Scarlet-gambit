"""Configuration and game rules for Silver Palace - Scarlet Gambit."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Suits in display order
SUITS: List[str] = ["Rose", "Feather", "Snowflake", "Moon"]

SUIT_INFO: Dict[str, Dict[str, str]] = {
    "Rose": {
        "vi": "Hoa hồng",
        "symbol": "🌹",
        "short": "R",
        "color": "#C94A5A",
        "bg": "#3A161D",
        "border": "#E05A6D",
    },
    "Feather": {
        "vi": "Lông vũ",
        "symbol": "🪶",
        "short": "F",
        "color": "#5AB5A5",
        "bg": "#15302C",
        "border": "#6FD1C0",
    },
    "Snowflake": {
        "vi": "Bông tuyết",
        "symbol": "❄",
        "short": "S",
        "color": "#6B92D6",
        "bg": "#17253D",
        "border": "#84AAF0",
    },
    "Moon": {
        "vi": "Mặt trăng",
        "symbol": "☽",
        "short": "M",
        "color": "#E3BE59",
        "bg": "#362C12",
        "border": "#F5D473",
    },
}

# Ranks in display order (high to low, matching in-game Rank sort!)
RANKS: List[str] = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]

# Numeric order for straight detection & sorting
RANK_ORDER: Dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}

# Base chip values per card in Scarlet Gambit
CARD_CHIPS: Dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}

# Official Level 1 Hand Scoring Table: (base_chips, base_integrity)
DEFAULT_HAND_SCORES: Dict[str, Tuple[int, int]] = {
    "Straight Flush": (100, 10),
    "Four of a Kind": (80, 8),
    "Full House": (60, 6),
    "Flush": (50, 6),
    "Straight": (40, 4),
    "Three of a Kind": (40, 3),
    "Two Pair": (40, 2),
    "One Pair": (30, 2),
    "High Card": (10, 1),
}

HAND_DISPLAY_VI: Dict[str, str] = {
    "Straight Flush": "Thùng Phá Sảnh",
    "Four of a Kind": "Tứ Quý",
    "Full House": "Cù Lũ",
    "Flush": "Thùng",
    "Straight": "Sảnh",
    "Three of a Kind": "Sám Cô",
    "Two Pair": "Thú - 2 Đôi",
    "One Pair": "Một Đôi",
    "High Card": "Mậu Thầu",
}

HAND_PRIORITY: List[str] = [
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "One Pair",
    "High Card",
]

# Reference geometry from 1920x1080 gameplay screenshots
REF_WIDTH = 1920
REF_HEIGHT = 1080

# Card size at 1920x1080: width ~110.5px, height ~170px
REF_CARD_W = 110.5
REF_CARD_H = 170
REF_HAND_X0 = 526
REF_HAND_Y0 = 805

# Relative crop boxes inside a 110x170 card (at 1920x1080)
# Top-left rank glyph region (covers both narrow 'J'/'10' and wide 'Q'/'A'/'K')
RANK_CROP = (5, 7, 37, 39)      # (x1, y1, x2, y2) -> 32x32
# Small suit icon directly under rank
SMALL_SUIT_CROP = (11, 40, 29, 55)  # 18x15
# Center suit icon region
CENTER_SUIT_CROP = (24, 48, 88, 128)  # 64x80

# Search band for card top-left rank glyphs at 1920x1080
# Wide enough to catch up to 12 cards AND selected/raised cards (up to ~100px raised!)
SEARCH_BAND_1080P = (220, 690, 1700, 885)  # (x1, y1, x2, y2)

# Default hotkeys
HOTKEY_NEW_ROUND = "f9"
HOTKEY_TOGGLE_SCAN = "f10"
HOTKEY_MANUAL_SCAN = "f8"
HOTKEY_TOGGLE_OVERLAY = "f11"


@dataclass(frozen=True, order=False)
class Card:
    rank: str
    suit: str

    @property
    def id(self) -> str:
        return f"{self.rank}_{self.suit}"

    @property
    def short(self) -> str:
        return f"{self.rank}{SUIT_INFO[self.suit]['symbol']}"

    @property
    def chips(self) -> int:
        return CARD_CHIPS[self.rank]

    @property
    def order(self) -> int:
        return RANK_ORDER[self.rank]

    def __str__(self) -> str:
        return self.short


def standard_deck() -> List[Card]:
    """Return a standard 52-card Scarlet Vine deck."""
    return [Card(rank=r, suit=s) for s in SUITS for r in RANKS]
