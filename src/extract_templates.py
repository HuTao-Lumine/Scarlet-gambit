"""Extract clean Rank (13) and Suit (4) templates from reference 1920x1080 screenshots."""

import os
import json
import cv2
import numpy as np
from typing import Dict, Tuple

from .config import (
    REF_HAND_X0,
    REF_HAND_Y0,
    REF_CARD_W,
    REF_CARD_H,
    RANK_CROP,
    SMALL_SUIT_CROP,
    CENTER_SUIT_CROP,
)

# Ground-truth card lists (left -> right, indices 0..7) for each reference 1920x1080 screenshot
REFERENCE_HANDS: Dict[str, list] = {
    "General.png": [
        ("A", "Feather"), ("Q", "Snowflake"), ("7", "Snowflake"), ("5", "Rose"),
        ("4", "Moon"), ("3", "Snowflake"), ("3", "Feather"), ("2", "Snowflake"),
    ],
    "Screenshot 2026-12-24 180859.png": [
        ("A", "Rose"), ("K", "Rose"), ("10", "Rose"), ("10", "Snowflake"),
        ("8", "Feather"), ("6", "Snowflake"), ("2", "Rose"), ("2", "Feather"),
    ],
    "Screenshot 2026-12-24 180942.png": [
        ("9", "Snowflake"), ("7", "Feather"), ("6", "Moon"), ("5", "Feather"),
        ("4", "Feather"), ("3", "Moon"), ("3", "Rose"), ("2", "Snowflake"),
    ],
    "Screenshot 2026-12-24 181034.png": [
        ("Q", "Snowflake"), ("J", "Moon"), ("10", "Rose"), ("6", "Feather"),
        ("3", "Rose"), ("3", "Snowflake"), ("3", "Feather"), ("2", "Feather"),
    ],
    "Screenshot 2026-12-24 181122.png": [
        ("Q", "Snowflake"), ("J", "Moon"), ("J", "Feather"), ("10", "Rose"),
        ("8", "Feather"), ("6", "Moon"), ("6", "Feather"), ("2", "Feather"),
    ],
    "Screenshot 2026-12-24 181148.png": [
        ("A", "Snowflake"), ("Q", "Snowflake"), ("10", "Rose"), ("8", "Feather"),
        ("7", "Moon"), ("7", "Rose"), ("3", "Moon"), ("2", "Feather"),
    ],
    "Screenshot 2026-12-24 192804.png": [
        ("A", "Feather"), ("J", "Moon"), ("9", "Snowflake"), ("7", "Moon"),
        ("6", "Moon"), ("6", "Feather"), ("5", "Moon"), ("5", "Rose"),
    ],
}


def crop_card(img: np.ndarray, idx: int) -> np.ndarray:
    """Crop card at slot index 0..7 from a 1920x1080 screenshot."""
    x0 = int(round(REF_HAND_X0 + idx * REF_CARD_W))
    y0 = REF_HAND_Y0
    w = int(round(REF_CARD_W))
    h = REF_CARD_H
    return img[y0:y0 + h, x0:x0 + w]


def extract_templates(source_dir: str, out_dir: str) -> Dict:
    """Build averaged grayscale rank templates and BGR suit templates + HSV signatures."""
    ranks_dir = os.path.join(out_dir, "ranks")
    suits_dir = os.path.join(out_dir, "suits")
    os.makedirs(ranks_dir, exist_ok=True)
    os.makedirs(suits_dir, exist_ok=True)

    rank_samples: Dict[str, list] = {}
    suit_small_samples: Dict[str, list] = {}
    suit_center_samples: Dict[str, list] = {}
    suit_hsv_pixels: Dict[str, list] = {}

    rx1, ry1, rx2, ry2 = RANK_CROP
    sx1, sy1, sx2, sy2 = SMALL_SUIT_CROP
    cx1, cy1, cx2, cy2 = CENTER_SUIT_CROP

    for fname, cards in REFERENCE_HANDS.items():
        path = os.path.join(source_dir, fname)
        if not os.path.exists(path):
            continue
        img = cv2.imread(path)
        if img is None or img.shape[1] != 1920 or img.shape[0] != 1080:
            continue

        for idx, (rank, suit) in enumerate(cards):
            card_img = crop_card(img, idx)

            # Rank patch (grayscale)
            r_patch = cv2.cvtColor(card_img[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
            rank_samples.setdefault(rank, []).append(r_patch.astype(np.float32))

            # Small suit patch (BGR) - identical on ALL cards including J/Q/K!
            s_patch = card_img[sy1:sy2, sx1:sx2]
            suit_small_samples.setdefault(suit, []).append(s_patch.astype(np.float32))

            # Center suit patch (only from non-face cards to avoid silhouette background)
            if rank not in ("J", "Q", "K"):
                c_patch = card_img[cy1:cy2, cx1:cx2]
                suit_center_samples.setdefault(suit, []).append(c_patch.astype(np.float32))

                # Collect chromatic pixels (high saturation, not pure white/gray) for robust color profile
                hsv = cv2.cvtColor(c_patch, cv2.COLOR_BGR2HSV)
                sat_mask = (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 245)
                if np.any(sat_mask):
                    suit_hsv_pixels.setdefault(suit, []).append(c_patch[sat_mask])

    # Save averaged rank templates
    saved_ranks = []
    for rank, patches in sorted(rank_samples.items()):
        mean_patch = np.mean(patches, axis=0).astype(np.uint8)
        cv2.imwrite(os.path.join(ranks_dir, f"{rank}.png"), mean_patch)
        saved_ranks.append(rank)

    # Save averaged small & center suit templates + mean BGR/HSV signatures
    suit_profiles = {}
    for suit in sorted(suit_small_samples.keys()):
        mean_small = np.mean(suit_small_samples[suit], axis=0).astype(np.uint8)
        cv2.imwrite(os.path.join(suits_dir, f"{suit}_small.png"), mean_small)

        mean_center = np.mean(suit_center_samples[suit], axis=0).astype(np.uint8)
        cv2.imwrite(os.path.join(suits_dir, f"{suit}_center.png"), mean_center)

        all_bgr = np.vstack(suit_hsv_pixels[suit])
        mean_bgr = np.median(all_bgr, axis=0).tolist()
        hsv_all = cv2.cvtColor(all_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        # Circular mean for Hue (0..180 in OpenCV)
        angles = hsv_all[:, 0].astype(np.float64) * (2.0 * np.pi / 180.0)
        mean_hue = (np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))) * 180.0 / (2.0 * np.pi)) % 180.0
        suit_profiles[suit] = {
            "median_bgr": [round(v, 1) for v in mean_bgr],
            "mean_hue": round(float(mean_hue), 1),
            "median_sat": round(float(np.median(hsv_all[:, 1])), 1),
            "median_val": round(float(np.median(hsv_all[:, 2])), 1),
            "sample_count": len(suit_small_samples[suit]),
        }

    meta = {
        "ranks": saved_ranks,
        "suits": list(suit_profiles.keys()),
        "suit_profiles": suit_profiles,
        "rank_crop": list(RANK_CROP),
        "small_suit_crop": list(SMALL_SUIT_CROP),
        "center_suit_crop": list(CENTER_SUIT_CROP),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


if __name__ == "__main__":
    import sys

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, "reference_screenshots")
    if not os.path.isdir(src_dir):
        print(f"Usage: python -m src.extract_templates <path_to_1080p_reference_screenshots>")
        print(f"Directory not found: {src_dir}")
        sys.exit(1)
    out_dir = os.path.join(base, "templates")
    meta = extract_templates(src_dir, out_dir)
    print(f"Extracted {len(meta['ranks'])} ranks: {meta['ranks']}")
    print(f"Extracted {len(meta['suits'])} suits:")
    for s, prof in meta["suit_profiles"].items():
        print(f"  {s:10s}: Hue={prof['mean_hue']:5.1f}, BGR={prof['median_bgr']} (n={prof['sample_count']})")
