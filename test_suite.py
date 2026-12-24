"""Self-contained verification suite for Silver Palace - Scarlet Gambit Deck Tracker."""

import os
import time
import numpy as np

from src.advisor import compute_strategic_advice
from src.config import Card, RANKS, SUITS
from src.deck_tracker import DeckTracker
from src.detector import CardDetector
from src.evaluator import analyze_hand, evaluate_subset
from src.hud_reader import HudState, _parse_int_from_ocr, parse_hand_levelup_title
from src.overlay import ScarletGambitOverlay


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")


def test_detector_templates_and_blank_frame() -> None:
    print("[1/6] Testing CardDetector template loading & dark-frame false-positive check...")
    det = CardDetector(TEMPLATES_DIR)
    assert len(det.rank_templates) == 13, f"Expected 13 rank templates, got {len(det.rank_templates)}"
    assert len(det.suit_small_templates) == 4, f"Expected 4 small suit templates, got {len(det.suit_small_templates)}"
    assert len(det.suit_center_templates) == 4, f"Expected 4 center suit templates, got {len(det.suit_center_templates)}"
    assert "round_start" in det.banner_templates and "success" in det.banner_templates

    # Non-gameplay / dark frame false-positive check
    blank = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    t0 = time.perf_counter()
    fp_cards = det.detect_cards(blank)
    blank_ms = (time.perf_counter() - t0) * 1000.0
    assert len(fp_cards) == 0, f"False positive on dark screen: {fp_cards}"
    assert det.detect_round_banner(blank) is None
    assert det.has_levelup_bar(blank) is False
    print(f"  PASS: All 13 ranks, 4 suits, 3 banners loaded cleanly; dark-frame skip={blank_ms:.1f}ms!")


def test_hand_evaluator_and_scores() -> None:
    print("[2/6] Testing HandEvaluator against official Scarlet Gambit scoring table...")
    # Three of a Kind: 3 Rose, 3 Snowflake, 3 Feather -> (40 + 9) * 3 = 147
    trips = evaluate_subset((Card("3", "Rose"), Card("3", "Snowflake"), Card("3", "Feather")))
    assert trips.hand_type == "Three of a Kind" and trips.total_score == 147, f"Got {trips}"

    # Two Pair: J Moon, J Feather, 6 Moon, 6 Feather -> (40 + 10+10+6+6) * 2 = 144
    twopair = evaluate_subset((Card("J", "Moon"), Card("J", "Feather"), Card("6", "Moon"), Card("6", "Feather")))
    assert twopair.hand_type == "Two Pair" and twopair.total_score == 144, f"Got {twopair}"

    # Straight Flush: A, K, Q, J, 10 Rose -> (100 + 11+10+10+10+10) * 10 = 1510
    sf = evaluate_subset((Card("A", "Rose"), Card("K", "Rose"), Card("Q", "Rose"), Card("J", "Rose"), Card("10", "Rose")))
    assert sf.hand_type == "Straight Flush" and sf.total_score == 1510, f"Got {sf}"

    # Wheel Straight: A, 2, 3, 4, 5 mixed suits -> (40 + 11+2+3+4+5) * 4 = 260
    wheel = evaluate_subset((Card("A", "Rose"), Card("2", "Moon"), Card("3", "Feather"), Card("4", "Snowflake"), Card("5", "Rose")))
    assert wheel.hand_type == "Straight" and wheel.total_score == 260, f"Got {wheel}"

    # Four of a Kind: 4 Aces + kicker -> (80 + 44) * 8 = 992
    quads = evaluate_subset((Card("A", "Rose"), Card("A", "Feather"), Card("A", "Snowflake"), Card("A", "Moon"), Card("2", "Rose")))
    assert quads.hand_type == "Four of a Kind" and quads.total_score == 992, f"Got {quads}"

    # Full House: K,K,K, A,A -> (60 + 30 + 22) * 6 = 672
    fh = evaluate_subset((Card("K", "Rose"), Card("K", "Moon"), Card("K", "Feather"), Card("A", "Rose"), Card("A", "Moon")))
    assert fh.hand_type == "Full House" and fh.total_score == 672, f"Got {fh}"

    # Draw outs test (4 Snowflakes in hand -> 9 Snowflake outs remaining in 44-card deck)
    sample_hand = [
        Card("A", "Feather"), Card("Q", "Snowflake"), Card("7", "Snowflake"), Card("5", "Rose"),
        Card("4", "Moon"), Card("3", "Snowflake"), Card("3", "Feather"), Card("2", "Snowflake"),
    ]
    tracker = DeckTracker()
    tracker.update_from_detection(sample_hand, bypass_stability=True)
    analysis = analyze_hand(sample_hand, tracker.hand_scores, tracker.remaining_deck)
    assert analysis.best_play is not None and analysis.best_play.hand_type == "Straight"
    assert any("Snowflake" in h.title and h.outs == 9 for h in analysis.draw_hints), f"Got {analysis.draw_hints}"
    print("  PASS: All hand scoring formulas and draw outs verified!")


def test_deck_tracker_and_banner_state_machine() -> None:
    print("[3/6] Testing DeckTracker counting, permanent edits & auto-round banner state machine...")
    tracker = DeckTracker()

    # Stability filter requires 2 identical frames
    hand1 = [
        Card("Q", "Snowflake"), Card("J", "Moon"), Card("10", "Rose"), Card("6", "Feather"),
        Card("3", "Rose"), Card("3", "Snowflake"), Card("3", "Feather"), Card("2", "Feather"),
    ]
    assert tracker.update_from_detection(hand1) is False
    assert tracker.update_from_detection(hand1) is True
    assert tracker.total_remaining_cards == 44

    # Play 3 cards, draw 3 new cards -> 41 remaining
    hand2 = [
        Card("Q", "Snowflake"), Card("J", "Moon"), Card("J", "Feather"), Card("10", "Rose"),
        Card("8", "Feather"), Card("6", "Moon"), Card("6", "Feather"), Card("2", "Feather"),
    ]
    tracker.update_from_detection(hand2)
    tracker.update_from_detection(hand2)
    assert tracker.total_remaining_cards == 41

    # Banner auto-reset: Success banner held across multiple ticks resets ONCE to Round 2 (52/52)
    assert tracker.handle_banner("round_end") is True
    assert tracker.handle_banner("round_end") is False
    assert tracker.round_number == 2 and tracker.total_remaining_cards == 52

    # Round Start banner immediately following does not double-bump
    assert tracker.handle_banner("round_start") is False
    assert tracker.round_number == 2

    # Permanent deck edits persist across rounds and reset on new_run
    a_rose = Card("A", "Rose")
    two_moon = Card("2", "Moon")
    tracker.modify_run_deck(a_rose, +1)
    tracker.modify_run_deck(two_moon, -1)
    assert tracker.run_deck[a_rose] == 2 and tracker.run_deck.get(two_moon, 0) == 0
    tracker.new_round()
    assert tracker.remaining_deck[a_rose] == 2 and tracker.remaining_deck.get(two_moon, 0) == 0
    tracker.new_run()
    assert tracker.total_run_cards == 52 and tracker.remaining_deck[a_rose] == 1 and tracker.remaining_deck[two_moon] == 1
    print("  PASS: Deck counting, permanent edits, and banner auto-reset verified!")


def test_strategic_advisor() -> None:
    print("[4/6] Testing 4-Tier Strategic AI Advisor (WIN_NOW / DISCARD / PLAY+JUNK)...")
    sample_hand = [
        Card("A", "Feather"), Card("Q", "Snowflake"), Card("7", "Snowflake"), Card("5", "Rose"),
        Card("4", "Moon"), Card("3", "Snowflake"), Card("3", "Feather"), Card("2", "Snowflake"),
    ]
    tr = DeckTracker()
    tr.update_from_detection(sample_hand, bypass_stability=True)

    # Tier 1: Instant Win (Straight = 260 >= needed 120)
    adv_win = compute_strategic_advice(
        sample_hand, tr.remaining_deck, tr.hand_scores,
        needed_score=120, plays_left=4, discards_left=3, suggest_junk_dump=True,
    )
    assert adv_win.action == "WIN_NOW", f"Expected WIN_NOW, got {adv_win.action}"

    # Tier 3: Hunt Flush (4 Snowflakes, needed=300, Play=4, Discard=3)
    adv_disc = compute_strategic_advice(
        sample_hand, tr.remaining_deck, tr.hand_scores,
        needed_score=300, plays_left=4, discards_left=3, suggest_junk_dump=True,
    )
    assert adv_disc.action == "DISCARD" and adv_disc.best_discard is not None
    assert adv_disc.best_discard.win_prob >= 0.55
    assert all(c.suit == "Snowflake" for c in adv_disc.best_discard.keep_cards)

    # Tier 4: Play Now + Junk Dump toggle (out of discards, best play = One Pair of 7s)
    pair_hand = [
        Card("A", "Snowflake"), Card("Q", "Snowflake"), Card("10", "Rose"), Card("8", "Feather"),
        Card("7", "Moon"), Card("7", "Rose"), Card("3", "Moon"), Card("2", "Feather"),
    ]
    tr2 = DeckTracker()
    tr2.update_from_detection(pair_hand, bypass_stability=True)
    adv_on = compute_strategic_advice(
        pair_hand, tr2.remaining_deck, tr2.hand_scores,
        needed_score=400, plays_left=2, discards_left=0, suggest_junk_dump=True,
    )
    adv_off = compute_strategic_advice(
        pair_hand, tr2.remaining_deck, tr2.hand_scores,
        needed_score=400, plays_left=2, discards_left=0, suggest_junk_dump=False,
    )
    assert adv_on.action == "PLAY_NOW" and len(adv_on.junk_dump_cards) >= 1
    assert len(adv_off.junk_dump_cards) == 0
    print(f"  PASS: WIN_NOW, DISCARD (Win={adv_disc.best_discard.win_prob*100:.0f}%), and PLAY+JUNK toggle OK!")


def test_hud_parsers_and_levelup() -> None:
    print("[5/6] Testing HUD OCR anti-glitch parsers & Hand Level-Up updates...")
    assert _parse_int_from_ocr(["Play 14)"], 0, 9, button_keywords=("play", "lay", "pla")) is None
    assert _parse_int_from_ocr(["Discard 13)"], 0, 9, button_keywords=("disc", "ard", "sca")) is None
    assert _parse_int_from_ocr(["10"], 0, 9, button_keywords=("play", "lay", "pla")) is None
    assert _parse_int_from_ocr(["(4)", "Play"], 0, 9, button_keywords=("play", "lay", "pla")) == 4
    assert _parse_int_from_ocr(["Discard (3)"], 0, 9, button_keywords=("disc", "ard", "sca")) == 3
    assert _parse_int_from_ocr(["You: 1,240"], 0, 999999, after_colon=True) == 1240

    assert parse_hand_levelup_title(["Two Pair Level 2"]) == ("Two Pair", 2)
    assert parse_hand_levelup_title(["Straight Flush Level 4"]) == ("Straight Flush", 4)
    assert parse_hand_levelup_title(["Four ofa Kind Level 2"]) == ("Four of a Kind", 2)
    assert parse_hand_levelup_title(["Fourofa Kind Level 1"]) == ("Four of a Kind", 1)
    assert parse_hand_levelup_title(["Three ofa Kind Level 3"]) == ("Three of a Kind", 3)
    assert parse_hand_levelup_title(["Straigh Flush Level 2"]) == ("Straight Flush", 2)

    tr = DeckTracker()
    assert tr.apply_hand_levelup("Two Pair", 40, 2, level=1) is False
    assert tr.apply_hand_levelup("Two Pair", 60, 4, level=2) is True
    assert tr.hand_scores["Two Pair"] == (60, 4) and tr.hand_levels["Two Pair"] == 2
    assert tr.apply_hand_levelup("Two Pair", 80, 6, level=3) is True
    assert tr.hand_scores["Two Pair"] == (80, 6) and tr.hand_levels["Two Pair"] == 3
    print("  PASS: Strict HUD & Hand Level-Up parsers verified!")


def test_overlay_ui_smoke() -> None:
    print("[6/6] Running Overlay UI smoke test (4 tabs, junk toggle, compact mode, bounds)...")
    app = ScarletGambitOverlay(
        templates_dir=TEMPLATES_DIR,
        test_image_path="__no_scan__",
        enable_ocr=False,
    )
    sample_hand = [
        Card("A", "Feather"), Card("Q", "Snowflake"), Card("7", "Snowflake"), Card("5", "Rose"),
        Card("4", "Moon"), Card("3", "Snowflake"), Card("3", "Feather"), Card("2", "Snowflake"),
    ]
    app.tracker.update_from_detection(sample_hand, bypass_stability=True)
    app.hud_state = HudState(you_score=0, opponent_score=300, plays_left=4, discards_left=3)
    app._advice_cache_key = None
    app._refresh_ui()
    app.root.update_idletasks()
    app.root.update()

    assert len(app.tracker.current_hand) == 8
    assert app.tracker.total_remaining_cards == 44
    for tab in ("discard", "top", "outs", "category"):
        app.set_play_view(tab)
        app.root.update()

    app.toggle_junk_dump()
    assert app.suggest_junk_dump is False
    app.toggle_junk_dump()
    assert app.suggest_junk_dump is True

    win_h = app.root.winfo_height()
    footer_bottom = app.footer_event_lbl.winfo_rooty() + app.footer_event_lbl.winfo_height() - app.root.winfo_rooty()
    assert footer_bottom <= win_h, f"Footer clipped: {footer_bottom} > {win_h}"

    app.toggle_compact()
    app.root.update()
    app.toggle_compact()
    app.root.update()
    app.close()
    print(f"  PASS: Overlay UI renders cleanly (H={win_h}, footer={footer_bottom}), all controls OK!")


if __name__ == "__main__":
    test_detector_templates_and_blank_frame()
    test_hand_evaluator_and_scores()
    test_deck_tracker_and_banner_state_machine()
    test_strategic_advisor()
    test_hud_parsers_and_levelup()
    test_overlay_ui_smoke()
    print("\nALL 6 VERIFICATION SUITES PASSED 100%!")
