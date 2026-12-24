"""Hand evaluator and optimal play calculator for Scarlet Gambit."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple

from .config import (
    Card,
    DEFAULT_HAND_SCORES,
    HAND_DISPLAY_VI,
    HAND_PRIORITY,
    SUIT_INFO,
)


@dataclass
class PlayOption:
    hand_type: str
    hand_type_vi: str
    played_cards: Tuple[Card, ...]
    scoring_cards: Tuple[Card, ...]
    base_chips: int
    card_chips: int
    integrity: int
    total_score: int

    @property
    def total_chips(self) -> int:
        return self.base_chips + self.card_chips

    @property
    def cards_str(self) -> str:
        return " ".join(c.short for c in self.scoring_cards)


@dataclass
class DrawHint:
    title: str
    detail: str
    outs: int
    probability_1: float  # % chance on a single drawn card


@dataclass
class HandAnalysis:
    best_play: Optional[PlayOption]
    best_by_category: List[PlayOption]
    top_plays: List[PlayOption]
    draw_hints: List[DrawHint]


def _is_straight(orders: List[int]) -> bool:
    """Return True if 5 sorted rank orders form a valid straight (including A-2-3-4-5)."""
    if len(orders) != 5:
        return False
    uniq = sorted(set(orders))
    if len(uniq) != 5:
        return False
    if uniq[-1] - uniq[0] == 4:
        return True
    # Wheel straight: A, 2, 3, 4, 5 -> [2, 3, 4, 5, 14]
    if uniq == [2, 3, 4, 5, 14]:
        return True
    return False


def evaluate_subset(
    cards: Tuple[Card, ...],
    hand_scores: Optional[Dict[str, Tuple[int, int]]] = None,
) -> PlayOption:
    """Evaluate a played subset of 1..5 cards according to Scarlet Gambit rules."""
    scores = hand_scores or DEFAULT_HAND_SCORES
    n = len(cards)
    rank_counts = Counter(c.rank for c in cards)
    suit_counts = Counter(c.suit for c in cards)

    # Sort cards high-to-low by rank order for clean display
    ordered = tuple(sorted(cards, key=lambda c: (-c.order, c.suit)))
    counts_sorted = sorted(rank_counts.items(), key=lambda kv: (-kv[1], -ordered[0].order))
    freq = sorted(rank_counts.values(), reverse=True)

    is_flush = (n == 5) and (len(suit_counts) == 1)
    is_straight = (n == 5) and _is_straight([c.order for c in cards])

    if is_flush and is_straight:
        hand_type = "Straight Flush"
        scoring = ordered
    elif freq[0] >= 4:
        # Four of a Kind (if 5 identical ranks from permanent dupes, treat as Four of a Kind with 4 highest/all 4)
        quad_rank = max((r for r, cnt in rank_counts.items() if cnt >= 4), key=lambda r: next(c.order for c in cards if c.rank == r))
        hand_type = "Four of a Kind"
        scoring = tuple(c for c in ordered if c.rank == quad_rank)[:4]
    elif n == 5 and freq == [3, 2]:
        hand_type = "Full House"
        # Show triplet first, then pair
        trip_rank = next(r for r, cnt in rank_counts.items() if cnt == 3)
        pair_rank = next(r for r, cnt in rank_counts.items() if cnt == 2)
        scoring = tuple(c for c in ordered if c.rank == trip_rank) + tuple(c for c in ordered if c.rank == pair_rank)
    elif is_flush:
        hand_type = "Flush"
        scoring = ordered
    elif is_straight:
        hand_type = "Straight"
        # For wheel A-2-3-4-5 display 5-4-3-2-A
        orders_set = {c.order for c in ordered}
        if orders_set == {2, 3, 4, 5, 14}:
            scoring = tuple(sorted(ordered, key=lambda c: -(1 if c.order == 14 else c.order)))
        else:
            scoring = ordered
    elif freq[0] == 3:
        trip_rank = next(r for r, cnt in rank_counts.items() if cnt == 3)
        hand_type = "Three of a Kind"
        scoring = tuple(c for c in ordered if c.rank == trip_rank)
    elif len(freq) >= 2 and freq[0] == 2 and freq[1] == 2:
        pair_ranks = [r for r, cnt in rank_counts.items() if cnt == 2]
        hand_type = "Two Pair"
        scoring = tuple(c for c in ordered if c.rank in pair_ranks)
    elif freq[0] == 2:
        pair_rank = next(r for r, cnt in rank_counts.items() if cnt == 2)
        hand_type = "One Pair"
        scoring = tuple(c for c in ordered if c.rank == pair_rank)
    else:
        hand_type = "High Card"
        scoring = (ordered[0],)

    base_chips, integrity = scores[hand_type]
    card_chips = sum(c.chips for c in scoring)
    total_score = (base_chips + card_chips) * integrity

    return PlayOption(
        hand_type=hand_type,
        hand_type_vi=HAND_DISPLAY_VI.get(hand_type, hand_type),
        played_cards=ordered,
        scoring_cards=scoring,
        base_chips=base_chips,
        card_chips=card_chips,
        integrity=integrity,
        total_score=total_score,
    )


def compute_draw_hints(
    hand: List[Card],
    remaining_deck: Counter,
) -> List[DrawHint]:
    """Compute actionable draw outs (Flush draw, 4-card Straight draw, Set/Quad outs) from remaining deck."""
    hints: List[DrawHint] = []
    total_rem = sum(remaining_deck.values())
    if not hand or total_rem <= 0:
        return hints

    # 1. Flush draw check (4 cards of the same suit in hand, not already 5+)
    suit_groups: Dict[str, List[Card]] = {}
    for c in hand:
        suit_groups.setdefault(c.suit, []).append(c)

    for suit, cards in suit_groups.items():
        if len(cards) == 4:
            outs = sum(cnt for c, cnt in remaining_deck.items() if c.suit == suit and cnt > 0)
            if outs > 0:
                prob = (outs / total_rem) * 100.0
                sym = SUIT_INFO[suit]["symbol"]
                hints.append(
                    DrawHint(
                        title=f"Chờ Thùng {sym} {suit} (đang có 4 lá)",
                        detail=f"Còn {outs}/{total_rem} lá {sym} trong bộ ({prob:.1f}% mỗi lá rút)",
                        outs=outs,
                        probability_1=prob,
                    )
                )

    # 2. 4-card Straight draw check (open-ended or gutshot)
    hand_orders = sorted(set(c.order for c in hand))
    # Also allow Ace as 1
    orders_with_low_ace = set(hand_orders)
    if 14 in orders_with_low_ace:
        orders_with_low_ace.add(1)

    needed_orders = set()
    # Check every 5-card straight window (1..5 up to 10..14)
    has_straight = False
    for start in range(1, 11):
        window = set(range(start, start + 5))
        if window.issubset(orders_with_low_ace):
            has_straight = True
            break

    if not has_straight:
        for start in range(1, 11):
            window = set(range(start, start + 5))
            missing = window - orders_with_low_ace
            if len(missing) == 1:
                m = next(iter(missing))
                needed_orders.add(14 if m == 1 else m)

        if needed_orders:
            outs = sum(cnt for c, cnt in remaining_deck.items() if c.order in needed_orders and cnt > 0)
            if outs > 0:
                prob = (outs / total_rem) * 100.0
                rank_names = {14: "A", 13: "K", 12: "Q", 11: "J"}
                need_str = "/".join(rank_names.get(o, str(o)) for o in sorted(needed_orders, reverse=True))
                hints.append(
                    DrawHint(
                        title=f"Chờ Sảnh (cần lá {need_str})",
                        detail=f"Còn {outs}/{total_rem} lá trong bộ ({prob:.1f}% mỗi lá rút)",
                        outs=outs,
                        probability_1=prob,
                    )
                )

    # 3. Quads / Full House outs if holding Trips or Two Pair
    rank_counts = Counter(c.rank for c in hand)
    trips = [r for r, cnt in rank_counts.items() if cnt == 3]
    for r in trips:
        outs = sum(cnt for c, cnt in remaining_deck.items() if c.rank == r and cnt > 0)
        if outs > 0:
            prob = (outs / total_rem) * 100.0
            hints.append(
                DrawHint(
                    title=f"Chờ Tứ Quý {r}",
                    detail=f"Còn {outs}/{total_rem} lá {r} trong bộ ({prob:.1f}% mỗi lá rút)",
                    outs=outs,
                    probability_1=prob,
                )
            )

    hints.sort(key=lambda h: h.outs, reverse=True)
    return hints[:4]


def analyze_hand(
    hand: List[Card],
    hand_scores: Optional[Dict[str, Tuple[int, int]]] = None,
    remaining_deck: Optional[Counter] = None,
    top_n: int = 12,
) -> HandAnalysis:
    """Enumerate all valid playable combinations (1..5 cards) and rank all options."""
    if not hand:
        return HandAnalysis(best_play=None, best_by_category=[], top_plays=[], draw_hints=[])

    # Cap enumeration safely if somehow >12 cards are detected
    cards_list = list(hand[:12])
    max_k = min(5, len(cards_list))

    # Deduplicate by (hand_type, scoring_card_ids_multiset) keeping clean minimal scoring hand
    unique_plays: Dict[Tuple[str, Tuple[str, ...]], PlayOption] = {}

    for k in range(1, max_k + 1):
        for comb in combinations(cards_list, k):
            opt = evaluate_subset(comb, hand_scores=hand_scores)
            key = (opt.hand_type, tuple(sorted(c.id for c in opt.scoring_cards)))
            existing = unique_plays.get(key)
            if existing is None or len(opt.played_cards) < len(existing.played_cards):
                unique_plays[key] = opt

    priority_idx = {name: i for i, name in enumerate(HAND_PRIORITY)}

    def sort_key(opt: PlayOption):
        return (
            -opt.total_score,
            priority_idx.get(opt.hand_type, 99),
            -opt.integrity,
            len(opt.scoring_cards),
        )

    all_sorted = sorted(unique_plays.values(), key=sort_key)

    # Best option per hand category (so user sees every type of hand available!)
    best_cat_map: Dict[str, PlayOption] = {}
    for opt in all_sorted:
        if opt.hand_type not in best_cat_map:
            best_cat_map[opt.hand_type] = opt

    best_by_category = sorted(best_cat_map.values(), key=sort_key)
    best_play = all_sorted[0] if all_sorted else None
    top_plays = all_sorted[:top_n]
    draw_hints = compute_draw_hints(cards_list, remaining_deck) if remaining_deck is not None else []

    return HandAnalysis(
        best_play=best_play,
        best_by_category=best_by_category,
        top_plays=top_plays,
        draw_hints=draw_hints,
    )
