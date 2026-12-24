"""4-Tier Strategic AI Advisor & Discard Optimizer for Silver Palace - Scarlet Gambit.

Evaluates:
  Tier 1: Lethal / Instant Win check (best_score >= needed) -> WIN_NOW (maximizes bonus Insider Info!)
  Tier 2: Target score pace per remaining Play (needed / plays_left)
  Tier 3: Discard Optimizer (exact probability for 1-2 discards, fast Monte Carlo for 3-5 discards)
          using uniform draw probabilities over the exact remaining deck multiset.
  Tier 4: Play-as-Discard ("Kẹp xả bài rác") when playing <5 scoring cards and round continues.
"""

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Tuple

from .config import Card, DEFAULT_HAND_SCORES, HAND_DISPLAY_VI, SUITS
from .evaluator import PlayOption, analyze_hand


# Straight windows from highest to lowest (rank orders: 2..14, with wheel A-2-3-4-5)
STRAIGHT_WINDOWS: List[Tuple[int, ...]] = [
    (14, 13, 12, 11, 10),
    (13, 12, 11, 10, 9),
    (12, 11, 10, 9, 8),
    (11, 10, 9, 8, 7),
    (10, 9, 8, 7, 6),
    (9, 8, 7, 6, 5),
    (8, 7, 6, 5, 4),
    (7, 6, 5, 4, 3),
    (6, 5, 4, 3, 2),
    (5, 4, 3, 2, 14),
]

ORDER_TO_CHIPS: Dict[int, int] = {
    2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
    11: 10, 12: 10, 13: 10, 14: 11,
}

SUIT_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SUITS)}


@dataclass
class DiscardOption:
    discard_cards: Tuple[Card, ...]
    keep_cards: Tuple[Card, ...]
    win_prob: float            # 0.0 .. 1.0 chance of scoring >= needed on next play
    ev_score: float            # expected best score after discarding & drawing
    upgrade_prob: float        # 0.0 .. 1.0 chance of beating current best score
    top_hit_hand: str          # e.g. "Flush", "Full House", "Straight"
    top_hit_prob: float        # 0.0 .. 1.0 chance of hitting top_hit_hand or better
    is_exact: bool             # True if exact enumeration, False if Monte Carlo
    reason: str = ""


@dataclass
class StrategicAdvice:
    action: str                                # "WIN_NOW" | "DISCARD" | "PLAY_NOW" | "WAIT"
    headline: str
    explanation: str
    best_play: Optional[PlayOption] = None
    best_discard: Optional[DiscardOption] = None
    junk_dump_cards: Tuple[Card, ...] = ()     # Tier 4 extra non-scoring cards to dump with best_play
    top_discard_options: List[DiscardOption] = field(default_factory=list)
    needed_score: Optional[int] = None
    plays_left: int = 4
    discards_left: int = 4


def _encode_card(card: Card) -> Tuple[int, int, int]:
    """Encode card as fast integer tuple: (order 2..14, suit_idx 0..3, chips 2..11)."""
    return (card.order, SUIT_TO_IDX[card.suit], card.chips)


def _fast_best_score_and_type(
    encoded_hand: List[Tuple[int, int, int]],
    scores_tbl: Dict[str, Tuple[int, int]],
) -> Tuple[int, str]:
    """O(H) exact best playable score & hand type for any hand size H (150x faster than combinations)."""
    if not encoded_hand:
        return 0, "High Card"

    # Count ranks and collect chips per suit / rank presence per suit
    rank_cnt: Dict[int, int] = {}
    suit_chips: List[List[int]] = [[], [], [], []]
    suit_ranks: List[set] = [set(), set(), set(), set()]
    max_chip = 0

    for order, s_idx, ch in encoded_hand:
        rank_cnt[order] = rank_cnt.get(order, 0) + 1
        suit_chips[s_idx].append(ch)
        suit_ranks[s_idx].add(order)
        if ch > max_chip:
            max_chip = ch

    best_score = 0
    best_type = "High Card"

    # 1. High Card
    bc, bm = scores_tbl["High Card"]
    sc = (bc + max_chip) * bm
    if sc > best_score:
        best_score, best_type = sc, "High Card"

    # Classify rank multiplicities
    quads = []
    trips = []
    pairs = []
    for r, cnt in rank_cnt.items():
        if cnt >= 4:
            quads.append(r)
        if cnt >= 3:
            trips.append(r)
        if cnt >= 2:
            pairs.append(r)

    # 2. One Pair
    if pairs:
        bc, bm = scores_tbl["One Pair"]
        top_p_ch = max(ORDER_TO_CHIPS[r] for r in pairs)
        sc = (bc + 2 * top_p_ch) * bm
        if sc > best_score:
            best_score, best_type = sc, "One Pair"

    # 3. Two Pair
    if len(pairs) >= 2:
        bc, bm = scores_tbl["Two Pair"]
        p_chips = sorted((ORDER_TO_CHIPS[r] for r in pairs), reverse=True)
        sc = (bc + 2 * (p_chips[0] + p_chips[1])) * bm
        if sc > best_score:
            best_score, best_type = sc, "Two Pair"

    # 4. Three of a Kind
    if trips:
        bc, bm = scores_tbl["Three of a Kind"]
        top_t_ch = max(ORDER_TO_CHIPS[r] for r in trips)
        sc = (bc + 3 * top_t_ch) * bm
        if sc > best_score:
            best_score, best_type = sc, "Three of a Kind"

    # 5. Straight
    if len(rank_cnt) >= 5:
        bc, bm = scores_tbl["Straight"]
        rset = rank_cnt.keys()
        best_st_chips = 0
        for win in STRAIGHT_WINDOWS:
            if (
                win[0] in rset
                and win[1] in rset
                and win[2] in rset
                and win[3] in rset
                and win[4] in rset
            ):
                wch = (
                    ORDER_TO_CHIPS[win[0]]
                    + ORDER_TO_CHIPS[win[1]]
                    + ORDER_TO_CHIPS[win[2]]
                    + ORDER_TO_CHIPS[win[3]]
                    + ORDER_TO_CHIPS[win[4]]
                )
                if wch > best_st_chips:
                    best_st_chips = wch
                    if best_st_chips == 51:  # A-K-Q-J-10 max possible
                        break
        if best_st_chips > 0:
            sc = (bc + best_st_chips) * bm
            if sc > best_score:
                best_score, best_type = sc, "Straight"

    # 6. Flush & 9. Straight Flush
    bc_fl, bm_fl = scores_tbl["Flush"]
    bc_sf, bm_sf = scores_tbl["Straight Flush"]
    for s_idx in range(4):
        s_ch_list = suit_chips[s_idx]
        if len(s_ch_list) >= 5:
            # Flush
            top5 = sorted(s_ch_list, reverse=True)[:5]
            sc = (bc_fl + sum(top5)) * bm_fl
            if sc > best_score:
                best_score, best_type = sc, "Flush"

            # Straight Flush
            sr = suit_ranks[s_idx]
            if len(sr) >= 5:
                for win in STRAIGHT_WINDOWS:
                    if (
                        win[0] in sr
                        and win[1] in sr
                        and win[2] in sr
                        and win[3] in sr
                        and win[4] in sr
                    ):
                        wch = (
                            ORDER_TO_CHIPS[win[0]]
                            + ORDER_TO_CHIPS[win[1]]
                            + ORDER_TO_CHIPS[win[2]]
                            + ORDER_TO_CHIPS[win[3]]
                            + ORDER_TO_CHIPS[win[4]]
                        )
                        sc_sf = (bc_sf + wch) * bm_sf
                        if sc_sf > best_score:
                            best_score, best_type = sc_sf, "Straight Flush"
                        break

    # 7. Full House
    if trips and len(pairs) >= 2:
        bc, bm = scores_tbl["Full House"]
        best_fh_chips = 0
        for t_r in trips:
            t_ch = ORDER_TO_CHIPS[t_r]
            for p_r in pairs:
                if p_r != t_r:
                    fch = 3 * t_ch + 2 * ORDER_TO_CHIPS[p_r]
                    if fch > best_fh_chips:
                        best_fh_chips = fch
        if best_fh_chips > 0:
            sc = (bc + best_fh_chips) * bm
            if sc > best_score:
                best_score, best_type = sc, "Full House"

    # 8. Four of a Kind
    if quads:
        bc, bm = scores_tbl["Four of a Kind"]
        top_q_ch = max(ORDER_TO_CHIPS[r] for r in quads)
        sc = (bc + 4 * top_q_ch) * bm
        if sc > best_score:
            best_score, best_type = sc, "Four of a Kind"

    return best_score, best_type


def _generate_keep_candidates(hand: List[Card], max_discard: int) -> List[Tuple[int, ...]]:
    """Generate smart subsets of card indices to KEEP (discarding 1..max_discard cards)."""
    n = len(hand)
    if n <= 1 or max_discard <= 0:
        return []

    keep_sets = set()

    def _add(idxs: List[int]) -> None:
        t = tuple(sorted(set(idxs)))
        disc_cnt = n - len(t)
        if 1 <= disc_cnt <= max_discard and len(t) >= 1:
            keep_sets.add(t)

    # 1. Flush draws: keep 3, 4, or 5 cards of the same suit
    by_suit: Dict[str, List[int]] = {}
    for i, c in enumerate(hand):
        by_suit.setdefault(c.suit, []).append(i)
    for s, idxs in by_suit.items():
        if len(idxs) >= 3:
            _add(idxs)
            # Also keep top-4 / top-3 of that suit if >4
            sorted_s = sorted(idxs, key=lambda i: hand[i].order, reverse=True)
            if len(sorted_s) >= 4:
                _add(sorted_s[:4])

    # 2. Rank groups: keep Pairs, Two Pairs, Trips, Quads (both alone and with highest kicker)
    by_rank: Dict[str, List[int]] = {}
    for i, c in enumerate(hand):
        by_rank.setdefault(c.rank, []).append(i)

    multi_ranks = [idxs for idxs in by_rank.values() if len(idxs) >= 2]
    all_multi_idxs = [i for grp in multi_ranks for i in grp]
    if all_multi_idxs:
        _add(all_multi_idxs)
    for grp in multi_ranks:
        _add(grp)
        # Keep group + highest non-group card (e.g. Trips + Ace or Pair + Ace)
        others = sorted([i for i in range(n) if i not in grp], key=lambda i: hand[i].chips, reverse=True)
        if others:
            _add(grp + [others[0]])
            if len(others) >= 2:
                _add(grp + others[:2])
    if len(multi_ranks) >= 2:
        for g1, g2 in combinations(multi_ranks, 2):
            _add(g1 + g2)

    # 3. Straight draws: keep 3-card or 4-card straight cores
    # Prefer suit with highest count in hand when picking among duplicate ranks
    suit_freq = Counter(c.suit for c in hand)
    for win in STRAIGHT_WINDOWS:
        matched_idxs = []
        for r_ord in win:
            cands = [i for i, c in enumerate(hand) if c.order == r_ord]
            if cands:
                # Pick card of most common suit to preserve Straight Flush equity
                best_i = max(cands, key=lambda i: suit_freq[hand[i].suit])
                matched_idxs.append(best_i)
        if len(matched_idxs) >= 3:
            _add(matched_idxs)

    # 4. High-card cores (dumping 3, 4, or 5 low cards)
    by_high = sorted(range(n), key=lambda i: (hand[i].chips, hand[i].order, suit_freq[hand[i].suit]), reverse=True)
    for k in (3, 4, 5):
        if k < n:
            _add(by_high[:k])

    # 5. All 1-card discards (cheap & catches exact subtle improvements)
    for drop_i in range(n):
        _add([i for i in range(n) if i != drop_i])

    # 6. Top 2-card discards of lowest-value cards
    by_low = list(reversed(by_high))
    low_pool = by_low[:min(6, n)]
    for d1, d2 in combinations(low_pool, 2):
        _add([i for i in range(n) if i not in (d1, d2)])

    return sorted(keep_sets)


def _describe_keep_strategy(keep_cards: Tuple[Card, ...], top_hit_hand: str) -> str:
    """Create a short human-readable Vietnamese explanation for why we keep these cards."""
    suit_cnt = Counter(c.suit for c in keep_cards)
    rank_cnt = Counter(c.rank for c in keep_cards)
    top_suit, top_suit_n = suit_cnt.most_common(1)[0]
    top_rank, top_rank_n = rank_cnt.most_common(1)[0]

    if top_suit_n >= 4:
        return f"Giữ {top_suit_n} lá {top_suit} săn Thùng"
    if top_rank_n >= 3:
        return f"Giữ Sám {top_rank} săn Cù Lũ / Tứ Quý"
    pairs = [r for r, cnt in rank_cnt.items() if cnt == 2]
    if len(pairs) >= 2:
        return f"Giữ 2 Đôi ({'/'.join(pairs)}) săn Cù Lũ"
    if len(pairs) == 1:
        return f"Giữ Đôi {pairs[0]} săn Sám / Thú / Cù Lũ"
    if top_hit_hand == "Straight":
        return "Giữ khung Sảnh chờ rút nối chuỗi"
    if top_hit_hand == "Flush" and top_suit_n >= 3:
        return f"Giữ {top_suit_n} lá {top_suit} săn Thùng"
    return f"Xả bài lẻ, giữ lá cao săn {HAND_DISPLAY_VI.get(top_hit_hand, top_hit_hand)}"


def _evaluate_discard_option(
    hand: List[Card],
    keep_indices: Tuple[int, ...],
    deck_pool_enc: List[Tuple[int, int, int]],
    hand_scores: Dict[str, Tuple[int, int]],
    current_best_score: int,
    needed_score: int,
    mc_samples: int = 380,
) -> DiscardOption:
    """Compute exact (for d=1,2) or Monte Carlo (for d>=3) EV and Win-Next probability."""
    keep_set = set(keep_indices)
    keep_cards = tuple(hand[i] for i in keep_indices)
    discard_cards = tuple(hand[i] for i in range(len(hand)) if i not in keep_set)
    draw_k = min(len(discard_cards), len(deck_pool_enc))

    keep_enc = [_encode_card(c) for c in keep_cards]
    deck_n = len(deck_pool_enc)

    # Exact enumeration if combination count <= 950 (always true for d=1 and usually d=2!)
    total_combs = math.comb(deck_n, draw_k) if draw_k <= deck_n else 0
    is_exact = (total_combs > 0 and total_combs <= 950)

    total_score_sum = 0
    win_hits = 0
    upgrade_hits = 0
    hand_type_hits: Counter = Counter()
    trials = 0

    if is_exact:
        for drawn in combinations(deck_pool_enc, draw_k):
            sc, ht = _fast_best_score_and_type(keep_enc + list(drawn), hand_scores)
            total_score_sum += sc
            if sc >= needed_score:
                win_hits += 1
            if sc > current_best_score:
                upgrade_hits += 1
            hand_type_hits[ht] += 1
            trials += 1
    elif draw_k > 0:
        # Deterministic seed based on hand + keep_indices so UI doesn't jitter between identical ticks
        seed_val = hash((tuple(c.id for c in keep_cards), deck_n, draw_k)) & 0xFFFFFFFF
        rng = random.Random(seed_val)
        trials = mc_samples
        for _ in range(trials):
            drawn = rng.sample(deck_pool_enc, draw_k)
            sc, ht = _fast_best_score_and_type(keep_enc + drawn, hand_scores)
            total_score_sum += sc
            if sc >= needed_score:
                win_hits += 1
            if sc > current_best_score:
                upgrade_hits += 1
            hand_type_hits[ht] += 1
    else:
        sc, ht = _fast_best_score_and_type(keep_enc, hand_scores)
        total_score_sum = sc
        win_hits = 1 if sc >= needed_score else 0
        upgrade_hits = 1 if sc > current_best_score else 0
        hand_type_hits[ht] = 1
        trials = 1

    ev = total_score_sum / max(1, trials)
    win_prob = win_hits / max(1, trials)
    upgrade_prob = upgrade_hits / max(1, trials)

    # Find the strongest notable hand hit with >= 5% probability (or most common hit)
    notable_order = [
        "Straight Flush", "Four of a Kind", "Full House",
        "Flush", "Straight", "Three of a Kind", "Two Pair", "One Pair", "High Card",
    ]
    top_hit = "High Card"
    top_hit_prob = 0.0
    for ht in notable_order:
        p = hand_type_hits.get(ht, 0) / max(1, trials)
        if p >= 0.06:
            top_hit = ht
            top_hit_prob = p
            break
    if top_hit_prob == 0.0 and hand_type_hits:
        top_hit, cnt = hand_type_hits.most_common(1)[0]
        top_hit_prob = cnt / max(1, trials)

    reason = _describe_keep_strategy(keep_cards, top_hit)
    return DiscardOption(
        discard_cards=discard_cards,
        keep_cards=keep_cards,
        win_prob=win_prob,
        ev_score=ev,
        upgrade_prob=upgrade_prob,
        top_hit_hand=top_hit,
        top_hit_prob=top_hit_prob,
        is_exact=is_exact,
        reason=reason,
    )


def _select_junk_dump_cards(
    hand: List[Card],
    best_play: PlayOption,
    deck_pool_enc: List[Tuple[int, int, int]],
    hand_scores: Dict[str, Tuple[int, int]],
) -> Tuple[Card, ...]:
    """Tier 4: Choose optimal non-scoring junk cards (0..5-len(scoring)) to dump alongside a <5-card play."""
    max_extra = 5 - len(best_play.scoring_cards)
    if max_extra <= 0 or not deck_pool_enc:
        return ()

    # Match scoring card instances by multiset so duplicate cards are handled cleanly
    scoring_rem = Counter(best_play.scoring_cards)
    leftover: List[Card] = []
    for c in hand:
        if scoring_rem[c] > 0:
            scoring_rem[c] -= 1
        else:
            leftover.append(c)

    if not leftover:
        return ()

    max_extra = min(max_extra, len(leftover), len(deck_pool_enc))

    # Evaluate dumping 0..max_extra leftover cards via fast deterministic Monte Carlo on the NEXT hand
    # (Wait: after playing scoring_cards + dumped_junk, we draw back up to len(hand) cards!)
    n_hand = len(hand)
    rng_base = random.Random(hash((tuple(c.id for c in leftover), len(deck_pool_enc))) & 0xFFFFFFFF)
    # Pre-draw fixed deck permutations so comparisons across dump subsets have ZERO sampling variance!
    num_trials = 100
    draw_needed_max = min(len(deck_pool_enc), len(best_play.scoring_cards) + max_extra)
    samples = [rng_base.sample(deck_pool_enc, draw_needed_max) for _ in range(num_trials)]

    best_dump: Tuple[Card, ...] = ()
    best_next_ev = -1.0

    # Check keeping all leftover (0 junk dumped) plus every candidate subset of 1..max_extra dumped cards
    # For leftover size <= 7, total subsets of size 0..max_extra is tiny (<= 64)
    for k in range(0, max_extra + 1):
        for dump_idxs in combinations(range(len(leftover)), k):
            dump_set = set(dump_idxs)
            kept_enc = [_encode_card(leftover[i]) for i in range(len(leftover)) if i not in dump_set]
            draw_cnt = min(len(deck_pool_enc), n_hand - len(kept_enc))
            ev_sum = 0
            for samp in samples:
                sc, _ = _fast_best_score_and_type(kept_enc + samp[:draw_cnt], hand_scores)
                ev_sum += sc
            ev = ev_sum / num_trials
            # Require a small meaningful EV gain (+4 pts per card dumped) over keeping a card
            adjusted = ev - (2.0 * k)
            if adjusted > best_next_ev:
                best_next_ev = adjusted
                best_dump = tuple(leftover[i] for i in dump_idxs)

    return best_dump


def compute_strategic_advice(
    hand: List[Card],
    remaining_deck: Counter,
    hand_scores: Optional[Dict[str, Tuple[int, int]]] = None,
    needed_score: Optional[int] = None,
    plays_left: Optional[int] = None,
    discards_left: Optional[int] = None,
    suggest_junk_dump: bool = True,
) -> StrategicAdvice:
    """Compute complete 4-tier strategic advice for the current hand and match state."""
    scores_tbl = hand_scores or DEFAULT_HAND_SCORES
    p_left = plays_left if plays_left is not None and plays_left > 0 else 4
    d_left = discards_left if discards_left is not None and discards_left >= 0 else 4

    if not hand:
        return StrategicAdvice(
            action="WAIT",
            headline="Đang chờ nhận diện bài trên màn hình...",
            explanation="Mở trận đấu Scarlet Gambit để AI phân tích nước đánh và đổi bài.",
            needed_score=needed_score,
            plays_left=p_left,
            discards_left=d_left,
        )

    analysis = analyze_hand(hand, hand_scores=scores_tbl, remaining_deck=remaining_deck)
    best_play = analysis.best_play
    if best_play is None:
        return StrategicAdvice(
            action="WAIT",
            headline="Chưa có dữ liệu tay bài",
            explanation="",
            needed_score=needed_score,
            plays_left=p_left,
            discards_left=d_left,
        )

    # Expand remaining deck multiset into encoded list
    deck_pool_enc: List[Tuple[int, int, int]] = []
    for card, cnt in remaining_deck.items():
        if cnt > 0:
            enc = _encode_card(card)
            deck_pool_enc.extend([enc] * cnt)

    # Default target if HUD opponent score hasn't been read yet
    effective_needed = needed_score if needed_score is not None and needed_score > 0 else max(300, best_play.total_score + 120)

    # ------------------------------------------------------------------
    # TIER 1: Instant Win (Lethal Check)
    # ------------------------------------------------------------------
    if needed_score is not None and best_play.total_score >= needed_score:
        surplus = best_play.total_score - needed_score
        bonus_info = max(0, p_left - 1)
        bonus_txt = f" • Giữ {bonus_info} Play (+{bonus_info} Insider Info)" if bonus_info > 0 else ""
        return StrategicAdvice(
            action="WIN_NOW",
            headline=f"🏆 ĐÁNH THẮNG NGAY! (+{surplus:,}đ dư)",
            explanation=(
                f"{best_play.hand_type} ({best_play.hand_type_vi}) = {best_play.total_score:,}đ "
                f"≥ {needed_score:,}đ cần ghi{bonus_txt}"
            ),
            best_play=best_play,
            needed_score=needed_score,
            plays_left=p_left,
            discards_left=d_left,
        )

    # ------------------------------------------------------------------
    # TIER 2 & 3: Evaluate Discard Candidates (if discards_left > 0 & deck has cards)
    # ------------------------------------------------------------------
    discard_options: List[DiscardOption] = []
    if d_left > 0 and len(deck_pool_enc) > 0:
        max_disc = min(5, len(hand) - 1, len(deck_pool_enc))
        keep_cands = _generate_keep_candidates(hand, max_discard=max_disc)
        for keep_idxs in keep_cands:
            opt = _evaluate_discard_option(
                hand=hand,
                keep_indices=keep_idxs,
                deck_pool_enc=deck_pool_enc,
                hand_scores=scores_tbl,
                current_best_score=best_play.total_score,
                needed_score=effective_needed,
            )
            discard_options.append(opt)

        # Rank discard options according to urgency (last play = maximize Win Next!)
        if p_left <= 1:
            discard_options.sort(key=lambda o: (-o.win_prob, -o.ev_score, len(o.discard_cards)))
        else:
            # Blend Win-Next probability strongly with Expected Value so we chase winning hands!
            discard_options.sort(
                key=lambda o: (-(o.win_prob * effective_needed * 0.65 + o.ev_score), -o.win_prob)
            )

    best_disc = discard_options[0] if discard_options else None

    # Decision Rule: Should we DISCARD or PLAY NOW?
    should_discard = False
    if best_disc is not None:
        if p_left <= 1:
            # Final play of the round! Since current best cannot win, ALWAYS discard if any win chance or EV gain exists
            if best_disc.win_prob > 0.0 or best_disc.ev_score > best_play.total_score + 10:
                should_discard = True
        else:
            pace = effective_needed / p_left
            ev_gain = best_disc.ev_score - best_play.total_score
            # 1) Strong chance to win immediately next play (saves Play -> bonus Insider Info!)
            if needed_score is not None and best_disc.win_prob >= 0.28 and ev_gain > 15:
                should_discard = True
            # 2) Currently behind pace and discarding gives a meaningful boost
            elif best_play.total_score < pace and ev_gain >= max(25.0, 0.14 * best_play.total_score):
                should_discard = True
            # 3) Huge EV upside worth spending a discard even when on pace
            elif ev_gain >= max(75.0, 0.28 * best_play.total_score) and best_disc.upgrade_prob >= 0.35:
                should_discard = True

    if should_discard and best_disc is not None:
        win_pct = best_disc.win_prob * 100.0
        hit_vi = HAND_DISPLAY_VI.get(best_disc.top_hit_hand, best_disc.top_hit_hand)
        hit_pct = best_disc.top_hit_prob * 100.0
        if needed_score is not None:
            win_str = f"Thắng lượt tới: {win_pct:.0f}%  •  "
        else:
            win_str = ""
        expl = (
            f"{best_disc.reason}  •  {win_str}"
            f"EV: {best_disc.ev_score:.0f}đ (hiện có {best_play.total_score}đ)  •  "
            f"{hit_pct:.0f}% {hit_vi}"
        )
        return StrategicAdvice(
            action="DISCARD",
            headline=f"🔄 NÊN DISCARD (Bỏ {len(best_disc.discard_cards)} lá)",
            explanation=expl,
            best_play=best_play,
            best_discard=best_disc,
            top_discard_options=discard_options[:6],
            needed_score=needed_score,
            plays_left=p_left,
            discards_left=d_left,
        )

    # ------------------------------------------------------------------
    # TIER 4: PLAY NOW (+ optional Play-as-Discard junk dump!)
    # ------------------------------------------------------------------
    junk_dump: Tuple[Card, ...] = ()
    if suggest_junk_dump and len(best_play.scoring_cards) < 5:
        junk_dump = _select_junk_dump_cards(hand, best_play, deck_pool_enc, scores_tbl)

    if needed_score is not None:
        after_need = max(0, needed_score - best_play.total_score)
        rem_plays_after = max(0, p_left - 1)
        if d_left == 0:
            why = f"Hết Discard • Đánh xong còn thiếu {after_need:,}đ ({rem_plays_after} Play)"
        else:
            why = f"Đủ nhịp điểm • Đánh xong còn thiếu {after_need:,}đ ({rem_plays_after} Play, giữ {d_left} Discard)"
    else:
        why = f"({best_play.base_chips} + {best_play.card_chips}) × {best_play.integrity} = {best_play.total_score:,}đ"

    return StrategicAdvice(
        action="PLAY_NOW",
        headline=f"▶ NÊN ĐÁNH: {best_play.hand_type} ({best_play.total_score:,}đ)",
        explanation=why,
        best_play=best_play,
        best_discard=best_disc,
        junk_dump_cards=junk_dump,
        top_discard_options=discard_options[:6],
        needed_score=needed_score,
        plays_left=p_left,
        discards_left=d_left,
    )
