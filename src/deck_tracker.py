"""Deck state manager for Scarlet Gambit (round tracking + permanent run modifications)."""

from collections import Counter
from typing import Dict, List, Optional, Tuple

from .config import Card, DEFAULT_HAND_SCORES, HAND_PRIORITY, RANKS, SUITS, standard_deck


class DeckTracker:
    """Tracks the permanent run deck, cards seen/drawn in the current round, and hand score levels."""

    def __init__(self):
        # Permanent deck for the entire run (persists across rounds; reset only on New Run)
        self.run_deck: Counter = Counter(standard_deck())
        # Cumulative cards drawn/seen in the CURRENT round
        self.seen_this_round: Counter = Counter()
        # Most recent stable hand visible on screen (plus which slots are currently selected/raised)
        self.current_hand: List[Card] = []
        self.selected_flags: List[bool] = []
        self._prev_hand_counts: Counter = Counter()

        # Stability filter: require N consecutive identical detections before committing
        self._candidate_hand_key: Optional[Tuple[str, ...]] = None
        self._candidate_streak: int = 0
        self.required_streak: int = 2

        # Editable Hand Scoring Table (Chips, Integrity) & Hand Levels (Lv.1+)
        self.hand_scores: Dict[str, Tuple[int, int]] = dict(DEFAULT_HAND_SCORES)
        self.hand_levels: Dict[str, int] = {h: 1 for h in HAND_PRIORITY}

        # Round counter & auto-reset state machine
        self.round_number: int = 1
        self.auto_reset_enabled: bool = True
        self._awaiting_new_hand: bool = False
        self.last_event: str = "Sẵn sàng quét (Tự làm mới lượt: BẬT)"

    @property
    def total_run_cards(self) -> int:
        return sum(self.run_deck.values())

    @property
    def total_seen_cards(self) -> int:
        return sum(self.seen_this_round.values())

    @property
    def remaining_deck(self) -> Counter:
        """Return multiset of cards still undrawn in the deck for this round."""
        rem = Counter()
        for card, total_cnt in self.run_deck.items():
            left = total_cnt - self.seen_this_round.get(card, 0)
            if left > 0:
                rem[card] = left
        return rem

    @property
    def total_remaining_cards(self) -> int:
        return sum(self.remaining_deck.values())

    def suit_remaining_counts(self) -> Dict[str, int]:
        rem = self.remaining_deck
        return {s: sum(cnt for c, cnt in rem.items() if c.suit == s) for s in SUITS}

    def rank_remaining_counts(self) -> Dict[str, int]:
        rem = self.remaining_deck
        return {r: sum(cnt for c, cnt in rem.items() if c.rank == r) for r in RANKS}

    @property
    def selected_cards(self) -> List[Card]:
        """Return the subset of cards currently raised/selected in hand."""
        return [c for c, sel in zip(self.current_hand, self.selected_flags) if sel]

    def update_from_detection(
        self,
        detected_cards: List[Card],
        bypass_stability: bool = False,
        selected_flags: Optional[List[bool]] = None,
    ) -> bool:
        """Process a frame's detected cards. Returns True if state changed."""
        if not detected_cards:
            # Don't wipe current hand if screen briefly transitions (animation / menu)
            self._candidate_hand_key = None
            self._candidate_streak = 0
            return False

        flags = list(selected_flags) if selected_flags is not None and len(selected_flags) == len(detected_cards) else [False] * len(detected_cards)

        # Order-insensitive multiset signature for stability (so clicking Sort or Selecting cards doesn't flicker)
        hand_key = tuple(sorted(c.id for c in detected_cards))

        if not bypass_stability:
            if hand_key == self._candidate_hand_key:
                self._candidate_streak += 1
            else:
                self._candidate_hand_key = hand_key
                self._candidate_streak = 1
                return False

            if self._candidate_streak < self.required_streak:
                return False

        # Already committed this exact hand multiset? Just update display order / selected highlight immediately!
        curr_counts = Counter(detected_cards)
        if curr_counts == self._prev_hand_counts:
            order_changed = [c.id for c in detected_cards] != [c.id for c in self.current_hand]
            sel_changed = flags != self.selected_flags
            if order_changed or sel_changed:
                self.current_hand = list(detected_cards)
                self.selected_flags = flags
                return True
            return False

        # Compute newly drawn cards relative to previous stable hand
        added_cards: List[Card] = []
        auto_duped: List[Card] = []

        for card, cnt in curr_counts.items():
            # Auto-adapt if game permanently added a duplicate card the user didn't enter yet
            if cnt > self.run_deck.get(card, 0):
                self.run_deck[card] = cnt
                auto_duped.append(card)

            prev_cnt = self._prev_hand_counts.get(card, 0)
            delta = cnt - prev_cnt
            if delta > 0:
                new_seen = min(self.run_deck[card], self.seen_this_round.get(card, 0) + delta)
                actual_inc = new_seen - self.seen_this_round.get(card, 0)
                if actual_inc > 0:
                    self.seen_this_round[card] = new_seen
                    added_cards.extend([card] * actual_inc)

        self.current_hand = list(detected_cards)
        self.selected_flags = flags
        self._prev_hand_counts = curr_counts
        self._awaiting_new_hand = False

        if auto_duped:
            dup_str = ", ".join(c.short for c in auto_duped)
            self.last_event = f"Tự cập nhật bản sao mới trong bộ: {dup_str}"
        elif added_cards:
            add_str = " ".join(c.short for c in added_cards)
            self.last_event = f"Đã rút thêm {len(added_cards)} lá: {add_str}"
        else:
            self.last_event = f"Cập nhật tay bài ({len(detected_cards)} lá)"

        return True

    def handle_banner(self, banner: Optional[str]) -> bool:
        """Automatically reset round when 'Round Start' or 'Success' banner is detected.

        Prevents double-resetting across Success -> Table Service -> Round Start transitions.
        Returns True if UI state changed.
        """
        if not self.auto_reset_enabled or banner not in ("round_start", "round_end"):
            return False

        if self.total_seen_cards > 0:
            self.seen_this_round.clear()
            self.current_hand.clear()
            self.selected_flags.clear()
            self._prev_hand_counts.clear()
            self._candidate_hand_key = None
            self._candidate_streak = 0
            self.round_number += 1
            self._awaiting_new_hand = True

            if banner == "round_end":
                self.last_event = (
                    f"Tự làm mới (Success) → Chuẩn bị Lượt {self.round_number} "
                    f"({self.total_run_cards} lá)"
                )
            else:
                self.last_event = (
                    f"Tự làm mới (Round Start) → Lượt {self.round_number} "
                    f"({self.total_run_cards} lá)"
                )
            return True

        # Already at 0 seen cards (e.g. fresh start before Round 1, or already reset on Success)
        if banner == "round_start" and not self._awaiting_new_hand:
            self._awaiting_new_hand = True
            self.last_event = f"Phát hiện Round Start — Sẵn sàng Lượt {self.round_number}!"
            return True

        return False

    def new_round(self) -> None:
        """Start a new round: return all cards to the current (possibly modified) run deck."""
        self.seen_this_round.clear()
        self.current_hand.clear()
        self.selected_flags.clear()
        self._prev_hand_counts.clear()
        self._candidate_hand_key = None
        self._candidate_streak = 0
        self._awaiting_new_hand = True
        self.round_number += 1
        self.last_event = f"Bắt đầu Lượt {self.round_number} — Đã hồi toàn bộ {self.total_run_cards} lá về bộ!"

    def new_run(self) -> None:
        """Start a completely new run: restore standard 52-card deck and Level 1 hand scores."""
        self.run_deck = Counter(standard_deck())
        self.seen_this_round.clear()
        self.current_hand.clear()
        self.selected_flags.clear()
        self._prev_hand_counts.clear()
        self._candidate_hand_key = None
        self._candidate_streak = 0
        self._awaiting_new_hand = False
        self.hand_scores = dict(DEFAULT_HAND_SCORES)
        self.hand_levels = {h: 1 for h in HAND_PRIORITY}
        self.round_number = 1
        self.last_event = "Bắt đầu Ván mới — Bộ bài chuẩn 52 lá & điểm Level 1!"

    def toggle_seen_manual(self, card: Card) -> None:
        """Manually cycle a card's seen/drawn count in the current round."""
        total = self.run_deck.get(card, 0)
        if total <= 0:
            return
        cur = self.seen_this_round.get(card, 0)
        if cur < total:
            self.seen_this_round[card] = cur + 1
            self.last_event = f"Đánh dấu thủ công đã rút: {card.short}"
        else:
            self.seen_this_round[card] = 0
            self.last_event = f"Đánh dấu thủ công còn trong bộ: {card.short}"

    def modify_run_deck(self, card: Card, delta: int) -> None:
        """Permanently add (+1) or remove (-1) a card from the run deck (Wax Seals / Table Service)."""
        new_cnt = max(0, self.run_deck.get(card, 0) + delta)
        if new_cnt == 0:
            self.run_deck.pop(card, None)
            self.seen_this_round.pop(card, None)
        else:
            self.run_deck[card] = new_cnt
            if self.seen_this_round.get(card, 0) > new_cnt:
                self.seen_this_round[card] = new_cnt

        action = "Thêm vĩnh viễn" if delta > 0 else "Xóa vĩnh viễn"
        self.last_event = f"{action} {card.short} (hiện có {new_cnt} lá trong bộ)"

    @property
    def upgraded_hands_count(self) -> int:
        """Number of hand types currently upgraded above Level 1 defaults."""
        return sum(
            1 for h, vals in self.hand_scores.items()
            if vals != DEFAULT_HAND_SCORES.get(h) or self.hand_levels.get(h, 1) > 1
        )

    def update_hand_score(
        self,
        hand_type: str,
        base_chips: int,
        base_integrity: int,
        level: Optional[int] = None,
    ) -> None:
        """Update base Chips, Integrity, and optional Level for a hand type."""
        if hand_type in self.hand_scores:
            c_val = max(1, int(base_chips))
            i_val = max(1, int(base_integrity))
            self.hand_scores[hand_type] = (c_val, i_val)
            if level is not None:
                self.hand_levels[hand_type] = max(1, int(level))
            elif (c_val, i_val) == DEFAULT_HAND_SCORES[hand_type]:
                self.hand_levels[hand_type] = 1
            lvl = self.hand_levels.get(hand_type, 1)
            self.last_event = f"Cập nhật {hand_type} Lv.{lvl}: {c_val} × {i_val}"

    def apply_hand_levelup(
        self,
        hand_type: str,
        new_chips: int,
        new_integrity: int,
        level: Optional[int] = None,
        allow_overwrite: bool = True,
    ) -> bool:
        """Apply an automatically detected between-round Hand Level-Up buff.

        Sets the hand's base Chips, Integrity, and Level directly to the exact values displayed
        on the final post-upgrade screen (never adds an arbitrary delta, and handles
        repeated upgrades like Lv.1->Lv.2->Lv.3 as well as fresh runs cleanly).
        """
        if hand_type not in self.hand_scores:
            return False
        cur_chips, cur_integ = self.hand_scores[hand_type]
        cur_lvl = self.hand_levels.get(hand_type, 1)

        # Basic sanity bounds (values must be at least Level 1 base and within reasonable limits)
        base_c, base_i = DEFAULT_HAND_SCORES[hand_type]
        if new_chips < base_c or new_integrity < base_i:
            return False
        if new_chips > 99999 or new_integrity > 999:
            return False

        if not allow_overwrite:
            if new_chips < cur_chips or new_integrity < cur_integ:
                return False

        new_lvl = int(level) if (level is not None and level >= 1) else (
            1 if (new_chips, new_integrity) == (base_c, base_i)
            else (cur_lvl + 1 if (new_chips > cur_chips or new_integrity > cur_integ) else cur_lvl)
        )

        if new_chips == cur_chips and new_integrity == cur_integ and new_lvl == cur_lvl:
            return False

        self.hand_scores[hand_type] = (int(new_chips), int(new_integrity))
        self.hand_levels[hand_type] = new_lvl
        self.last_event = (
            f"⬆ Tự cập nhật Buff: {hand_type} Lv.{new_lvl} → {new_chips} × {new_integrity}!"
        )
        return True
