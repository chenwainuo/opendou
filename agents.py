"""
Baseline & Strong Tactical Agents for Tencent 欢乐斗地主:
  - RandomAgent
  - GreedyAgent
  - TencentHeuristicAgent (hand decomposition, lethal check, farmer cooperation, Tencent bidding/doubling)
"""
from __future__ import annotations
from typing import Optional
import numpy as np
from engine import (
    Move, PASS, SINGLE, PAIR, TRIPLE, TRIPLE_1, TRIPLE_2, STRAIGHT,
    PAIR_STRAIGHT, AIRPLANE, AIRPLANE_1, AIRPLANE_2, FOUR_2_SINGLE,
    FOUR_2_PAIR, BOMB, ROCKET, PASS_MOVE,
)


def decompose_hand_stats(hand: np.ndarray) -> tuple[int, float, int]:
    """
    Fast O(15) greedy hand decomposition returning:
      (turns_to_out, control_score, n_bombs_rockets)
    Used by TencentHeuristicAgent for both bidding and move evaluation.
    """
    c = hand.copy()
    total_cards = int(c.sum())
    if total_cards == 0:
        return 0, 20.0, 0

    turns = 0
    control = 0.0
    n_bombs = 0

    # 1. Rocket
    if c[13] == 1 and c[14] == 1:
        c[13] = 0; c[14] = 0
        turns += 1
        control += 7.5
        n_bombs += 1

    # 2. Bombs
    for r in range(13):
        if c[r] == 4:
            c[r] = 0
            turns += 1
            control += 5.5 + 0.15 * r
            n_bombs += 1

    # 3. Extract greedy longest straights (>=5 in 0..11) where removing reduces turns
    while True:
        best_s, best_l = -1, 0
        i = 0
        while i < 12:
            if c[i] >= 1:
                j = i
                while j < 12 and c[j] >= 1:
                    j += 1
                if j - i >= 5 and (j - i) > best_l:
                    best_s, best_l = i, j - i
                i = j
            else:
                i += 1
        if best_l >= 5:
            c[best_s:best_s + best_l] -= 1
            turns += 1
            if best_s + best_l >= 11:
                control += 1.0
        else:
            break

    # 4. Extract pair straights (>=3 in 0..11)
    while True:
        best_s, best_l = -1, 0
        i = 0
        while i < 12:
            if c[i] >= 2:
                j = i
                while j < 12 and c[j] >= 2:
                    j += 1
                if j - i >= 3 and (j - i) > best_l:
                    best_s, best_l = i, j - i
                i = j
            else:
                i += 1
        if best_l >= 3:
            c[best_s:best_s + best_l] -= 2
            turns += 1
            if best_s + best_l >= 11:
                control += 1.0
        else:
            break

    # 5. Count remaining triples, pairs, singles (each triple absorbs 1 single/pair kicker!)
    triples = int(np.sum(c[:13] == 3))
    pairs = int(np.sum(c[:13] == 2))
    singles = int(np.sum(c == 1))

    # High control cards (RJ, BJ, 2s, As)
    if c[14] == 1: control += 4.2
    if c[13] == 1: control += 3.2
    control += float(c[12]) * 2.2
    control += float(c[11]) * 0.9
    control += float(c[10]) * 0.35

    # Triples carry singles/pairs as free wings
    free_wings = triples
    rem_singles = max(0, singles - free_wings)
    leftover_wings = max(0, free_wings - singles)
    rem_pairs = max(0, pairs - leftover_wings)

    turns += triples + rem_pairs + rem_singles
    return turns, control, n_bombs


def hand_strength(hand: np.ndarray) -> float:
    """Scalar strength score for a hand (higher = stronger)."""
    turns, control, n_bombs = decompose_hand_stats(hand)
    low_singles = int(np.sum(hand[:7] == 1))
    return control * 2.2 + n_bombs * 3.5 - turns * 2.8 - low_singles * 0.35


class BaseAgent:
    name: str = "Base"
    def act(self, obs: dict):
        raise NotImplementedError


class RandomAgent(BaseAgent):
    def __init__(self, seed: int = 0):
        self.name = "Random"
        self.rng = np.random.default_rng(seed)

    def act(self, obs: dict):
        acts = obs["legal_actions"]
        return acts[int(self.rng.integers(0, len(acts)))]


class GreedyAgent(BaseAgent):
    """Simple baseline: bids moderately, plays smallest legal non-bomb move."""
    def __init__(self):
        self.name = "Greedy"

    def act(self, obs: dict):
        phase = obs["phase"]
        acts = obs["legal_actions"]
        if phase in ("CALL", "GRAB"):
            s = hand_strength(obs["hand"])
            return 1 if s > (1.5 if phase == "CALL" else 4.5) else 0
        if phase == "DOUBLE":
            return 1
        # PLAY
        hand_n = int(obs["hand"].sum())
        for m in acts:
            if m.mtype != PASS and len(m.cards) == hand_n:
                return m
        non_pass = [m for m in acts if m.mtype != PASS]
        non_bomb = [m for m in non_pass if m.mtype not in (BOMB, ROCKET)]
        if non_bomb:
            # Prefer longest combo, then lowest rank
            non_bomb.sort(key=lambda m: (-len(m.cards), m.rank))
            return non_bomb[0]
        if PASS_MOVE in acts:
            return PASS_MOVE
        return non_pass[0]


class TencentHeuristicAgent(BaseAgent):
    """
    Strong Tencent 欢乐斗地主 tactical heuristic bot:
      - Optimal hand decomposition evaluation
      - Instant 1-move lethal & bomb-setup detection
      - Role-aware Farmer cooperation (地主上家 守门员 / 地主下家 配合)
      - Urgent blocking when opponent has <= 2 cards
      - Calibrated Tencent 叫地主 / 抢地主 / 加倍 / 超级加倍 policy
    """
    def __init__(self, name: str = "Heuristic"):
        self.name = name

    def act(self, obs: dict):
        phase = obs["phase"]
        hand = obs["hand"]
        acts = obs["legal_actions"]

        if phase == "CALL":
            return 1 if hand_strength(hand) >= 0.5 else 0
        if phase == "GRAB":
            thresh = 3.5 + 2.0 * obs["n_grabs"]
            return 1 if hand_strength(hand) >= thresh else 0
        if phase == "DOUBLE":
            s = hand_strength(hand)
            if obs["role"] == "landlord":
                return 4 if s >= 10.0 else (2 if s >= 4.5 else 1)
            else:
                return 4 if s >= 9.0 else (2 if s >= 3.5 else 1)

        # ---- PLAY PHASE ----
        total_cards = int(hand.sum())
        seat = obs["seat"]
        role = obs["role"]
        landlord = obs["landlord"]
        last_move: Optional[Move] = obs["last_move"]
        last_seat: int = obs["last_move_seat"]
        cards_left = obs["cards_left"]

        # 1. Immediate win check!
        for m in acts:
            if m.mtype != PASS and len(m.cards) == total_cards:
                return m

        # Determine opponent danger & whether teammate currently holds lead
        is_farmer = (role != "landlord")
        teammate_has_lead = is_farmer and (last_seat != -1) and (last_seat != landlord) and (last_seat != seat)
        if is_farmer:
            teammate_seat = [s for s in range(3) if s != seat and s != landlord][0]
            opp_min_cards = cards_left[landlord]
            tm_cards = cards_left[teammate_seat]
        else:
            opp_min_cards = min(cards_left[(landlord + 1) % 3], cards_left[(landlord + 2) % 3])
            tm_cards = 99

        # 2. Farmer cooperation: don't waste cards overriding teammate when teammate has strong lead or low cards!
        if teammate_has_lead and last_move is not None and PASS_MOVE in acts:
            if tm_cards <= 3:
                return PASS_MOVE
            if last_move.mtype in (BOMB, ROCKET):
                return PASS_MOVE
            if last_move.mtype == SINGLE and last_move.rank >= 10:  # K, A, 2, Jokers
                return PASS_MOVE
            if last_move.mtype == PAIR and last_move.rank >= 9:     # QQ+
                return PASS_MOVE
            if last_move.mtype in (TRIPLE, TRIPLE_1, TRIPLE_2, STRAIGHT, PAIR_STRAIGHT, AIRPLANE, AIRPLANE_1, AIRPLANE_2) and last_move.rank >= 7:
                return PASS_MOVE

        # 3. Evaluate all legal moves using post-move hand strength + tactical bonuses
        base_turns, base_ctrl, base_bombs = decompose_hand_stats(hand)
        base_score = hand_strength(hand)

        best_move = acts[0]
        best_val = -1e9

        for m in acts:
            if m.mtype == PASS:
                val = base_score
                # Passing when opponent is about to win (<=2 cards) is heavily penalized!
                if not teammate_has_lead:
                    if opp_min_cards == 1:
                        val -= 14.0
                    elif opp_min_cards == 2:
                        val -= 7.5
                    elif opp_min_cards <= 4:
                        val -= 2.5
                else:
                    # Slight preference for letting teammate play unless we can shed cleanly
                    val += 1.6
                if val > best_val:
                    best_val, best_move = val, m
                continue

            # Compute remaining hand after playing m
            rem = hand.copy()
            for r in m.cards:
                rem[r] -= 1
            t_after, c_after, b_after = decompose_hand_stats(rem)
            val = hand_strength(rem)

            # Free lead vs responding
            is_lead = (last_move is None)
            if is_lead:
                # Shedding low multi-card combos (straights, airplanes, 3+1, pairs) is great!
                val += 0.35 * len(m.cards) - 0.12 * m.rank
                if m.mtype in (STRAIGHT, PAIR_STRAIGHT, AIRPLANE, AIRPLANE_1, AIRPLANE_2):
                    val += 1.2
                elif m.mtype in (TRIPLE_1, TRIPLE_2):
                    val += 0.7
                elif m.mtype in (BOMB, ROCKET):
                    # Only lead with bomb/rocket if it leads to a 1-turn finish!
                    val += 12.0 if t_after <= 1 else -9.0
                # Danger avoidance: if opponent has 1 card left, avoid leading low singles!
                if opp_min_cards == 1 and m.mtype == SINGLE and m.rank < 11:
                    val -= 6.5
                if opp_min_cards == 2 and m.mtype == PAIR and m.rank < 10:
                    val -= 4.0
                # If we are Landlord-Up (地主上家) and teammate has 1 card, feed them a small single!
                if is_farmer and tm_cards == 1 and m.mtype == SINGLE and m.rank <= 6:
                    val += 8.0
                if is_farmer and tm_cards == 2 and m.mtype == PAIR and m.rank <= 6:
                    val += 6.0
            else:
                # Responding to opponent/teammate
                # Prefer taking control without wasting bombs early
                if m.mtype in (BOMB, ROCKET):
                    if t_after <= 1:
                        val += 14.0  # Guaranteed 2-turn win!
                    elif opp_min_cards <= 3 and not teammate_has_lead:
                        val += 6.0   # Emergency stop!
                    elif t_after <= 2 and c_after >= 3.0:
                        val += 3.5
                    else:
                        val -= 8.5   # Save bomb!
                else:
                    # Reward reducing turns efficiently; slightly penalize spending high control cards early
                    turn_gain = base_turns - t_after
                    val += 1.2 * turn_gain
                    if opp_min_cards <= 2 and not teammate_has_lead:
                        val += 2.5 + 0.15 * m.rank  # Block aggressively with high cards!
                    else:
                        val -= 0.08 * m.rank
                    if teammate_has_lead:
                        val -= 1.5  # Don't steal from teammate unless hugely improving hand

            if val > best_val:
                best_val, best_move = val, m

        return best_move
