"""
Exact Tencent 欢乐斗地主 (Classic Happy DouDiZhu) Game Engine.

Features:
- Canonical 15-rank representation: 3..A (0..11), 2 (12), BJ/小王 (13), RJ/大王 (14).
- All 14 official Tencent hand types + PASS with exact dominance & kicker rules.
- Full Tencent 叫地主 / 抢地主 (Call / Grab Landlord) bidding state machine.
- 底牌 (3 bottom cards) reveal + 加倍 / 超级加倍 (Double / Super-Double x1/x2/x4).
- 炸弹 / 王炸 (Bomb / Rocket x2) & 春天 / 反春天 (Spring / Anti-Spring x2) multipliers.
- Built-in 记牌器 (exact remaining unseen cards per rank + played history).
- Zero-sum Tencent 欢乐豆 (ADP) scoring.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Tuple
import numpy as np

RANK_STR = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "BJ", "RJ"]
RANK_CN  = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "小王", "大王"]
FULL_DECK_COUNTS = np.array([4]*13 + [1, 1], dtype=np.int8)

# Official Tencent Hand Types
PASS          = 0
SINGLE        = 1   # 单张
PAIR          = 2   # 对子
TRIPLE        = 3   # 三不带
TRIPLE_1      = 4   # 三带一
TRIPLE_2      = 5   # 三带二
STRAIGHT      = 6   # 顺子 (>=5)
PAIR_STRAIGHT = 7   # 连对 (>=3)
AIRPLANE      = 8   # 飞机不带 (>=2)
AIRPLANE_1    = 9   # 飞机带单翅膀
AIRPLANE_2    = 10  # 飞机带双翅膀
FOUR_2_SINGLE = 11  # 四带二单 (NOT a bomb!)
FOUR_2_PAIR   = 12  # 四带两对 (NOT a bomb!)
BOMB          = 13  # 炸弹 (x2)
ROCKET        = 14  # 王炸 (x2)

TYPE_NAME = {
    PASS: "PASS", SINGLE: "SINGLE", PAIR: "PAIR", TRIPLE: "TRIPLE",
    TRIPLE_1: "3+1", TRIPLE_2: "3+2", STRAIGHT: "STRAIGHT",
    PAIR_STRAIGHT: "PAIRS", AIRPLANE: "PLANE", AIRPLANE_1: "PLANE+1",
    AIRPLANE_2: "PLANE+2", FOUR_2_SINGLE: "4+1+1", FOUR_2_PAIR: "4+2+2",
    BOMB: "BOMB", ROCKET: "ROCKET",
}

@dataclass(frozen=True, slots=True)
class Move:
    mtype: int                 # 0..14
    rank: int                  # main rank (lowest rank for chains, -1 for PASS, 14 for ROCKET)
    length: int                # chain length (1 for singles/pairs/triples/bombs, >=5 straight, >=3 pair_straight, >=2 plane)
    cards: Tuple[int, ...]     # sorted tuple of rank indices (empty for PASS)

    def pretty(self) -> str:
        if self.mtype == PASS:
            return "过(PASS)"
        s = "".join(RANK_STR[r] if r < 13 else ("[" + RANK_STR[r] + "]") for r in self.cards)
        return f"{TYPE_NAME[self.mtype]}:{s}"

PASS_MOVE = Move(PASS, -1, 0, ())
ROCKET_MOVE = Move(ROCKET, 14, 1, (13, 14))


def move_to_vec(move: Move) -> np.ndarray:
    v = np.zeros(15, dtype=np.int8)
    for r in move.cards:
        v[r] += 1
    return v


def can_beat(move: Move, prev: Optional[Move]) -> bool:
    """Return True if `move` legally beats `prev` (where prev=None means free lead)."""
    if prev is None or prev.mtype == PASS:
        return move.mtype != PASS
    if move.mtype == PASS:
        return True
    if prev.mtype == ROCKET:
        return False
    if move.mtype == ROCKET:
        return True
    if move.mtype == BOMB:
        return prev.mtype != BOMB or move.rank > prev.rank
    if prev.mtype == BOMB:
        return False
    return move.mtype == prev.mtype and move.length == prev.length and move.rank > prev.rank


def _gen_k_singles(counts: np.ndarray, k: int, forbidden: set) -> List[Tuple[int, ...]]:
    """Generate distinct sorted multiset combinations of `k` single kickers from `counts` excluding `forbidden` ranks."""
    # Allow up to min(cnt, 2) per rank (or 3 if cnt==3, never a 4-of-a-kind bomb as kickers),
    # and never include both Jokers (13, 14) together as kickers (since that's a Rocket).
    avail = []
    for r in range(15):
        if r in forbidden:
            continue
        c = int(counts[r])
        if c > 0:
            avail.append((r, min(c, 3)))
    res: List[Tuple[int, ...]] = []
    cur: List[int] = []

    def dfs(idx: int, rem: int):
        if rem == 0:
            if not (13 in cur and 14 in cur):
                res.append(tuple(cur))
            return
        if idx >= len(avail):
            return
        r, max_c = avail[idx]
        # Prune if not enough cards left
        # Option: take t copies of rank r (0..min(rem, max_c))
        for t in range(min(rem, max_c), -1, -1):
            if t > 0:
                cur.extend([r] * t)
            dfs(idx + 1, rem - t)
            if t > 0:
                del cur[-t:]

    dfs(0, k)
    return res


def _gen_k_pairs(counts: np.ndarray, k: int, forbidden: set) -> List[Tuple[int, ...]]:
    """Generate distinct sorted combinations of `k` pairs from `counts` excluding `forbidden` ranks."""
    pair_ranks = []
    for r in range(13):  # Jokers cannot form pairs
        if r in forbidden:
            continue
        p = int(counts[r]) // 2
        if p > 0:
            pair_ranks.append((r, p))
    res: List[Tuple[int, ...]] = []
    cur: List[int] = []

    def dfs(idx: int, rem: int):
        if rem == 0:
            res.append(tuple(cur))
            return
        if idx >= len(pair_ranks):
            return
        r, max_p = pair_ranks[idx]
        for t in range(min(rem, max_p), -1, -1):
            if t > 0:
                cur.extend([r, r] * t)
            dfs(idx + 1, rem - t)
            if t > 0:
                del cur[-2 * t:]

    dfs(0, k)
    return res


def generate_legal_moves(hand: np.ndarray, prev: Optional[Move] = None) -> List[Move]:
    """
    Generate ALL legal Tencent 欢乐斗地主 moves from `hand` (int8[15]) given `prev` move.
    If `prev` is None (free lead), generates every legal opening combination (no PASS).
    If `prev` is a Move, generates PASS + all moves that strictly beat `prev`.
    """
    moves: List[Move] = []
    c = hand

    # Helper to append bombs & rocket
    def add_bombs(min_bomb_rank: int = -1):
        for r in range(min_bomb_rank + 1, 13):
            if c[r] == 4:
                moves.append(Move(BOMB, r, 1, (r, r, r, r)))
        if c[13] == 1 and c[14] == 1:
            moves.append(ROCKET_MOVE)

    # ---- RESPONDING TO A PREVIOUS PLAY ----
    if prev is not None and prev.mtype != PASS:
        moves.append(PASS_MOVE)
        pt = prev.mtype
        pr = prev.rank
        pl = prev.length

        if pt == ROCKET:
            return moves

        if pt == BOMB:
            add_bombs(min_bomb_rank=pr)
            return moves

        if pt == SINGLE:
            for r in range(pr + 1, 15):
                if c[r] >= 1:
                    moves.append(Move(SINGLE, r, 1, (r,)))

        elif pt == PAIR:
            for r in range(pr + 1, 13):
                if c[r] >= 2:
                    moves.append(Move(PAIR, r, 1, (r, r)))

        elif pt == TRIPLE:
            for r in range(pr + 1, 13):
                if c[r] >= 3:
                    moves.append(Move(TRIPLE, r, 1, (r, r, r)))

        elif pt == TRIPLE_1:
            for r in range(pr + 1, 13):
                if c[r] >= 3:
                    for k in range(15):
                        if k != r and c[k] >= 1:
                            cards = tuple(sorted((r, r, r, k)))
                            moves.append(Move(TRIPLE_1, r, 1, cards))

        elif pt == TRIPLE_2:
            for r in range(pr + 1, 13):
                if c[r] >= 3:
                    for k in range(13):
                        if k != r and c[k] >= 2:
                            cards = tuple(sorted((r, r, r, k, k)))
                            moves.append(Move(TRIPLE_2, r, 1, cards))

        elif pt == STRAIGHT:
            for start in range(pr + 1, 12 - pl + 1):
                if np.all(c[start:start + pl] >= 1):
                    moves.append(Move(STRAIGHT, start, pl, tuple(range(start, start + pl))))

        elif pt == PAIR_STRAIGHT:
            for start in range(pr + 1, 12 - pl + 1):
                if np.all(c[start:start + pl] >= 2):
                    cards = tuple(r for r in range(start, start + pl) for _ in range(2))
                    moves.append(Move(PAIR_STRAIGHT, start, pl, cards))

        elif pt == AIRPLANE:
            for start in range(pr + 1, 12 - pl + 1):
                if np.all(c[start:start + pl] >= 3):
                    cards = tuple(r for r in range(start, start + pl) for _ in range(3))
                    moves.append(Move(AIRPLANE, start, pl, cards))

        elif pt == AIRPLANE_1:
            for start in range(pr + 1, 12 - pl + 1):
                if np.all(c[start:start + pl] >= 3):
                    forb = set(range(start, start + pl))
                    base = [r for r in range(start, start + pl) for _ in range(3)]
                    for kick in _gen_k_singles(c, pl, forb):
                        moves.append(Move(AIRPLANE_1, start, pl, tuple(sorted(base + list(kick)))))

        elif pt == AIRPLANE_2:
            for start in range(pr + 1, 12 - pl + 1):
                if np.all(c[start:start + pl] >= 3):
                    forb = set(range(start, start + pl))
                    base = [r for r in range(start, start + pl) for _ in range(3)]
                    for kick in _gen_k_pairs(c, pl, forb):
                        moves.append(Move(AIRPLANE_2, start, pl, tuple(sorted(base + list(kick)))))

        elif pt == FOUR_2_SINGLE:
            for r in range(pr + 1, 13):
                if c[r] == 4:
                    base = [r, r, r, r]
                    for kick in _gen_k_singles(c, 2, {r}):
                        moves.append(Move(FOUR_2_SINGLE, r, 1, tuple(sorted(base + list(kick)))))

        elif pt == FOUR_2_PAIR:
            for r in range(pr + 1, 13):
                if c[r] == 4:
                    base = [r, r, r, r]
                    for kick in _gen_k_pairs(c, 2, {r}):
                        moves.append(Move(FOUR_2_PAIR, r, 1, tuple(sorted(base + list(kick)))))

        add_bombs(min_bomb_rank=-1)
        return moves

    # ---- FREE LEAD (OPENING PLAY) ----
    # 1. Singles, Pairs, Triples, 3+1, 3+2, Bombs, 4+2s, 4+2p
    for r in range(15):
        cnt = int(c[r])
        if cnt >= 1:
            moves.append(Move(SINGLE, r, 1, (r,)))
        if cnt >= 2 and r < 13:
            moves.append(Move(PAIR, r, 1, (r, r)))
        if cnt >= 3 and r < 13:
            moves.append(Move(TRIPLE, r, 1, (r, r, r)))
            for k in range(15):
                if k != r and c[k] >= 1:
                    moves.append(Move(TRIPLE_1, r, 1, tuple(sorted((r, r, r, k)))))
            for k in range(13):
                if k != r and c[k] >= 2:
                    moves.append(Move(TRIPLE_2, r, 1, tuple(sorted((r, r, r, k, k)))))
        if cnt == 4 and r < 13:
            moves.append(Move(BOMB, r, 1, (r, r, r, r)))
            base = [r, r, r, r]
            for kick in _gen_k_singles(c, 2, {r}):
                moves.append(Move(FOUR_2_SINGLE, r, 1, tuple(sorted(base + list(kick)))))
            for kick in _gen_k_pairs(c, 2, {r}):
                moves.append(Move(FOUR_2_PAIR, r, 1, tuple(sorted(base + list(kick)))))

    # 2. Rocket
    if c[13] == 1 and c[14] == 1:
        moves.append(ROCKET_MOVE)

    # 3. Straights (len 5..12 in 0..11)
    for start in range(8):
        if c[start] < 1:
            continue
        end = start
        while end < 12 and c[end] >= 1:
            end += 1
            L = end - start
            if L >= 5:
                moves.append(Move(STRAIGHT, start, L, tuple(range(start, end))))

    # 4. Pair Straights (len 3..10 in 0..11)
    for start in range(10):
        if c[start] < 2:
            continue
        end = start
        while end < 12 and c[end] >= 2:
            end += 1
            L = end - start
            if L >= 3:
                cards = tuple(r for r in range(start, end) for _ in range(2))
                moves.append(Move(PAIR_STRAIGHT, start, L, cards))

    # 5. Airplanes (len 2..6 in 0..11) + wings
    for start in range(11):
        if c[start] < 3:
            continue
        end = start
        while end < 12 and c[end] >= 3:
            end += 1
            L = end - start
            if L >= 2:
                base = [r for r in range(start, end) for _ in range(3)]
                moves.append(Move(AIRPLANE, start, L, tuple(base)))
                forb = set(range(start, end))
                for kick in _gen_k_singles(c, L, forb):
                    moves.append(Move(AIRPLANE_1, start, L, tuple(sorted(base + list(kick)))))
                for kick in _gen_k_pairs(c, L, forb):
                    moves.append(Move(AIRPLANE_2, start, L, tuple(sorted(base + list(kick)))))

    return moves


class TencentDouDiZhuEnv:
    """
    Full Tencent 欢乐斗地主 (Classic Mode) Environment.

    Phases:
      - "CALL":   叫地主 (actions: 0=不叫, 1=叫地主)
      - "GRAB":   抢地主 (actions: 0=不抢, 1=抢地主 [x2])
      - "DOUBLE": 加倍   (actions: 1=不加倍, 2=加倍, 4=超级加倍)
      - "PLAY":   出牌   (actions: Move from generate_legal_moves)
      - "DONE":   结算   (scores[3], spring/anti-spring, multipliers)

    Seat indices are 0, 1, 2 clockwise.
    Once Landlord is assigned, role names are:
      - "landlord"      : landlord_seat
      - "landlord_down" : (landlord_seat + 1) % 3  (地主下家)
      - "landlord_up"   : (landlord_seat + 2) % 3  (地主上家)
    """

    def __init__(self, seed: Optional[int] = None, base_stake: int = 1):
        self.rng = np.random.default_rng(seed)
        self.base_stake = base_stake
        self.reset()

    def reset(self, seed: Optional[int] = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._redeal_count = 0
        self._deal()
        return self.get_obs()

    def _deal(self):
        deck = np.repeat(np.arange(15, dtype=np.int8), FULL_DECK_COUNTS)
        self.rng.shuffle(deck)
        self.hands = [np.zeros(15, dtype=np.int8) for _ in range(3)]
        for p in range(3):
            for card in deck[p * 17:(p + 1) * 17]:
                self.hands[p][card] += 1
        self.bottom = np.zeros(15, dtype=np.int8)
        for card in deck[51:54]:
            self.bottom[card] += 1
        self.bottom_revealed = False

        # Bidding state (Tencent 叫地主 -> 抢地主)
        self.phase = "CALL"
        self.first_bidder = int(self.rng.integers(0, 3))
        self.current_player = self.first_bidder
        self.call_turns = 0
        self.caller = -1
        self.last_bidder = -1
        self.grab_queue: List[int] = []
        self.n_grabs = 0
        self.bid_history: List[Tuple[int, str, int]] = []  # (seat, "CALL"/"GRAB", 0/1)

        # Doubling state
        self.landlord = -1
        self.double_mult = [1, 1, 1]  # 1, 2, or 4 per seat
        self.double_queue: List[int] = []

        # Play state
        self.played_by_seat = [np.zeros(15, dtype=np.int8) for _ in range(3)]
        self.played_total = np.zeros(15, dtype=np.int8)
        self.move_history: List[Tuple[int, Move]] = []
        self.last_non_pass: Optional[Move] = None
        self.last_non_pass_seat: int = -1
        self.consecutive_passes = 0
        self.n_bombs = 0
        self.play_counts = [0, 0, 0]  # non-pass plays per seat (for 春天 / 反春天!)

        # Terminal state
        self.winner_seat = -1
        self.landlord_won = False
        self.spring_type = "NONE"  # "NONE", "SPRING" (春天), "ANTI_SPRING" (反春天)
        self.scores = np.zeros(3, dtype=np.float64)

    def role_of(self, seat: int) -> str:
        if self.landlord == -1:
            return "unknown"
        if seat == self.landlord:
            return "landlord"
        if seat == (self.landlord + 1) % 3:
            return "landlord_down"
        return "landlord_up"

    def seat_of_role(self, role: str) -> int:
        if role == "landlord":
            return self.landlord
        if role == "landlord_down":
            return (self.landlord + 1) % 3
        return (self.landlord + 2) % 3

    def base_multiplier(self) -> int:
        spring_m = 2 if self.spring_type != "NONE" else 1
        return self.base_stake * (2 ** self.n_grabs) * (2 ** self.n_bombs) * spring_m

    def card_counter(self, seat: int) -> np.ndarray:
        """记牌器: Exact counts of remaining cards held by the OTHER TWO players."""
        return FULL_DECK_COUNTS - self.played_total - self.hands[seat]

    def legal_actions(self):
        if self.phase in ("CALL", "GRAB"):
            return [0, 1]
        if self.phase == "DOUBLE":
            return [1, 2, 4]
        if self.phase == "PLAY":
            prev = None if self.last_non_pass is None else self.last_non_pass
            return generate_legal_moves(self.hands[self.current_player], prev)
        return []

    def _start_double_phase(self, landlord_seat: int):
        self.landlord = landlord_seat
        self.hands[landlord_seat] += self.bottom
        self.bottom_revealed = True
        self.phase = "DOUBLE"
        # Farmers decide doubling first, then Landlord (official Tencent order)
        self.double_queue = [(landlord_seat + 1) % 3, (landlord_seat + 2) % 3, landlord_seat]
        self.current_player = self.double_queue.pop(0)

    def step(self, action) -> Tuple[dict, bool]:
        """Advance the Tencent DouDiZhu state machine by one action. Returns (obs, done)."""
        p = self.current_player

        if self.phase == "CALL":
            act = int(action)
            assert act in (0, 1)
            self.bid_history.append((p, "CALL", act))
            self.call_turns += 1
            if act == 1:
                self.caller = p
                self.last_bidder = p
                self.phase = "GRAB"
                self.grab_queue = [(p + 1) % 3, (p + 2) % 3]
                self.current_player = self.grab_queue.pop(0)
            else:
                if self.call_turns >= 3:
                    # All 3 passed -> redeal (force first_bidder after 3 redeals to prevent infinite loops)
                    self._redeal_count += 1
                    if self._redeal_count >= 3:
                        self._start_double_phase(self.first_bidder)
                    else:
                        self._deal()
                else:
                    self.current_player = (p + 1) % 3
            return self.get_obs(), False

        if self.phase == "GRAB":
            act = int(action)
            assert act in (0, 1)
            self.bid_history.append((p, "GRAB", act))
            if act == 1:
                self.n_grabs += 1
                self.last_bidder = p
            if self.grab_queue:
                self.current_player = self.grab_queue.pop(0)
            else:
                # If caller hasn't had their final re-grab turn AND at least one other player grabbed
                if p != self.caller and self.n_grabs > 0:
                    self.current_player = self.caller
                else:
                    self._start_double_phase(self.last_bidder)
            return self.get_obs(), False

        if self.phase == "DOUBLE":
            act = int(action)
            assert act in (1, 2, 4)
            self.double_mult[p] = act
            if self.double_queue:
                self.current_player = self.double_queue.pop(0)
            else:
                self.phase = "PLAY"
                self.current_player = self.landlord
            return self.get_obs(), False

        if self.phase == "PLAY":
            move: Move = action
            assert can_beat(move, self.last_non_pass), f"Illegal move {move} over {self.last_non_pass}"
            self.move_history.append((p, move))

            if move.mtype == PASS:
                self.consecutive_passes += 1
                if self.consecutive_passes >= 2:
                    self.last_non_pass = None
                    self.last_non_pass_seat = -1
                    self.consecutive_passes = 0
            else:
                # Apply cards
                for r in move.cards:
                    self.hands[p][r] -= 1
                    assert self.hands[p][r] >= 0, f"Card underflow on rank {r}"
                    self.played_by_seat[p][r] += 1
                    self.played_total[r] += 1
                self.play_counts[p] += 1
                if move.mtype in (BOMB, ROCKET):
                    self.n_bombs += 1
                self.last_non_pass = move
                self.last_non_pass_seat = p
                self.consecutive_passes = 0

                # Check win!
                if int(self.hands[p].sum()) == 0:
                    self._finish_game(p)
                    return self.get_obs(), True

            self.current_player = (p + 1) % 3
            return self.get_obs(), False

        raise RuntimeError(f"step() called in terminal phase {self.phase}")

    def _finish_game(self, winner: int):
        self.phase = "DONE"
        self.winner_seat = winner
        self.landlord_won = (winner == self.landlord)
        down = (self.landlord + 1) % 3
        up   = (self.landlord + 2) % 3

        # Official Tencent 春天 / 反春天 check:
        if self.landlord_won and (self.play_counts[down] == 0 and self.play_counts[up] == 0):
            self.spring_type = "SPRING"
        elif (not self.landlord_won) and self.play_counts[self.landlord] <= 1:
            self.spring_type = "ANTI_SPRING"
        else:
            self.spring_type = "NONE"

        bm = float(self.base_multiplier())
        ld_d = float(self.double_mult[self.landlord])
        s_down = bm * ld_d * float(self.double_mult[down])
        s_up   = bm * ld_d * float(self.double_mult[up])
        if self.landlord_won:
            self.scores[down] = -s_down
            self.scores[up]   = -s_up
            self.scores[self.landlord] = s_down + s_up
        else:
            self.scores[down] = s_down
            self.scores[up]   = s_up
            self.scores[self.landlord] = -(s_down + s_up)

    def get_obs(self) -> dict:
        p = self.current_player
        return {
            "phase": self.phase,
            "seat": p,
            "role": self.role_of(p),
            "hand": self.hands[p].copy(),
            "bottom": self.bottom.copy() if self.bottom_revealed else np.zeros(15, dtype=np.int8),
            "bottom_revealed": self.bottom_revealed,
            "card_counter": self.card_counter(p),  # 记牌器!
            "played_by_seat": [x.copy() for x in self.played_by_seat],
            "cards_left": [int(h.sum()) for h in self.hands],
            "last_move": self.last_non_pass,
            "last_move_seat": self.last_non_pass_seat,
            "move_history": self.move_history[-15:],
            "landlord": self.landlord,
            "n_grabs": self.n_grabs,
            "n_bombs": self.n_bombs,
            "double_mult": list(self.double_mult),
            "base_mult": self.base_multiplier(),
            "spring_type": self.spring_type,
            "scores": self.scores.copy(),
            "legal_actions": self.legal_actions(),
        }
