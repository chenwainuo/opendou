"""
DouZero-Style Deep Monte Carlo (DMC) Neural Architecture for Tencent 欢乐斗地主.

Includes:
- Fast thermometer card-count encoding (4 x 15 = 60 dims per card set)
- Complete Tencent context: my hand, 记牌器, played cards per seat, 底牌, last 6 moves, multipliers
- Fast Two-Tower + Bilinear Fusion ResNet (state tower runs ONCE per ply, action tower batches all K legal moves)
- 3 specialized role networks: landlord, landlord_down, landlord_up
- Dedicated BidDoubleNet for Tencent 叫地主 / 抢地主 / 加倍 / 超级加倍
"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine import Move, PASS, BOMB, ROCKET

# ---- Fast precomputed 5x4 thermometer lookup table for card counts 0..4 ----
_THERM_LUT = np.array([
    [0, 0, 0, 0],
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [1, 1, 1, 0],
    [1, 1, 1, 1],
], dtype=np.float32)

STATE_DIM = 60 * 7 + 60 * 6 + 34   # = 814
ACTION_DIM = 60 + 60 + 18          # = 138
BID_DIM = 60 * 2 + 12              # = 132


def encode_cards_60(counts: np.ndarray) -> np.ndarray:
    """Encode int8[15] card counts (0..4) into flat float32[60] thermometer vector."""
    return _THERM_LUT[counts].reshape(60)


def encode_move_60(move: Optional[Move]) -> np.ndarray:
    if move is None or move.mtype == PASS:
        return np.zeros(60, dtype=np.float32)
    c = np.zeros(15, dtype=np.int8)
    for r in move.cards:
        c[r] += 1
    return _THERM_LUT[c].reshape(60)


def encode_state(obs: dict) -> np.ndarray:
    """Encode a TencentDouDiZhu PLAY observation into float32[STATE_DIM]."""
    out = np.zeros(STATE_DIM, dtype=np.float32)
    seat = obs["seat"]
    nxt = (seat + 1) % 3
    prv = (seat + 2) % 3

    # 1. Seven 60-dim card planes (0..420)
    out[0:60]     = encode_cards_60(obs["hand"])
    out[60:120]   = encode_cards_60(obs["card_counter"])  # 记牌器!
    out[120:180]  = encode_cards_60(obs["played_by_seat"][seat])
    out[180:240]  = encode_cards_60(obs["played_by_seat"][nxt])
    out[240:300]  = encode_cards_60(obs["played_by_seat"][prv])
    out[300:360]  = encode_cards_60(obs["bottom"])
    out[360:420]  = encode_move_60(obs["last_move"])

    # 2. Last 6 moves history (420..780)
    hist = obs["move_history"]
    h_len = len(hist)
    for i in range(min(6, h_len)):
        _, mv = hist[h_len - 1 - i]
        base = 420 + i * 60
        out[base:base + 60] = encode_move_60(mv)

    # 3. Scalar & tactical context (780..814 = 34 dims)
    off = 780
    cl = obs["cards_left"]
    for idx, s_id in enumerate((seat, nxt, prv)):
        n = cl[s_id]
        out[off + idx * 4 + 0] = n / 20.0
        out[off + idx * 4 + 1] = 1.0 if n == 1 else 0.0
        out[off + idx * 4 + 2] = 1.0 if n == 2 else 0.0
        out[off + idx * 4 + 3] = 1.0 if n <= 4 else 0.0
    off += 12

    last_m = obs["last_move"]
    last_s = obs["last_move_seat"]
    landlord = obs["landlord"]
    is_farmer = (seat != landlord)
    tm_lead = 1.0 if (is_farmer and last_s != -1 and last_s != landlord and last_s != seat) else 0.0
    out[off] = tm_lead
    out[off + 1] = 1.0 if last_m is None else 0.0
    off += 2

    if last_m is not None:
        out[off + last_m.mtype] = 1.0
    off += 15

    # Tencent multiplier & doubling context (5 dims)
    out[off + 0] = min(obs["n_bombs"], 4) / 4.0
    out[off + 1] = min(obs["n_grabs"], 3) / 3.0
    out[off + 2] = min(math.log2(max(1, obs["base_mult"])), 6.0) / 6.0
    out[off + 3] = obs["double_mult"][seat] / 4.0
    opp_d = obs["double_mult"][landlord] if is_farmer else max(obs["double_mult"][nxt], obs["double_mult"][prv])
    out[off + 4] = opp_d / 4.0
    return out


def encode_actions_batch(hand: np.ndarray, moves: List[Move]) -> np.ndarray:
    """Vectorized encoding of K candidate legal moves into float32[K, ACTION_DIM]."""
    K = len(moves)
    out = np.zeros((K, ACTION_DIM), dtype=np.float32)
    hand_sum = int(hand.sum())
    hand_60 = _THERM_LUT[hand].reshape(60)

    for i, m in enumerate(moves):
        if m.mtype == PASS:
            out[i, 60:120] = hand_60
            out[i, 120 + PASS] = 1.0
            out[i, 135] = 1.0  # is_pass
        else:
            mc = np.zeros(15, dtype=np.int8)
            for r in m.cards:
                mc[r] += 1
            rem = hand - mc
            out[i, 0:60] = _THERM_LUT[mc].reshape(60)
            out[i, 60:120] = _THERM_LUT[rem].reshape(60)
            out[i, 120 + m.mtype] = 1.0
            out[i, 136] = len(m.cards) / 20.0
            if len(m.cards) == hand_sum:
                out[i, 137] = 1.0  # instant winning move!
    return out


def encode_bid_state(obs: dict) -> np.ndarray:
    """Encode Tencent CALL / GRAB / DOUBLE observation into float32[BID_DIM]."""
    out = np.zeros(BID_DIM, dtype=np.float32)
    out[0:60] = encode_cards_60(obs["hand"])
    out[60:120] = encode_cards_60(obs["bottom"])
    off = 120
    ph = obs["phase"]
    out[off + 0] = 1.0 if ph == "CALL" else 0.0
    out[off + 1] = 1.0 if ph == "GRAB" else 0.0
    out[off + 2] = 1.0 if ph == "DOUBLE" else 0.0
    out[off + 3] = 1.0 if obs["role"] == "landlord" else 0.0
    out[off + 4] = 1.0 if obs["role"] == "landlord_down" else 0.0
    out[off + 5] = 1.0 if obs["role"] == "landlord_up" else 0.0
    out[off + 6] = min(obs["n_grabs"], 3) / 3.0
    out[off + 7] = int(obs["hand"].sum()) / 20.0
    # Hand quick summary features (bombs, rocket, 2s, Aces)
    h = obs["hand"]
    out[off + 8] = float(np.sum(h[:13] == 4)) / 3.0
    out[off + 9] = 1.0 if (h[13] == 1 and h[14] == 1) else 0.0
    out[off + 10] = float(h[12]) / 4.0
    out[off + 11] = float(h[11]) / 4.0
    return out


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(F.silu(h))


class DouZeroNet(nn.Module):
    """
    Fast Action-Conditioned Two-Tower + Bilinear Fusion Q-Network.
    - State tower runs ONCE per decision state (O(1) per ply!)
    - Action tower & fusion head score all K legal actions in one batched pass.
    """
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM, hidden: int = 384):
        super().__init__()
        self.state_in = nn.Linear(state_dim, hidden)
        self.state_b1 = ResBlock(hidden)
        self.state_b2 = ResBlock(hidden)

        self.act_in = nn.Linear(action_dim, hidden)
        self.act_b1 = ResBlock(hidden)

        self.fuse_norm = nn.LayerNorm(hidden)
        self.fuse_b1 = ResBlock(hidden)
        self.fuse_b2 = ResBlock(hidden)
        self.head = nn.Linear(hidden, 1)

    def encode_state_emb(self, s: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.state_in(s))
        h = self.state_b1(h)
        return self.state_b2(h)

    def score_actions_from_emb(self, s_emb: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        s_emb: (B, H) or (1, H)
        a:     (B, A) or (K, A)
        Returns Q-values: (B,) or (K,)
        """
        a_emb = self.act_b1(F.silu(self.act_in(a)))
        h = self.fuse_norm(s_emb + a_emb + s_emb * a_emb)
        h = self.fuse_b1(h)
        h = self.fuse_b2(h)
        return self.head(h).squeeze(-1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Standard batched forward for training: s (B, S), a (B, A) -> Q (B,)."""
        s_emb = self.encode_state_emb(s)
        return self.score_actions_from_emb(s_emb, a)


class BidDoubleNet(nn.Module):
    """
    Tencent 欢乐斗地主 Bidding & Doubling Value Network.
    Predicts expected normalized ADP for each action:
      - CALL/GRAB head: 2 outputs [pass(0), call/grab(1)]
      - DOUBLE head:    3 outputs [x1, x2, x4]
    """
    def __init__(self, in_dim: int = BID_DIM, hidden: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            ResBlock(hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.bid_head = nn.Linear(hidden, 2)
        self.dbl_head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.bid_head(h), self.dbl_head(h)


class DouZeroAgent:
    """Inference wrapper holding the 3 role Q-networks + BidDoubleNet."""
    def __init__(self, hidden: int = 384, device: str = "cpu", name: str = "DouZero-DMC"):
        self.name = name
        self.device = torch.device(device)
        self.nets = {
            "landlord":      DouZeroNet(hidden=hidden).to(self.device),
            "landlord_down": DouZeroNet(hidden=hidden).to(self.device),
            "landlord_up":   DouZeroNet(hidden=hidden).to(self.device),
        }
        self.bid_net = BidDoubleNet().to(self.device)
        self.set_eval()

    def set_eval(self):
        for n in self.nets.values():
            n.eval()
        self.bid_net.eval()

    def load_state_dicts(self, ckpt: dict):
        for r in ("landlord", "landlord_down", "landlord_up"):
            self.nets[r].load_state_dict(ckpt[r])
        if "bid_net" in ckpt:
            self.bid_net.load_state_dict(ckpt["bid_net"])
        self.set_eval()

    def save(self, path: str, meta: Optional[dict] = None):
        payload = {r: self.nets[r].state_dict() for r in self.nets}
        payload["bid_net"] = self.bid_net.state_dict()
        if meta:
            payload["meta"] = meta
        torch.save(payload, path)

    @torch.no_grad()
    def act(self, obs: dict, eps: float = 0.0, rng: Optional[np.random.Generator] = None):
        phase = obs["phase"]
        acts = obs["legal_actions"]

        if phase in ("CALL", "GRAB", "DOUBLE"):
            if eps > 0.0 and rng is not None and rng.random() < eps:
                return acts[int(rng.integers(0, len(acts)))]
            x = torch.from_numpy(encode_bid_state(obs)).unsqueeze(0).to(self.device)
            bid_q, dbl_q = self.bid_net(x)
            if phase in ("CALL", "GRAB"):
                return int(torch.argmax(bid_q[0]).item())
            else:
                idx = int(torch.argmax(dbl_q[0]).item())
                return [1, 2, 4][idx]

        # PLAY phase
        if len(acts) == 1:
            return acts[0]

        # Instant lethal check (always take a 1-move win!)
        hand = obs["hand"]
        h_sum = int(hand.sum())
        for m in acts:
            if m.mtype != PASS and len(m.cards) == h_sum:
                return m

        if eps > 0.0 and rng is not None and rng.random() < eps:
            return acts[int(rng.integers(0, len(acts)))]

        s_np = encode_state(obs)
        a_np = encode_actions_batch(hand, acts)
        s_t = torch.from_numpy(s_np).unsqueeze(0).to(self.device)
        a_t = torch.from_numpy(a_np).to(self.device)
        net = self.nets[obs["role"]]
        s_emb = net.encode_state_emb(s_t)
        q_vals = net.score_actions_from_emb(s_emb, a_t)
        best_i = int(torch.argmax(q_vals).item())
        return acts[best_i]
