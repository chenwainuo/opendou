"""
Pluggable SOTA v4.0 ("PerfectDou-MoE-v4") + Real-Time Thinking Engine (`SotaV4ThinkingModel`).

Combines:
  1. SOTA v4.0 20.4M Role-Specialized MoE Backbone (15-Rank Card-Conv + Hidden-Card Belief Head
     + Multi-Scale Conv1d Action Encoder + 18-Token Cross-Attention + Legal-Move SetContext + PTIE V_oracle)
  2. Full-Round 3-Ply Trick-Complete Belief-Sampled Expectimax (`me -> nxt -> prv -> me`)
  3. C++ 4MB Zobrist-TT Iterative-Deepening Exact Alpha-Beta Endgame Solver (`<= 34` cards)
  4. Sound Lethal-Threat Bayesian Pass-History Deduction

Drop-in APIs:
  - `action, meta = model.decide(obs)`       # Pluggable DecisionModel contract (obs from engine.py)
  - `action = model.act(obs)`                # TencentDouDiZhuEnv / play_cli.py agent contract
  - `move_str, move_obj, meta = model.recommend_from_cards(...)`  # Standalone string helper
"""
from __future__ import annotations

import ctypes
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from agents import decompose_hand_stats
from engine import (
    FULL_DECK_COUNTS,
    PASS,
    PASS_MOVE,
    Move,
    generate_legal_moves,
)
from fast_env import (
    ACT_DIM_V3,
    HIST_DIM,
    HIST_LEN,
    PHASE_CALL,
    PHASE_DOUBLE,
    PHASE_GRAB,
    PUB_DIM_V3,
)
from model import encode_bid_state
from search_agent import SearchConfig, get_search_lib
from sota_model import make_pack_indices, scatter_logits_fast
from sota_v3_model import SotaV3Agent
from sota_v4_model import SotaV4Agent

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_V4_CKPT = os.path.join(ROOT, "weights", "sota_v4_ptie.pt")
DEFAULT_RANKED_CKPT = os.path.join(ROOT, "weights", "sota_v4_ranked.pt")
DEFAULT_CLASSIC_FINAL = DEFAULT_V4_CKPT
FALLBACK_SW_CKPT = os.path.join(ROOT, "checkpoints_sota", "v4_ptie_swa_6m.pt")
FALLBACK_V3_CKPT = os.path.join(ROOT, "checkpoints_sota", "v3_4090_iter15000.pt")

ROLE_TO_ID = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}

THINKING_PRESETS: Dict[str, SearchConfig] = {
    "0ply": SearchConfig(
        name="0ply_neural",
        enable_search=False,
        q_blend=0.08,
    ),
    "fast": SearchConfig(
        name="v4_fast_orc_ab32",
        enable_search=True,
        skip_prob=0.88,
        use_midgame_roll=False,
        use_midgame_orc=True,
        use_midgame_3ply=False,  # Auto-upgraded to 3-ply when device=='cuda'!
        b2_replies=3,
        b3_replies=2,
        w_orc_mid=2.5,
        top_k_mid=5,
        m_worlds_mid=14,
        top_k_end=7,
        m_worlds_end=28,
        ab_max_total_cards=32,
        ab_node_budget=40000,
        q_blend=0.08,
    ),
    "deep": SearchConfig(
        name="v4_deep_3ply_ab34",
        enable_search=True,
        skip_prob=0.90,
        use_midgame_roll=False,
        use_midgame_orc=True,
        use_midgame_3ply=True,
        b2_replies=2,
        b3_replies=2,
        w_orc_mid=2.5,
        top_k_mid=4,
        m_worlds_mid=10,
        top_k_end=8,
        m_worlds_end=36,
        ab_max_total_cards=34,
        ab_node_budget=75000,
        q_blend=0.08,
    ),
    "ranked": SearchConfig(
        name="v4_ranked_pure_wp_openhand_bomb_prior",
        enable_search=True,
        skip_prob=0.92,
        use_midgame_roll=False,
        use_midgame_orc=True,
        use_midgame_3ply=True,
        b2_replies=2,
        b3_replies=2,
        w_orc_mid=2.8,
        w_ab_end=5.0,
        top_k_mid=5,
        m_worlds_mid=12,
        top_k_end=8,
        m_worlds_end=36,
        ab_max_total_cards=34,
        ab_node_budget=85000,
        q_blend=0.12,  # Pure Q_wp win-probability weight for Ranked star climbing
    ),
}


def _write_therm60(dst: np.ndarray, off: int, cnt: np.ndarray):
    for r in range(15):
        c = int(cnt[r])
        if c > 0:
            lim = 4 if c > 4 else c
            for k in range(lim):
                dst[off + r * 4 + k] = 1.0


def _move_to_cnt(mv: Move) -> np.ndarray:
    c = np.zeros(15, dtype=np.int8)
    for r in mv.cards:
        c[r] += 1
    return c


def parse_cards_str(s: str) -> np.ndarray:
    """
    Parse human card string into int8[15] rank counts (`3..A, 2, BJ, RJ`).
    Accepts e.g. '33456789TJQKA22BR', '10 J Q K A', '小王 大王', or 'S X' (S/B=小王, X/R=大王).
    """
    cnt = np.zeros(15, dtype=np.int8)
    if not s:
        return cnt
    t = (
        s.strip()
        .replace("10", "T")
        .replace("小王", "B")
        .replace("大王", "R")
        .replace("[BJ]", "B")
        .replace("[RJ]", "R")
        .replace("BJ", "B")
        .replace("RJ", "R")
    )
    char_map = {
        "3": 0, "4": 1, "5": 2, "6": 3, "7": 4, "8": 5, "9": 6,
        "T": 7, "J": 8, "Q": 9, "K": 10, "A": 11, "2": 12,
        "B": 13, "S": 13, "R": 14, "X": 14,
    }
    for ch in t.upper():
        if ch in char_map:
            cnt[char_map[ch]] += 1
    return cnt


class SotaV4ThinkingModel:
    """
    Standalone Pluggable SOTA v4.0 + C++ Thinking Engine.
    Works with `TencentDouDiZhuEnv` (`engine.py`), `play_cli.py`, and custom `obs` dicts.
    """

    def __init__(
        self,
        ckpt_path: str = "",
        mode: str = "fast",
        device: str = "cpu",
        search_cfg: Optional[SearchConfig] = None,
        seed: int = 202601,
    ):
        if not ckpt_path:
            order_cands = (
                (DEFAULT_RANKED_CKPT, DEFAULT_CLASSIC_FINAL, DEFAULT_V4_CKPT, FALLBACK_SW_CKPT, FALLBACK_V3_CKPT)
                if mode == "ranked"
                else (DEFAULT_CLASSIC_FINAL, DEFAULT_V4_CKPT, FALLBACK_SW_CKPT, FALLBACK_V3_CKPT)
            )
            for cand in order_cands:
                if os.path.exists(cand):
                    ckpt_path = cand
                    break
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = str(meta.get("arch", ""))
        self.is_v4 = arch.startswith("sota_v4")
        self.agent = (
            SotaV4Agent.load(ckpt_path, device=device)
            if self.is_v4
            else SotaV3Agent.load(ckpt_path, device=device)
        )
        self.agent.eval_mode()

        if search_cfg is not None:
            self.cfg = search_cfg
            self.mode = search_cfg.name
        else:
            if mode not in THINKING_PRESETS:
                raise ValueError(f"Unknown mode '{mode}'. Choose from {list(THINKING_PRESETS.keys())}")
            import dataclasses
            self.cfg = dataclasses.replace(THINKING_PRESETS[mode])
            if mode == "fast" and str(device).startswith("cuda"):
                self.cfg.use_midgame_3ply = True
                self.cfg.ab_max_total_cards = 34
                self.cfg.ab_node_budget = 80000
                self.cfg.m_worlds_end = 36
            self.mode = mode

        self.is_ranked = (self.mode == "ranked") or ("ranked" in str(self.cfg.name).lower())
        self.lib = get_search_lib() if self.cfg.enable_search else None
        self.rng_seed = np.uint64(seed)
        arch_tag = "SOTA-v4-PTIE" if self.is_v4 else "SOTA-v3-MoE"
        self.name = f"{arch_tag}({os.path.basename(ckpt_path)}, mode={self.mode})"

    def act(self, obs: dict) -> Any:
        """Drop-in compatibility with `TencentDouDiZhuEnv` & `play_cli.py`."""
        action, _ = self.decide(obs)
        return action

    def _canonical_landlord_and_role(self, obs: dict) -> Tuple[int, int, int]:
        seat = int(obs.get("seat", 0))
        role_str = obs.get("role", "landlord")
        role_id = ROLE_TO_ID.get(role_str, 0)
        landlord = int(obs.get("landlord", -1))
        if landlord < 0 or landlord > 2:
            landlord = (seat - role_id) % 3
        else:
            role_id = (seat - landlord) % 3
        return seat, landlord, role_id

    def _encode_play(self, obs: dict):
        legal: List[Move] = obs["legal_actions"]
        K = len(legal)
        seat, landlord, role_id = self._canonical_landlord_and_role(obs)
        nxt = (seat + 1) % 3
        prv = (seat + 2) % 3

        my_cnt = np.asarray(obs["hand"], dtype=np.int8)
        cc_cnt = np.clip(np.asarray(obs["card_counter"], dtype=np.int8), 0, 4)
        p_me = np.asarray(obs["played_by_seat"][seat], dtype=np.int8)
        p_nxt = np.asarray(obs["played_by_seat"][nxt], dtype=np.int8)
        p_prv = np.asarray(obs["played_by_seat"][prv], dtype=np.int8)
        bot_cnt = np.asarray(obs["bottom"], dtype=np.int8)
        hand_len = int(my_cnt.sum())

        last_m: Optional[Move] = obs.get("last_move")
        last_s = int(obs.get("last_move_seat", -1))
        has_last = (last_m is not None) and (last_m.mtype != PASS) and (last_s != seat)

        pub = np.zeros((1, PUB_DIM_V3), dtype=np.float32)
        p0 = pub[0]
        _write_therm60(p0, 0, my_cnt)
        _write_therm60(p0, 60, cc_cnt)
        _write_therm60(p0, 120, p_me)
        _write_therm60(p0, 180, p_nxt)
        _write_therm60(p0, 240, p_prv)
        _write_therm60(p0, 300, bot_cnt)
        # Ranked Rule #1: When opponent Landlord used 1-card bottom swap (选底牌/换底牌),
        # each of the 3 displayed bottom cards only has ~2/3 certainty of still being in Landlord's pool!
        if role_id != 0 and bool(obs.get("bottom_uncertain", False)):
            p0[300:360] *= 0.67
        if has_last and last_m is not None:
            _write_therm60(p0, 360, _move_to_cnt(last_m))

        off = 420
        cl = obs["cards_left"]
        for i, s_id in enumerate((seat, nxt, prv)):
            n = int(cl[s_id])
            p0[off + i * 4 + 0] = n / 20.0
            p0[off + i * 4 + 1] = 1.0 if n == 1 else 0.0
            p0[off + i * 4 + 2] = 1.0 if n == 2 else 0.0
            p0[off + i * 4 + 3] = 1.0 if n <= 4 else 0.0
        off += 12

        is_fm = (role_id != 0)
        tm_lead = is_fm and has_last and (last_s != landlord) and (last_s != seat) and (last_s >= 0)
        p0[off + 0] = 1.0 if tm_lead else 0.0
        p0[off + 1] = 0.0 if has_last else 1.0
        off += 2
        if has_last and last_m is not None:
            p0[off + int(last_m.mtype)] = 1.0
        off += 15

        nb = int(obs.get("n_bombs", 0))
        p0[off + 0] = min(nb, 4) / 4.0
        p0[off + 1] = min(int(obs.get("n_grabs", 0)), 3) / 3.0
        p0[off + 2] = min(float(nb), 6.0) / 6.0
        p0[off + 3] = 0.25
        p0[off + 4] = 0.25

        running = 0
        for r in range(14, -1, -1):
            p0[454 + r] = 1.0 if (my_cnt[r] > 0 and running == 0) else 0.0
            p0[469 + r] = min(running, 12) / 12.0
            running += int(cc_cnt[r])

        hist = np.zeros((1, HIST_LEN, HIST_DIM), dtype=np.float32)
        seq = obs.get("move_history") or []
        take = min(len(seq), HIST_LEN)
        for i in range(take):
            s_id, mv = seq[len(seq) - take + i]
            tok = hist[0, HIST_LEN - take + i]
            mt = int(mv.mtype) if mv is not None else 0
            if mt != 0 and mv is not None:
                _write_therm60(tok, 0, _move_to_cnt(mv))
            tok[60 + mt] = 1.0
            rel = (int(s_id) - seat) % 3
            tok[75 + rel] = 1.0
            tok[78] = 1.0 if mt == 0 else 0.0
            tok[79] = (len(mv.cards) / 20.0) if mv is not None else 0.0

        acts = np.zeros((K, ACT_DIM_V3), dtype=np.float32)
        max_cc_s = max_cc_p = max_cc_t = -1
        for r in range(14, -1, -1):
            if max_cc_s < 0 and cc_cnt[r] >= 1:
                max_cc_s = r
            if r < 13 and max_cc_p < 0 and cc_cnt[r] >= 2:
                max_cc_p = r
            if r < 13 and max_cc_t < 0 and cc_cnt[r] >= 3:
                max_cc_t = r
        cur_t, cur_c, cur_b = decompose_hand_stats(my_cnt)
        if is_fm:
            opp_min = int(cl[landlord])
            tm_seat = 3 - seat - landlord
            tm_cards = int(cl[tm_seat]) if 0 <= tm_seat < 3 else opp_min
        else:
            opp_min = min(int(cl[nxt]), int(cl[prv]))
            tm_cards = opp_min

        for i, mv in enumerate(legal):
            dst = acts[i]
            if mv.mtype == PASS:
                _write_therm60(dst, 60, my_cnt)
                dst[120 + 0] = 1.0
                dst[135] = 1.0
                dst[138] = cur_t / 10.0
                dst[140] = cur_c / 15.0
                dst[144] = 1.0 if ((not tm_lead) and opp_min <= 2) else 0.0
                dst[146] = -0.1
                dst[147] = (tm_cards if tm_lead else opp_min) / 20.0
            else:
                mc = _move_to_cnt(mv)
                rem = np.maximum(0, my_cnt - mc)
                _write_therm60(dst, 0, mc)
                _write_therm60(dst, 60, rem)
                mt, mr = int(mv.mtype), int(mv.rank)
                dst[120 + mt] = 1.0
                dst[136] = len(mv.cards) / 20.0
                if len(mv.cards) == hand_len:
                    dst[137] = 1.0
                rem_t, rem_c, rem_b = decompose_hand_stats(rem)
                dst[138] = rem_t / 10.0
                dst[139] = (cur_t - rem_t) / 4.0
                dst[140] = rem_c / 15.0
                dst[141] = (cur_c - rem_c) / 8.0
                dst[142] = 1.0 if (cur_b > rem_b and mt not in (13, 14)) else 0.0
                dst[143] = 1.0 if tm_lead else 0.0
                unb = (
                    (mt in (13, 14))
                    or (mt == 1 and mr >= max_cc_s)
                    or (mt == 2 and mr >= max_cc_p)
                    or (mt in (3, 4, 5) and mr >= max_cc_t)
                )
                dst[145] = 1.0 if unb else 0.0
                dst[146] = mr / 14.0
                dst[147] = (tm_cards if tm_lead else opp_min) / 20.0

        return (
            pub, hist, role_id, seat, landlord, my_cnt, cc_cnt,
            has_last, last_m, last_s, acts, np.array([K], dtype=np.int32),
        )

    def _deduce_belief_multipliers(self, obs: dict, landlord: int, my_role: int) -> Tuple[np.ndarray, np.ndarray]:
        """Strict sound deduction on 1-card/2-card lethal opponent leads."""
        mult_role = np.ones((3, 15), dtype=np.float32)
        c_left = [20, 17, 17]
        lead_role = -1
        lead_mt = 0
        lead_rk = -1
        consec_p = 0
        nxt_role = (my_role + 1) % 3
        prv_role = (my_role + 2) % 3

        seq = obs.get("move_history") or []
        # Only track exact c_left if full game history from start is present
        first_actor = ((int(seq[0][0]) - landlord) % 3) if seq else -1
        if first_actor != 0:
            return mult_role[nxt_role], mult_role[prv_role]

        for s_id, mv in seq:
            actor = (int(s_id) - landlord) % 3
            if mv is not None and mv.mtype != PASS:
                c_left[actor] -= len(mv.cards)
                lead_role = actor
                lead_mt = int(mv.mtype)
                lead_rk = int(mv.rank)
                consec_p = 0
            else:
                consec_p += 1
                if lead_role >= 0 and actor != my_role:
                    opp_lead = (actor == 0) != (lead_role == 0)
                    if opp_lead:
                        l_rem = c_left[lead_role]
                        if lead_mt == 1 and lead_rk < 14 and l_rem == 1:
                            mult_role[actor, lead_rk + 1 : 15] *= 0.06
                        elif lead_mt == 2 and lead_rk < 12 and l_rem == 2:
                            mult_role[actor, lead_rk + 1 : 13] *= 0.15
                if consec_p >= 2:
                    lead_role = -1
                    lead_mt = 0
                    consec_p = 0
        return np.clip(mult_role[nxt_role], 0.02, 1.0), np.clip(mult_role[prv_role], 0.02, 1.0)

    def _pack_role_history(self, obs: dict, landlord: int, max_take: int) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        played_by_role = np.zeros((3, 15), dtype=np.int8)
        for s_id in range(3):
            r_idx = (s_id - landlord) % 3
            played_by_role[r_idx] = np.asarray(obs["played_by_seat"][s_id], dtype=np.int8)
        bot_i8 = np.ascontiguousarray(obs["bottom"], dtype=np.int8)

        seq = obs.get("move_history") or []
        take_h = min(len(seq), max_take)
        h_meta = np.zeros((max(1, take_h), 3), dtype=np.int32)
        h_cnts = np.zeros((max(1, take_h), 15), dtype=np.int8)
        for i in range(take_h):
            s_id, mv = seq[len(seq) - take_h + i]
            actor_role = (int(s_id) - landlord) % 3
            mt = int(mv.mtype) if mv is not None else 0
            nc = len(mv.cards) if (mv is not None and mt != 0) else 0
            h_meta[i, 0] = actor_role
            h_meta[i, 1] = mt
            h_meta[i, 2] = nc
            if nc > 0 and mv is not None:
                h_cnts[i] = _move_to_cnt(mv)
        return take_h, h_meta, h_cnts, played_by_role, bot_i8

    def _eval_oracle_1ply(
        self, obs: dict, landlord: int, role_id: int, my_i8: np.ndarray,
        has_last: bool, lm_mt: int, lm_rk: int, lm_ln: int, lm_i8: np.ndarray, last_role: int,
        Kc: int, cand_cnts: np.ndarray, cand_meta: np.ndarray,
        M: int, worlds_nxt: np.ndarray, worlds_prv: np.ndarray,
    ) -> np.ndarray:
        take_h, h_meta, h_cnts, played_by_role, bot_i8 = self._pack_role_history(obs, landlord, 23)
        BM = Kc * M
        ch_pub = np.empty((BM, PUB_DIM_V3), dtype=np.float32)
        ch_hist = np.empty((BM, HIST_LEN, HIST_DIM), dtype=np.float32)
        ch_orc = np.empty((BM, 120), dtype=np.float32)
        self.lib.step_and_encode_children_v3(
            my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            role_id,
            played_by_role.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            bot_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(has_last), lm_mt, lm_rk, lm_ln,
            lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            last_role, int(obs.get("n_bombs", 0)),
            take_h,
            h_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            h_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            Kc,
            cand_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            cand_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            M,
            worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ch_pub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ch_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ch_orc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        dev = self.agent.device
        nxt_role = (role_id + 1) % 3
        rel_sign = 1.0 if role_id == 1 else -1.0
        nr_t = torch.full((BM,), nxt_role, dtype=torch.long, device=dev)
        p_t = torch.from_numpy(ch_pub).to(dev)
        h_t = torch.from_numpy(ch_hist).to(dev)
        o_t = torch.from_numpy(ch_orc).to(dev)
        if self.is_v4:
            v_next = self.agent.net.oracle_values_only(p_t, h_t, nr_t, o_t)[:, 0].float().cpu().numpy()
        else:
            s_ctx, _ = self.agent.net.encode_shared(p_t, h_t, nr_t)
            exp_n = self.agent.net.experts[nxt_role]
            r_ctx, _ = exp_n.refine_state(s_ctx)
            v_next = exp_n.oracle_value(r_ctx, o_t).float().cpu().numpy()
        return (rel_sign * v_next).reshape(Kc, M).mean(axis=1)

    def _eval_3ply(
        self, obs: dict, landlord: int, role_id: int, my_i8: np.ndarray,
        has_last: bool, lm_mt: int, lm_rk: int, lm_ln: int, lm_i8: np.ndarray, last_role: int,
        Kc: int, cand_cnts: np.ndarray, cand_meta: np.ndarray,
        M: int, worlds_nxt: np.ndarray, worlds_prv: np.ndarray, B2: int, B3: int,
    ) -> np.ndarray:
        take_h, h_meta, h_cnts, played_by_role, bot_i8 = self._pack_role_history(obs, landlord, 21)
        n_bombs = int(obs.get("n_bombs", 0))
        BM = Kc * M
        nxt_lethal = np.zeros(BM, dtype=np.int8)
        n_act_arr = np.zeros(1, dtype=np.int32)
        tot_k1_arr = np.zeros(1, dtype=np.int32)

        handle = self.lib.create_2ply_children(
            my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            role_id,
            played_by_role.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            bot_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(has_last), lm_mt, lm_rk, lm_ln,
            lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            last_role, n_bombs,
            take_h,
            h_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            h_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            Kc,
            cand_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            cand_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            M,
            worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            nxt_lethal.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            n_act_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tot_k1_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        try:
            dev = self.agent.device
            nxt_role = (role_id + 1) % 3
            prv_role = (role_id + 2) % 3
            nxt_win_val = 1.0 if (role_id == 1) else -1.0
            prv_win_val = 1.0 if (role_id == 2) else -1.0
            child_vals = np.full(BM, nxt_win_val, dtype=np.float32)

            n_act = int(n_act_arr[0])
            tot_k1 = int(tot_k1_arr[0])
            if n_act > 0 and tot_k1 > 0:
                pub1 = np.empty((n_act, PUB_DIM_V3), dtype=np.float32)
                hist1 = np.empty((n_act, HIST_LEN, HIST_DIM), dtype=np.float32)
                acts1 = np.empty((tot_k1, ACT_DIM_V3), dtype=np.float32)
                lens1 = np.empty(n_act, dtype=np.int32)
                idx1 = np.empty(n_act, dtype=np.int32)
                self.lib.encode_2ply_children(
                    handle,
                    pub1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    hist1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    acts1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    lens1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    idx1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                eidx1, cidx1, max_k1 = make_pack_indices(lens1)
                tk1 = min(B2, max_k1)
                with torch.no_grad():
                    nr_t = torch.full((n_act,), nxt_role, dtype=torch.long, device=dev)
                    ei1_t = torch.from_numpy(eidx1).to(dev)
                    ci1_t = torch.from_numpy(cidx1).to(dev)
                    p1_t = torch.from_numpy(pub1).to(dev)
                    h1_t = torch.from_numpy(hist1).to(dev)
                    a1_t = torch.from_numpy(acts1).to(dev)
                    if self.is_v4:
                        fl1, _, _, _, _, _ = self.agent.net.forward_all(
                            p1_t, h1_t, nr_t, a1_t, ei1_t, oracle=None, cand_idx=ci1_t
                        )
                    else:
                        fl1, _, _, _, _ = self.agent.net.forward_all(
                            p1_t, h1_t, nr_t, a1_t, ei1_t, oracle=None
                        )
                    pad1, msk1 = scatter_logits_fast(fl1.float(), ei1_t, ci1_t, n_act, max_k1)
                    pad1 = pad1.masked_fill(~msk1, -1e9)
                    top_v1, top_i1 = torch.topk(pad1, k=tk1, dim=-1)
                    probs1 = F.softmax(top_v1 / 0.6, dim=-1).cpu().numpy()
                    tv1_np = top_v1.cpu().numpy()
                    ti1_np = top_i1.cpu().numpy()

                reply_ids = np.full((n_act, B2), -1, dtype=np.int32)
                for i in range(n_act):
                    for b in range(tk1):
                        if tv1_np[i, b] > -1e8:
                            reply_ids[i, b] = ti1_np[i, b]

                max_gc = n_act * B2
                ppos = np.empty((max_gc, 2), dtype=np.int32)
                prv_lethal = np.zeros(max_gc, dtype=np.int8)
                n_gca_arr = np.zeros(1, dtype=np.int32)
                tot_k2_arr = np.zeros(1, dtype=np.int32)
                n_gc = self.lib.prepare_3ply_grandchildren(
                    handle,
                    reply_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    B2,
                    ppos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    prv_lethal.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    n_gca_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    tot_k2_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )

                if n_gc > 0:
                    gc_vals = np.full(n_gc, prv_win_val, dtype=np.float32)
                    n_gca = int(n_gca_arr[0])
                    tot_k2 = int(tot_k2_arr[0])
                    if n_gca > 0 and tot_k2 > 0:
                        pub2 = np.empty((n_gca, PUB_DIM_V3), dtype=np.float32)
                        hist2 = np.empty((n_gca, HIST_LEN, HIST_DIM), dtype=np.float32)
                        acts2 = np.empty((tot_k2, ACT_DIM_V3), dtype=np.float32)
                        lens2 = np.empty(n_gca, dtype=np.int32)
                        gc_idx = np.empty(n_gca, dtype=np.int32)
                        self.lib.encode_3ply_grandchildren(
                            handle,
                            pub2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            hist2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            acts2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            lens2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            gc_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        )
                        eidx2, cidx2, max_k2 = make_pack_indices(lens2)
                        tk2 = min(B3, max_k2)
                        with torch.no_grad():
                            pr_t = torch.full((n_gca,), prv_role, dtype=torch.long, device=dev)
                            ei2_t = torch.from_numpy(eidx2).to(dev)
                            ci2_t = torch.from_numpy(cidx2).to(dev)
                            p2_t = torch.from_numpy(pub2).to(dev)
                            h2_t = torch.from_numpy(hist2).to(dev)
                            a2_t = torch.from_numpy(acts2).to(dev)
                            if self.is_v4:
                                fl2, _, _, _, _, _ = self.agent.net.forward_all(
                                    p2_t, h2_t, pr_t, a2_t, ei2_t, oracle=None, cand_idx=ci2_t
                                )
                            else:
                                fl2, _, _, _, _ = self.agent.net.forward_all(
                                    p2_t, h2_t, pr_t, a2_t, ei2_t, oracle=None
                                )
                            pad2, msk2 = scatter_logits_fast(fl2.float(), ei2_t, ci2_t, n_gca, max_k2)
                            pad2 = pad2.masked_fill(~msk2, -1e9)
                            top_v2, top_i2 = torch.topk(pad2, k=tk2, dim=-1)
                            probs2 = F.softmax(top_v2 / 0.6, dim=-1).cpu().numpy()
                            tv2_np = top_v2.cpu().numpy()
                            ti2_np = top_i2.cpu().numpy()

                        reply2_ids = np.full((n_gca, B3), -1, dtype=np.int32)
                        for i in range(n_gca):
                            for b in range(tk2):
                                if tv2_np[i, b] > -1e8:
                                    reply2_ids[i, b] = ti2_np[i, b]

                        max_lf = n_gca * B3
                        pub3 = np.empty((max_lf, PUB_DIM_V3), dtype=np.float32)
                        hist3 = np.empty((max_lf, HIST_LEN, HIST_DIM), dtype=np.float32)
                        orc3 = np.empty((max_lf, 120), dtype=np.float32)
                        me_lethal = np.zeros(max_lf, dtype=np.int8)
                        gc_pos = np.empty((max_lf, 2), dtype=np.int32)
                        n_lf = self.lib.step_3ply_leaves(
                            handle,
                            reply2_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            B3,
                            pub3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            hist3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            orc3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            me_lethal.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            gc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        )
                        if n_lf > 0:
                            with torch.no_grad():
                                mr_t = torch.full((n_lf,), role_id, dtype=torch.long, device=dev)
                                p3_t = torch.from_numpy(pub3[:n_lf]).to(dev)
                                h3_t = torch.from_numpy(hist3[:n_lf]).to(dev)
                                o3_t = torch.from_numpy(orc3[:n_lf]).to(dev)
                                if self.is_v4:
                                    v3 = self.agent.net.oracle_values_only(p3_t, h3_t, mr_t, o3_t)[:, 0].float().cpu().numpy()
                                else:
                                    s_ctx, _ = self.agent.net.encode_shared(p3_t, h3_t, mr_t)
                                    exp_m = self.agent.net.experts[role_id]
                                    r_ctx, _ = exp_m.refine_state(s_ctx)
                                    v3 = exp_m.oracle_value(r_ctx, o3_t).float().cpu().numpy()
                            v3 = np.where(me_lethal[:n_lf] != 0, 1.0, v3).astype(np.float32)

                            lf_mat = np.full((n_gca, B3), np.nan, dtype=np.float32)
                            lf_mat[gc_pos[:n_lf, 0], gc_pos[:n_lf, 1]] = v3
                            self_open = bool(obs.get("self_open_hand", False))
                            prv_is_opp = (role_id != 2)
                            for i in range(n_gca):
                                row = lf_mat[i, :tk2]
                                valid = ~np.isnan(row)
                                if valid.any():
                                    vr = row[valid]
                                    pr = probs2[i][valid]
                                    pr = pr / max(1e-6, float(pr.sum()))
                                    exp_v = float(np.dot(vr, pr))
                                    # Ranked Rule #3: When WE declared 明牌 (self_open_hand=True), opponents see our hand!
                                    if self_open and prv_is_opp:
                                        gc_vals[gc_idx[i]] = 0.45 * float(vr.min()) + 0.55 * exp_v
                                    else:
                                        gc_vals[gc_idx[i]] = exp_v

                    gc_mat = np.full((n_act, B2), np.nan, dtype=np.float32)
                    gc_mat[ppos[:n_gc, 0], ppos[:n_gc, 1]] = gc_vals
                    self_open = bool(obs.get("self_open_hand", False))
                    nxt_is_opp = (role_id != 1)
                    for i in range(n_act):
                        row = gc_mat[i, :tk1]
                        valid = ~np.isnan(row)
                        if valid.any():
                            vr = row[valid]
                            pr = probs1[i][valid]
                            pr = pr / max(1e-6, float(pr.sum()))
                            exp_v = float(np.dot(vr, pr))
                            if self_open and nxt_is_opp:
                                child_vals[idx1[i]] = 0.45 * float(vr.min()) + 0.55 * exp_v
                            else:
                                child_vals[idx1[i]] = exp_v
        finally:
            self.lib.destroy_2ply_children(handle)

        return child_vals.reshape(Kc, M).mean(axis=1)

    def _extract_known_opp_hands(
        self, obs: dict, seat: int, landlord: int
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Ranked Rule #3 (明牌): Extract publicly revealed opponent hand(s) if provided in
        `obs['known_hands']` or `obs['open_hands']` (keyed by seat int `0..2` or role str).
        """
        raw = obs.get("known_hands") or obs.get("open_hands")
        if not raw or not isinstance(raw, dict):
            return None, None
        nxt_seat = (seat + 1) % 3
        prv_seat = (seat + 2) % 3
        nxt_role_name = ["landlord", "landlord_down", "landlord_up"][(nxt_seat - landlord) % 3]
        prv_role_name = ["landlord", "landlord_down", "landlord_up"][(prv_seat - landlord) % 3]

        def _get_h(s_id: int, r_name: str) -> Optional[np.ndarray]:
            val = raw.get(s_id, raw.get(str(s_id), raw.get(r_name)))
            if val is None:
                return None
            arr = parse_cards_str(val) if isinstance(val, str) else np.asarray(val, dtype=np.int8)
            if arr.shape == (15,) and int(arr.sum()) > 0:
                return np.clip(arr, 0, 4).astype(np.int8)
            return None

        return _get_h(nxt_seat, nxt_role_name), _get_h(prv_seat, prv_role_name)

    def choose_bottom_2of3(
        self, hand_17: Any, bottom_3: Any
    ) -> Tuple[List[int], int, Dict[str, Any]]:
        """
        Ranked Rule #1 (地主选底牌 / 换1张底牌):
        Given 17-card Landlord starting hand (`str` or `int8[15]`) and 3 bottom cards
        (`str`, `[r0, r1, r2]`, or `int8[15]` of sum 3), evaluates all 3 choices of keeping
        2 bottom cards + expected 20th replacement draw from the 34 remaining deck cards
        using BOTH structural hand decomposition (turns, controls, bombs, straight/pair fills)
        and `agent.bid_net` neural value estimation!

        Returns: `(keep_two_ranks, drop_rank, meta)`
        """
        h17 = parse_cards_str(hand_17) if isinstance(hand_17, str) else np.asarray(hand_17, dtype=np.int8).copy()
        if isinstance(bottom_3, str):
            b_cnt = parse_cards_str(bottom_3)
            b_list = [r for r in range(15) for _ in range(int(b_cnt[r]))]
        else:
            b_arr = np.asarray(bottom_3, dtype=np.int8)
            if b_arr.shape == (15,) and int(b_arr.sum()) == 3:
                b_list = [r for r in range(15) for _ in range(int(b_arr[r]))]
            else:
                b_list = [int(x) for x in bottom_3]
        if len(b_list) != 3:
            raise ValueError(f"Expected 3 bottom cards, got {b_list}")

        b_full = np.zeros(15, dtype=np.int8)
        for r in b_list:
            b_full[r] += 1
        unseen_34 = np.clip(FULL_DECK_COUNTS - h17 - b_full, 0, 4).astype(np.int8)
        tot_unseen = max(1, int(unseen_34.sum()))

        cand_scores = []
        with torch.no_grad():
            for drop_i in range(3):
                drop_r = b_list[drop_i]
                keep_rs = [b_list[j] for j in range(3) if j != drop_i]
                h19 = h17.copy()
                for kr in keep_rs:
                    h19[kr] += 1

                # Expected value over exact replacement draw r_draw ~ unseen_34
                ev_struct = 0.0
                batch_bf = []
                batch_w = []
                for r_draw in range(15):
                    w = int(unseen_34[r_draw])
                    if w <= 0:
                        continue
                    h20 = h19.copy()
                    h20[r_draw] += 1
                    turns, ctrls, bombs = decompose_hand_stats(h20)
                    ev_struct += (w / tot_unseen) * (-1.35 * turns + 0.95 * ctrls + 2.60 * bombs)
                    b_rep = np.zeros(15, dtype=np.int8)
                    for kr in keep_rs:
                        b_rep[kr] += 1
                    b_rep[r_draw] += 1
                    obs_d = {
                        "phase": "DOUBLE", "seat": 0, "landlord": 0, "role": "landlord",
                        "hand": h20, "bottom": b_rep, "bottom_revealed": True,
                        "n_grabs": 0, "base_mult": 1, "double_mult": [1, 1, 1], "bid_history": [],
                    }
                    batch_bf.append(encode_bid_state(obs_d))
                    batch_w.append(w / tot_unseen)

                if batch_bf:
                    bf_np = np.stack(batch_bf, axis=0)
                    _, _, v_arr = self.agent.act_bids_batch(
                        bf_np, np.full(len(batch_bf), PHASE_DOUBLE, dtype=np.int32), greedy=True
                    )
                    ev_nn = float(np.dot(np.asarray(v_arr, dtype=np.float64), np.asarray(batch_w, dtype=np.float64)))
                else:
                    ev_nn = 0.0

                total_ev = 2.5 * ev_nn + 0.25 * ev_struct
                cand_scores.append((total_ev, ev_nn, ev_struct, keep_rs, drop_r))

        cand_scores.sort(key=lambda x: -x[0])
        best = cand_scores[0]
        return best[3], best[4], {
            "keep_ranks": best[3],
            "drop_rank": best[4],
            "ev_nn": round(best[1], 4),
            "alternatives": [
                {"drop": c[4], "keep": c[3], "score": round(c[0], 4), "ev_nn": round(c[1], 4)}
                for c in cand_scores
            ],
        }

    @torch.no_grad()
    def decide(self, obs: dict) -> Tuple[Any, Dict[str, Any]]:
        """
        Main pluggable decision entry point: `decide(obs) -> (action, meta)`.
        """
        t0 = time.perf_counter()
        phase = obs["phase"]
        legal = obs["legal_actions"]
        ranked_active = self.is_ranked or bool(obs.get("ranked_mode", False))

        # 1. Bidding / Doubling phases (with Ranked Mulligan EV & Star-Climbing X4 Calibration)
        if phase in ("CALL", "GRAB", "DOUBLE"):
            bf = encode_bid_state(obs)[None, :]
            ph_id = {"CALL": PHASE_CALL, "GRAB": PHASE_GRAB, "DOUBLE": PHASE_DOUBLE}[phase]
            dev = self.agent.device
            bx_t = torch.from_numpy(bf).to(dev)
            call_l, grab_l, dbl_l, val_t = self.agent.bid_net(bx_t)
            v_est = float(val_t[0].item())
            wp_est = float(np.clip(0.5 * (v_est + 1.0), 0.0, 1.0))

            if ranked_active:
                if phase in ("CALL", "GRAB"):
                    # Ranked Rule #1: 1-card bottom Mulligan boosts Landlord starting EV on near-complete hands
                    lg = (call_l[0] if phase == "CALL" else grab_l[0]).float().cpu().numpy().copy()
                    lg[1] += 0.32
                    act = int(np.argmax(lg))
                else:
                    # Ranked Rule #4: Star-protection & bonus performance score calibration
                    # Only hit 超级加倍 (x4) on high win-prob (>=70%), 加倍 (x2) on >=56%, else 不加倍 (x1)
                    if wp_est >= 0.70 and (4 in legal or not legal):
                        act = 4
                    elif wp_est >= 0.56 and (2 in legal or not legal):
                        act = 2
                    else:
                        act = 1
            else:
                a_arr, _, _ = self.agent.act_bids_batch(bf, np.array([ph_id], dtype=np.int32), greedy=True)
                idx = int(a_arr[0])
                act = [1, 2, 4][idx] if phase == "DOUBLE" else idx

            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return act, {
                "model": self.name,
                "mode": "bid_net_ranked" if ranked_active else "bid_net",
                "ms": ms,
                "win_prob": round(wp_est, 3),
                "top_candidates": [],
            }

        # 2. Forced single legal action
        if len(legal) == 1:
            return legal[0], {
                "model": self.name,
                "mode": "forced",
                "ms": 0.1,
                "win_prob": None,
                "top_candidates": [{"move": legal[0].pretty(), "prob": 1.0}],
            }

        # 3. Instant 1-move lethal check
        hand_sum = int(np.asarray(obs["hand"]).sum())
        for mv in legal:
            if mv.mtype != PASS and len(mv.cards) == hand_sum:
                return mv, {
                    "model": self.name,
                    "mode": "lethal_1move",
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "win_prob": 1.0,
                    "solved_pct": 100.0,
                    "top_candidates": [{"move": mv.pretty(), "prob": 1.0, "win_prob": 1.0}],
                }

        # 4. SOTA v4.0 / v3.0 0-Ply Forward Pass + Belief Head
        (
            pub, hist, role_id, seat, landlord, my_cnt, cc_cnt,
            has_last, last_m, last_s, acts, lens,
        ) = self._encode_play(obs)
        eidx_np, cidx_np, max_k = make_pack_indices(lens)
        dev = self.agent.device

        pub_t = torch.from_numpy(pub).to(dev)
        hist_t = torch.from_numpy(hist).to(dev)
        role_t = torch.tensor([role_id], dtype=torch.long, device=dev)
        acts_t = torch.from_numpy(acts).to(dev)
        eidx_t = torch.from_numpy(eidx_np).to(dev)
        cidx_t = torch.from_numpy(cidx_np).to(dev)

        if self.is_v4:
            flat_l, flat_qw, _, bel_logits, v_pub, _ = self.agent.net.forward_all(
                pub_t, hist_t, role_t, acts_t, eidx_t, oracle=None, cand_idx=cidx_t
            )
            base_v = float(v_pub[0, 0].item())
        else:
            flat_l, flat_qw, bel_logits, v_pub, _ = self.agent.net.forward_all(
                pub_t, hist_t, role_t, acts_t, eidx_t, oracle=None
            )
            base_v = float(v_pub[0].item())

        logits_t = flat_l.float() + self.cfg.q_blend * flat_qw.float()
        logits = logits_t.cpu().numpy()
        q_np = flat_qw.float().cpu().numpy()
        log_probs = F.log_softmax(logits_t, dim=0).cpu().numpy()
        probs = np.exp(log_probs)
        top_idx = int(np.argmax(logits))
        base_wp = float(np.clip(0.5 * (float(q_np[top_idx]) + 1.0), 0.0, 1.0))

        def _fmt_top0():
            ord0 = np.argsort(-logits)[:4]
            return [
                {
                    "move": legal[int(i)].pretty(),
                    "prob": round(float(probs[int(i)]), 3),
                    "win_prob": round(float(np.clip(0.5 * (float(q_np[int(i)]) + 1.0), 0.0, 1.0)), 3),
                }
                for i in ord0
            ]

        if not self.cfg.enable_search:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return legal[top_idx], {
                "model": self.name,
                "mode": "0ply",
                "ms": ms,
                "win_prob": round(base_wp, 3),
                "top_candidates": _fmt_top0(),
            }

        cl = obs["cards_left"]
        nxt_seat = (seat + 1) % 3
        prv_seat = (seat + 2) % 3
        n_nxt = int(cl[nxt_seat])
        n_prv = int(cl[prv_seat])
        n_total = hand_sum + n_nxt + n_prv

        # Ranked Rule #3 (明牌): Check if one or both opponents have publicly visible open hands!
        known_nxt, known_prv = self._extract_known_opp_hands(obs, seat, landlord)
        if known_nxt is not None and known_prv is None:
            rem_for_prv = np.clip(cc_cnt - known_nxt, 0, 4).astype(np.int8)
            if int(rem_for_prv.sum()) == n_prv:
                known_prv = rem_for_prv  # 3-player deck conservation locks BOTH hands 100%!
        elif known_prv is not None and known_nxt is None:
            rem_for_nxt = np.clip(cc_cnt - known_prv, 0, 4).astype(np.int8)
            if int(rem_for_nxt.sum()) == n_nxt:
                known_nxt = rem_for_nxt  # 3-player deck conservation locks BOTH hands 100%!

        exact_open_world = (known_nxt is not None) and (known_prv is not None)
        eff_ab_max_cards = 44 if exact_open_world else self.cfg.ab_max_total_cards
        eff_ab_budget = max(self.cfg.ab_node_budget, 250000) if exact_open_world else self.cfg.ab_node_budget
        is_endgame = (n_total <= eff_ab_max_cards)

        want_mid = self.cfg.use_midgame_3ply or self.cfg.use_midgame_2ply or self.cfg.use_midgame_orc
        if (not is_endgame) and (not exact_open_world) and ((not want_mid) or probs[top_idx] >= self.cfg.skip_prob):
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return legal[top_idx], {
                "model": self.name,
                "mode": "0ply_confident_skip",
                "ms": ms,
                "win_prob": round(base_wp, 3),
                "top_candidates": _fmt_top0(),
            }

        # 5. Candidate Selection
        order = np.argsort(-logits)
        max_cands = (self.cfg.top_k_end + 2 if exact_open_world else self.cfg.top_k_end) if is_endgame else self.cfg.top_k_mid
        gap_lim = 7.5 if exact_open_world else (6.0 if is_endgame else 3.8)
        best_l = logits[order[0]]
        cand_ids = [int(order[0])]
        for idx in order[1:max_cands]:
            if best_l - logits[idx] <= gap_lim:
                cand_ids.append(int(idx))
        if len(cand_ids) <= 1:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return legal[cand_ids[0]], {
                "model": self.name,
                "mode": "0ply_single_plausible",
                "ms": ms,
                "win_prob": round(base_wp, 3),
                "top_candidates": _fmt_top0(),
            }

        # 6. Belief World Sampling + Open-Hand Lock + Ranked Clustered-Bomb Prior
        bprobs = F.softmax(bel_logits[0].float().cpu(), dim=-1).numpy()
        counts_grid = np.arange(5, dtype=np.float32)
        e_nxt = (bprobs[0] * counts_grid).sum(axis=-1)
        e_prv = (bprobs[1] * counts_grid).sum(axis=-1)
        if self.cfg.use_hist_deduction:
            m_nxt, m_prv = self._deduce_belief_multipliers(obs, landlord, role_id)
            e_nxt = e_nxt * m_nxt
            e_prv = e_prv * m_prv
        p_nxt = np.ascontiguousarray((e_nxt + 0.03) / (e_nxt + e_prv + 0.06), dtype=np.float32)

        if exact_open_world:
            M = 1
            worlds_nxt = np.ascontiguousarray(known_nxt[None, :], dtype=np.int8)
            worlds_prv = np.ascontiguousarray(known_prv[None, :], dtype=np.int8)
        elif known_nxt is not None:
            # 1 opponent open-hand + 1 swapped bottom card (pool differs by 1 card)
            M = 12
            rem_pool = np.ascontiguousarray(np.clip(cc_cnt - known_nxt, 0, 4), dtype=np.int8)
            rem_extra = max(0, int(rem_pool.sum()) - n_prv)
            worlds_nxt = np.repeat(known_nxt[None, :], M, axis=0).astype(np.int8)
            worlds_prv = np.empty((M, 15), dtype=np.int8)
            dummy_ex = np.empty((M, 15), dtype=np.int8)
            p_keep = np.ascontiguousarray(np.clip(e_prv / np.maximum(rem_pool, 1), 0.05, 0.95), dtype=np.float32)
            self.rng_seed += np.uint64(131)
            self.lib.sample_belief_worlds(
                rem_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                p_keep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_prv, rem_extra, M, ctypes.c_uint64(self.rng_seed),
                worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                dummy_ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
        elif known_prv is not None:
            M = 12
            rem_pool = np.ascontiguousarray(np.clip(cc_cnt - known_prv, 0, 4), dtype=np.int8)
            rem_extra = max(0, int(rem_pool.sum()) - n_nxt)
            worlds_prv = np.repeat(known_prv[None, :], M, axis=0).astype(np.int8)
            worlds_nxt = np.empty((M, 15), dtype=np.int8)
            dummy_ex = np.empty((M, 15), dtype=np.int8)
            p_keep = np.ascontiguousarray(np.clip(e_nxt / np.maximum(rem_pool, 1), 0.05, 0.95), dtype=np.float32)
            self.rng_seed += np.uint64(131)
            self.lib.sample_belief_worlds(
                rem_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                p_keep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_nxt, rem_extra, M, ctypes.c_uint64(self.rng_seed),
                worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                dummy_ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
        else:
            M = self.cfg.m_worlds_end if is_endgame else self.cfg.m_worlds_mid
            cc_i8 = np.ascontiguousarray(cc_cnt, dtype=np.int8)
            worlds_nxt = np.empty((M, 15), dtype=np.int8)
            worlds_prv = np.empty((M, 15), dtype=np.int8)
            self.rng_seed += np.uint64(131)
            self.lib.sample_belief_worlds(
                cc_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                p_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_nxt, n_prv, M, ctypes.c_uint64(self.rng_seed),
                worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            # Ranked Rule #2 (好牌/炸弹聚拢洗牌): Inject 35% clustered-bomb worlds for unseen 4-of-a-kinds!
            if ranked_active and M >= 6:
                bomb_ranks = [r for r in range(13) if cc_cnt[r] == 4]
                if bomb_ranks:
                    n_clust = max(2, int(0.35 * M))
                    rng_loc = np.random.default_rng(int(self.rng_seed & np.uint64(0xFFFFFFFF)))
                    for m_i in range(n_clust):
                        br = int(bomb_ranks[m_i % len(bomb_ranks)])
                        give_nxt = (rng_loc.random() < float(p_nxt[br])) and (n_nxt >= 4)
                        if not give_nxt and n_prv < 4 and n_nxt >= 4:
                            give_nxt = True
                        if (give_nxt and n_nxt >= 4) or ((not give_nxt) and n_prv >= 4):
                            cc_sub = cc_i8.copy()
                            cc_sub[br] = 0
                            wn_sub = np.empty((1, 15), dtype=np.int8)
                            wp_sub = np.empty((1, 15), dtype=np.int8)
                            self.rng_seed += np.uint64(17)
                            self.lib.sample_belief_worlds(
                                cc_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                p_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                n_nxt - (4 if give_nxt else 0),
                                n_prv - (0 if give_nxt else 4),
                                1, ctypes.c_uint64(self.rng_seed),
                                wn_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                wp_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            )
                            if give_nxt:
                                wn_sub[0, br] = 4
                            else:
                                wp_sub[0, br] = 4
                            worlds_nxt[m_i] = wn_sub[0]
                            worlds_prv[m_i] = wp_sub[0]

        Kc = len(cand_ids)
        cand_cnts = np.zeros((Kc, 15), dtype=np.int8)
        cand_meta = np.zeros((Kc, 3), dtype=np.int32)
        for j, ci in enumerate(cand_ids):
            mv = legal[ci]
            if mv.mtype != PASS:
                cand_cnts[j] = _move_to_cnt(mv)
            cand_meta[j, 0] = int(mv.mtype)
            cand_meta[j, 1] = int(mv.rank)
            cand_meta[j, 2] = int(mv.length)

        my_i8 = np.ascontiguousarray(my_cnt, dtype=np.int8)
        if has_last and last_m is not None:
            lm_mt, lm_rk, lm_ln = int(last_m.mtype), int(last_m.rank), int(last_m.length)
            lm_i8 = np.ascontiguousarray(_move_to_cnt(last_m), dtype=np.int8)
            last_role = (last_s - landlord) % 3
        else:
            lm_mt, lm_rk, lm_ln = 0, -1, 0
            lm_i8 = np.zeros(15, dtype=np.int8)
            last_role = -1

        # 7. Endgame Zobrist-TT Iterative-Deepening Solver OR Midgame Full-Round 3-Ply Expectimax
        if is_endgame:
            out_vals = np.empty(Kc, dtype=np.float32)
            out_solved = np.empty(Kc, dtype=np.float32)
            self.lib.eval_candidates_cpp(
                my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                role_id, int(has_last), lm_mt, lm_rk, lm_ln,
                lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                last_role, int(obs.get("n_bombs", 0)),
                Kc,
                cand_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                cand_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                M,
                worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                1, eff_ab_budget, 0,  # use_adp=0: pure Win-Probability exact minimax!
                out_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_solved.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            solv_mean = float(out_solved.mean())
            # When exact_open_world solves 100% (M=1 perfect info), trust exact minimax almost completely!
            prior_tie = 0.04 if (exact_open_world and solv_mean >= 0.99) else 0.25
            w_ab_eff = (8.0 if exact_open_world else self.cfg.w_ab_end) * (solv_mean * solv_mean)
            scores = w_ab_eff * out_vals + prior_tie * np.array([log_probs[ci] for ci in cand_ids])
            est_vals = out_vals.copy()
            if solv_mean < 0.85 and (self.cfg.use_midgame_orc or self.cfg.use_midgame_3ply):
                # Fast 1-ply PTIE V_oracle fallback for unsolved early-endgame worlds
                orc_vals = self._eval_oracle_1ply(
                    obs, landlord, role_id, my_i8,
                    has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                    Kc, cand_cnts, cand_meta, min(M, 16), worlds_nxt[:min(M, 16)], worlds_prv[:min(M, 16)],
                )
                scores = scores + (1.0 - solv_mean) * self.cfg.w_orc_mid * orc_vals
                est_vals = solv_mean * out_vals + (1.0 - solv_mean) * orc_vals
            tag_prefix = "openhand_exact_zobrist_tt" if exact_open_world else "endgame_zobrist_tt"
            search_tag = f"{tag_prefix}(M={M}, solved={solv_mean*100:.0f}%)"
        else:
            solv_mean = 0.0
            if self.cfg.use_midgame_3ply:
                orc_vals = self._eval_3ply(
                    obs, landlord, role_id, my_i8,
                    has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                    Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv,
                    self.cfg.b2_replies, self.cfg.b3_replies,
                )
                search_tag = f"midgame_3ply_expectimax(M={M}, B={self.cfg.b2_replies}x{self.cfg.b3_replies})"
            else:
                orc_vals = self._eval_oracle_1ply(
                    obs, landlord, role_id, my_i8,
                    has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                    Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv,
                )
                search_tag = f"midgame_1ply_ptie_oracle(M={M})"
            scores = self.cfg.w_orc_mid * orc_vals + np.array([log_probs[ci] for ci in cand_ids])
            est_vals = orc_vals

        j_ord = np.argsort(-scores)
        best_j = int(j_ord[0])
        best_wp = float(np.clip(0.5 * (float(est_vals[best_j]) + 1.0), 0.0, 1.0))
        top_cands = [
            {
                "move": legal[cand_ids[int(j)]].pretty(),
                "prob": round(float(probs[cand_ids[int(j)]]), 3),
                "win_prob": round(float(np.clip(0.5 * (float(est_vals[int(j)]) + 1.0), 0.0, 1.0)), 3),
                "score": round(float(scores[int(j)]), 3),
            }
            for j in j_ord[:4]
        ]
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return legal[cand_ids[best_j]], {
            "model": self.name,
            "mode": search_tag,
            "ms": ms,
            "win_prob": round(best_wp, 3),
            "solved_pct": round(solv_mean * 100.0, 1) if is_endgame else None,
            "top_candidates": top_cands,
        }

    def recommend_from_cards(
        self,
        hand: str,
        role: str = "landlord",
        last_move: str = "",
        last_move_role: str = "",
        played_landlord: str = "",
        played_down: str = "",
        played_up: str = "",
        bottom: str = "",
        cards_left_by_role: Optional[Dict[str, int]] = None,
        n_bombs: int = 0,
    ) -> Tuple[str, Move, Dict[str, Any]]:
        """
        Convenience standalone API using plain card strings (no env setup required!).
        Example:
            move_str, move_obj, meta = bot.recommend_from_cards(
                hand="778899JQKA2BR",
                role="landlord",
                last_move="556677",
                last_move_role="landlord_down",
                cards_left_by_role={"landlord": 13, "landlord_down": 6, "landlord_up": 9},
            )
        """
        role_id = ROLE_TO_ID[role]
        my_cnt = parse_cards_str(hand)
        p_ld = parse_cards_str(played_landlord)
        p_dn = parse_cards_str(played_down)
        p_up = parse_cards_str(played_up)
        bot_cnt = parse_cards_str(bottom)

        prev_mv: Optional[Move] = None
        last_s = -1
        if last_move and last_move.strip().upper() not in ("PASS", "P", "过"):
            lm_cnt = parse_cards_str(last_move)
            lm_sum = int(lm_cnt.sum())
            # Match exact Move descriptor from generate_legal_moves on lm_cnt
            for cand in generate_legal_moves(lm_cnt, None):
                if len(cand.cards) == lm_sum:
                    prev_mv = cand
                    break
            if prev_mv is None:
                raise ValueError(f"Invalid DouDiZhu combination in last_move='{last_move}'")
            last_s = ROLE_TO_ID.get(last_move_role, (role_id + 2) % 3)
            # Ensure last_move cards are reflected in played counts if user didn't pass played_*
            p_by_r = [p_ld, p_dn, p_up]
            if int(p_by_r[last_s].sum()) == 0:
                p_by_r[last_s] = np.maximum(p_by_r[last_s], lm_cnt)
                p_ld, p_dn, p_up = p_by_r

        played_tot = p_ld + p_dn + p_up
        cc_cnt = np.clip(FULL_DECK_COUNTS - my_cnt - played_tot, 0, 4).astype(np.int8)

        if cards_left_by_role is not None:
            cl = [
                int(cards_left_by_role.get("landlord", int(my_cnt.sum()) if role_id == 0 else 10)),
                int(cards_left_by_role.get("landlord_down", int(my_cnt.sum()) if role_id == 1 else 10)),
                int(cards_left_by_role.get("landlord_up", int(my_cnt.sum()) if role_id == 2 else 10)),
            ]
        else:
            rem_unseen = int(cc_cnt.sum())
            other1 = rem_unseen // 2
            other2 = rem_unseen - other1
            cl = [0, 0, 0]
            cl[role_id] = int(my_cnt.sum())
            cl[(role_id + 1) % 3] = other1
            cl[(role_id + 2) % 3] = other2

        legal = generate_legal_moves(my_cnt, prev_mv)
        obs = {
            "phase": "PLAY",
            "seat": role_id,
            "landlord": 0,
            "role": role,
            "hand": my_cnt,
            "card_counter": cc_cnt,
            "played_by_seat": [p_ld, p_dn, p_up],
            "bottom": bot_cnt,
            "cards_left": cl,
            "last_move": prev_mv,
            "last_move_seat": last_s,
            "n_bombs": n_bombs,
            "n_grabs": 0,
            "move_history": [(last_s, prev_mv)] if prev_mv is not None else [],
            "legal_actions": legal,
        }
        mv, meta = self.decide(obs)
        return mv.pretty(), mv, meta
