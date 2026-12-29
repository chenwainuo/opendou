"""
Adaptive Belief-Guided PIMC Search + Exact C++ Alpha-Beta Endgame Solver (`search_agent.py`).

Combines:
  1. SOTA v3.0 Policy Actor + Hidden-Card Belief Head (67.7% exact unseen card count acc!)
  2. Native C++17 Efraimidis-Spirakis Belief-Constrained World Sampler (`ddz_search.cpp`)
  3. Native C++17 Exact Perfect-Info Alpha-Beta Minimax Endgame Solver (<= 26 total cards)
  4. Native C++17 Fast PIMC Rollouts for ambiguous mid-game forks
  5. Adaptive Early-Exit: spends ~1ms on clear moves (p_top1 >= skip_prob) and focuses
     thinking budget strictly on critical mid-game forks & endgames!

Also includes a parallel Thinking-Time Pareto Sweep directly inside Kwai's UNMODIFIED
DouZero `GameEnv` against official `douzero_WP` and `douzero_ADP`!
"""
from __future__ import annotations

import argparse
import ctypes
import multiprocessing as mp
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from fast_env import PUB_DIM_V3, HIST_LEN, HIST_DIM, ACT_DIM_V3
from sota_model import make_pack_indices, scatter_logits_fast
from sota_v3_model import SotaV3Agent
from sota_v4_model import SotaV4Agent
import bench_vs_douzero as bvd

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "ddz_search.cpp")
_LIB_PATH = os.path.join(_HERE, "libddz_search.so")


def _load_search_lib() -> ctypes.CDLL:
    need_build = (not os.path.exists(_LIB_PATH)) or (os.path.getmtime(_SRC) > os.path.getmtime(_LIB_PATH))
    if need_build:
        cmd = ["c++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-shared", "-fPIC", _SRC, "-o", _LIB_PATH]
        try:
            subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        except Exception:
            cmd = ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", _SRC, "-o", _LIB_PATH]
            subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(_LIB_PATH)
    lib.sample_belief_worlds.argtypes = [
        ctypes.POINTER(ctypes.c_int8),   # cc[15]
        ctypes.POINTER(ctypes.c_float),  # p_nxt[15]
        ctypes.c_int,                    # n_nxt
        ctypes.c_int,                    # n_prv
        ctypes.c_int,                    # M
        ctypes.c_uint64,                 # seed
        ctypes.POINTER(ctypes.c_int8),   # out_nxt[M*15]
        ctypes.POINTER(ctypes.c_int8),   # out_prv[M*15]
    ]
    lib.eval_candidates_cpp.argtypes = [
        ctypes.POINTER(ctypes.c_int8),   # my_hand[15]
        ctypes.c_int,                    # my_role
        ctypes.c_int,                    # has_last
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # last mtype, rank, len
        ctypes.POINTER(ctypes.c_int8),   # last_cnt[15]
        ctypes.c_int,                    # last_role
        ctypes.c_int,                    # n_bombs
        ctypes.c_int,                    # K
        ctypes.POINTER(ctypes.c_int8),   # cand_cnts[K*15]
        ctypes.POINTER(ctypes.c_int32),  # cand_meta[K*3]
        ctypes.c_int,                    # M
        ctypes.POINTER(ctypes.c_int8),   # worlds_nxt[M*15]
        ctypes.POINTER(ctypes.c_int8),   # worlds_prv[M*15]
        ctypes.c_int,                    # mode (0=rollout, 1=alphabeta)
        ctypes.c_int,                    # node_budget
        ctypes.c_int,                    # use_adp
        ctypes.POINTER(ctypes.c_float),  # out_vals[K]
        ctypes.POINTER(ctypes.c_float),  # out_solved_frac[K]
    ]
    lib.step_and_encode_children_v3.argtypes = [
        ctypes.POINTER(ctypes.c_int8),   # my_hand[15]
        ctypes.c_int,                    # my_role
        ctypes.POINTER(ctypes.c_int8),   # played_by_role[3*15]
        ctypes.POINTER(ctypes.c_int8),   # bottom[15]
        ctypes.c_int,                    # has_last
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # lm
        ctypes.POINTER(ctypes.c_int8),   # last_cnt[15]
        ctypes.c_int,                    # last_role
        ctypes.c_int,                    # n_bombs
        ctypes.c_int,                    # h_len
        ctypes.POINTER(ctypes.c_int32),  # h_meta[h_len*3]
        ctypes.POINTER(ctypes.c_int8),   # h_cnts[h_len*15]
        ctypes.c_int,                    # K
        ctypes.POINTER(ctypes.c_int8),   # cand_cnts[K*15]
        ctypes.POINTER(ctypes.c_int32),  # cand_meta[K*3]
        ctypes.c_int,                    # M
        ctypes.POINTER(ctypes.c_int8),   # worlds_nxt[M*15]
        ctypes.POINTER(ctypes.c_int8),   # worlds_prv[M*15]
        ctypes.POINTER(ctypes.c_float),  # pub_out[K*M*484]
        ctypes.POINTER(ctypes.c_float),  # hist_out[K*M*24*80]
        ctypes.POINTER(ctypes.c_float),  # oracle_out[K*M*120]
    ]
    lib.create_2ply_children.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.create_2ply_children.restype = ctypes.c_void_p
    lib.encode_2ply_children.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.step_2ply_grandchildren.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.step_2ply_grandchildren.restype = ctypes.c_int
    lib.destroy_2ply_children.argtypes = [ctypes.c_void_p]
    lib.prepare_3ply_grandchildren.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.prepare_3ply_grandchildren.restype = ctypes.c_int
    lib.encode_3ply_grandchildren.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.step_3ply_leaves.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.step_3ply_leaves.restype = ctypes.c_int
    return lib


SEARCH_LIB: Optional[ctypes.CDLL] = None


def get_search_lib() -> ctypes.CDLL:
    global SEARCH_LIB
    if SEARCH_LIB is None:
        SEARCH_LIB = _load_search_lib()
    return SEARCH_LIB


@dataclass
class SearchConfig:
    name: str = "0ply"
    enable_search: bool = False
    skip_prob: float = 0.88         # Skip search if top-1 neural prob >= this
    top_k_mid: int = 5              # Max candidate moves searched in midgame
    top_k_end: int = 8              # Max candidate moves solved in endgame
    m_worlds_mid: int = 16          # Belief-sampled worlds for midgame rollouts
    m_worlds_end: int = 20          # Belief-sampled worlds for endgame Alpha-Beta
    ab_max_total_cards: int = 26    # Trigger exact Alpha-Beta when sum(cards_left) <= this
    ab_node_budget: int = 8000      # Node budget per (move, world) in Alpha-Beta
    w_roll_mid: float = 1.8         # Weight on C++ rollout win-rate in midgame (vs policy logp)
    w_orc_mid: float = 0.0          # Weight on Batched Neural V_oracle 1-ply lookahead in midgame!
    w_ab_end: float = 6.0           # Weight on exact Alpha-Beta value in endgame (dominant!)
    use_belief: bool = True         # Use v3.0 Belief Head (False = uniform random worlds ablation)
    use_midgame_roll: bool = True   # Enable midgame PIMC rollouts
    use_midgame_orc: bool = False   # Enable midgame Batched Neural V_oracle 1-ply lookahead
    use_midgame_2ply: bool = False  # Enable True 2-Ply Belief-Sampled Expectimax (me -> nxt top-B2 -> prv V_oracle!)
    use_midgame_3ply: bool = False  # Enable Full-Round 3-Ply Expectimax (me -> nxt -> prv -> ME V_oracle!)
    b2_replies: int = 3             # Top-B2 neural replies explored for next player
    b3_replies: int = 2             # Top-B3 neural replies explored for third player in 3-ply full-round search
    use_endgame_ab: bool = True     # Enable endgame exact Alpha-Beta solver
    q_blend: float = 0.0            # Blend auxiliary Q_wp(s,a) head into move ranking & pruning
    use_hist_deduction: bool = True # Apply strict lethal-threat pass deductions onto unseen card belief!


def _move_meta(mv: List[int], get_move_type_fn) -> Tuple[int, int, int]:
    """Convert DouZero move list -> (our_mtype, our_rank, length)."""
    if not mv:
        return 0, 0, 0
    info = get_move_type_fn(mv)
    mt = bvd.DZ_TYPE_TO_OUR.get(info["type"], 0)
    if "rank" in info:
        rk = bvd.DZ_TO_RANK[info["rank"]]
    elif mt == 14:
        rk = 14
    else:
        rk = 0
    ln = int(info.get("len", 1))
    return mt, rk, ln


class SotaSearchDouZeroAdapter:
    """
    Adaptive Belief-Guided Search + C++ Exact Alpha-Beta Endgame Solver playing directly
    inside Kwai's UNMODIFIED DouZero `GameEnv`.
    """
    def __init__(self, agent: SotaV3Agent, position: str, get_move_type_fn, cfg: SearchConfig, seed: int = 1234):
        self.agent = agent
        self.position = position
        self.role_id = bvd.POS_TO_ROLE[position]
        self.get_move_type = get_move_type_fn
        self.cfg = cfg
        self.lib = get_search_lib()
        self.rng_seed = seed
        self.move_times_ms: List[float] = []
        self.n_searched_mid = 0
        self.n_searched_end = 0
        self.ab_solved_sum = 0.0
        self.ab_solved_cnt = 0

    def _encode_state_and_acts(self, infoset):
        legal = infoset.legal_actions
        K = len(legal)
        hand = infoset.player_hand_cards
        hand_len = len(hand)
        pos = self.position
        nxt = bvd.NEXT_POS[pos]
        prv = bvd.PREV_POS[pos]

        my_cnt = bvd.cards_to_counts(hand)
        cc_cnt = bvd.cards_to_counts(infoset.other_hand_cards)
        p_me = bvd.cards_to_counts(infoset.played_cards[pos])
        p_nxt = bvd.cards_to_counts(infoset.played_cards[nxt])
        p_prv = bvd.cards_to_counts(infoset.played_cards[prv])
        bot_cnt = bvd.cards_to_counts(infoset.three_landlord_cards)

        last_move = infoset.last_move
        has_last = (len(last_move) > 0) and (infoset.last_pid != pos)

        pub = np.zeros((1, PUB_DIM_V3), dtype=np.float32)
        p0 = pub[0]
        bvd.write_therm60(p0, 0, my_cnt)
        bvd.write_therm60(p0, 60, cc_cnt)
        bvd.write_therm60(p0, 120, p_me)
        bvd.write_therm60(p0, 180, p_nxt)
        bvd.write_therm60(p0, 240, p_prv)
        bvd.write_therm60(p0, 300, bot_cnt)
        if has_last:
            bvd.write_therm60(p0, 360, bvd.cards_to_counts(last_move))

        off = 420
        for i, seat_name in enumerate((pos, nxt, prv)):
            n = int(infoset.num_cards_left_dict[seat_name])
            p0[off + i * 4 + 0] = n / 20.0
            p0[off + i * 4 + 1] = 1.0 if n == 1 else 0.0
            p0[off + i * 4 + 2] = 1.0 if n == 2 else 0.0
            p0[off + i * 4 + 3] = 1.0 if n <= 4 else 0.0
        off += 12

        is_fm = (pos != "landlord")
        tm_lead = is_fm and has_last and (infoset.last_pid != "landlord") and (infoset.last_pid != pos)
        p0[off + 0] = 1.0 if tm_lead else 0.0
        p0[off + 1] = 0.0 if has_last else 1.0
        off += 2
        if has_last:
            lm_mt, lm_rk, lm_ln = _move_meta(last_move, self.get_move_type)
            p0[off + lm_mt] = 1.0
        else:
            lm_mt = lm_rk = lm_ln = 0
        off += 15
        nb = int(infoset.bomb_num)
        p0[off + 0] = min(nb, 4) / 4.0
        p0[off + 1] = 0.0
        p0[off + 2] = min(float(nb), 6.0) / 6.0
        p0[off + 3] = 0.25
        p0[off + 4] = 0.25

        running = 0
        for r in range(14, -1, -1):
            p0[454 + r] = 1.0 if (my_cnt[r] > 0 and running == 0) else 0.0
            p0[469 + r] = min(running, 12) / 12.0
            running += int(cc_cnt[r])

        hist = np.zeros((1, HIST_LEN, HIST_DIM), dtype=np.float32)
        seq = infoset.card_play_action_seq
        h_sz = len(seq)
        take = min(h_sz, HIST_LEN)
        for i in range(take):
            turn_idx = h_sz - take + i
            mv = seq[turn_idx]
            tok = hist[0, HIST_LEN - take + i]
            mt, _, _ = _move_meta(mv, self.get_move_type)
            if mt != 0:
                bvd.write_therm60(tok, 0, bvd.cards_to_counts(mv))
            tok[60 + mt] = 1.0
            tok[75 + ((turn_idx % 3) - self.role_id) % 3] = 1.0
            tok[78] = 1.0 if mt == 0 else 0.0
            tok[79] = len(mv) / 20.0

        acts = np.zeros((K, ACT_DIM_V3), dtype=np.float32)
        max_cc_s = max_cc_p = max_cc_t = -1
        for r in range(14, -1, -1):
            if max_cc_s < 0 and cc_cnt[r] >= 1: max_cc_s = r
            if r < 13 and max_cc_p < 0 and cc_cnt[r] >= 2: max_cc_p = r
            if r < 13 and max_cc_t < 0 and cc_cnt[r] >= 3: max_cc_t = r
        cur_t, cur_c, cur_b = bvd.decomp_stats_py(my_cnt)
        opp_min = (
            int(infoset.num_cards_left_dict["landlord"])
            if is_fm
            else min(int(infoset.num_cards_left_dict["landlord_down"]), int(infoset.num_cards_left_dict["landlord_up"]))
        )
        tm_pos = "landlord_up" if pos == "landlord_down" else "landlord_down"
        tm_cards = int(infoset.num_cards_left_dict[tm_pos]) if is_fm else opp_min

        for i, mv in enumerate(legal):
            dst = acts[i]
            if not mv:
                bvd.write_therm60(dst, 60, my_cnt)
                dst[120 + 0] = 1.0
                dst[135] = 1.0
                dst[138] = cur_t / 10.0
                dst[140] = cur_c / 15.0
                dst[144] = 1.0 if ((not tm_lead) and opp_min <= 2) else 0.0
                dst[146] = -0.1
                dst[147] = (tm_cards if tm_lead else opp_min) / 20.0
            else:
                mc = bvd.cards_to_counts(mv)
                rem = my_cnt - mc
                bvd.write_therm60(dst, 0, mc)
                bvd.write_therm60(dst, 60, rem)
                mt, mr, _ = _move_meta(mv, self.get_move_type)
                dst[120 + mt] = 1.0
                dst[136] = len(mv) / 20.0
                if len(mv) == hand_len:
                    dst[137] = 1.0
                rem_t, rem_c, rem_b = bvd.decomp_stats_py(rem)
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

        return pub, hist, acts, my_cnt, cc_cnt, has_last, lm_mt, lm_rk, lm_ln

    def act(self, infoset):
        legal = infoset.legal_actions
        K = len(legal)
        if K == 1:
            return legal[0]
        hand = infoset.player_hand_cards
        hand_len = len(hand)
        for a in legal:
            if len(a) == hand_len:
                return a

        t0 = time.perf_counter()
        pub, hist, acts, my_cnt, cc_cnt, has_last, lm_mt, lm_rk, lm_ln = self._encode_state_and_acts(infoset)

        # Single neural forward pass -> policy logits + Belief Head (supports CPU or CUDA!)
        dev = self.agent.device
        eidx = torch.zeros(K, dtype=torch.long, device=dev)
        roles_t = torch.tensor([self.role_id], dtype=torch.long, device=dev)
        is_v4 = isinstance(self.agent, SotaV4Agent)
        with torch.no_grad():
            pub_t = torch.from_numpy(pub).to(dev)
            hist_t = torch.from_numpy(hist).to(dev)
            acts_t = torch.from_numpy(acts).to(dev)
            if is_v4:
                flat_logits, flat_q, _, bel_logits, _, _ = self.agent.net.forward_all(
                    pub_t, hist_t, roles_t, acts_t, eidx, oracle=None
                )
            else:
                flat_logits, flat_q, bel_logits, _, _ = self.agent.net.forward_all(
                    pub_t, hist_t, roles_t, acts_t, eidx, oracle=None
                )
        logits_raw = flat_logits.float().cpu().numpy()
        q_raw = flat_q.float().cpu().numpy()
        logits = logits_raw + (self.cfg.q_blend * q_raw if self.cfg.q_blend > 0.0 else 0.0)
        log_probs = logits_raw - np.log(np.sum(np.exp(logits_raw - logits_raw.max()))) - logits_raw.max()
        probs = np.exp(log_probs)
        top_idx = int(np.argmax(logits))

        if not self.cfg.enable_search:
            self.move_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return legal[top_idx]

        # Determine if Endgame vs Midgame
        n_total = sum(int(v) for v in infoset.num_cards_left_dict.values())
        is_endgame = self.cfg.use_endgame_ab and (n_total <= self.cfg.ab_max_total_cards)

        # Adaptive Early-Exit: skip search on crystal-clear midgame moves, NEVER skip <= 26-card exact endgames!
        want_mid = self.cfg.use_midgame_roll or self.cfg.use_midgame_orc or self.cfg.use_midgame_2ply or self.cfg.use_midgame_3ply
        if (not is_endgame) and ((not want_mid) or probs[top_idx] >= self.cfg.skip_prob):
            self.move_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return legal[top_idx]
        if is_endgame and n_total > 26 and probs[top_idx] >= 0.995:
            self.move_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return legal[top_idx]

        # Prune to top-K plausible candidates
        order = np.argsort(-logits)
        max_k = self.cfg.top_k_end if is_endgame else self.cfg.top_k_mid
        best_l = logits[order[0]]
        cand_ids = [int(order[0])]
        gap_lim = 6.0 if is_endgame else 3.8
        for idx in order[1:max_k]:
            if best_l - logits[idx] <= gap_lim:
                cand_ids.append(int(idx))
        if len(cand_ids) <= 1:
            self.move_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return legal[cand_ids[0]]

        # Compute Belief marginal p_nxt[15] from Belief Head + Bayesian Pass-History Deduction!
        pos = self.position
        nxt = bvd.NEXT_POS[pos]
        prv = bvd.PREV_POS[pos]
        n_nxt = int(infoset.num_cards_left_dict[nxt])
        n_prv = int(infoset.num_cards_left_dict[prv])

        if self.cfg.use_belief:
            bprobs = F.softmax(bel_logits[0].float().cpu(), dim=-1).numpy()  # (2, 15, 5)
            counts_grid = np.arange(5, dtype=np.float32)
            e_nxt = (bprobs[0] * counts_grid).sum(axis=-1)
            e_prv = (bprobs[1] * counts_grid).sum(axis=-1)
            if self.cfg.use_hist_deduction:
                m_nxt, m_prv = self._deduce_belief_multipliers(infoset)
                e_nxt = e_nxt * m_nxt
                e_prv = e_prv * m_prv
            p_nxt = (e_nxt + 0.03) / (e_nxt + e_prv + 0.06)
        else:
            p_nxt = np.full(15, n_nxt / max(1.0, float(n_nxt + n_prv)), dtype=np.float32)

        M = self.cfg.m_worlds_end if is_endgame else self.cfg.m_worlds_mid
        cc_i8 = np.ascontiguousarray(cc_cnt, dtype=np.int8)
        p_nxt_f32 = np.ascontiguousarray(p_nxt, dtype=np.float32)
        worlds_nxt = np.empty((M, 15), dtype=np.int8)
        worlds_prv = np.empty((M, 15), dtype=np.int8)
        self.rng_seed += 131
        self.lib.sample_belief_worlds(
            cc_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            p_nxt_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_nxt, n_prv, M, ctypes.c_uint64(self.rng_seed),
            worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )

        # Pack top-K candidate moves for C++ evaluator
        Kc = len(cand_ids)
        cand_cnts = np.zeros((Kc, 15), dtype=np.int8)
        cand_meta = np.zeros((Kc, 3), dtype=np.int32)
        for j, ci in enumerate(cand_ids):
            mv = legal[ci]
            if mv:
                cand_cnts[j] = bvd.cards_to_counts(mv).astype(np.int8)
            mt, rk, ln = _move_meta(mv, self.get_move_type)
            cand_meta[j, 0] = mt; cand_meta[j, 1] = rk; cand_meta[j, 2] = ln

        my_i8 = np.ascontiguousarray(my_cnt, dtype=np.int8)
        lm_i8 = np.ascontiguousarray(
            bvd.cards_to_counts(infoset.last_move) if has_last else np.zeros(15, dtype=np.int8),
            dtype=np.int8,
        )
        last_role = bvd.POS_TO_ROLE[infoset.last_pid] if (has_last and infoset.last_pid in bvd.POS_TO_ROLE) else -1
        out_vals = np.empty(Kc, dtype=np.float32)
        out_solved = np.empty(Kc, dtype=np.float32)

        mode = 1 if is_endgame else 0
        budget = self.cfg.ab_node_budget if is_endgame else 1

        if is_endgame or self.cfg.use_midgame_roll:
            self.lib.eval_candidates_cpp(
                my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                self.role_id, int(has_last), lm_mt, lm_rk, lm_ln,
                lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                last_role, int(infoset.bomb_num),
                Kc,
                cand_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                cand_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                M,
                worlds_nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                worlds_prv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                mode, budget, 0,
                out_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_solved.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        else:
            out_vals.fill(0.0)

        if is_endgame:
            self.n_searched_end += 1
            solv_mean = float(out_solved.mean())
            self.ab_solved_sum += solv_mean
            self.ab_solved_cnt += 1
            w_ab_eff = self.cfg.w_ab_end * (solv_mean * solv_mean)
            scores = w_ab_eff * out_vals + 0.25 * np.array([log_probs[ci] for ci in cand_ids])
            if solv_mean < 0.85 and (self.cfg.use_midgame_orc or self.cfg.use_midgame_2ply or self.cfg.use_midgame_3ply) and self.cfg.w_orc_mid > 0.0:
                if self.cfg.use_midgame_3ply:
                    orc_vals = self._eval_expectimax_3ply(
                        infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                        Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4,
                        self.cfg.b2_replies, self.cfg.b3_replies
                    )
                else:
                    orc_vals = self._eval_oracle_1ply(
                        infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                        Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4
                    )
                scores = scores + (1.0 - solv_mean) * self.cfg.w_orc_mid * orc_vals
        else:
            self.n_searched_mid += 1
            orc_vals = np.zeros(Kc, dtype=np.float32)
            if self.cfg.use_midgame_3ply and self.cfg.w_orc_mid > 0.0:
                orc_vals = self._eval_expectimax_3ply(
                    infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                    Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4,
                    self.cfg.b2_replies, self.cfg.b3_replies
                )
            elif self.cfg.use_midgame_2ply and self.role_id == 1 and self.cfg.w_orc_mid > 0.0:
                orc_vals = self._eval_expectimax_2ply(
                    infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                    Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4, self.cfg.b2_replies
                )
            elif (self.cfg.use_midgame_orc or self.cfg.use_midgame_2ply) and self.cfg.w_orc_mid > 0.0:
                orc_vals = self._eval_oracle_1ply(
                    infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
                    Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4
                )

            scores = (
                (self.cfg.w_roll_mid * out_vals if self.cfg.use_midgame_roll else 0.0)
                + (self.cfg.w_orc_mid * orc_vals if (self.cfg.use_midgame_orc or self.cfg.use_midgame_2ply or self.cfg.use_midgame_3ply) else 0.0)
                + np.array([log_probs[ci] for ci in cand_ids])
            )

        best_j = int(np.argmax(scores))
        self.move_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return legal[cand_ids[best_j]]

    def _deduce_belief_multipliers(self, infoset) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bayesian Pass-History Card Deduction:
        Replays card_play_action_seq tracking exact remaining cards per seat.
        When nxt or prv PASSED against an OPPONENT's lead (especially lethal 1-3 card threats
        or high singles/pairs), down-weights ranks that would have cleanly beaten that lead!
        """
        mult_role = np.ones((3, 15), dtype=np.float32)
        c_left = [20, 17, 17]
        lead_role = -1
        lead_mt = 0
        lead_rk = -1
        consec_p = 0

        nxt_role = (self.role_id + 1) % 3
        prv_role = (self.role_id + 2) % 3

        for ti, mv in enumerate(infoset.card_play_action_seq):
            actor = ti % 3
            if mv:
                mt, rk, _ = _move_meta(mv, self.get_move_type)
                c_left[actor] -= len(mv)
                lead_role = actor
                lead_mt = mt
                lead_rk = rk
                consec_p = 0
            else:
                consec_p += 1
                if lead_role >= 0 and actor != self.role_id:
                    # Check if passer (`actor`) is an OPPONENT of `lead_role`!
                    opp_lead = (actor == 0) != (lead_role == 0)
                    if opp_lead:
                        l_rem = c_left[lead_role]
                        # STRICT SOUND DEDUCTION: Only deduce on true 1-card/2-card lethal threats
                        # (in early/midgame, strong players routinely save 2s/Jokers and pass on A!)
                        if lead_mt == 1 and lead_rk < 14 and l_rem == 1:
                            mult_role[actor, lead_rk + 1 : 15] *= 0.06
                        elif lead_mt == 2 and lead_rk < 12 and l_rem == 2:
                            mult_role[actor, lead_rk + 1 : 13] *= 0.15
                if consec_p >= 2:
                    lead_role = -1
                    lead_mt = 0
                    consec_p = 0

        return np.clip(mult_role[nxt_role], 0.02, 1.0), np.clip(mult_role[prv_role], 0.02, 1.0)

    def _eval_oracle_1ply(
        self, infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
        Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4: bool
    ) -> np.ndarray:
        played_by_role = np.zeros((3, 15), dtype=np.int8)
        for p_name, r_idx in bvd.POS_TO_ROLE.items():
            played_by_role[r_idx] = bvd.cards_to_counts(infoset.played_cards[p_name]).astype(np.int8)
        bot_i8 = np.ascontiguousarray(bvd.cards_to_counts(infoset.three_landlord_cards), dtype=np.int8)
        seq = infoset.card_play_action_seq
        take_h = min(len(seq), 23)
        h_meta = np.zeros((max(1, take_h), 3), dtype=np.int32)
        h_cnts = np.zeros((max(1, take_h), 15), dtype=np.int8)
        for i in range(take_h):
            ti = len(seq) - take_h + i
            mv_h = seq[ti]
            mt_h, _, _ = _move_meta(mv_h, self.get_move_type)
            h_meta[i, 0] = ti % 3; h_meta[i, 1] = mt_h; h_meta[i, 2] = len(mv_h)
            if mv_h:
                h_cnts[i] = bvd.cards_to_counts(mv_h).astype(np.int8)

        BM = Kc * M
        ch_pub = np.empty((BM, PUB_DIM_V3), dtype=np.float32)
        ch_hist = np.empty((BM, HIST_LEN, HIST_DIM), dtype=np.float32)
        ch_orc = np.empty((BM, 120), dtype=np.float32)
        self.lib.step_and_encode_children_v3(
            my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.role_id,
            played_by_role.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            bot_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(has_last), lm_mt, lm_rk, lm_ln,
            lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            last_role, int(infoset.bomb_num),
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
        nxt_role = (self.role_id + 1) % 3
        rel_sign = 1.0 if self.role_id == 1 else -1.0
        with torch.no_grad():
            nr_t = torch.full((BM,), nxt_role, dtype=torch.long, device=dev)
            ch_pub_t = torch.from_numpy(ch_pub).to(dev)
            ch_hist_t = torch.from_numpy(ch_hist).to(dev)
            ch_orc_t = torch.from_numpy(ch_orc).to(dev)
            if is_v4:
                v_both = self.agent.net.oracle_values_only(ch_pub_t, ch_hist_t, nr_t, ch_orc_t)
                v_next = v_both[:, 0].float().cpu().numpy()
            else:
                s_ctx, _ = self.agent.net.encode_shared(ch_pub_t, ch_hist_t, nr_t)
                exp_n = self.agent.net.experts[nxt_role]
                r_ctx, _ = exp_n.refine_state(s_ctx)
                v_next = exp_n.oracle_value(r_ctx, ch_orc_t).float().cpu().numpy()
        return (rel_sign * v_next).reshape(Kc, M).mean(axis=1)

    def _eval_expectimax_2ply(
        self, infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
        Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4: bool, B2: int = 3
    ) -> np.ndarray:
        """
        True 2-Ply Belief-Sampled Expectimax:
          me plays cand_k -> nxt plays top-B2 neural replies -> prv evaluated by V_oracle!
        Exact teammate cooperation: MAX over nxt replies if nxt is Farmer teammate (my_role==1),
        MIN over nxt replies if nxt is opponent (my_role in {0, 2})!
        """
        played_by_role = np.zeros((3, 15), dtype=np.int8)
        for p_name, r_idx in bvd.POS_TO_ROLE.items():
            played_by_role[r_idx] = bvd.cards_to_counts(infoset.played_cards[p_name]).astype(np.int8)
        bot_i8 = np.ascontiguousarray(bvd.cards_to_counts(infoset.three_landlord_cards), dtype=np.int8)
        seq = infoset.card_play_action_seq
        take_h = min(len(seq), 22)
        h_meta = np.zeros((max(1, take_h), 3), dtype=np.int32)
        h_cnts = np.zeros((max(1, take_h), 15), dtype=np.int8)
        for i in range(take_h):
            ti = len(seq) - take_h + i
            mv_h = seq[ti]
            mt_h, _, _ = _move_meta(mv_h, self.get_move_type)
            h_meta[i, 0] = ti % 3; h_meta[i, 1] = mt_h; h_meta[i, 2] = len(mv_h)
            if mv_h:
                h_cnts[i] = bvd.cards_to_counts(mv_h).astype(np.int8)

        BM = Kc * M
        nxt_lethal = np.zeros(BM, dtype=np.int8)
        n_act_arr = np.zeros(1, dtype=np.int32)
        tot_k1_arr = np.zeros(1, dtype=np.int32)
        handle = self.lib.create_2ply_children(
            my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.role_id,
            played_by_role.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            bot_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(has_last), lm_mt, lm_rk, lm_ln,
            lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            last_role, int(infoset.bomb_num),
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
            nxt_is_teammate = (self.role_id == 1)
            nxt_win_val = 1.0 if nxt_is_teammate else -1.0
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

                dev = self.agent.device
                nxt_role = (self.role_id + 1) % 3
                prv_role = (self.role_id + 2) % 3
                eidx1, cidx1, max_k1 = make_pack_indices(lens1)
                with torch.no_grad():
                    nr_t = torch.full((n_act,), nxt_role, dtype=torch.long, device=dev)
                    ei_t = torch.from_numpy(eidx1).to(dev)
                    ci_t = torch.from_numpy(cidx1).to(dev)
                    p1_t = torch.from_numpy(pub1).to(dev)
                    h1_t = torch.from_numpy(hist1).to(dev)
                    a1_t = torch.from_numpy(acts1).to(dev)
                    if is_v4:
                        fl1, _, _, _, _, _ = self.agent.net.forward_all(
                            p1_t, h1_t, nr_t, a1_t, ei_t, oracle=None, cand_idx=ci_t
                        )
                    else:
                        fl1, _, _, _, _ = self.agent.net.forward_all(
                            p1_t, h1_t, nr_t, a1_t, ei_t, oracle=None
                        )
                    pad1, msk1 = scatter_logits_fast(fl1.float(), ei_t, ci_t, n_act, max_k1)
                    pad1 = pad1.masked_fill(~msk1, -1e9)
                    tk = min(B2, max_k1)
                    top_v, top_i = torch.topk(pad1, k=tk, dim=-1)
                    probs1 = F.softmax(top_v, dim=-1).cpu().numpy()
                    tv_np = top_v.cpu().numpy()
                    ti_np = top_i.cpu().numpy()

                reply_ids = np.full((n_act, B2), -1, dtype=np.int32)
                for i in range(n_act):
                    for b in range(tk):
                        if tv_np[i, b] > -1e8:
                            reply_ids[i, b] = ti_np[i, b]

                max_gc = n_act * B2
                pub2 = np.empty((max_gc, PUB_DIM_V3), dtype=np.float32)
                hist2 = np.empty((max_gc, HIST_LEN, HIST_DIM), dtype=np.float32)
                orc2 = np.empty((max_gc, 120), dtype=np.float32)
                ppos = np.empty((max_gc, 2), dtype=np.int32)
                n_gc = self.lib.step_2ply_grandchildren(
                    handle,
                    reply_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    B2,
                    pub2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    hist2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    orc2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ppos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )

                if n_gc > 0:
                    # rel_sign_2ply converts V_oracle(prv_role) -> my_role's perspective!
                    rel_sign_2ply = 1.0 if self.role_id == 2 else -1.0
                    with torch.no_grad():
                        pr_t = torch.full((n_gc,), prv_role, dtype=torch.long, device=dev)
                        p2_t = torch.from_numpy(pub2[:n_gc]).to(dev)
                        h2_t = torch.from_numpy(hist2[:n_gc]).to(dev)
                        o2_t = torch.from_numpy(orc2[:n_gc]).to(dev)
                        if is_v4:
                            v2 = self.agent.net.oracle_values_only(p2_t, h2_t, pr_t, o2_t)[:, 0].float().cpu().numpy()
                        else:
                            s_ctx, _ = self.agent.net.encode_shared(p2_t, h2_t, pr_t)
                            exp_p = self.agent.net.experts[prv_role]
                            r_ctx, _ = exp_p.refine_state(s_ctx)
                            v2 = exp_p.oracle_value(r_ctx, o2_t).float().cpu().numpy()
                    v2_my = rel_sign_2ply * v2

                    # Aggregate per active child: 50% best-response (max/min) + 50% policy-weighted expectimax!
                    gc_mat = np.full((n_act, B2), np.nan, dtype=np.float32)
                    for g_i in range(n_gc):
                        gc_mat[ppos[g_i, 0], ppos[g_i, 1]] = v2_my[g_i]
                    for i in range(n_act):
                        row = gc_mat[i, :tk]
                        valid = ~np.isnan(row)
                        if valid.any():
                            vr = row[valid]
                            pr = probs1[i][valid]
                            pr = pr / max(1e-6, float(pr.sum()))
                            exp_v = float(np.dot(vr, pr))
                            if nxt_is_teammate:
                                child_vals[idx1[i]] = 0.45 * float(vr.max()) + 0.55 * exp_v
                            else:
                                # Policy-weighted expectimax avoids PIMC worst-case over-pessimism for Landlord!
                                child_vals[idx1[i]] = exp_v
        finally:
            self.lib.destroy_2ply_children(handle)

        return child_vals.reshape(Kc, M).mean(axis=1)

    def _eval_expectimax_3ply(
        self, infoset, my_i8, has_last, lm_mt, lm_rk, lm_ln, lm_i8, last_role,
        Kc, cand_cnts, cand_meta, M, worlds_nxt, worlds_prv, is_v4: bool, B2: int = 3, B3: int = 2
    ) -> np.ndarray:
        """
        Full-Round 3-Ply Trick-Complete Belief-Sampled Expectimax:
          me plays cand_k -> nxt plays top-B2 replies -> prv plays top-B3 replies -> ME evaluated by V_oracle!
        Completes the entire 3-player cycle (seeing BOTH opponents respond when Landlord, or BOTH
        teammate assist + Landlord counter when Farmer) and evaluates V_oracle on ME's own turn!
        """
        played_by_role = np.zeros((3, 15), dtype=np.int8)
        for p_name, r_idx in bvd.POS_TO_ROLE.items():
            played_by_role[r_idx] = bvd.cards_to_counts(infoset.played_cards[p_name]).astype(np.int8)
        bot_i8 = np.ascontiguousarray(bvd.cards_to_counts(infoset.three_landlord_cards), dtype=np.int8)
        seq = infoset.card_play_action_seq
        take_h = min(len(seq), 21)
        h_meta = np.zeros((max(1, take_h), 3), dtype=np.int32)
        h_cnts = np.zeros((max(1, take_h), 15), dtype=np.int8)
        for i in range(take_h):
            ti = len(seq) - take_h + i
            mv_h = seq[ti]
            mt_h, _, _ = _move_meta(mv_h, self.get_move_type)
            h_meta[i, 0] = ti % 3; h_meta[i, 1] = mt_h; h_meta[i, 2] = len(mv_h)
            if mv_h:
                h_cnts[i] = bvd.cards_to_counts(mv_h).astype(np.int8)

        BM = Kc * M
        nxt_lethal = np.zeros(BM, dtype=np.int8)
        n_act_arr = np.zeros(1, dtype=np.int32)
        tot_k1_arr = np.zeros(1, dtype=np.int32)
        handle = self.lib.create_2ply_children(
            my_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.role_id,
            played_by_role.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            bot_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(has_last), lm_mt, lm_rk, lm_ln,
            lm_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            last_role, int(infoset.bomb_num),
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
            nxt_role = (self.role_id + 1) % 3
            prv_role = (self.role_id + 2) % 3
            nxt_is_teammate = (self.role_id == 1)
            prv_is_teammate = (self.role_id == 2)
            nxt_win_val = 1.0 if nxt_is_teammate else -1.0
            prv_win_val = 1.0 if prv_is_teammate else -1.0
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
                    if is_v4:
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
                    # Sharp play-temperature (tau=0.6) infoset blueprint policy: zero perfect-info strategy fusion!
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
                            if is_v4:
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
                                mr_t = torch.full((n_lf,), self.role_id, dtype=torch.long, device=dev)
                                p3_t = torch.from_numpy(pub3[:n_lf]).to(dev)
                                h3_t = torch.from_numpy(hist3[:n_lf]).to(dev)
                                o3_t = torch.from_numpy(orc3[:n_lf]).to(dev)
                                if is_v4:
                                    v3 = self.agent.net.oracle_values_only(p3_t, h3_t, mr_t, o3_t)[:, 0].float().cpu().numpy()
                                else:
                                    s_ctx, _ = self.agent.net.encode_shared(p3_t, h3_t, mr_t)
                                    exp_m = self.agent.net.experts[self.role_id]
                                    r_ctx, _ = exp_m.refine_state(s_ctx)
                                    v3 = exp_m.oracle_value(r_ctx, o3_t).float().cpu().numpy()
                            # Exact +1.0 when ME wins immediately on ply 4; V_oracle is already from ME's perspective!
                            v3 = np.where(me_lethal[:n_lf] != 0, 1.0, v3).astype(np.float32)

                            lf_mat = np.full((n_gca, B3), np.nan, dtype=np.float32)
                            lf_mat[gc_pos[:n_lf, 0], gc_pos[:n_lf, 1]] = v3
                            for i in range(n_gca):
                                row = lf_mat[i, :tk2]
                                valid = ~np.isnan(row)
                                if valid.any():
                                    vr = row[valid]
                                    pr = probs2[i][valid]
                                    pr = pr / max(1e-6, float(pr.sum()))
                                    gc_vals[gc_idx[i]] = float(np.dot(vr, pr))

                    gc_mat = np.full((n_act, B2), np.nan, dtype=np.float32)
                    gc_mat[ppos[:n_gc, 0], ppos[:n_gc, 1]] = gc_vals
                    for i in range(n_act):
                        row = gc_mat[i, :tk1]
                        valid = ~np.isnan(row)
                        if valid.any():
                            vr = row[valid]
                            pr = probs1[i][valid]
                            pr = pr / max(1e-6, float(pr.sum()))
                            child_vals[idx1[i]] = float(np.dot(vr, pr))
        finally:
            self.lib.destroy_2ply_children(handle)

        return child_vals.reshape(Kc, M).mean(axis=1)


def _pareto_worker(args_tuple):
    douzero_dir, ckpt_path, baseline_dir, deal_seeds, cfg = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if douzero_dir not in sys.path:
        sys.path.insert(0, douzero_dir)
    from douzero.env.game import GameEnv
    from douzero.env.move_detector import get_move_type
    from douzero.evaluation.deep_agent import DeepAgent

    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})

    dz_ld = DeepAgent("landlord", os.path.join(baseline_dir, "landlord.ckpt"))
    dz_dn = DeepAgent("landlord_down", os.path.join(baseline_dir, "landlord_down.ckpt"))
    dz_up = DeepAgent("landlord_up", os.path.join(baseline_dir, "landlord_up.ckpt"))

    meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sota = SotaV4Agent.load(ckpt_path, device="cpu") if meta.get("arch", "").startswith("sota_v4") else SotaV3Agent.load(ckpt_path, device="cpu")
    s_ld = SotaSearchDouZeroAdapter(sota, "landlord", get_move_type, cfg, seed=deal_seeds[0] * 17 + 1)
    s_dn = SotaSearchDouZeroAdapter(sota, "landlord_down", get_move_type, cfg, seed=deal_seeds[0] * 17 + 2)
    s_up = SotaSearchDouZeroAdapter(sota, "landlord_up", get_move_type, cfg, seed=deal_seeds[0] * 17 + 3)

    ld_wins = fm_wins = 0
    ld_adp = fm_adp = 0.0

    for seed in deal_seeds:
        deal = bvd.make_deal(seed)
        env_a = GameEnv({"landlord": s_ld, "landlord_down": dz_dn, "landlord_up": dz_up})
        env_a.card_play_init({k: list(v) for k, v in deal.items()})
        while not env_a.game_over:
            env_a.step()
        ma = float(2 ** env_a.bomb_num)
        if env_a.winner == "landlord":
            ld_wins += 1; ld_adp += 2.0 * ma
        else:
            ld_adp -= 2.0 * ma

        env_b = GameEnv({"landlord": dz_ld, "landlord_down": s_dn, "landlord_up": s_up})
        env_b.card_play_init({k: list(v) for k, v in deal.items()})
        while not env_b.game_over:
            env_b.step()
        mb = float(2 ** env_b.bomb_num)
        if env_b.winner == "farmer":
            fm_wins += 1; fm_adp += 1.0 * mb
        else:
            fm_adp -= 1.0 * mb

    all_ms = s_ld.move_times_ms + s_dn.move_times_ms + s_up.move_times_ms
    n_mid = s_ld.n_searched_mid + s_dn.n_searched_mid + s_up.n_searched_mid
    n_end = s_ld.n_searched_end + s_dn.n_searched_end + s_up.n_searched_end
    ab_sum = s_ld.ab_solved_sum + s_dn.ab_solved_sum + s_up.ab_solved_sum
    ab_cnt = s_ld.ab_solved_cnt + s_dn.ab_solved_cnt + s_up.ab_solved_cnt
    return len(deal_seeds), ld_wins, ld_adp, fm_wins, fm_adp, all_ms, n_mid, n_end, ab_sum, ab_cnt


def run_pareto_config(douzero_dir: str, ckpt_path: str, baseline: str, cfg: SearchConfig, deals: int, workers: int, seed: int):
    # Precompile once before spawning workers!
    get_search_lib()
    bdir = os.path.join(douzero_dir, "baselines", baseline)
    seeds = list(range(seed, seed + deals))
    chunks = [seeds[i::workers] for i in range(workers)]
    tasks = [(douzero_dir, ckpt_path, bdir, ch, cfg) for ch in chunks if ch]

    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=len(tasks)) as pool:
        outs = pool.map(_pareto_worker, tasks)
    dt = time.perf_counter() - t0

    tot = sum(o[0] for o in outs)
    ld_wp = sum(o[1] for o in outs) / tot
    ld_adp = sum(o[2] for o in outs) / tot
    fm_wp = sum(o[3] for o in outs) / tot
    fm_adp = sum(o[4] for o in outs) / tot
    all_ms = [x for o in outs for x in o[5]]
    n_mid = sum(o[6] for o in outs)
    n_end = sum(o[7] for o in outs)
    ab_sum = sum(o[8] for o in outs)
    ab_cnt = sum(o[9] for o in outs)

    mean_ms = float(np.mean(all_ms)) if all_ms else 0.0
    p95_ms = float(np.percentile(all_ms, 95)) if all_ms else 0.0
    exact_rate = (ab_sum / ab_cnt * 100.0) if ab_cnt > 0 else 0.0
    wp = 0.5 * (ld_wp + fm_wp)
    net_adp = 0.5 * (ld_adp + 2.0 * fm_adp)
    print(
        f"  [{cfg.name:20s}] vs {baseline:11s} | WP={wp*100:5.1f}% (LD={ld_wp*100:5.1f}%, FM={fm_wp*100:5.1f}%) | "
        f"ADP={net_adp:+5.2f} | avg={mean_ms:5.1f}ms (p95={p95_ms:6.1f}ms) | "
        f"end_exact={exact_rate:4.1f}% (mid={n_mid}, end={n_end}) | {dt:.1f}s",
        flush=True,
    )
    return wp, net_adp, mean_ms


def main():
    ap = argparse.ArgumentParser(description="Thinking-Time Pareto Sweep: SOTA v3.0 + C++ Search vs Official DouZero")
    ap.add_argument("--douzero-dir", type=str, default=os.path.expanduser("~/DouZero"))
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--baseline", type=str, default="douzero_WP")
    ap.add_argument("--deals", type=int, default=160)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202601)
    args = ap.parse_args()

    configs = [
        SearchConfig(name="0-ply_neural", enable_search=False),
        SearchConfig(
            name="ab28_tt_only", enable_search=True, skip_prob=0.88,
            use_midgame_roll=False, use_midgame_orc=False,
            top_k_end=8, m_worlds_end=20, ab_max_total_cards=28, ab_node_budget=12000,
        ),
        SearchConfig(
            name="v4_orc1ply+ab28", enable_search=True, skip_prob=0.80,
            use_midgame_roll=False, use_midgame_orc=True, w_orc_mid=2.5,
            top_k_mid=5, m_worlds_mid=12,
            top_k_end=8, m_worlds_end=20, ab_max_total_cards=28, ab_node_budget=12000,
        ),
        SearchConfig(
            name="v4_deep_orc+ab28", enable_search=True, skip_prob=0.88,
            use_midgame_roll=False, use_midgame_orc=True, w_orc_mid=3.0,
            top_k_mid=6, m_worlds_mid=16,
            top_k_end=10, m_worlds_end=24, ab_max_total_cards=28, ab_node_budget=18000,
        ),
    ]

    print(f"===============================================================================================")
    print(f"  THINKING-TIME PARETO SWEEP | ckpt={os.path.basename(args.ckpt)} | {args.deals} dup deals ({args.deals*2} games)")
    print(f"===============================================================================================", flush=True)
    for cfg in configs:
        run_pareto_config(args.douzero_dir, args.ckpt, args.baseline, cfg, args.deals, args.workers, args.seed)


if __name__ == "__main__":
    main()
