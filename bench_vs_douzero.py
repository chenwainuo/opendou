"""
Official Apples-to-Apples Duplicate-Deal Mirror Benchmark against Kwai's Pretrained DouZero!

Supports BOTH SOTA v2.1 (`sota_unified_v2.1`) AND SOTA v3.0 40M Role-MoE (`sota_v3_moe40m`)
automatically! Runs INSIDE Kwai's UNMODIFIED `douzero.env.game.GameEnv` using Kwai's UNMODIFIED
`douzero.evaluation.deep_agent.DeepAgent` (`sl`, `douzero_WP`, `douzero_ADP`).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from fast_env import PUB_DIM, PUB_DIM_V3, HIST_LEN, HIST_DIM, ACT_DIM, ACT_DIM_V3
from sota_model import SotaDouDiZhuAgent
from sota_v3_model import SotaV3Agent
from sota_v4_model import SotaV4Agent

DZ_TO_RANK = {
    3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
    11: 8, 12: 9, 13: 10, 14: 11, 17: 12, 20: 13, 30: 14,
}
POS_TO_ROLE = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}
NEXT_POS = {"landlord": "landlord_down", "landlord_down": "landlord_up", "landlord_up": "landlord"}
PREV_POS = {"landlord": "landlord_up", "landlord_down": "landlord", "landlord_up": "landlord_down"}

DZ_TYPE_TO_OUR = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 13, 5: 14, 6: 4, 7: 5,
    8: 6, 9: 7, 10: 8, 11: 9, 12: 10, 13: 11, 14: 12, 15: 0,
}


def cards_to_counts(cards: List[int]) -> np.ndarray:
    c = np.zeros(15, dtype=np.int32)
    for x in cards:
        c[DZ_TO_RANK[x]] += 1
    return c


def write_therm60(dst: np.ndarray, offset: int, cnt: np.ndarray):
    for r in range(15):
        v = int(cnt[r])
        if v > 0:
            dst[offset + r * 4 : offset + r * 4 + min(v, 4)] = 1.0


def decomp_stats_py(hand: np.ndarray) -> Tuple[int, float, int]:
    """Exact 1:1 mirror of FastGame::decomp_stats in ddz_fast.cpp."""
    c = hand.copy()
    if int(c.sum()) == 0:
        return 0, 20.0, 0
    turns = 0
    bombs = 0
    ctrl = 0.0
    if c[13] == 1 and c[14] == 1:
        c[13] = 0; c[14] = 0; turns += 1; ctrl += 7.5; bombs += 1
    for r in range(13):
        if c[r] == 4:
            c[r] = 0; turns += 1; ctrl += 5.5 + 0.15 * r; bombs += 1
    # Straights (len >= 5)
    while True:
        best_s = -1; best_l = 0; cur = 0
        for r in range(12):
            if c[r] >= 1:
                cur += 1
                if cur >= 5 and cur > best_l:
                    best_l = cur; best_s = r - cur + 1
            else:
                cur = 0
        if best_l >= 5:
            c[best_s : best_s + best_l] -= 1
            turns += 1
        else:
            break
    # Pair straights (len >= 3)
    while True:
        best_s = -1; best_l = 0; cur = 0
        for r in range(12):
            if c[r] >= 2:
                cur += 1
                if cur >= 3 and cur > best_l:
                    best_l = cur; best_s = r - cur + 1
            else:
                cur = 0
        if best_l >= 3:
            c[best_s : best_s + best_l] -= 2
            turns += 1
        else:
            break
    tri = prs = sng = 0
    for r in range(15):
        if c[r] == 3: tri += 1
        elif c[r] == 2: prs += 1
        elif c[r] == 1: sng += 1
    if c[14] == 1: ctrl += 4.2
    if c[13] == 1: ctrl += 3.2
    ctrl += c[12] * 2.2 + c[11] * 0.9 + c[10] * 0.35
    rem_s = max(0, sng - tri)
    left_w = max(0, tri - sng)
    rem_p = max(0, prs - left_w)
    turns += tri + rem_p + rem_s
    return turns, float(ctrl), bombs


class SotaDouZeroAdapter:
    """Wraps SotaDouDiZhuAgent (v2.1), SotaV3Agent (v3.0), or SotaV4Agent (v4.0) inside official DouZero GameEnv."""
    def __init__(self, agent, arch_ver: int, position: str, get_move_type_fn, q_blend: float = 0.0):
        self.agent = agent
        self.arch_ver = arch_ver  # 2, 3, or 4
        self.is_v3 = arch_ver >= 3
        self.position = position
        self.role_id = POS_TO_ROLE[position]
        self.get_move_type = get_move_type_fn
        self.q_blend = q_blend

    def _mtype(self, move: List[int]) -> int:
        if not move:
            return 0
        return DZ_TYPE_TO_OUR.get(self.get_move_type(move)["type"], 0)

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

        pos = self.position
        nxt = NEXT_POS[pos]
        prv = PREV_POS[pos]
        my_cnt = cards_to_counts(hand)
        cc_cnt = cards_to_counts(infoset.other_hand_cards)
        p_me = cards_to_counts(infoset.played_cards[pos])
        p_nxt = cards_to_counts(infoset.played_cards[nxt])
        p_prv = cards_to_counts(infoset.played_cards[prv])
        bot_cnt = cards_to_counts(infoset.three_landlord_cards)

        last_move = infoset.last_move
        has_last = (len(last_move) > 0) and (infoset.last_pid != pos)

        pub = np.zeros((1, PUB_DIM_V3 if self.is_v3 else PUB_DIM), dtype=np.float32)
        p0 = pub[0]
        write_therm60(p0, 0, my_cnt)
        write_therm60(p0, 60, cc_cnt)
        write_therm60(p0, 120, p_me)
        write_therm60(p0, 180, p_nxt)
        write_therm60(p0, 240, p_prv)
        write_therm60(p0, 300, bot_cnt)
        if has_last:
            write_therm60(p0, 360, cards_to_counts(last_move))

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
            p0[off + self._mtype(last_move)] = 1.0
        off += 15
        nb = int(infoset.bomb_num)
        p0[off + 0] = min(nb, 4) / 4.0
        p0[off + 1] = 0.0
        p0[off + 2] = min(float(nb), 6.0) / 6.0
        p0[off + 3] = 0.25
        p0[off + 4] = 0.25

        if self.is_v3:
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
            mt = self._mtype(mv)
            if mt != 0:
                write_therm60(tok, 0, cards_to_counts(mv))
            tok[60 + mt] = 1.0
            tok[75 + ((turn_idx % 3) - self.role_id) % 3] = 1.0
            tok[78] = 1.0 if mt == 0 else 0.0
            tok[79] = len(mv) / 20.0

        act_dim = ACT_DIM_V3 if self.is_v3 else ACT_DIM
        acts = np.zeros((K, act_dim), dtype=np.float32)

        if self.is_v3:
            max_cc_s = max_cc_p = max_cc_t = -1
            for r in range(14, -1, -1):
                if max_cc_s < 0 and cc_cnt[r] >= 1: max_cc_s = r
                if r < 13 and max_cc_p < 0 and cc_cnt[r] >= 2: max_cc_p = r
                if r < 13 and max_cc_t < 0 and cc_cnt[r] >= 3: max_cc_t = r
            cur_t, cur_c, cur_b = decomp_stats_py(my_cnt)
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
                write_therm60(dst, 60, my_cnt)
                dst[120 + 0] = 1.0
                dst[135] = 1.0
                if self.is_v3:
                    dst[138] = cur_t / 10.0
                    dst[140] = cur_c / 15.0
                    dst[144] = 1.0 if ((not tm_lead) and opp_min <= 2) else 0.0
                    dst[146] = -0.1
                    dst[147] = (tm_cards if tm_lead else opp_min) / 20.0
            else:
                mc = cards_to_counts(mv)
                rem = my_cnt - mc
                write_therm60(dst, 0, mc)
                write_therm60(dst, 60, rem)
                mt_info = self.get_move_type(mv)
                mt = DZ_TYPE_TO_OUR.get(mt_info["type"], 0)
                dst[120 + mt] = 1.0
                dst[136] = len(mv) / 20.0
                if len(mv) == hand_len:
                    dst[137] = 1.0
                if self.is_v3:
                    rem_t, rem_c, rem_b = decomp_stats_py(rem)
                    mr = DZ_TO_RANK[mt_info["rank"]] if "rank" in mt_info else (14 if mt == 14 else 0)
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

        roles_np = np.array([self.role_id], dtype=np.int64)
        lens_np = np.array([K], dtype=np.int32)
        if self.arch_ver == 4:
            chosen, _, _ = self.agent.act_plays_v4(
                pub, hist, roles_np, acts, lens_np, greedy=True, q_blend=self.q_blend
            )
        elif self.arch_ver == 3:
            chosen, _, _ = self.agent.act_plays_v3(
                pub, hist, roles_np, acts, lens_np, greedy=True, q_blend=self.q_blend
            )
        else:
            chosen, _, _ = self.agent.act_plays_unified(pub, hist, roles_np, acts, lens_np, greedy=True)
        return legal[int(chosen[0])]


def make_deal(seed: int) -> Dict[str, List[int]]:
    rng = np.random.default_rng(seed)
    deck = [c for c in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17) for _ in range(4)] + [20, 30]
    rng.shuffle(deck)
    bottom = sorted(deck[51:])
    return {
        "landlord": sorted(deck[:17] + bottom),
        "landlord_down": sorted(deck[17:34]),
        "landlord_up": sorted(deck[34:51]),
        "three_landlord_cards": bottom,
    }


def _worker_run_slice(args_tuple):
    douzero_dir, ckpt_path, baseline_dir, deal_seeds, q_blend = args_tuple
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
    arch = meta.get("arch", "")
    if arch.startswith("sota_v4"):
        arch_ver = 4
        sota = SotaV4Agent.load(ckpt_path, device="cpu")
    elif arch.startswith("sota_v3"):
        arch_ver = 3
        sota = SotaV3Agent.load(ckpt_path, device="cpu")
    else:
        arch_ver = 2
        sota = SotaDouDiZhuAgent.load(ckpt_path, device="cpu")
    sota_ld = SotaDouZeroAdapter(sota, arch_ver, "landlord", get_move_type, q_blend=q_blend)
    sota_dn = SotaDouZeroAdapter(sota, arch_ver, "landlord_down", get_move_type, q_blend=q_blend)
    sota_up = SotaDouZeroAdapter(sota, arch_ver, "landlord_up", get_move_type, q_blend=q_blend)

    ld_wins = fm_wins = 0
    ld_adp_sum = fm_adp_sum = 0.0

    for seed in deal_seeds:
        deal = make_deal(seed)
        env_a = GameEnv({"landlord": sota_ld, "landlord_down": dz_dn, "landlord_up": dz_up})
        env_a.card_play_init({k: list(v) for k, v in deal.items()})
        while not env_a.game_over:
            env_a.step()
        mult_a = float(2 ** env_a.bomb_num)
        if env_a.winner == "landlord":
            ld_wins += 1; ld_adp_sum += 2.0 * mult_a
        else:
            ld_adp_sum -= 2.0 * mult_a

        env_b = GameEnv({"landlord": dz_ld, "landlord_down": sota_dn, "landlord_up": sota_up})
        env_b.card_play_init({k: list(v) for k, v in deal.items()})
        while not env_b.game_over:
            env_b.step()
        mult_b = float(2 ** env_b.bomb_num)
        if env_b.winner == "farmer":
            fm_wins += 1; fm_adp_sum += 1.0 * mult_b
        else:
            fm_adp_sum -= 1.0 * mult_b

    return len(deal_seeds), ld_wins, ld_adp_sum, fm_wins, fm_adp_sum


def evaluate_vs_baseline(
    douzero_dir: str, ckpt_path: str, baseline_name: str,
    n_deals: int = 200, workers: int = 8, base_seed: int = 202601, q_blend: float = 0.0,
) -> Dict[str, float]:
    baseline_dir = os.path.join(douzero_dir, "baselines", baseline_name)
    all_seeds = list(range(base_seed, base_seed + n_deals))
    chunks = [all_seeds[i::workers] for i in range(workers)]
    tasks = [(douzero_dir, ckpt_path, baseline_dir, ch, q_blend) for ch in chunks if ch]

    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=len(tasks)) as pool:
        outs = pool.map(_worker_run_slice, tasks)
    dt = time.perf_counter() - t0

    tot = sum(o[0] for o in outs)
    ld_wp = sum(o[1] for o in outs) / tot
    ld_adp = sum(o[2] for o in outs) / tot
    fm_wp = sum(o[3] for o in outs) / tot
    fm_adp = sum(o[4] for o in outs) / tot
    return {
        "deals": tot, "games": tot * 2,
        "wp": 0.5 * (ld_wp + fm_wp), "ld_wp": ld_wp, "fm_wp": fm_wp,
        "ld_adp": ld_adp, "fm_adp": fm_adp, "net_adp": 0.5 * (ld_adp + 2.0 * fm_adp), "sec": dt,
    }


def main():
    ap = argparse.ArgumentParser(description="Mirror Benchmark: SOTA v2.1 / v3.0 vs Official Kwai DouZero")
    ap.add_argument("--douzero-dir", type=str, default=os.path.expanduser("~/DouZero"))
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--baselines", nargs="+", default=["sl", "douzero_WP", "douzero_ADP"])
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--q-blend", type=float, default=0.0, help="Optional Q-value blend for v3.0")
    ap.add_argument("--seed", type=int, default=202601)
    args = ap.parse_args()

    for ckpt in args.ckpts:
        if not os.path.exists(ckpt):
            print(f"[SKIP] Missing checkpoint: {ckpt}")
            continue
        meta = torch.load(ckpt, map_location="cpu", weights_only=False)
        tag = f"{os.path.basename(ckpt)} (arch={meta.get('arch','v2')}, iter={meta.get('iter','?')}, games={meta.get('games','?')})"
        print(f"\n=========================================================================")
        print(f"  BENCHMARKING: {tag}")
        print(f"  {args.deals} duplicate deals ({args.deals*2} games) per official Kwai baseline")
        print(f"=========================================================================", flush=True)
        for b in args.baselines:
            res = evaluate_vs_baseline(
                args.douzero_dir, ckpt, b, n_deals=args.deals,
                workers=args.workers, base_seed=args.seed, q_blend=args.q_blend,
            )
            print(
                f"  vs {b:12s} | AVG WP = {res['wp']*100:5.1f}% "
                f"(As LD: {res['ld_wp']*100:5.1f}%, As FM: {res['fm_wp']*100:5.1f}%) | "
                f"Net ADP = {res['net_adp']:+6.2f} "
                f"(LD {res['ld_adp']:+5.2f}, FM {res['fm_adp']:+5.2f}) | {res['sec']:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
