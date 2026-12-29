"""
Official Apples-to-Apples Duplicate-Deal Mirror Benchmark against NetEase/SJTU/CMU's
NeurIPS 2022 Pretrained `PerfectDou` (2.5 Billion Frames ONNX)!

Runs inside PerfectDou's UNMODIFIED `perfectdou.env.game.GameEnv` via `/opt/conda/envs/py37_pd/bin/python`.
Supports BOTH SOTA v3.0 AND SOTA v4.0 (0-ply OR Belief-Guided Search + Zobrist-TT Endgame Solver)!
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def _patch_torch113():
    if not hasattr(F, "scaled_dot_product_attention"):
        def _sdpa_compat(q, k, v, attn_mask=None):
            sc = 1.0 / math.sqrt(q.shape[-1])
            scores = torch.matmul(q, k.transpose(-2, -1)) * sc
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, -1e9)
            return torch.matmul(F.softmax(scores, dim=-1), v)
        F.scaled_dot_product_attention = _sdpa_compat

    _orig_load = torch.load
    def _load_compat(*a, **kw):
        kw.pop("weights_only", None)
        return _orig_load(*a, **kw)
    torch.load = _load_compat


_patch_torch113()

import bench_vs_douzero as bvd
from sota_v3_model import SotaV3Agent
from sota_v4_model import SotaV4Agent
from search_agent import SearchConfig, SotaSearchDouZeroAdapter, get_search_lib


def _worker_vs_pd(args_tuple):
    pd_dir, ckpt_path, deal_seeds, use_search, search_cfg_dict, q_blend, device_str, omp_threads = args_tuple
    os.environ["OMP_NUM_THREADS"] = str(max(1, omp_threads))
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(max(1, omp_threads))
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device_str = "cpu"
    _patch_torch113()

    os.chdir(pd_dir)
    if pd_dir not in sys.path:
        sys.path.insert(0, pd_dir)
    from perfectdou.env.game import GameEnv
    from perfectdou.env.move_detector import get_move_type
    from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent

    pd_ld = PerfectDouAgent("landlord")
    pd_dn = PerfectDouAgent("landlord_down")
    pd_up = PerfectDouAgent("landlord_up")

    meta = torch.load(ckpt_path, map_location="cpu")
    arch = meta.get("arch", "")
    is_v4 = arch.startswith("sota_v4")
    sota = SotaV4Agent.load(ckpt_path, device=device_str) if is_v4 else SotaV3Agent.load(ckpt_path, device=device_str)

    if use_search:
        cfg = SearchConfig(**search_cfg_dict)
        s_ld = SotaSearchDouZeroAdapter(sota, "landlord", get_move_type, cfg, seed=deal_seeds[0] * 17 + 1)
        s_dn = SotaSearchDouZeroAdapter(sota, "landlord_down", get_move_type, cfg, seed=deal_seeds[0] * 17 + 2)
        s_up = SotaSearchDouZeroAdapter(sota, "landlord_up", get_move_type, cfg, seed=deal_seeds[0] * 17 + 3)
    else:
        arch_ver = 4 if is_v4 else 3
        s_ld = bvd.SotaDouZeroAdapter(sota, arch_ver, "landlord", get_move_type, q_blend=q_blend)
        s_dn = bvd.SotaDouZeroAdapter(sota, arch_ver, "landlord_down", get_move_type, q_blend=q_blend)
        s_up = bvd.SotaDouZeroAdapter(sota, arch_ver, "landlord_up", get_move_type, q_blend=q_blend)

    ld_wins = fm_wins = 0
    ld_adp = fm_adp = 0.0

    for seed in deal_seeds:
        deal = bvd.make_deal(seed)
        # Game A: Our AI as Landlord vs Official PerfectDou Farmers
        env_a = GameEnv({"landlord": s_ld, "landlord_down": pd_dn, "landlord_up": pd_up})
        env_a.card_play_init({k: list(v) for k, v in deal.items()})
        while not env_a.game_over:
            env_a.step()
        ma = float(2 ** env_a.bomb_num)
        if env_a.winner == "landlord":
            ld_wins += 1; ld_adp += 2.0 * ma
        else:
            ld_adp -= 2.0 * ma

        # Game B: Official PerfectDou as Landlord vs Our AI Farmers
        env_b = GameEnv({"landlord": pd_ld, "landlord_down": s_dn, "landlord_up": s_up})
        env_b.card_play_init({k: list(v) for k, v in deal.items()})
        while not env_b.game_over:
            env_b.step()
        mb = float(2 ** env_b.bomb_num)
        if env_b.winner == "farmer":
            fm_wins += 1; fm_adp += 1.0 * mb
        else:
            fm_adp -= 1.0 * mb

    all_ms = (s_ld.move_times_ms + s_dn.move_times_ms + s_up.move_times_ms) if use_search else []
    return len(deal_seeds), ld_wins, ld_adp, fm_wins, fm_adp, all_ms


def main():
    ap = argparse.ArgumentParser(description="Head-to-Head Duplicate Mirror Benchmark vs Official NeurIPS 2022 PerfectDou")
    ap.add_argument("--perfectdou-dir", type=str, default="/workspace/PerfectDou")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--q-blend", type=float, default=0.0)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--ab-cards", type=int, default=28)
    ap.add_argument("--ab-budget", type=int, default=12000)
    ap.add_argument("--m-end", type=int, default=20)
    ap.add_argument("--use-orc", action="store_true")
    ap.add_argument("--use-2ply", action="store_true")
    ap.add_argument("--use-3ply", action="store_true")
    ap.add_argument("--m-mid", type=int, default=12)
    ap.add_argument("--b2", type=int, default=3)
    ap.add_argument("--b3", type=int, default=2)
    ap.add_argument("--skip-prob", type=float, default=0.84)
    ap.add_argument("--top-k-mid", type=int, default=5)
    ap.add_argument("--top-k-end", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--omp-threads", type=int, default=1)
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(max(1, args.omp_threads))
    if args.search:
        get_search_lib()

    cfg_dict = dict(
        name="search_vs_pd", enable_search=True, skip_prob=args.skip_prob,
        use_midgame_roll=False, use_midgame_orc=args.use_orc,
        use_midgame_2ply=args.use_2ply, use_midgame_3ply=args.use_3ply,
        b2_replies=args.b2, b3_replies=args.b3, w_orc_mid=2.5,
        top_k_mid=args.top_k_mid, m_worlds_mid=args.m_mid,
        top_k_end=args.top_k_end, m_worlds_end=args.m_end,
        ab_max_total_cards=args.ab_cards, ab_node_budget=args.ab_budget,
        q_blend=args.q_blend if args.q_blend > 0.0 else 0.15,
    )

    seeds = list(range(args.seed, args.seed + args.deals))
    chunks = [seeds[i::args.workers] for i in range(args.workers)]
    tasks = [(args.perfectdou_dir, args.ckpt, ch, args.search, cfg_dict, args.q_blend, args.device, args.omp_threads) for ch in chunks if ch]

    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=len(tasks)) as pool:
        outs = pool.map(_worker_vs_pd, tasks)
    dt = time.perf_counter() - t0

    tot = sum(o[0] for o in outs)
    ld_wp = sum(o[1] for o in outs) / tot
    ld_adp = sum(o[2] for o in outs) / tot
    fm_wp = sum(o[3] for o in outs) / tot
    fm_adp = sum(o[4] for o in outs) / tot
    wp = 0.5 * (ld_wp + fm_wp)
    net_adp = 0.5 * (ld_adp + 2.0 * fm_adp)
    all_ms = [x for o in outs for x in o[5]]
    ms_str = f" | avg={np.mean(all_ms):.1f}ms" if all_ms else ""
    mode = (
        f"SEARCH(ab<={args.ab_cards}, 3ply={args.use_3ply}, 2ply={args.use_2ply}, orc={args.use_orc}, dev={args.device})"
        if args.search else f"0-ply(q={args.q_blend})"
    )
    print(
        f"  [{mode:26s}] vs OFFICIAL PerfectDou | AVG WP = {wp*100:5.1f}% "
        f"(As LD: {ld_wp*100:5.1f}%, As FM: {fm_wp*100:5.1f}%) | "
        f"Net ADP = {net_adp:+5.2f} (LD {ld_adp:+.2f}, FM {fm_adp:+.2f}){ms_str} | {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
