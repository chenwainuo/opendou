"""
Interactive Terminal Arena for Tencent 欢乐斗地主 (Human vs 2 AI, with 记牌器 & SOTA v4.0 Thinking Hint!).
"""
from __future__ import annotations

import argparse
import os
import torch

from agents import TencentHeuristicAgent
from engine import PASS, RANK_CN, TencentDouDiZhuEnv
from model import DouZeroAgent
from thinking_model import DEFAULT_V4_CKPT, SotaV4ThinkingModel


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fmt_hand(hand) -> str:
    parts = []
    for r in range(14, -1, -1):
        c = int(hand[r])
        if c > 0:
            parts.extend([RANK_CN[r]] * c)
    return " ".join(parts)


def fmt_counter(cc) -> str:
    return " ".join(f"{RANK_CN[r]}:{int(cc[r])}" for r in range(14, -1, -1) if cc[r] > 0)


def play(ckpt_path: str = "", mode: str = "fast", seed: int = None):
    device = "cpu"
    ai = None
    has_decide = False

    if ckpt_path and os.path.exists(ckpt_path):
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = str(meta.get("arch", ""))
        if arch.startswith("sota_v4") or arch.startswith("sota_v3"):
            ai = SotaV4ThinkingModel(ckpt_path=ckpt_path, mode=mode, device=device)
            has_decide = True
            print(f"Loaded {ai.name} on {device}")
        else:
            dev = _pick_device()
            ai = DouZeroAgent(device=str(dev), name="DouZero-DMC")
            ai.load_state_dicts(meta)
            print(f"Loaded DouZero-DMC AI from {ckpt_path} ({dev})")
    else:
        ai = TencentHeuristicAgent(name="TencentHeuristic")
        print("Using TencentHeuristicAgent (pass --ckpt checkpoints_sota/v4_ptie_iter01500.pt for SOTA v4.0 Thinking AI)")

    env = TencentDouDiZhuEnv(seed=seed)
    human_seat = 0
    done = False

    while not done:
        obs = env.get_obs()
        seat = obs["seat"]
        phase = obs["phase"]

        if seat != human_seat:
            act = ai.act(obs)
            if phase in ("CALL", "GRAB"):
                txt = ("叫地主" if phase == "CALL" else "抢地主") if act == 1 else ("不叫" if phase == "CALL" else "不抢")
                print(f"[AI Seat {seat}] {txt}")
            elif phase == "DOUBLE":
                txt = {1: "不加倍", 2: "加倍(x2)", 4: "超级加倍(x4)"}[act]
                print(f"[AI Seat {seat} ({obs['role']})] {txt}")
            else:
                print(f"[AI Seat {seat} ({obs['role']}, left={obs['cards_left'][seat]})] {act.pretty()}")
            _, done = env.step(act)
            continue

        # Human turn!
        print("\n" + "=" * 72)
        print(f"Phase: {phase} | Your Role: {obs['role']} | Base Mult: x{obs['base_mult']} | Double: {obs['double_mult']}")
        if obs["bottom_revealed"]:
            print(f"底牌 (Bottom): {fmt_hand(obs['bottom'])}")
        print(f"你的手牌 ({int(obs['hand'].sum())}张): {fmt_hand(obs['hand'])}")
        if phase == "PLAY":
            print(f"记牌器 (Unseen): {fmt_counter(obs['card_counter'])}")
            print(f"Cards left: Seat0(You)={obs['cards_left'][0]}, Seat1={obs['cards_left'][1]}, Seat2={obs['cards_left'][2]}")
            if obs["last_move"] is not None:
                print(f"To beat (Seat {obs['last_move_seat']}): {obs['last_move'].pretty()}")

        acts = obs["legal_actions"]
        if has_decide:
            hint, info = ai.decide(obs)
        else:
            hint, info = ai.act(obs), {}

        if phase in ("CALL", "GRAB"):
            prompt = "0=不叫, 1=叫地主" if phase == "CALL" else "0=不抢, 1=抢地主(x2)"
            wp_s = f" (est WP={info['win_prob']*100:.1f}%)" if info.get("win_prob") is not None else ""
            print(f"AI Hint: {hint}{wp_s}")
            while True:
                s = input(f"Choose [{prompt}] (Enter for AI hint): ").strip()
                if s == "":
                    act = hint; break
                if s in ("0", "1"):
                    act = int(s); break
        elif phase == "DOUBLE":
            print(f"AI Hint: x{hint}")
            while True:
                s = input("Choose [1=不加倍, 2=加倍, 4=超级加倍] (Enter for hint): ").strip()
                if s == "":
                    act = hint; break
                if s in ("1", "2", "4"):
                    act = int(s); break
        else:
            if info:
                wp_s = f"WP={info['win_prob']*100:.1f}% | " if info.get("win_prob") is not None else ""
                print(f"Thinking [{info.get('mode', '')}] {wp_s}{info.get('ms', 0)}ms | Top: {info.get('top_candidates', [])[:3]}")
            for idx, m in enumerate(acts[:35]):
                star = "  <-- AI THINKING HINT" if m == hint else ""
                print(f"  [{idx:2d}] {m.pretty()}{star}")
            if len(acts) > 35:
                print(f"  ... ({len(acts) - 35} more legal moves; press Enter for AI hint: {hint.pretty()})")
            while True:
                s = input("Move index (Enter for AI hint): ").strip()
                if s == "":
                    act = hint; break
                if s.isdigit() and 0 <= int(s) < len(acts):
                    act = acts[int(s)]; break
        _, done = env.step(act)

    print("\n" + "#" * 72)
    print(f"GAME OVER! Winner: Seat {env.winner_seat} ({'地主 LANDLORD' if env.landlord_won else '农民 FARMERS'})")
    print(f"Grabs: {env.n_grabs} | Bombs/Rockets: {env.n_bombs} | Spring: {env.spring_type} | Base Mult: x{env.base_multiplier()}")
    print(f"欢乐豆 Scores -> You(Seat 0): {env.scores[0]:+.0f} | Seat 1: {env.scores[1]:+.0f} | Seat 2: {env.scores[2]:+.0f}")
    print("#" * 72)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_V4_CKPT)
    ap.add_argument("--mode", choices=["0ply", "fast", "deep"], default="fast")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    play(args.ckpt, args.mode, args.seed)
