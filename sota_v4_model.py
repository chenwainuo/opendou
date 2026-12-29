"""
SOTA v4.0 ("PerfectDou-MoE-v4") — Rank-Grounded Set-Context Transformer for DouDiZhu.

Architectural breakthroughs over v3.0 designed specifically to push from ~50% -> 55-60% vs DouZero:
  1. Preserves ALL 15 Per-Rank Tokens (3..BJ) + Per-Rank Belief Injection:
     - CardRankEncoderV4 keeps `r_tokens: (B, 15, d_tok)` all the way into action scoring.
     - Hidden-Card Belief probabilities (B, 2, 15, 5) are projected back PER RANK (10 -> d_tok)
       and added directly to each rank token, so rank `2` explicitly knows P(next has 2) vs P(prev has 2)!
  2. Multi-Scale 1D-Conv Action Encoder over `(move_cards, rem_cards)`:
     - Every legal candidate action runs Conv1d(k=1, 3, 5) along the 15-rank axis of its
       played cards + remaining hand, natively understanding remaining straights/pair-straights/bombs!
  3. Rank-Grounded Cross-Attention (18 KV Memory Tokens):
     - Each candidate action attends directly to all 15 belief-enriched rank tokens + 3 role-state tokens!
  4. O(K) Legal-Action Set-Context Block (`SetContext`):
     - Computes per-state `mean(h)` and `max(h)` across ALL K sibling legal actions using zero-sync
       scatter-reduce, allowing every move to explicitly compare itself against alternative legal plays
       (e.g. Bomb vs 2 vs Straight vs Pass)!
  5. Perfect-Info 15-Rank Joint Card-Conv Oracle Critic (`OracleCriticV4` — training & search):
     - Sees ALL THREE HANDS (my_hand, opp_nxt_hand, opp_prv_hand) aligned rank-by-rank (B, 15, 34)
       through Conv1d(k=1, 3, 5) + 2-layer Bidirectional 15-Rank Transformer!
     - Predicts BOTH `V_oracle_wp` and `V_oracle_adp` for surgical Per-Ply PerfectDou GAE(lambda=0.95)!
  6. Dual WP + ADP Value/Q Heads (`[logit, Q_wp, Q_adp]` and `[V_pub_wp, V_pub_adp]`).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_env import (
    PUB_DIM_V3,
    HIST_LEN,
    HIST_DIM,
    ORACLE_DIM,
    ACT_DIM_V3,
    BID_DIM,
    PHASE_CALL,
    PHASE_GRAB,
    PHASE_DOUBLE,
)
from sota_model import (
    RMSNorm,
    SwiGLU,
    SwiGLUResBlock,
    CausalTransformerBlock,
    SotaBidDoubleNet,
    make_pack_indices,
    scatter_logits_fast,
)


class CardRankEncoderV4(nn.Module):
    """
    15-Rank Multi-Scale Card-Conv + 2-Layer Bidirectional 15-Rank Transformer.
    Returns BOTH global card embedding `card_h: (B, hidden)` AND all 15 rank tokens `r: (B, 15, d_rank)`.
    """
    def __init__(self, d_rank: int = 192, hidden: int = 384, n_heads: int = 6):
        super().__init__()
        self.in_ch = 30
        c_branch = d_rank // 2
        self.conv1 = nn.Conv1d(self.in_ch, c_branch, kernel_size=1)
        self.conv3 = nn.Conv1d(self.in_ch, c_branch, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(self.in_ch, c_branch, kernel_size=5, padding=2)
        self.merge_rank = nn.Sequential(
            nn.Linear(c_branch * 3, d_rank),
            RMSNorm(d_rank),
            nn.SiLU(),
        )
        self.rank_pos = nn.Parameter(torch.randn(1, 15, d_rank) * 0.02)
        self.rank_blocks = nn.ModuleList([
            CausalTransformerBlock(d_rank, n_heads=n_heads) for _ in range(2)
        ])
        self.rank_norm = RMSNorm(d_rank)

        self.scalar_enc = nn.Sequential(
            nn.Linear(34, d_rank),
            RMSNorm(d_rank),
            nn.SiLU(),
        )
        self.pool_q = nn.Linear(d_rank, 2, bias=False)
        self.rank_compress = nn.Linear(d_rank, d_rank // 4, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(15 * (d_rank // 4) + 2 * d_rank + d_rank, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
        )

    def forward(self, pub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = pub.shape[0]
        planes7 = pub[:, :420].view(B, 7, 15, 4).permute(0, 2, 1, 3).reshape(B, 15, 28)
        dom2 = pub[:, 454:484].view(B, 2, 15).permute(0, 2, 1)
        x_rank = torch.cat([planes7, dom2], dim=-1)  # (B, 15, 30)

        xt = x_rank.transpose(1, 2)  # (B, 30, 15)
        h = torch.cat([self.conv1(xt), self.conv3(xt), self.conv5(xt)], dim=1).transpose(1, 2)
        r = self.merge_rank(h) + self.rank_pos

        for blk in self.rank_blocks:
            r = blk(r, attn_mask=None)
        r = self.rank_norm(r)  # (B, 15, d_rank)

        w = F.softmax(self.pool_q(r), dim=1)
        pooled = torch.einsum("brd,brk->bkd", r, w).reshape(B, -1)
        flat_r = self.rank_compress(r).reshape(B, -1)
        glob = self.scalar_enc(pub[:, 420:454])
        card_h = self.out_proj(torch.cat([flat_r, pooled, glob], dim=-1))
        return card_h, r


class OracleCriticV4(nn.Module):
    """
    Perfect-Info 15-Rank Joint Card-Conv Oracle Critic (ByteDance PerfectDou Secret Sauce).
    Aligns ALL THREE HANDS (my_hand, opp_nxt_hand, opp_prv_hand) + played + last_move + dom2
    rank-by-rank into (B, 15, 34), runs Conv1d(k=1,3,5) + 2-Layer Bidirectional Rank Transformer,
    and outputs BOTH [V_oracle_wp, V_oracle_adp]!
    """
    def __init__(self, hidden: int = 384, d_orc: int = 192, n_heads: int = 6):
        super().__init__()
        # 8 card planes x 4 (my, opp_nxt, opp_prv, p_me, p_nxt, p_prv, bottom, last_move) + 2 dom = 34
        c_b = d_orc // 2
        self.conv1 = nn.Conv1d(34, c_b, kernel_size=1)
        self.conv3 = nn.Conv1d(34, c_b, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(34, c_b, kernel_size=5, padding=2)
        self.merge = nn.Sequential(
            nn.Linear(c_b * 3, d_orc),
            RMSNorm(d_orc),
            nn.SiLU(),
        )
        self.pos = nn.Parameter(torch.randn(1, 15, d_orc) * 0.02)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(d_orc, n_heads=n_heads) for _ in range(2)
        ])
        self.norm = RMSNorm(d_orc)
        self.pool_q = nn.Linear(d_orc, 2, bias=False)
        self.compress = nn.Linear(d_orc, d_orc // 4, bias=False)
        orc_flat = 15 * (d_orc // 4) + 2 * d_orc
        self.head = nn.Sequential(
            nn.Linear(hidden + orc_flat, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
            SwiGLUResBlock(hidden, mult=2.0),
            RMSNorm(hidden),
            nn.Linear(hidden, 2),  # [V_oracle_wp, V_oracle_adp]
        )

    def forward(self, r_ctx: torch.Tensor, pub: torch.Tensor, oracle: torch.Tensor) -> torch.Tensor:
        B = pub.shape[0]
        # my_hand = pub[:, 0:60], skip cc (60:120), p_me..last_move = pub[:, 120:420] (5 planes)
        my_p = pub[:, 0:60].view(B, 1, 15, 4)
        rest_p = pub[:, 120:420].view(B, 5, 15, 4)
        opp_p = oracle.view(B, 2, 15, 4)  # exact opp_nxt + opp_prv!
        planes8 = torch.cat([my_p, opp_p, rest_p], dim=1).permute(0, 2, 1, 3).reshape(B, 15, 32)
        dom2 = pub[:, 454:484].view(B, 2, 15).permute(0, 2, 1)
        x = torch.cat([planes8, dom2], dim=-1)  # (B, 15, 34)

        xt = x.transpose(1, 2)
        h = torch.cat([self.conv1(xt), self.conv3(xt), self.conv5(xt)], dim=1).transpose(1, 2)
        r = self.merge(h) + self.pos
        for blk in self.blocks:
            r = blk(r, attn_mask=None)
        r = self.norm(r)

        w = F.softmax(self.pool_q(r), dim=1)
        pooled = torch.einsum("brd,brk->bkd", r, w).reshape(B, -1)
        flat_r = self.compress(r).reshape(B, -1)
        return self.head(torch.cat([r_ctx, flat_r, pooled], dim=-1))  # (B, 2)


class DeepRoleExpertV4(nn.Module):
    """
    Dedicated Role Expert v4.0:
      - Role SwiGLU trunk
      - 1D-Conv Action Encoder over (move_cards, rem_cards) + tactical scalars
      - Rank-Grounded Cross-Attention over 15 belief-enriched rank tokens + 3 role memory tokens!
      - O(K) Legal-Action Set-Context Block (compares each action vs mean & max of sibling actions!)
      - Triple Output Head: [policy_logit, Q_wp, Q_adp]
      - Dual Public Value Head: [V_pub_wp, V_pub_adp]
      - Perfect-Info 15-Rank Joint Card-Conv Oracle Critic: [V_oracle_wp, V_oracle_adp]
    """
    def __init__(
        self,
        hidden: int = 384,
        d_rank: int = 192,
        act_hidden: int = 192,
        n_heads: int = 6,
        n_state_mem: int = 3,
    ):
        super().__init__()
        self.act_hidden = act_hidden
        self.n_heads = n_heads
        self.head_dim = act_hidden // n_heads
        self.n_state_mem = n_state_mem
        self.n_mem = 15 + n_state_mem  # 18 KV memory tokens!
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.role_trunk = SwiGLUResBlock(hidden, mult=2.5)
        self.role_norm = RMSNorm(hidden)

        # Compact Rank-Grounded Attention dim (d_attn = 128 -> 4x less KV memory traffic!)
        self.d_attn = 128
        self.attn_heads = 4
        self.attn_hd = self.d_attn // self.attn_heads
        self.attn_scale = 1.0 / math.sqrt(self.attn_hd)

        # Project 15 belief-enriched rank tokens -> KV, and role state -> 3 KV + FiLM
        self.rank_kv = nn.Linear(d_rank, 2 * self.d_attn, bias=False)
        self.state_pack = nn.Linear(hidden, n_state_mem * 2 * self.d_attn + 2 * act_hidden, bias=False)

        # Multi-Scale 1D-Conv Action Encoder over (move[15,4], rem[15,4]) -> (N, 8, 15)
        self.act_conv1 = nn.Conv1d(8, 16, kernel_size=1)
        self.act_conv3 = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        self.act_conv5 = nn.Conv1d(8, 16, kernel_size=5, padding=2)
        self.act_rank_down = nn.Linear(48, 12, bias=False)  # 15 * 12 = 180
        # Concatenate conv features (180) + pooled conv (48) + raw move/rem/scalars (148) = 376
        self.act_in = nn.Sequential(
            nn.Linear(15 * 12 + 48 + ACT_DIM_V3, act_hidden),
            RMSNorm(act_hidden),
            nn.SiLU(),
            SwiGLUResBlock(act_hidden, mult=2.0),
        )
        self.q_proj = nn.Linear(act_hidden, self.d_attn, bias=False)
        self.ca_proj = nn.Linear(self.d_attn, act_hidden, bias=False)

        # O(K) Legal-Action Set-Context Block: fuses [h, h - mean(h), max(h) - h]
        self.set_ctx = nn.Sequential(
            nn.Linear(act_hidden * 3, act_hidden),
            RMSNorm(act_hidden),
            nn.SiLU(),
        )
        self.set_gate = nn.Linear(act_hidden, act_hidden)

        # Deep post-fusion combinatorial scorer -> [policy_logit, Q_wp, Q_adp]
        self.act_deep = nn.Sequential(
            SwiGLUResBlock(act_hidden, mult=2.0),
            SwiGLUResBlock(act_hidden, mult=2.0),
            RMSNorm(act_hidden),
        )
        self.triple_head = nn.Linear(act_hidden, 3)  # [0]=logit, [1]=Q_wp, [2]=Q_adp

        self.pub_val = nn.Sequential(
            RMSNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 2),  # [V_pub_wp, V_pub_adp]
        )

        self.oracle_critic = OracleCriticV4(hidden=hidden, d_orc=d_rank, n_heads=max(4, d_rank // 32))

    def refine_state(self, shared_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r_ctx = self.role_norm(self.role_trunk(shared_ctx))
        v_pub = self.pub_val(r_ctx)  # (B_r, 2)
        return r_ctx, v_pub

    def _encode_actions(self, acts: torch.Tensor) -> torch.Tensor:
        N = acts.shape[0]
        # acts[:, 0:60] = move (15, 4), acts[:, 60:120] = rem (15, 4) -> (N, 8, 15)
        card2 = acts[:, :120].view(N, 2, 15, 4).permute(0, 1, 3, 2).reshape(N, 8, 15)
        c_cat = F.silu(torch.cat([self.act_conv1(card2), self.act_conv3(card2), self.act_conv5(card2)], dim=1))  # (N, 72, 15)
        c_pool = c_cat.mean(dim=-1)  # (N, 72)
        c_flat = self.act_rank_down(c_cat.transpose(1, 2)).reshape(N, -1)  # (N, 240)
        return self.act_in(torch.cat([c_flat, c_pool, acts], dim=-1))

    def score_actions(
        self,
        r_ctx: torch.Tensor,      # (B_r, hidden)
        r_tokens: torch.Tensor,   # (B_r, 15, d_rank)
        acts: torch.Tensor,       # (sum_K_r, ACT_DIM_V3)
        env_idx: torch.Tensor,    # (sum_K_r,) int64 in [0, B_r-1]
        cand_idx: torch.Tensor,   # (sum_K_r,) int64 in [0, max_k_r-1]
        max_k_r: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = r_ctx.shape[0]
        N = acts.shape[0]
        H_a = self.act_hidden
        M_s = self.n_state_mem

        # Build 18-token KV memory per state ONCE on B states (compact d_attn=128!)
        D_a = self.d_attn
        AH = self.attn_heads
        HD = self.attn_hd
        rk_kv = self.rank_kv(r_tokens).view(B, 15, 2, AH, HD)
        packed = self.state_pack(r_ctx)
        st_kv_flat, film = packed.split([2 * M_s * D_a, 2 * H_a], dim=-1)
        st_kv = st_kv_flat.view(B, M_s, 2, AH, HD)
        kv = torch.cat([rk_kv, st_kv], dim=1)  # (B, 18, 2, AH, HD)

        a = self._encode_actions(acts)
        q_flat = self.q_proj(a)                # (N, D_a)

        # Adaptive: use FlashAttention SDPA when padding ratio is small, else direct compact sparse attention!
        if B * max_k_r <= 3 * N:
            k = kv[:, :, 0].permute(0, 2, 1, 3)  # (B, AH, 18, HD)
            v = kv[:, :, 1].permute(0, 2, 1, 3)  # (B, AH, 18, HD)
            q_pad = torch.zeros((B, max_k_r, D_a), dtype=q_flat.dtype, device=a.device)
            q_pad[env_idx, cand_idx] = q_flat
            q_4d = q_pad.view(B, max_k_r, AH, HD).permute(0, 2, 1, 3)
            ca_4d = F.scaled_dot_product_attention(q_4d, k, v)
            ca = ca_4d.permute(0, 2, 1, 3).reshape(B, max_k_r, D_a)[env_idx, cand_idx]
        else:
            # Zero-padding blowup when 1 freak hand has max_k=299!
            q = q_flat.view(N, AH, 1, HD)
            kv_a = kv[env_idx]
            k = kv_a[:, :, 0].transpose(1, 2)  # (N, AH, 18, HD)
            v = kv_a[:, :, 1].transpose(1, 2)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale, dim=-1)
            ca = torch.matmul(attn, v).squeeze(2).reshape(N, D_a)

        gamma, beta = film[env_idx].chunk(2, dim=-1)
        h = (a + self.ca_proj(ca)) * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        # O(K) Legal-Action Set-Context Block (per-state mean & max across sibling moves!)
        h_f = h.float()
        idx_exp = env_idx.unsqueeze(1).expand(-1, H_a)
        sum_h = torch.zeros((B, H_a), dtype=torch.float32, device=h.device)
        sum_h.scatter_add_(0, idx_exp, h_f)
        cnt_h = torch.zeros(B, dtype=torch.float32, device=h.device)
        cnt_h.scatter_add_(0, env_idx, torch.ones(N, dtype=torch.float32, device=h.device))
        mean_h = (sum_h / cnt_h.clamp_min(1.0).unsqueeze(1)).to(h.dtype)

        max_h = torch.full((B, H_a), -1e4, dtype=torch.float32, device=h.device)
        max_h.scatter_reduce_(0, idx_exp, h_f, reduce="amax", include_self=False)
        max_h = max_h.to(h.dtype)

        m_e = mean_h[env_idx]
        x_e = max_h[env_idx]
        ctx = self.set_ctx(torch.cat([h, h - m_e, x_e - h], dim=-1))
        h = h + torch.sigmoid(self.set_gate(ctx)) * ctx

        h = self.act_deep(h)
        out = self.triple_head(h)
        return out[:, 0], out[:, 1], out[:, 2]  # policy_logits, Q_wp, Q_adp

    def oracle_value(self, r_ctx: torch.Tensor, pub: torch.Tensor, oracle: torch.Tensor) -> torch.Tensor:
        return self.oracle_critic(r_ctx, pub, oracle)  # (B_r, 2) -> [V_oracle_wp, V_oracle_adp]


class SotaV4Net(nn.Module):
    """
    SOTA v4.0 ("PerfectDou-MoE-v4") Network:
      - 15-Rank Multi-Scale Card-Conv + 2-Layer Bidirectional Rank Transformer (preserves 15 rank tokens)
      - 3-Layer Causal History Transformer over 24 chronological moves
      - Auxiliary Hidden-Card Belief Head with PER-RANK belief injection directly into the 15 rank tokens!
      - 3 Dedicated Role Experts (`DeepRoleExpertV4`) with:
          * Action 1D-Conv over (move, rem)
          * Rank-Grounded 18-Token Cross-Attention
          * O(K) Legal-Action Set-Context Block
          * Dual WP + ADP Q-Heads & Public Value Heads
          * 15-Rank Perfect-Info Joint Card-Conv Oracle Critic (CTDE)
    """
    def __init__(
        self,
        hidden: int = 384,
        d_tok: int = 192,
        n_heads: int = 6,
        n_hist_layers: int = 3,
        act_hidden: int = 192,
        act_heads: int = 6,
    ):
        super().__init__()
        self.hidden = hidden
        self.d_tok = d_tok
        self.act_hidden = act_hidden

        self.role_emb = nn.Embedding(3, hidden)
        self.role_rank_emb = nn.Embedding(3, d_tok)
        self.card_enc = CardRankEncoderV4(d_rank=d_tok, hidden=hidden, n_heads=n_heads)
        self.card_to_tok = nn.Linear(hidden, d_tok, bias=False)

        self.hist_in = nn.Linear(HIST_DIM, d_tok)
        self.hist_pos = nn.Parameter(torch.randn(1, HIST_LEN + 1, d_tok) * 0.02)
        self.hist_blocks = nn.ModuleList([
            CausalTransformerBlock(d_tok, n_heads=n_heads) for _ in range(n_hist_layers)
        ])
        self.hist_norm = RMSNorm(d_tok)

        self.fuse_in = nn.Sequential(
            nn.Linear(hidden + d_tok, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
        )
        self.shared_blocks = nn.Sequential(
            SwiGLUResBlock(hidden, mult=2.5),
            SwiGLUResBlock(hidden, mult=2.5),
            RMSNorm(hidden),
        )

        # Hidden-Card Belief Head + BOTH global belief embedding AND per-rank belief injection!
        self.belief_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * 15 * 5),
        )
        self.belief_embed = nn.Sequential(
            nn.Linear(2 * 15 * 5, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
        )
        # Per-rank belief projection: for each rank r in 0..14, concat [P_nxt(5), P_prv(5)] -> d_tok!
        self.belief_rank_proj = nn.Sequential(
            nn.Linear(10, d_tok),
            RMSNorm(d_tok),
            nn.SiLU(),
        )
        self.rank_fuse_norm = RMSNorm(d_tok)

        self.experts = nn.ModuleList([
            DeepRoleExpertV4(hidden=hidden, d_rank=d_tok, act_hidden=act_hidden, n_heads=act_heads, n_state_mem=3)
            for _ in range(3)
        ])

        causal = torch.tril(torch.ones(HIST_LEN + 1, HIST_LEN + 1, dtype=torch.bool))
        self.register_buffer("_causal_mask", causal, persistent=False)
        eye = torch.eye(HIST_LEN + 1, dtype=torch.bool).unsqueeze(0)
        self.register_buffer("_eye_mask", eye, persistent=False)

    def encode_shared(
        self,
        pub: torch.Tensor,    # (B, 484)
        hist: torch.Tensor,   # (B, 24, 80)
        roles: torch.Tensor,  # (B,) int64
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = pub.shape[0]
        r_emb = self.role_emb(roles)
        card_h, r_tokens = self.card_enc(pub)  # card_h: (B, hidden), r_tokens: (B, 15, d_tok)
        card_h = card_h + r_emb

        hist_tok = self.hist_in(hist)
        state_tok = self.card_to_tok(card_h).unsqueeze(1)
        seq = torch.cat([hist_tok, state_tok], dim=1) + self.hist_pos

        valid_hist = hist.abs().sum(dim=-1) > 0.0
        valid_tok = torch.cat([valid_hist, torch.ones(B, 1, dtype=torch.bool, device=pub.device)], dim=1)
        attn_mask = ((self._causal_mask.unsqueeze(0) & valid_tok.unsqueeze(1)) | self._eye_mask).unsqueeze(1)

        x = seq
        for blk in self.hist_blocks:
            x = blk(x, attn_mask=attn_mask)
        tr_out = self.hist_norm(x[:, -1, :])

        trunk = self.shared_blocks(self.fuse_in(torch.cat([card_h, tr_out], dim=-1)))
        belief_logits = self.belief_head(trunk).view(B, 2, 15, 5)
        bprobs = F.softmax(belief_logits, dim=-1)  # (B, 2, 15, 5)
        shared_ctx = trunk + 0.5 * self.belief_embed(bprobs.view(B, -1))

        # Per-rank belief injection directly into the 15 rank tokens!
        b_rank = bprobs.permute(0, 2, 1, 3).reshape(B, 15, 10)  # (B, 15, 10)
        r_enriched = self.rank_fuse_norm(
            r_tokens + 0.5 * self.belief_rank_proj(b_rank) + self.role_rank_emb(roles).unsqueeze(1)
        )
        return shared_ctx, r_enriched, belief_logits

    def oracle_values_only(
        self,
        pub: torch.Tensor,
        hist: torch.Tensor,
        roles: torch.Tensor,
        oracle: torch.Tensor,
    ) -> torch.Tensor:
        """Fast batched evaluation of [V_oracle_wp, V_oracle_adp] without scoring actions (for GAE & search!)."""
        B = pub.shape[0]
        shared_ctx, _, _ = self.encode_shared(pub, hist, roles)
        v_orc = torch.empty((B, 2), dtype=torch.float32, device=pub.device)
        for r in range(3):
            s_mask = roles == r
            if not s_mask.any():
                continue
            s_idx = torch.nonzero(s_mask, as_tuple=False).squeeze(-1)
            expert = self.experts[r]
            r_ctx, _ = expert.refine_state(shared_ctx[s_idx])
            v_orc[s_idx] = expert.oracle_value(r_ctx, pub[s_idx], oracle[s_idx]).float()
        return v_orc

    def forward_all(
        self,
        pub: torch.Tensor,
        hist: torch.Tensor,
        roles: torch.Tensor,
        acts: torch.Tensor,
        env_idx: torch.Tensor,
        oracle: Optional[torch.Tensor] = None,
        cand_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Full v4.0 forward pass.
        Returns: (flat_logits, flat_q_wp, flat_q_adp, belief_logits, v_pub[B,2], v_orc[B,2]_or_None)
        """
        B = pub.shape[0]
        N = acts.shape[0]
        device = pub.device

        if cand_idx is None:
            # Compute within-env candidate indices on-the-fly in O(N) GPU ops
            if B == 1:
                cand_idx = torch.arange(N, dtype=torch.long, device=device)
            else:
                cnts = torch.bincount(env_idx, minlength=B)
                starts = torch.cumsum(cnts, dim=0) - cnts
                cand_idx = torch.arange(N, dtype=torch.long, device=device) - starts[env_idx]

        shared_ctx, r_enriched, belief_logits = self.encode_shared(pub, hist, roles)

        flat_logits = torch.empty(N, dtype=torch.float32, device=device)
        flat_q_wp = torch.empty(N, dtype=torch.float32, device=device)
        flat_q_adp = torch.empty(N, dtype=torch.float32, device=device)
        v_pub = torch.empty((B, 2), dtype=torch.float32, device=device)
        v_orc = torch.empty((B, 2), dtype=torch.float32, device=device) if oracle is not None else None

        act_roles = roles[env_idx]
        for r in range(3):
            s_mask = roles == r
            if not s_mask.any():
                continue
            s_idx = torch.nonzero(s_mask, as_tuple=False).squeeze(-1)
            expert = self.experts[r]
            r_ctx, vp_r = expert.refine_state(shared_ctx[s_idx])
            v_pub[s_idx] = vp_r.float()
            if oracle is not None:
                # True PerfectDou PTIE: detach actor trunk so perfect-info critic NEVER corrupts policy logits!
                v_orc[s_idx] = expert.oracle_value(r_ctx.detach(), pub[s_idx], oracle[s_idx]).float()

            a_mask = act_roles == r
            a_idx = torch.nonzero(a_mask, as_tuple=False).squeeze(-1)
            remap = torch.empty(B, dtype=torch.long, device=device)
            remap[s_idx] = torch.arange(len(s_idx), device=device)
            local_eidx = remap[env_idx[a_idx]]
            local_cidx = cand_idx[a_idx]
            max_k_r = int(local_cidx.max().item()) + 1

            l_r, qw_r, qa_r = expert.score_actions(
                r_ctx, r_enriched[s_idx], acts[a_idx], local_eidx, local_cidx, max_k_r
            )
            flat_logits[a_idx] = l_r.float()
            flat_q_wp[a_idx] = qw_r.float()
            flat_q_adp[a_idx] = qa_r.float()

        return flat_logits, flat_q_wp, flat_q_adp, belief_logits, v_pub, v_orc


class SotaV4Agent:
    """Wrapper for SOTA v4.0 PerfectDou-MoE-v4 Agent + Bid/Double Network."""
    def __init__(
        self,
        hidden: int = 384,
        d_tok: int = 192,
        n_heads: int = 6,
        n_hist_layers: int = 3,
        act_hidden: int = 192,
        act_heads: int = 6,
        device: str = "cpu",
    ):
        self.cfg = dict(
            hidden=hidden, d_tok=d_tok, n_heads=n_heads,
            n_hist_layers=n_hist_layers, act_hidden=act_hidden, act_heads=act_heads,
        )
        self.device = torch.device(device)
        self.net = SotaV4Net(**self.cfg).to(self.device)
        self.bid_net = SotaBidDoubleNet(hidden=256).to(self.device)

    def eval_mode(self):
        self.net.eval()
        self.bid_net.eval()

    def train_mode(self):
        self.net.train()
        self.bid_net.train()

    def param_count(self) -> int:
        raw = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        return sum(p.numel() for p in raw.parameters()) + sum(p.numel() for p in self.bid_net.parameters())

    def active_infer_param_count(self) -> int:
        raw = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        tot = sum(p.numel() for p in raw.parameters())
        two_exp = sum(p.numel() for p in raw.experts[1].parameters()) + sum(p.numel() for p in raw.experts[2].parameters())
        orc0 = sum(p.numel() for p in raw.experts[0].oracle_critic.parameters())
        return tot - two_exp - orc0

    def save(self, path: str, extra: Optional[dict] = None):
        raw_net = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        payload = {
            "arch": "sota_v4_perfectdou_moe",
            "cfg": self.cfg,
            "net": raw_net.state_dict(),
            "bid_net": self.bid_net.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SotaV4Agent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = cls(**ckpt["cfg"], device=device)
        agent.net.load_state_dict(ckpt["net"])
        agent.bid_net.load_state_dict(ckpt["bid_net"])
        agent.eval_mode()
        return agent

    def clone_frozen(self) -> "SotaV4Agent":
        raw_net = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        snap = SotaV4Agent(**self.cfg, device=str(self.device))
        snap.net.load_state_dict({k: v.detach().clone() for k, v in raw_net.state_dict().items()})
        snap.bid_net.load_state_dict({k: v.detach().clone() for k, v in self.bid_net.state_dict().items()})
        snap.eval_mode()
        return snap

    @torch.no_grad()
    def act_bids_batch(
        self,
        bfeat_np: np.ndarray,
        phases_np: np.ndarray,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(bfeat_np).to(self.device, non_blocking=True)
        call_l, grab_l, dbl_l, val = self.bid_net(x)
        B = len(phases_np)
        acts = np.zeros(B, dtype=np.int32)
        logps = np.zeros(B, dtype=np.float32)
        vals = val.float().cpu().numpy()

        for ph, logits in ((PHASE_CALL, call_l), (PHASE_GRAB, grab_l), (PHASE_DOUBLE, dbl_l)):
            idx = np.where(phases_np == ph)[0]
            if len(idx) == 0:
                continue
            l_sub = logits[idx].float()
            lp = F.log_softmax(l_sub / max(temperature, 1e-4), dim=-1)
            a = l_sub.argmax(dim=-1) if greedy else torch.multinomial(lp.exp().clamp_min(1e-12), 1).squeeze(-1)
            chosen_lp = lp.gather(1, a.unsqueeze(1)).squeeze(1)
            acts[idx] = a.cpu().numpy().astype(np.int32)
            logps[idx] = chosen_lp.cpu().numpy().astype(np.float32)
        return acts, logps, vals

    @torch.no_grad()
    def act_plays_v4(
        self,
        pub_np: np.ndarray,
        hist_np: np.ndarray,
        roles_np: np.ndarray,
        acts_np: np.ndarray,
        lens_np: np.ndarray,
        temperature: float = 1.0,
        greedy: bool = False,
        q_blend: float = 0.0,
        return_belief: bool = False,
        return_ab_aux: bool = False,
        ab_top_k: int = 6,
        amp_dtype: Optional[torch.dtype] = None,
    ):
        B = len(lens_np)
        eidx_np, cidx_np, max_k = make_pack_indices(lens_np)

        pub_t = torch.from_numpy(pub_np).to(self.device, non_blocking=True)
        hist_t = torch.from_numpy(hist_np).to(self.device, non_blocking=True)
        roles_t = torch.from_numpy(roles_np.astype(np.int64)).to(self.device, non_blocking=True)
        acts_t = torch.from_numpy(acts_np).to(self.device, non_blocking=True)
        eidx_t = torch.from_numpy(eidx_np).to(self.device, non_blocking=True)
        cidx_t = torch.from_numpy(cidx_np).to(self.device, non_blocking=True)

        use_amp = (self.device.type == "cuda" and amp_dtype is not None)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
            flat_logits, flat_q_wp, _, bel_logits, _, _ = self.net.forward_all(
                pub_t, hist_t, roles_t, acts_t, eidx_t, oracle=None, cand_idx=cidx_t
            )

        score_flat = flat_logits.float() + (q_blend * flat_q_wp.float() if q_blend > 0.0 else 0.0)
        padded, mask = scatter_logits_fast(score_flat, eidx_t, cidx_t, B, max_k)
        scaled = (padded / max(temperature, 1e-4)).masked_fill(~mask, -1e9)
        log_probs = F.log_softmax(scaled, dim=-1)
        if greedy:
            act = padded.argmax(dim=-1)
        else:
            probs = (log_probs.exp().clamp_min(1e-12)) * mask.float()
            act = torch.multinomial(probs, num_samples=1).squeeze(-1)
        chosen_lp = log_probs.gather(1, act.unsqueeze(1)).squeeze(1)

        if return_ab_aux:
            tk = min(ab_top_k, max_k)
            top_vals, top_ids = torch.topk(padded, k=tk, dim=-1)
            top_ids_np = np.full((B, ab_top_k), -1, dtype=np.int32)
            t_np = top_ids.cpu().numpy()
            v_np = top_vals.cpu().numpy()
            for bi in range(B):
                for ki in range(tk):
                    if v_np[bi, ki] > -1e8:
                        top_ids_np[bi, ki] = t_np[bi, ki]
            bprobs = F.softmax(bel_logits.float(), dim=-1).cpu().numpy()
            cg = np.arange(5, dtype=np.float32)
            e_nxt = (bprobs[:, 0] * cg).sum(axis=-1)
            e_prv = (bprobs[:, 1] * cg).sum(axis=-1)
            p_nxt = ((e_nxt + 0.05) / (e_nxt + e_prv + 0.10)).astype(np.float32)
            return act.cpu().numpy().astype(np.int32), chosen_lp.cpu().numpy().astype(np.float32), top_ids_np, p_nxt

        pred_bel = bel_logits.argmax(dim=-1).cpu().numpy() if return_belief else None
        return act.cpu().numpy().astype(np.int32), chosen_lp.cpu().numpy().astype(np.float32), pred_bel
