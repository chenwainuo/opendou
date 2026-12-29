"""
SOTA v3.0 — ~40M-Parameter Role-MoE Card-Conv Transformer for Tencent 欢乐斗地主.

Designed directly from forensic head-to-head error analysis against Kwai's DouZero:
  1. 15-Rank Multi-Scale 1D-Conv + 15-Rank Self-Attention Card Encoder (`CardRankEncoder`):
     - Reshapes the 7 card planes (my_hand, card_counter, played_me/nxt/prv, bottom, last_move)
       + 2 dominance planes (boss_rank, cc_higher_cnt) into a structured (B, 15, 30) rank tensor.
     - Multi-scale 1D Convolutions (k=1, k=3 for pair-straights/airplanes, k=5 for straights)
       + 2-layer Pre-RMSNorm 15-Rank Transformer natively understand rank adjacency & dominance.
  2. 3-Layer Causal History Transformer over 24 chronological moves + card/global summary tokens.
  3. Auxiliary Hidden-Card Belief Head (2 x 15 x 5) fed directly back into the shared trunk.
  4. Role-Specialized Mixture-of-Experts (3 Dedicated Role Experts: Landlord / Down / Up):
     - Total parameters: ~40M (9x larger than DouZero's 4.5M), with only ~23M active per forward!
     - Each role owns a deep 640-dim SwiGLU Expert + Deep 256-dim 3-layer SwiGLU + Multi-Head
       Cross-Attention Combinatorial Action Scorer (3x deeper & 2.7x wider than v2.1's 96-dim head!)
       + Role-Specific Perfect-Info Oracle Critic (CTDE) & Public Value Head.
  5. Dual Policy Logit + Auxiliary Action-Value Q(s, a) Output:
     - Trains explicit action values Q(s, a) alongside Duplicate-Deal GRPO policy gradients!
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


class CardRankEncoder(nn.Module):
    """
    Game-specific 15-Rank Card Structure Encoder.
    Turns pub_v3 (B, 484) into structured 15-rank card planes (B, 15, 30):
      - 7 x 4 thermometer planes from pub[0:420]
      - 2 x 1 rank dominance planes from pub[454:484] (boss_rank, cc_higher_cnt)
    Applies parallel Conv1d(k=1, 3, 5) along the rank axis 3..BJ + 2-layer Rank Transformer,
    and fuses with the 34 global scalar features pub[420:454].
    """
    def __init__(self, d_rank: int = 320, hidden: int = 640, n_heads: int = 8):
        super().__init__()
        self.in_ch = 30
        c_branch = d_rank // 2  # 160 -> 3*160 = 480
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

        # Global scalars (34 dims: card counts, teammate lead, last_mtype, multipliers)
        self.scalar_enc = nn.Sequential(
            nn.Linear(34, d_rank),
            RMSNorm(d_rank),
            nn.SiLU(),
        )
        # Attention pooling + flattened rank projection -> hidden
        self.pool_q = nn.Linear(d_rank, 2, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(15 * (d_rank // 4) + 2 * d_rank + d_rank, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
        )
        self.rank_compress = nn.Linear(d_rank, d_rank // 4, bias=False)

    def forward(self, pub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = pub.shape[0]
        # Slice 7 card planes (B, 7, 15, 4) -> (B, 15, 28)
        planes7 = pub[:, :420].view(B, 7, 15, 4).permute(0, 2, 1, 3).reshape(B, 15, 28)
        dom2 = pub[:, 454:484].view(B, 2, 15).permute(0, 2, 1)  # (B, 15, 2)
        x_rank = torch.cat([planes7, dom2], dim=-1)  # (B, 15, 30)

        # Multi-scale 1D Convs along the 15-rank axis (straights, pair-straights, airplanes!)
        xt = x_rank.transpose(1, 2)  # (B, 30, 15)
        h = torch.cat([self.conv1(xt), self.conv3(xt), self.conv5(xt)], dim=1).transpose(1, 2)
        r = self.merge_rank(h) + self.rank_pos  # (B, 15, d_rank)

        # Bidirectional 15-rank self-attention (attn_mask=None!)
        for blk in self.rank_blocks:
            r = blk(r, attn_mask=None)
        r = self.rank_norm(r)

        # Pool rank representation + preserve per-rank slots
        w = F.softmax(self.pool_q(r), dim=1)  # (B, 15, 2)
        pooled = torch.einsum("brd,brk->bkd", r, w).reshape(B, -1)  # (B, 2*d_rank)
        flat_r = self.rank_compress(r).reshape(B, -1)              # (B, 15*(d_rank//4))
        glob = self.scalar_enc(pub[:, 420:454])                    # (B, d_rank)

        card_h = self.out_proj(torch.cat([flat_r, pooled, glob], dim=-1))  # (B, hidden)
        return card_h, glob


class DeepRoleExpert(nn.Module):
    """
    Dedicated Role Expert (one each for Landlord, Landlord-Down, Landlord-Up).
    Combines:
      - Deep 640-dim SwiGLU Expert Block
      - Deep 256-dim 3-layer SwiGLU + Multi-Head Cross-Attention Combinatorial Action Scorer
        emitting BOTH policy logit AND auxiliary Action-Value Q(s, a)!
      - Role-Specific Perfect-Info Oracle Critic (CTDE) & Public Value Head
    """
    def __init__(self, hidden: int = 640, act_hidden: int = 256, n_heads: int = 8, n_mem: int = 6):
        super().__init__()
        self.act_hidden = act_hidden
        self.n_heads = n_heads
        self.head_dim = act_hidden // n_heads
        self.n_mem = n_mem
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Deep role-specialized state trunk (~3.1M params at hidden=640)
        self.role_trunk = SwiGLUResBlock(hidden, mult=2.5)
        self.role_norm = RMSNorm(hidden)

        # State-side packing (runs ONLY on B states, NOT sum_K actions!)
        self.state_pack = nn.Linear(hidden, n_mem * 2 * act_hidden + 2 * act_hidden, bias=False)

        # Deep combinatorial action encoder (256-dim + SwiGLUResBlock)
        self.act_in = nn.Sequential(
            nn.Linear(ACT_DIM_V3, act_hidden),
            RMSNorm(act_hidden),
            nn.SiLU(),
            SwiGLUResBlock(act_hidden, mult=2.0),
        )
        self.q_proj = nn.Linear(act_hidden, act_hidden, bias=False)
        self.ca_proj = nn.Linear(act_hidden, act_hidden, bias=False)

        # Deep post-fusion combinatorial scorer (2 x SwiGLUResBlock -> [policy_logit, Q_val])
        self.act_deep = nn.Sequential(
            SwiGLUResBlock(act_hidden, mult=2.0),
            SwiGLUResBlock(act_hidden, mult=2.0),
            RMSNorm(act_hidden),
        )
        self.dual_head = nn.Linear(act_hidden, 2)  # [0]=policy_logit, [1]=Q(s, a)

        # Role-specific Public Value Head
        self.pub_val = nn.Sequential(
            RMSNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        # Role-specific Perfect-Info Oracle Critic (CTDE — training ONLY, scales cleanly with hidden!)
        orc_h = max(128, hidden // 2)
        self.oracle_in = nn.Sequential(
            nn.Linear(ORACLE_DIM, orc_h),
            RMSNorm(orc_h),
            nn.SiLU(),
        )
        self.oracle_critic = nn.Sequential(
            nn.Linear(hidden + orc_h, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
            SwiGLUResBlock(hidden, mult=1.5),
            RMSNorm(hidden),
            nn.Linear(hidden, 1),
        )

    def refine_state(self, shared_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r_ctx = self.role_norm(self.role_trunk(shared_ctx))
        v_pub = self.pub_val(r_ctx).squeeze(-1)
        return r_ctx, v_pub

    def score_actions(
        self,
        r_ctx: torch.Tensor,     # (B_r, hidden)
        acts: torch.Tensor,      # (sum_K_r, ACT_DIM_V3)
        env_idx: torch.Tensor,   # (sum_K_r,) int64 in [0, B_r-1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = r_ctx.shape[0]
        N = acts.shape[0]
        H_a = self.act_hidden
        M = self.n_mem

        packed = self.state_pack(r_ctx)
        kv_flat, film = packed.split([2 * M * H_a, 2 * H_a], dim=-1)
        kv = kv_flat.view(B, M, 2, self.n_heads, self.head_dim)

        a = self.act_in(acts)
        q = self.q_proj(a).view(N, self.n_heads, 1, self.head_dim)

        kv_a = kv[env_idx]
        k = kv_a[:, :, 0].transpose(1, 2)
        v = kv_a[:, :, 1].transpose(1, 2)

        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        ca = torch.matmul(attn, v).squeeze(2).reshape(N, H_a)

        gamma, beta = film[env_idx].chunk(2, dim=-1)
        h = (a + self.ca_proj(ca)) * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        h = self.act_deep(h)
        out = self.dual_head(h)
        return out[:, 0], out[:, 1]  # policy_logits, q_values

    def oracle_value(self, r_ctx: torch.Tensor, oracle: torch.Tensor) -> torch.Tensor:
        o_h = self.oracle_in(oracle)
        return self.oracle_critic(torch.cat([r_ctx, o_h], dim=-1)).squeeze(-1)


class SotaV3Net(nn.Module):
    """
    ~40M-Parameter Role-MoE Card-Conv Transformer for Tencent 欢乐斗地主.
    Shared Card-Conv + 15-Rank Transformer + 3-Layer History Transformer + Belief Head (~14M)
    + 3 Dedicated Role Experts (~26M) = ~40M total params (~23M active per forward!).
    """
    def __init__(
        self,
        hidden: int = 640,
        d_tok: int = 320,
        n_heads: int = 8,
        n_hist_layers: int = 3,
        act_hidden: int = 256,
    ):
        super().__init__()
        self.hidden = hidden
        self.d_tok = d_tok
        self.act_hidden = act_hidden

        self.role_emb = nn.Embedding(3, hidden)
        self.card_enc = CardRankEncoder(d_rank=d_tok, hidden=hidden, n_heads=n_heads)
        self.card_to_tok = nn.Linear(hidden, d_tok, bias=False)

        # 3-Layer Causal History Transformer over 24 past moves + [CARD_STATE] token
        self.hist_in = nn.Linear(HIST_DIM, d_tok)
        self.hist_pos = nn.Parameter(torch.randn(1, HIST_LEN + 1, d_tok) * 0.02)
        self.hist_blocks = nn.ModuleList([
            CausalTransformerBlock(d_tok, n_heads=n_heads) for _ in range(n_hist_layers)
        ])
        self.hist_norm = RMSNorm(d_tok)

        # Deep Shared Trunk (2 x SwiGLUResBlock @ 640 -> ~7M params)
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

        # Auxiliary Hidden-Card Belief Head (2 unseen players x 15 ranks x 5 counts)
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

        # 3 Dedicated Role Experts (Role-MoE!)
        self.experts = nn.ModuleList([
            DeepRoleExpert(hidden=hidden, act_hidden=act_hidden, n_heads=n_heads, n_mem=6)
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = pub.shape[0]
        r_emb = self.role_emb(roles)
        card_h, _ = self.card_enc(pub)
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
        belief_probs = F.softmax(belief_logits, dim=-1).view(B, -1)
        shared_ctx = trunk + 0.5 * self.belief_embed(belief_probs)
        return shared_ctx, belief_logits

    def forward_all(
        self,
        pub: torch.Tensor,
        hist: torch.Tensor,
        roles: torch.Tensor,
        acts: torch.Tensor,
        env_idx: torch.Tensor,
        oracle: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Full Role-MoE forward pass:
          1. Shared Card-Conv + History Transformer runs ONCE on all B states.
          2. Routes each role r in {0, 1, 2} to its dedicated DeepRoleExpert!
        Returns: (flat_logits, flat_q, belief_logits, v_pub, v_oracle_or_None)
        """
        B = pub.shape[0]
        N = acts.shape[0]
        device = pub.device

        shared_ctx, belief_logits = self.encode_shared(pub, hist, roles)

        flat_logits = torch.empty(N, dtype=torch.float32, device=device)
        flat_q = torch.empty(N, dtype=torch.float32, device=device)
        v_pub = torch.empty(B, dtype=torch.float32, device=device)
        v_orc = torch.empty(B, dtype=torch.float32, device=device) if oracle is not None else None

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
                v_orc[s_idx] = expert.oracle_value(r_ctx, oracle[s_idx]).float()

            a_mask = act_roles == r
            a_idx = torch.nonzero(a_mask, as_tuple=False).squeeze(-1)
            # Remap global env_idx[a_idx] -> local [0 .. len(s_idx)-1]
            remap = torch.empty(B, dtype=torch.long, device=device)
            remap[s_idx] = torch.arange(len(s_idx), device=device)
            local_eidx = remap[env_idx[a_idx]]

            l_r, q_r = expert.score_actions(r_ctx, acts[a_idx], local_eidx)
            flat_logits[a_idx] = l_r.float()
            flat_q[a_idx] = q_r.float()

        return flat_logits, flat_q, belief_logits, v_pub, v_orc


class SotaV3Agent:
    """Wrapper for the ~40M-param SOTA v3.0 Role-MoE Agent + Bid/Double Network."""
    def __init__(
        self,
        hidden: int = 640,
        d_tok: int = 320,
        n_heads: int = 8,
        n_hist_layers: int = 3,
        act_hidden: int = 256,
        device: str = "cpu",
    ):
        self.cfg = dict(
            hidden=hidden, d_tok=d_tok, n_heads=n_heads,
            n_hist_layers=n_hist_layers, act_hidden=act_hidden,
        )
        self.device = torch.device(device)
        self.net = SotaV3Net(**self.cfg).to(self.device)
        self.bid_net = SotaBidDoubleNet(hidden=256).to(self.device)

    def eval_mode(self):
        self.net.eval()
        self.bid_net.eval()

    def train_mode(self):
        self.net.train()
        self.bid_net.train()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters()) + sum(p.numel() for p in self.bid_net.parameters())

    def active_param_count(self) -> int:
        tot = self.param_count()
        two_experts = sum(p.numel() for p in self.net.experts[1].parameters()) + sum(p.numel() for p in self.net.experts[2].parameters())
        return tot - two_experts

    def save(self, path: str, extra: Optional[dict] = None):
        raw_net = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        payload = {
            "arch": "sota_v3_moe40m",
            "cfg": self.cfg,
            "net": raw_net.state_dict(),
            "bid_net": self.bid_net.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SotaV3Agent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = cls(**ckpt["cfg"], device=device)
        agent.net.load_state_dict(ckpt["net"])
        agent.bid_net.load_state_dict(ckpt["bid_net"])
        agent.eval_mode()
        return agent

    def clone_frozen(self) -> "SotaV3Agent":
        raw_net = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        snap = SotaV3Agent(**self.cfg, device=str(self.device))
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
        x = torch.from_numpy(bfeat_np).to(self.device)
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
    def act_plays_v3(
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
        use_bf16_cpu: bool = False,
        amp_dtype: Optional[torch.dtype] = None,
    ):
        B = len(lens_np)
        eidx_np, cidx_np, max_k = make_pack_indices(lens_np)

        pub_t = torch.from_numpy(pub_np).to(self.device)
        hist_t = torch.from_numpy(hist_np).to(self.device)
        roles_t = torch.from_numpy(roles_np.astype(np.int64)).to(self.device)
        acts_t = torch.from_numpy(acts_np).to(self.device)
        eidx_t = torch.from_numpy(eidx_np).to(self.device)
        cidx_t = torch.from_numpy(cidx_np).to(self.device)

        if self.device.type == "cuda" and amp_dtype is not None:
            ctx_mgr = torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        elif self.device.type == "cpu" and use_bf16_cpu:
            ctx_mgr = torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)
        else:
            ctx_mgr = torch.amp.autocast(device_type="cpu", enabled=False)

        with ctx_mgr:
            flat_logits, flat_q, bel_logits, _, _ = self.net.forward_all(
                pub_t, hist_t, roles_t, acts_t, eidx_t, oracle=None
            )

        # Optional Q-value re-ranking blend at greedy inference!
        score_flat = flat_logits.float() + (q_blend * flat_q.float() if q_blend > 0.0 else 0.0)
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
            # Return top-K candidate indices (B, ab_top_k) and belief P(next_player)[B, 15]
            tk = min(ab_top_k, max_k)
            top_vals, top_ids = torch.topk(padded, k=tk, dim=-1)
            top_ids_np = np.full((B, ab_top_k), -1, dtype=np.int32)
            t_np = top_ids.cpu().numpy()
            v_np = top_vals.cpu().numpy()
            for bi in range(B):
                for ki in range(tk):
                    if v_np[bi, ki] > -1e8:
                        top_ids_np[bi, ki] = t_np[bi, ki]
            bprobs = F.softmax(bel_logits.float(), dim=-1).cpu().numpy()  # (B, 2, 15, 5)
            cg = np.arange(5, dtype=np.float32)
            e_nxt = (bprobs[:, 0] * cg).sum(axis=-1)
            e_prv = (bprobs[:, 1] * cg).sum(axis=-1)
            p_nxt = ((e_nxt + 0.05) / (e_nxt + e_prv + 0.10)).astype(np.float32)
            return act.cpu().numpy().astype(np.int32), chosen_lp.cpu().numpy().astype(np.float32), top_ids_np, p_nxt
        pred_bel = bel_logits.argmax(dim=-1).cpu().numpy() if return_belief else None
        return act.cpu().numpy().astype(np.int32), chosen_lp.cpu().numpy().astype(np.float32), pred_bel
