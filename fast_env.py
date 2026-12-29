"""
Zero-overhead ctypes wrapper for the C++17 Vectorized Tencent DouDiZhu Engine (`ddz_fast.cpp`).
Auto-compiles `libddz_fast.so` on first import on both macOS (clang++) and Linux/Google Colab (g++).
"""
from __future__ import annotations
import ctypes
import os
import subprocess
import numpy as np

PUB_DIM    = 454
PUB_DIM_V3 = 484
HIST_LEN   = 24
HIST_DIM   = 80
ORACLE_DIM = 120
ACT_DIM    = 138
ACT_DIM_V3 = 148
BID_DIM    = 132

PHASE_CALL   = 0
PHASE_GRAB   = 1
PHASE_DOUBLE = 2
PHASE_PLAY   = 3
PHASE_DONE   = 4

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.join(_HERE, "ddz_fast.cpp")
_LIB_PATH = os.path.join(_HERE, "libddz_fast.so")


def _load_lib() -> ctypes.CDLL:
    need_build = (not os.path.exists(_LIB_PATH)) or (os.path.getmtime(_SRC) > os.path.getmtime(_LIB_PATH))
    if need_build:
        cmd_omp = ["c++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-shared", "-fPIC", _SRC, "-o", _LIB_PATH]
        cmd_std = ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", _SRC, "-o", _LIB_PATH]
        try:
            subprocess.run(cmd_omp, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            subprocess.run(cmd_std, check=True)
    lib = ctypes.CDLL(_LIB_PATH)
    lib.vec_create.argtypes = [ctypes.c_int]
    lib.vec_create.restype = ctypes.c_void_p
    lib.vec_destroy.argtypes = [ctypes.c_void_p]
    lib.vec_reset_one.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.vec_reset_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.vec_reset_all_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int8)]
    lib.vec_reset_all_ranked.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8)
    ]
    lib.vec_status.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.vec_heuristic_actions.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
    ]
    lib.vec_encode_bids.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.vec_encode_plays.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.vec_encode_plays.restype = ctypes.c_int
    lib.vec_encode_plays_v3.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.vec_encode_plays_v3.restype = ctypes.c_int
    lib.vec_step_all.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cpp_legal_count.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.cpp_legal_count.restype = ctypes.c_int
    lib.vec_total_cards.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
    ]
    lib.vec_endgame_ab_targets.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.vec_endgame_ab_distill_soft.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    return lib


LIB = _load_lib()


class FastVecEnv:
    """N parallel Tencent 欢乐斗地主 environments running natively in C++17."""
    def __init__(self, n_envs: int):
        self.n_envs = n_envs
        self.ptr = LIB.vec_create(n_envs)
        self._phases = np.empty(n_envs, dtype=np.int32)
        self._seats  = np.empty(n_envs, dtype=np.int32)
        self._roles  = np.empty(n_envs, dtype=np.int32)
        self._nleg   = np.empty(n_envs, dtype=np.int32)
        self._lethal = np.empty(n_envs, dtype=np.int32)
        self._done   = np.empty(n_envs, dtype=np.int8)
        self._scores = np.empty((n_envs, 3), dtype=np.float32)
        self._meta   = np.empty((n_envs, 5), dtype=np.int32)

    def __del__(self):
        if getattr(self, "ptr", None) and LIB is not None:
            LIB.vec_destroy(self.ptr)
            self.ptr = None

    def reset_one(self, idx: int, seed: int):
        LIB.vec_reset_one(self.ptr, idx, ctypes.c_uint64(seed))

    def reset_all(self, seeds: np.ndarray):
        s = np.ascontiguousarray(seeds, dtype=np.uint64)
        LIB.vec_reset_all(self.ptr, s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))

    def reset_all_ex(self, seeds: np.ndarray, nobid_flags: np.ndarray):
        s = np.ascontiguousarray(seeds, dtype=np.uint64)
        nb = np.ascontiguousarray(nobid_flags, dtype=np.int8)
        LIB.vec_reset_all_ex(
            self.ptr,
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            nb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )

    def reset_all_ranked(self, seeds: np.ndarray, nobid_flags: np.ndarray, ranked_flags: np.ndarray):
        s = np.ascontiguousarray(seeds, dtype=np.uint64)
        nb = np.ascontiguousarray(nobid_flags, dtype=np.int8)
        rk = np.ascontiguousarray(ranked_flags, dtype=np.int8)
        LIB.vec_reset_all_ranked(
            self.ptr,
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            nb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            rk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )

    def status(self):
        LIB.vec_status(
            self.ptr,
            self._phases.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._seats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._roles.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._nleg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._lethal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._phases, self._seats, self._roles, self._nleg, self._lethal

    def heuristic_actions(self, env_ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        out = np.empty(len(ids), dtype=np.int32)
        LIB.vec_heuristic_actions(
            self.ptr, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids), out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        return out

    def encode_bids(self, env_ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        out = np.empty((len(ids), BID_DIM), dtype=np.float32)
        LIB.vec_encode_bids(
            self.ptr, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return out

    def encode_plays(self, env_ids: np.ndarray, total_k: int, need_oracle: bool = True):
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        B = len(ids)
        pub  = np.empty((B, PUB_DIM), dtype=np.float32)
        hist = np.empty((B, HIST_LEN, HIST_DIM), dtype=np.float32)
        orc  = np.empty((B, ORACLE_DIM), dtype=np.float32) if need_oracle else None
        bel  = np.empty((B, 2, 15), dtype=np.int64) if need_oracle else None
        acts = np.empty((total_k, ACT_DIM), dtype=np.float32)
        lens = np.empty(B, dtype=np.int32)
        LIB.vec_encode_plays(
            self.ptr, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B,
            pub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            orc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_oracle else ctypes.POINTER(ctypes.c_float)(),
            bel.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if need_oracle else ctypes.POINTER(ctypes.c_int64)(),
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return pub, hist, orc, bel, acts, lens

    def encode_plays_v3(self, env_ids: np.ndarray, total_k: int, need_oracle: bool = True):
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        B = len(ids)
        pub  = np.empty((B, PUB_DIM_V3), dtype=np.float32)
        hist = np.empty((B, HIST_LEN, HIST_DIM), dtype=np.float32)
        orc  = np.empty((B, ORACLE_DIM), dtype=np.float32) if need_oracle else None
        bel  = np.empty((B, 2, 15), dtype=np.int64) if need_oracle else None
        acts = np.empty((total_k, ACT_DIM_V3), dtype=np.float32)
        lens = np.empty(B, dtype=np.int32)
        LIB.vec_encode_plays_v3(
            self.ptr, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B,
            pub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            orc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_oracle else ctypes.POINTER(ctypes.c_float)(),
            bel.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if need_oracle else ctypes.POINTER(ctypes.c_int64)(),
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return pub, hist, orc, bel, acts, lens

    def step_all(self, actions: np.ndarray, redeal_seeds: np.ndarray):
        a = np.ascontiguousarray(actions, dtype=np.int32)
        rs = np.ascontiguousarray(redeal_seeds, dtype=np.uint64)
        LIB.vec_step_all(
            self.ptr,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self._done.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self._scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._done, self._scores, self._meta

    def total_cards(self, env_ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        out = np.empty(len(ids), dtype=np.int32)
        LIB.vec_total_cards(
            self.ptr, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids), out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        return out

    def endgame_ab_targets(
        self,
        env_ids: np.ndarray,
        cand_ids: np.ndarray,
        p_nxt_all: np.ndarray,
        M: int = 8,
        node_budget: int = 4000,
        min_margin: float = 0.35,
        seed: int = 12345,
    ) -> np.ndarray:
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        cids = np.ascontiguousarray(cand_ids, dtype=np.int32)
        pn = np.ascontiguousarray(p_nxt_all, dtype=np.float32)
        out = np.empty(len(ids), dtype=np.int32)
        LIB.vec_endgame_ab_targets(
            self.ptr,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids), int(cids.shape[1]),
            cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(node_budget), ctypes.c_float(min_margin),
            ctypes.c_uint64(seed),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out

    def endgame_ab_distill_soft(
        self,
        env_ids: np.ndarray,
        cand_ids: np.ndarray,
        p_nxt_all: np.ndarray,
        M: int = 8,
        node_budget: int = 5000,
        seed: int = 12345,
    ):
        ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        cids = np.ascontiguousarray(cand_ids, dtype=np.int32)
        pn = np.ascontiguousarray(p_nxt_all, dtype=np.float32)
        max_k = int(cids.shape[1])
        out_vals = np.empty((len(ids), max_k), dtype=np.float32)
        out_solved = np.empty(len(ids), dtype=np.float32)
        LIB.vec_endgame_ab_distill_soft(
            self.ptr,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids), max_k,
            cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(node_budget),
            ctypes.c_uint64(seed),
            out_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_solved.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_vals, out_solved
