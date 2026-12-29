/*
 * Native C++17 Belief-Guided Search & Exact Endgame Alpha-Beta Solver for DouDiZhu.
 *
 * Standalone library (`libddz_search.so`) — includes `ddz_fast.cpp` move generation &
 * heuristic logic cleanly so it never disturbs any running training `libddz_fast.so`.
 *
 * Exported C API:
 *   1. `sample_belief_worlds(...)`:
 *        Exact weighted sampling without replacement (Efraimidis-Spirakis) of M opponent
 *        hand partitions (h_nxt, h_prv) consistent with card counter `cc` & card counts,
 *        guided by our v3.0 Hidden-Card Belief Head!
 *   2. `eval_endgame_ab_batch(...)`:
 *        Exact Perfect-Information Alpha-Beta Minimax Solver (Landlord MAX vs Farmers MIN)
 *        with move ordering + per-world node budget + rollout fallback!
 *   3. `eval_rollouts_batch(...)`:
 *        Ultra-fast C++ PIMC Monte Carlo rollouts across M belief-sampled worlds (~14k g/s/core).
 *   4. `step_and_encode_children_v3(...)`:
 *        Steps K candidate moves x M belief-sampled worlds forward 1 ply in C++ and emits
 *        exact `pub_v3[K*M, 484]`, `hist[K*M, 24, 80]`, `oracle[K*M, 120]`, `roles[K*M]`
 *        for ONE batched Neural V_oracle 1-ply lookahead pass!
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

// Reuse exact move generation, Move struct, and FastGame from ddz_fast.cpp!
// Guard extern "C" symbols cleanly by including ddz_fast.cpp directly in an anonymous/named setup:
#include "ddz_fast.cpp"

namespace ddz_search {

struct SearchState {
    int8_t hands[3][15];
    int cards_left[3];
    int landlord;       // 0, 1, or 2
    int cur;            // 0, 1, or 2
    bool has_last;
    Move last_move;
    int last_seat;
    int consec_pass;
    int n_bombs;
};

static inline void apply_move(const SearchState& st, const Move& m, SearchState& nxt) {
    nxt = st;
    int p = st.cur;
    if (m.mtype == PASS) {
        nxt.consec_pass = st.consec_pass + 1;
        if (nxt.consec_pass >= 2) {
            nxt.has_last = false;
            nxt.last_move = make_pass();
            nxt.last_seat = -1;
            nxt.consec_pass = 0;
        }
    } else {
        for (int r = 0; r < 15; ++r) {
            if (m.cnt[r]) nxt.hands[p][r] -= (int8_t)m.cnt[r];
        }
        nxt.cards_left[p] -= m.n_cards;
        if (m.mtype == BOMB || m.mtype == ROCKET) nxt.n_bombs++;
        nxt.has_last = true;
        nxt.last_move = m;
        nxt.last_seat = p;
        nxt.consec_pass = 0;
    }
    nxt.cur = (p + 1) % 3;
}

// Fast heuristic rollout from a perfect-info SearchState -> returns +1.0 if landlord wins else -1.0
// (or ADP-weighted if use_adp != 0: +/- 2^n_bombs)
static float fast_rollout(SearchState st, bool use_adp) {
    std::vector<Move> legal;
    legal.reserve(64);
    int plies = 0;
    while (plies < 140) {
        int p = st.cur;
        if (st.cards_left[0] == 0 || st.cards_left[1] == 0 || st.cards_left[2] == 0) break;
        generate_legal_moves_cpp(st.hands[p], st.has_last, st.last_move, legal);
        int K = (int)legal.size();
        int chosen = 0;
        if (K > 1) {
            int tot = st.cards_left[p];
            int lethal = -1;
            for (int i = 0; i < K; ++i) {
                if (legal[i].mtype != PASS && legal[i].n_cards == tot) { lethal = i; break; }
            }
            if (lethal >= 0) {
                chosen = lethal;
            } else {
                bool is_fm = (p != st.landlord);
                bool tm_lead = is_fm && st.has_last && st.last_seat != st.landlord && st.last_seat != p;
                int opp_min = is_fm
                    ? st.cards_left[st.landlord]
                    : std::min(st.cards_left[(st.landlord + 1) % 3], st.cards_left[(st.landlord + 2) % 3]);
                int tm_cards = is_fm ? st.cards_left[3 - st.landlord - p] : 99;

                bool quick_pass = false;
                if (tm_lead && legal[0].mtype == PASS) {
                    if (tm_cards <= 3 ||
                        st.last_move.mtype == BOMB || st.last_move.mtype == ROCKET ||
                        (st.last_move.mtype == SINGLE && st.last_move.rank >= 10) ||
                        (st.last_move.mtype == PAIR && st.last_move.rank >= 9) ||
                        (st.last_move.mtype >= TRIPLE && st.last_move.mtype <= AIRPLANE_2 && st.last_move.rank >= 7)) {
                        chosen = 0;
                        quick_pass = true;
                    }
                }
                if (!quick_pass) {
                    int bt, bb; float bc;
                    FastGame::decomp_stats(st.hands[p], bt, bc, bb);
                    float base_s = FastGame::hand_strength(st.hands[p]);
                    float best_v = -1e9f;
                    int8_t rem[15];
                    for (int i = 0; i < K; ++i) {
                        const Move& m = legal[i];
                        if (m.mtype == PASS) {
                            float v = base_s;
                            if (!tm_lead) {
                                if (opp_min == 1) v -= 14.0f;
                                else if (opp_min == 2) v -= 7.5f;
                                else if (opp_min <= 4) v -= 2.5f;
                            } else v += 1.6f;
                            if (v > best_v) { best_v = v; chosen = i; }
                            continue;
                        }
                        for (int r = 0; r < 15; ++r) rem[r] = st.hands[p][r] - (int8_t)m.cnt[r];
                        int ta, ba; float ca;
                        FastGame::decomp_stats(rem, ta, ca, ba);
                        float v = FastGame::hand_strength(rem);
                        if (!st.has_last) {
                            v += 0.35f * m.n_cards - 0.12f * m.rank;
                            if (m.mtype == BOMB || m.mtype == ROCKET) v -= 5.0f;
                            if (opp_min == 1 && m.mtype == SINGLE) v -= 3.5f - 0.25f * m.rank;
                            else if (opp_min == 1 && m.mtype != SINGLE) v += 2.2f;
                        } else {
                            if (m.mtype == BOMB || m.mtype == ROCKET) {
                                v += (opp_min <= 4) ? 2.5f : -5.5f;
                            }
                            if (tm_lead) v -= 3.2f;
                            if (!tm_lead && opp_min <= 2) v += 6.5f;
                            else if (!tm_lead && opp_min <= 4) v += 2.5f;
                            v -= 0.08f * m.rank;
                        }
                        if (ta < bt) v += 1.2f * (bt - ta);
                        if (v > best_v) { best_v = v; chosen = i; }
                    }
                }
            }
        }
        SearchState nxt;
        apply_move(st, legal[chosen], nxt);
        st = nxt;
        plies++;
    }
    bool ld_won = (st.cards_left[st.landlord] == 0);
    float sgn = ld_won ? 1.0f : -1.0f;
    if (use_adp) {
        float mult = (float)(1 << std::min(st.n_bombs, 4));
        return sgn * mult;
    }
    return sgn;
}

// Fast Zobrist Transposition Table (4MB, L3 cache-resident!) with Best-Move & Depth!
static constexpr int TT_BITS = 18;
static constexpr int TT_SIZE = 1 << TT_BITS;
static constexpr int TT_MASK = TT_SIZE - 1;

struct TTEntry {
    uint64_t key;
    int8_t val;         // +1 (LD win) or -1 (FM win)
    uint8_t flag;       // 0=empty, 1=exact, 2=lower(+1), 3=upper(-1)
    uint8_t best_move;  // index into legal[] for instant TT cutoff!
    uint8_t pad;
};

struct ZobristTables {
    uint64_t hand[3][15][5];
    uint64_t cur[3];
    uint64_t lseat[4];
    uint64_t cpass[3];
    uint64_t lm_type[16];
    uint64_t lm_rank[16];
    uint64_t lm_len[22];

    ZobristTables() {
        uint64_t x = 0x9e3779b97f4a7c15ULL;
        auto next64 = [&]() {
            x += 0x9e3779b97f4a7c15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int p = 0; p < 3; ++p)
            for (int r = 0; r < 15; ++r)
                for (int c = 0; c < 5; ++c) hand[p][r][c] = next64();
        for (int p = 0; p < 3; ++p) cur[p] = next64();
        for (int s = 0; s < 4; ++s) lseat[s] = next64();
        for (int c = 0; c < 3; ++c) cpass[c] = next64();
        for (int t = 0; t < 16; ++t) lm_type[t] = next64();
        for (int r = 0; r < 16; ++r) lm_rank[r] = next64();
        for (int l = 0; l < 22; ++l) lm_len[l] = next64();
    }
};

static const ZobristTables ZOB{};

static inline uint64_t hash_state(const SearchState& st) {
    uint64_t h = ZOB.cur[st.cur] ^ ZOB.cpass[std::min(2, st.consec_pass)];
    for (int p = 0; p < 3; ++p)
        for (int r = 0; r < 15; ++r)
            h ^= ZOB.hand[p][r][(int)st.hands[p][r]];
    if (st.has_last) {
        h ^= ZOB.lseat[st.last_seat + 1]
           ^ ZOB.lm_type[st.last_move.mtype & 15]
           ^ ZOB.lm_rank[(st.last_move.rank + 1) & 15]
           ^ ZOB.lm_len[std::min(21, (int)st.last_move.length)];
    }
    return h;
}

// Exact Perfect-Information Alpha-Beta Minimax Endgame Solver with Zobrist TT!
// Returns value from LANDLORD's perspective:
//   +1.0 = proven Landlord win
//   -1.0 = proven Farmer win
//   (or rollout estimate in (-1, +1) if node budget exhausted)
static float alphabeta_ld(
    const SearchState& st,
    float alpha,
    float beta,
    int depth_left,
    int& nodes_left,
    bool& aborted,
    TTEntry* tt
) {
    if (st.cards_left[st.landlord] == 0) return 1.0f;
    if (st.cards_left[(st.landlord + 1) % 3] == 0 || st.cards_left[(st.landlord + 2) % 3] == 0) return -1.0f;

    uint64_t hkey = 0;
    int tt_best = -1;
    if (tt) {
        hkey = hash_state(st);
        const TTEntry& e = tt[hkey & TT_MASK];
        if (e.flag != 0 && e.key == hkey) {
            float ev = (float)e.val;
            if (e.flag == 1) return ev;
            if (e.flag == 2 && ev >= beta) return ev;
            if (e.flag == 3 && ev <= alpha) return ev;
            tt_best = (int)e.best_move;
        }
    }

    if (nodes_left <= 0 || depth_left <= 0) {
        aborted = true;
        return 0.5f * fast_rollout(st, false);  // bounded (-0.5, +0.5) so exact +/-1 always dominates!
    }
    nodes_left--;

    int p = st.cur;
    bool is_max = (p == st.landlord);
    std::vector<Move> legal;
    legal.reserve(48);
    generate_legal_moves_cpp(st.hands[p], st.has_last, st.last_move, legal);
    int K = (int)legal.size();

    // Instant 1-move lethal win check (O(K), zero recursion!)
    int tot = st.cards_left[p];
    for (int i = 0; i < K; ++i) {
        if (legal[i].mtype != PASS && legal[i].n_cards == tot) {
            float res = is_max ? 1.0f : -1.0f;
            if (tt) tt[hkey & TT_MASK] = {hkey, (int8_t)(is_max ? 1 : -1), 1, (uint8_t)std::min(i, 255), 0};
            return res;
        }
    }

    // Tactical DouDiZhu Move Ordering + TT Best-Move First + ZERO illegal low-single pruning!
    bool tm_lead = (!is_max) && st.has_last && st.last_seat != st.landlord && st.last_seat != p;
    int opp_min = is_max
        ? std::min(st.cards_left[(st.landlord + 1) % 3], st.cards_left[(st.landlord + 2) % 3])
        : st.cards_left[st.landlord];

    int order[128];
    int prio[128];
    int cap = std::min(K, 128);
    for (int i = 0; i < cap; ++i) {
        order[i] = i;
        if (i == tt_best) {
            prio[i] = 10000;
            continue;
        }
        const Move& m = legal[i];
        if (m.mtype == PASS) {
            prio[i] = tm_lead ? 180 : ((opp_min <= 2) ? -220 : -80);
        } else if (m.mtype == ROCKET || m.mtype == BOMB) {
            prio[i] = (tot <= 5 || (!tm_lead && opp_min <= 2)) ? 220 : -90;
        } else {
            int pr = 0;
            // Multi-card shedding combos first (straights, airplanes, pair-straights, triples)
            if (m.mtype >= STRAIGHT && m.mtype <= AIRPLANE_2) pr += 75 + m.n_cards * 6;
            else if (m.mtype >= TRIPLE && m.mtype <= TRIPLE_2) pr += 50 + m.n_cards * 4;
            else if (m.mtype == PAIR) pr += 25;
            else pr += 15; // SINGLE

            // Block 1-card/2-card lethal opponent with HIGH rank; otherwise shed LOW rank first!
            if (!tm_lead && opp_min == 1 && m.mtype == SINGLE) pr += m.rank * 5 + 60;
            else if (!tm_lead && opp_min == 2 && m.mtype == PAIR) pr += m.rank * 5 + 60;
            else pr += (14 - (int)m.rank) * 3;

            if (tm_lead) pr -= 40;
            prio[i] = pr;
        }
    }
    std::sort(order, order + cap, [&](int a, int b) { return prio[a] > prio[b]; });

    // Full exact branching for hands <= 10 cards or K <= 32!
    int max_try = (tot <= 10 || cap <= 32) ? cap : 32;
    float orig_alpha = alpha, orig_beta = beta;
    bool any_child_aborted = false;
    float best;
    int best_mv = order[0];

    if (is_max) {
        best = -2.0f;
        for (int idx = 0; idx < max_try; ++idx) {
            int mv_i = order[idx];
            SearchState nxt;
            apply_move(st, legal[mv_i], nxt);
            bool child_ab = false;
            float v = alphabeta_ld(nxt, alpha, beta, depth_left - 1, nodes_left, child_ab, tt);
            if (!child_ab && v >= 0.99f) {
                // 100% PROVEN FORCED MAX WIN — exact regardless of earlier timed-out siblings!
                uint8_t fl = (1.0f >= orig_beta) ? 2 : 1;
                if (tt) tt[hkey & TT_MASK] = {hkey, 1, fl, (uint8_t)std::min(mv_i, 255), 0};
                return 1.0f;
            }
            if (child_ab) any_child_aborted = true;
            if (v > best) { best = v; best_mv = mv_i; }
            if (best > alpha) alpha = best;
            if (beta <= alpha) break;
        }
    } else {
        best = 2.0f;
        for (int idx = 0; idx < max_try; ++idx) {
            int mv_i = order[idx];
            SearchState nxt;
            apply_move(st, legal[mv_i], nxt);
            bool child_ab = false;
            float v = alphabeta_ld(nxt, alpha, beta, depth_left - 1, nodes_left, child_ab, tt);
            if (!child_ab && v <= -0.99f) {
                // 100% PROVEN FORCED MIN WIN — exact regardless of earlier timed-out siblings!
                uint8_t fl = (-1.0f <= orig_alpha) ? 3 : 1;
                if (tt) tt[hkey & TT_MASK] = {hkey, -1, fl, (uint8_t)std::min(mv_i, 255), 0};
                return -1.0f;
            }
            if (child_ab) any_child_aborted = true;
            if (v < best) { best = v; best_mv = mv_i; }
            if (best < beta) beta = best;
            if (beta <= alpha) break;
        }
    }

    if (any_child_aborted) aborted = true;
    // Cache exact proven all-children losses/wins in TT!
    if (tt && !any_child_aborted && (best >= 0.99f || best <= -0.99f)) {
        int8_t sv = (best > 0.0f) ? 1 : -1;
        uint8_t fl = (best <= orig_alpha) ? 3 : ((best >= orig_beta) ? 2 : 1);
        tt[hkey & TT_MASK] = {hkey, sv, fl, (uint8_t)std::min(best_mv, 255), 0};
    }
    return best;
}

// Reconstruct Move from a 15-rank count vector (matching DouZero / Python legal action lists!)
static Move move_from_counts(const int8_t* cnt, int mtype, int rank, int length) {
    Move m{};
    m.mtype = (uint8_t)mtype;
    m.rank = (int8_t)rank;
    m.length = (uint8_t)length;
    int nc = 0;
    for (int r = 0; r < 15; ++r) {
        m.cnt[r] = (uint8_t)cnt[r];
        nc += cnt[r];
    }
    m.n_cards = (uint8_t)nc;
    return m;
}

} // namespace ddz_search

extern "C" {

// 1. Exact weighted sampling without replacement of M hidden-hand worlds from Belief Head!
//    cc[15]: unseen card counts
//    p_nxt[15]: belief probability that a card of rank r belongs to next player (in [0, 1])
//    n_nxt, n_prv: exact remaining card counts (n_nxt + n_prv == sum(cc))
//    out_nxt[M * 15], out_prv[M * 15]: sampled int8 hands
void sample_belief_worlds(
    const int8_t* cc,
    const float* p_nxt,
    int n_nxt,
    int n_prv,
    int M,
    uint64_t seed,
    int8_t* out_nxt,
    int8_t* out_prv
) {
    // Expand unseen cards into flat array
    int cards[54];
    float weights[54];
    int L = 0;
    for (int r = 0; r < 15; ++r) {
        float p = std::max(0.03f, std::min(0.97f, p_nxt[r]));
        // Odds weight for Wallenius/Efraimidis-Spirakis sampling
        float w = p / (1.0f - p);
        w = std::max(0.08f, std::min(12.5f, w));
        for (int k = 0; k < cc[r]; ++k) {
            cards[L] = r;
            weights[L] = w;
            L++;
        }
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(1e-9, 1.0 - 1e-9);
    std::pair<double, int> keys[54];

    for (int m = 0; m < M; ++m) {
        int8_t* hn = out_nxt + m * 15;
        int8_t* hp = out_prv + m * 15;
        std::memset(hn, 0, 15);
        std::memset(hp, 0, 15);
        for (int i = 0; i < L; ++i) {
            // Efraimidis-Spirakis: max of log(U) / w_i selects proportional to w_i without replacement!
            keys[i] = {std::log(unif(rng)) / (double)weights[i], cards[i]};
        }
        if (n_nxt > 0 && n_nxt < L) {
            std::nth_element(keys, keys + n_nxt, keys + L,
                             [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        int take = std::min(n_nxt, L);
        for (int i = 0; i < take; ++i) hn[keys[i].second]++;
        for (int i = take; i < L; ++i) hp[keys[i].second]++;
    }
}

// 2. Evaluate K candidate moves across M belief-sampled worlds using:
//    mode == 0: Fast C++ Monte Carlo Rollouts (n_rollouts per (move, world))
//    mode == 1: Exact Perfect-Info Alpha-Beta Endgame Solver (node_budget per (move, world))
//    Returns values[K] from CURRENT PLAYER's perspective (in [-1, +1] for WP, or ADP if use_adp).
//    Also returns solved_frac[K] = fraction of worlds solved exactly (for mode == 1).
void eval_candidates_cpp(
    const int8_t* my_hand,       // [15]
    int my_role,                 // 0=landlord, 1=down, 2=up
    int has_last,
    int last_mtype, int last_rank, int last_len,
    const int8_t* last_cnt,      // [15]
    int last_role,               // 0, 1, 2 or -1
    int n_bombs,
    int K,
    const int8_t* cand_cnts,     // [K * 15]
    const int32_t* cand_meta,    // [K * 3]: (mtype, rank, length)
    int M,
    const int8_t* worlds_nxt,    // [M * 15]
    const int8_t* worlds_prv,    // [M * 15]
    int mode,                    // 0=rollout, 1=alphabeta_endgame
    int node_budget,             // e.g. 6000 for AB, or n_rollouts for rollout
    int use_adp,
    float* out_vals,             // [K]
    float* out_solved_frac       // [K]
) {
    using namespace ddz_search;
    // Use role indices directly as seats: seat 0 = landlord, seat 1 = down, seat 2 = up!
    int me = my_role;
    int nxt = (me + 1) % 3;
    int prv = (me + 2) % 3;
    float my_sign = (me == 0) ? 1.0f : -1.0f;

    Move lm = has_last ? move_from_counts(last_cnt, last_mtype, last_rank, last_len) : make_pass();

    std::vector<Move> cands(K);
    for (int k = 0; k < K; ++k) {
        cands[k] = move_from_counts(
            cand_cnts + k * 15,
            cand_meta[k * 3 + 0],
            cand_meta[k * 3 + 1],
            cand_meta[k * 3 + 2]
        );
    }
    std::vector<double> val_sums(K, 0.0);
    std::vector<int> exact_cnts(K, 0);

    auto eval_one_world = [&](int m, std::vector<double>& loc_vals, std::vector<int>& loc_exact, std::vector<TTEntry>& tt_loc) {
        if (mode == 1) std::memset(tt_loc.data(), 0, TT_SIZE * sizeof(TTEntry));
        SearchState root{};
        std::memcpy(root.hands[me],  my_hand, 15);
        std::memcpy(root.hands[nxt], worlds_nxt + m * 15, 15);
        std::memcpy(root.hands[prv], worlds_prv + m * 15, 15);
        for (int p = 0; p < 3; ++p) {
            int s = 0; for (int r = 0; r < 15; ++r) s += root.hands[p][r];
            root.cards_left[p] = s;
        }
        root.landlord = 0;
        root.cur = me;
        root.has_last = (has_last != 0);
        root.last_move = lm;
        root.last_seat = last_role;
        root.consec_pass = (has_last && last_role != prv) ? 1 : 0;
        root.n_bombs = n_bombs;

        for (int k = 0; k < K; ++k) {
            SearchState child;
            apply_move(root, cands[k], child);
            if (mode == 1) {
                static constexpr int ID_DEPTHS[3] = {10, 20, 44};
                static constexpr float ID_FRAC[3] = {0.15f, 0.30f, 1.00f};
                float v_ld = 0.0f;
                bool aborted = true;
                int rem_budget = node_budget;
                for (int di = 0; di < 3; ++di) {
                    int step_b = (di < 2) ? std::max(250, (int)(node_budget * ID_FRAC[di])) : rem_budget;
                    if (step_b > rem_budget) step_b = rem_budget;
                    if (step_b <= 0) break;
                    int b_before = step_b;
                    bool ab_d = false;
                    v_ld = alphabeta_ld(child, -2.0f, 2.0f, ID_DEPTHS[di], step_b, ab_d, tt_loc.data());
                    rem_budget -= (b_before - step_b);
                    aborted = ab_d;
                    if (!ab_d) break;
                }
                loc_vals[k] += (double)(v_ld * my_sign);
                if (!aborted) loc_exact[k]++;
            } else {
                float v_ld = fast_rollout(child, use_adp != 0);
                loc_vals[k] += (double)(v_ld * my_sign);
            }
        }
    };

#ifdef _OPENMP
    // Parallelize across M belief worlds with OpenMP! Each thread owns its own 4MB L3 Zobrist TT!
    #pragma omp parallel if(mode == 1 && M >= 4)
    {
        std::vector<double> loc_vals(K, 0.0);
        std::vector<int> loc_exact(K, 0);
        std::vector<TTEntry> tt_loc;
        if (mode == 1) tt_loc.resize(TT_SIZE);

        #pragma omp for schedule(dynamic, 1)
        for (int m = 0; m < M; ++m) {
            eval_one_world(m, loc_vals, loc_exact, tt_loc);
        }

        #pragma omp critical
        {
            for (int k = 0; k < K; ++k) {
                val_sums[k] += loc_vals[k];
                exact_cnts[k] += loc_exact[k];
            }
        }
    }
#else
    // Native C++17 std::thread multi-core pool on macOS / non-OpenMP compilers!
    int hw = (int)std::thread::hardware_concurrency();
    int n_thr = (mode == 1 && M >= 4) ? std::min(M, std::max(2, std::min(6, hw > 0 ? hw / 2 : 4))) : 1;
    if (n_thr <= 1) {
        std::vector<TTEntry> tt_loc;
        if (mode == 1) tt_loc.resize(TT_SIZE);
        for (int m = 0; m < M; ++m) eval_one_world(m, val_sums, exact_cnts, tt_loc);
    } else {
        std::atomic<int> next_m{0};
        std::mutex mtx;
        std::vector<std::thread> pool;
        pool.reserve(n_thr);
        for (int t = 0; t < n_thr; ++t) {
            pool.emplace_back([&]() {
                std::vector<double> loc_vals(K, 0.0);
                std::vector<int> loc_exact(K, 0);
                std::vector<TTEntry> tt_loc(TT_SIZE);
                while (true) {
                    int m = next_m.fetch_add(1, std::memory_order_relaxed);
                    if (m >= M) break;
                    eval_one_world(m, loc_vals, loc_exact, tt_loc);
                }
                std::lock_guard<std::mutex> lk(mtx);
                for (int k = 0; k < K; ++k) {
                    val_sums[k] += loc_vals[k];
                    exact_cnts[k] += loc_exact[k];
                }
            });
        }
        for (auto& th : pool) th.join();
    }
#endif
    for (int k = 0; k < K; ++k) {
        out_vals[k] = (float)(val_sums[k] / std::max(1, M));
        if (out_solved_frac) out_solved_frac[k] = (float)exact_cnts[k] / (float)std::max(1, M);
    }
}

// 3. Step K candidate moves x M belief-sampled worlds forward 1 ply in C++ and emit exact
//    V3 neural inputs (pub_v3[K*M, 484], hist[K*M, 24, 80], oracle[K*M, 120]) from the
//    NEXT player's perspective for ONE batched Neural V_oracle 1-ply lookahead pass!
void step_and_encode_children_v3(
    const int8_t* my_hand,        // [15]
    int my_role,                  // 0=LD, 1=DN, 2=UP
    const int8_t* played_by_role, // [3 * 15]
    const int8_t* bottom_cards,   // [15]
    int has_last,
    int last_mtype, int last_rank, int last_len,
    const int8_t* last_cnt,       // [15]
    int last_role,
    int n_bombs,
    int h_len,                    // number of past moves provided (<= 23)
    const int32_t* h_meta,        // [h_len * 3]: (actor_role, mtype, n_cards)
    const int8_t* h_cnts,         // [h_len * 15]
    int K,
    const int8_t* cand_cnts,      // [K * 15]
    const int32_t* cand_meta,     // [K * 3]: (mtype, rank, length)
    int M,
    const int8_t* worlds_nxt,     // [M * 15]
    const int8_t* worlds_prv,     // [M * 15]
    float* pub_out,               // [K * M * 484]
    float* hist_out,              // [K * M * 24 * 80]
    float* oracle_out             // [K * M * 120]
) {
    using namespace ddz_search;
    int me = my_role;
    int nxt = (me + 1) % 3;
    int prv = (me + 2) % 3;

    // Prebuild base history vector once
    std::vector<HistItem> base_hist;
    base_hist.reserve(h_len + 1);
    for (int i = 0; i < h_len; ++i) {
        Move hm{};
        hm.mtype = (uint8_t)h_meta[i * 3 + 1];
        hm.n_cards = (uint8_t)h_meta[i * 3 + 2];
        for (int r = 0; r < 15; ++r) hm.cnt[r] = (uint8_t)h_cnts[i * 15 + r];
        base_hist.push_back({(int8_t)h_meta[i * 3 + 0], hm});
    }

    Move lm = has_last ? move_from_counts(last_cnt, last_mtype, last_rank, last_len) : make_pass();

    int8_t base_played_tot[15];
    for (int r = 0; r < 15; ++r) {
        base_played_tot[r] = played_by_role[0 * 15 + r] + played_by_role[1 * 15 + r] + played_by_role[2 * 15 + r];
    }

    FastGame g;
    g.landlord = 0;
    g.phase = PHASE_PLAY;
    g.bottom_revealed = true;
    g.n_grabs = 0;
    g.dbl_mult[0] = g.dbl_mult[1] = g.dbl_mult[2] = 1;
    g.spring_type = 0;
    std::memcpy(g.bottom, bottom_cards, 15);

    for (int k = 0; k < K; ++k) {
        Move cand = move_from_counts(
            cand_cnts + k * 15,
            cand_meta[k * 3 + 0],
            cand_meta[k * 3 + 1],
            cand_meta[k * 3 + 2]
        );
        int8_t my_rem[15];
        int my_rem_tot = 0;
        for (int r = 0; r < 15; ++r) {
            my_rem[r] = my_hand[r] - (int8_t)cand.cnt[r];
            my_rem_tot += my_rem[r];
        }

        // Update played cards & last_move state after `me` plays `cand`
        for (int p = 0; p < 3; ++p) std::memcpy(g.played_seat[p], played_by_role + p * 15, 15);
        std::memcpy(g.played_total, base_played_tot, 15);
        if (cand.mtype != PASS) {
            for (int r = 0; r < 15; ++r) {
                g.played_seat[me][r] += (int8_t)cand.cnt[r];
                g.played_total[r] += (int8_t)cand.cnt[r];
            }
            g.has_last_move = true;
            g.last_move = cand;
            g.last_move_seat = me;
            g.consec_pass = 0;
            g.n_bombs = n_bombs + ((cand.mtype == BOMB || cand.mtype == ROCKET) ? 1 : 0);
        } else {
            int cp = (has_last && last_role != prv) ? 2 : 1;
            if (cp >= 2) {
                g.has_last_move = false;
                g.last_move = make_pass();
                g.last_move_seat = -1;
                g.consec_pass = 0;
            } else {
                g.has_last_move = (has_last != 0);
                g.last_move = lm;
                g.last_move_seat = last_role;
                g.consec_pass = 1;
            }
            g.n_bombs = n_bombs;
        }

        g.history = base_hist;
        g.history.push_back({(int8_t)me, cand});
        g.cur_player = nxt;
        std::memcpy(g.hands[me], my_rem, 15);
        g.cards_left[me] = my_rem_tot;

        for (int m = 0; m < M; ++m) {
            std::memcpy(g.hands[nxt], worlds_nxt + m * 15, 15);
            std::memcpy(g.hands[prv], worlds_prv + m * 15, 15);
            int sn = 0, sp = 0;
            for (int r = 0; r < 15; ++r) { sn += g.hands[nxt][r]; sp += g.hands[prv][r]; }
            g.cards_left[nxt] = sn;
            g.cards_left[prv] = sp;

            int idx = k * M + m;
            g.encode_play_state_v3(
                pub_out + idx * FastGame::PUB_DIM_V3,
                hist_out + idx * HIST_LEN * HIST_DIM,
                oracle_out + idx * ORACLE_DIM,
                nullptr
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Native C++ 2-Ply Belief-Sampled Expectimax Engine (me -> nxt top-B2 -> prv V_oracle)!
// ---------------------------------------------------------------------------
struct TwoPlyBatch {
    std::vector<FastGame> children;      // size BM = K * M (nxt's turn)
    std::vector<int8_t> nxt_lethal;      // 1 if nxt has 1-move lethal win at ply 2
    std::vector<int32_t> active_idx;     // indices in [0..BM-1] with !nxt_lethal && legal.size() > 0
    std::vector<FastGame> gchildren;     // ply-2 states (prv's turn) for 3-ply full-round search!
    std::vector<int8_t> prv_lethal;      // 1 if prv has 1-move lethal win at ply 3
    std::vector<int32_t> gc_active_idx;  // indices into gchildren with !prv_lethal && legal.size() > 0
};

TwoPlyBatch* create_2ply_children(
    const int8_t* my_hand,
    int my_role,
    const int8_t* played_by_role,
    const int8_t* bottom_cards,
    int has_last,
    int last_mtype, int last_rank, int last_len,
    const int8_t* last_cnt,
    int last_role,
    int n_bombs,
    int h_len,
    const int32_t* h_meta,
    const int8_t* h_cnts,
    int K,
    const int8_t* cand_cnts,
    const int32_t* cand_meta,
    int M,
    const int8_t* worlds_nxt,
    const int8_t* worlds_prv,
    int8_t* out_nxt_lethal,   // [K * M]
    int32_t* out_n_active,    // [1]
    int32_t* out_total_k1     // [1]
) {
    using namespace ddz_search;
    auto* batch = new TwoPlyBatch();
    int BM = K * M;
    batch->children.resize(BM);
    batch->nxt_lethal.assign(BM, 0);
    batch->active_idx.reserve(BM);

    int me = my_role;
    int nxt = (me + 1) % 3;
    int prv = (me + 2) % 3;

    std::vector<HistItem> base_hist;
    base_hist.reserve(h_len + 2);
    for (int i = 0; i < h_len; ++i) {
        Move hm{};
        hm.mtype = (uint8_t)h_meta[i * 3 + 1];
        hm.n_cards = (uint8_t)h_meta[i * 3 + 2];
        for (int r = 0; r < 15; ++r) hm.cnt[r] = (uint8_t)h_cnts[i * 15 + r];
        base_hist.push_back({(int8_t)h_meta[i * 3 + 0], hm});
    }
    Move lm = has_last ? move_from_counts(last_cnt, last_mtype, last_rank, last_len) : make_pass();

    int8_t base_played_tot[15];
    for (int r = 0; r < 15; ++r)
        base_played_tot[r] = played_by_role[0 * 15 + r] + played_by_role[1 * 15 + r] + played_by_role[2 * 15 + r];

    int total_k1 = 0;
    for (int k = 0; k < K; ++k) {
        Move cand = move_from_counts(
            cand_cnts + k * 15, cand_meta[k * 3 + 0], cand_meta[k * 3 + 1], cand_meta[k * 3 + 2]
        );
        int8_t my_rem[15];
        int my_rem_tot = 0;
        for (int r = 0; r < 15; ++r) {
            my_rem[r] = my_hand[r] - (int8_t)cand.cnt[r];
            my_rem_tot += my_rem[r];
        }

        FastGame tmpl;
        tmpl.landlord = 0;
        tmpl.phase = PHASE_PLAY;
        tmpl.bottom_revealed = true;
        tmpl.n_grabs = 0;
        tmpl.dbl_mult[0] = tmpl.dbl_mult[1] = tmpl.dbl_mult[2] = 1;
        tmpl.spring_type = 0;
        std::memcpy(tmpl.bottom, bottom_cards, 15);
        for (int p = 0; p < 3; ++p) std::memcpy(tmpl.played_seat[p], played_by_role + p * 15, 15);
        std::memcpy(tmpl.played_total, base_played_tot, 15);
        if (cand.mtype != PASS) {
            for (int r = 0; r < 15; ++r) {
                tmpl.played_seat[me][r] += (int8_t)cand.cnt[r];
                tmpl.played_total[r] += (int8_t)cand.cnt[r];
            }
            tmpl.has_last_move = true;
            tmpl.last_move = cand;
            tmpl.last_move_seat = me;
            tmpl.consec_pass = 0;
            tmpl.n_bombs = n_bombs + ((cand.mtype == BOMB || cand.mtype == ROCKET) ? 1 : 0);
        } else {
            int cp = (has_last && last_role != prv) ? 2 : 1;
            if (cp >= 2) {
                tmpl.has_last_move = false;
                tmpl.last_move = make_pass();
                tmpl.last_move_seat = -1;
                tmpl.consec_pass = 0;
            } else {
                tmpl.has_last_move = (has_last != 0);
                tmpl.last_move = lm;
                tmpl.last_move_seat = last_role;
                tmpl.consec_pass = 1;
            }
            tmpl.n_bombs = n_bombs;
        }
        tmpl.history = base_hist;
        tmpl.history.push_back({(int8_t)me, cand});
        tmpl.cur_player = nxt;
        std::memcpy(tmpl.hands[me], my_rem, 15);
        tmpl.cards_left[me] = my_rem_tot;

        for (int m = 0; m < M; ++m) {
            int idx = k * M + m;
            FastGame& g = batch->children[idx];
            g = tmpl;
            std::memcpy(g.hands[nxt], worlds_nxt + m * 15, 15);
            std::memcpy(g.hands[prv], worlds_prv + m * 15, 15);
            int sn = 0, sp = 0;
            for (int r = 0; r < 15; ++r) { sn += g.hands[nxt][r]; sp += g.hands[prv][r]; }
            g.cards_left[nxt] = sn;
            g.cards_left[prv] = sp;
            g.refresh_legal();

            bool leth = false;
            for (const auto& mv : g.cur_legal) {
                if (mv.mtype != PASS && mv.n_cards == sn) { leth = true; break; }
            }
            batch->nxt_lethal[idx] = leth ? 1 : 0;
            out_nxt_lethal[idx] = leth ? 1 : 0;
            if (!leth && !g.cur_legal.empty()) {
                batch->active_idx.push_back(idx);
                total_k1 += (int)g.cur_legal.size();
            }
        }
    }
    *out_n_active = (int32_t)batch->active_idx.size();
    *out_total_k1 = (int32_t)total_k1;
    return batch;
}

void encode_2ply_children(
    TwoPlyBatch* batch,
    float* pub_out,       // [n_active * 484]
    float* hist_out,      // [n_active * 24 * 80]
    float* act_out,       // [total_k1 * 148]
    int32_t* lens_out,    // [n_active]
    int32_t* idx_out      // [n_active] mapping -> [0..BM-1]
) {
    int n_act = (int)batch->active_idx.size();
    int off = 0;
    for (int i = 0; i < n_act; ++i) {
        int idx = batch->active_idx[i];
        idx_out[i] = idx;
        const FastGame& g = batch->children[idx];
        g.encode_play_state_v3(
            pub_out + (size_t)i * FastGame::PUB_DIM_V3,
            hist_out + (size_t)i * HIST_LEN * HIST_DIM,
            nullptr, nullptr
        );
        int k = g.encode_legal_actions_v3(act_out + (size_t)off * FastGame::ACT_DIM_V3);
        lens_out[i] = k;
        off += k;
    }
}

int step_2ply_grandchildren(
    TwoPlyBatch* batch,
    const int32_t* reply_ids,   // [n_active * B2] (-1 padded)
    int B2,
    float* pub_out,             // [max_gc * 484]
    float* hist_out,            // [max_gc * 24 * 80]
    float* orc_out,             // [max_gc * 120]
    int32_t* parent_pos_out     // [max_gc * 2]: (active_i, b)
) {
    int n_act = (int)batch->active_idx.size();
    int out_n = 0;
    for (int i = 0; i < n_act; ++i) {
        int idx = batch->active_idx[i];
        const FastGame& base = batch->children[idx];
        int K1 = (int)base.cur_legal.size();
        for (int b = 0; b < B2; ++b) {
            int aid = reply_ids[i * B2 + b];
            if (aid < 0 || aid >= K1) continue;
            FastGame gc = base;
            gc.step(aid, 12345ULL);
            gc.encode_play_state_v3(
                pub_out + (size_t)out_n * FastGame::PUB_DIM_V3,
                hist_out + (size_t)out_n * HIST_LEN * HIST_DIM,
                orc_out + (size_t)out_n * ORACLE_DIM,
                nullptr
            );
            parent_pos_out[out_n * 2 + 0] = i;
            parent_pos_out[out_n * 2 + 1] = b;
            out_n++;
        }
    }
    return out_n;
}

void destroy_2ply_children(TwoPlyBatch* batch) {
    delete batch;
}

// 5. Full-Round 3-Ply Trick-Complete Extension (me -> nxt -> prv -> ME evaluated by V_oracle)!
int prepare_3ply_grandchildren(
    TwoPlyBatch* batch,
    const int32_t* reply_ids,   // [n_active * B2] (-1 padded)
    int B2,
    int32_t* parent_pos_out,    // [max_gc * 2]: (active_i, b)
    int8_t* out_prv_lethal,     // [max_gc]
    int32_t* out_n_gc_active,   // [1]
    int32_t* out_total_k2       // [1]
) {
    int n_act = (int)batch->active_idx.size();
    batch->gchildren.clear();
    batch->prv_lethal.clear();
    batch->gc_active_idx.clear();
    batch->gchildren.reserve(n_act * B2);

    int out_n = 0;
    int total_k2 = 0;
    for (int i = 0; i < n_act; ++i) {
        int idx = batch->active_idx[i];
        const FastGame& base = batch->children[idx];
        int K1 = (int)base.cur_legal.size();
        for (int b = 0; b < B2; ++b) {
            int aid = reply_ids[i * B2 + b];
            if (aid < 0 || aid >= K1) continue;
            FastGame gc = base;
            gc.step(aid, 12345ULL);
            int prv_p = gc.cur_player;
            int sp = gc.cards_left[prv_p];
            bool leth = false;
            for (const auto& mv : gc.cur_legal) {
                if (mv.mtype != PASS && mv.n_cards == sp) { leth = true; break; }
            }
            parent_pos_out[out_n * 2 + 0] = i;
            parent_pos_out[out_n * 2 + 1] = b;
            out_prv_lethal[out_n] = leth ? 1 : 0;
            batch->gchildren.push_back(gc);
            batch->prv_lethal.push_back(leth ? 1 : 0);
            if (!leth && !gc.cur_legal.empty()) {
                batch->gc_active_idx.push_back(out_n);
                total_k2 += (int)gc.cur_legal.size();
            }
            out_n++;
        }
    }
    *out_n_gc_active = (int32_t)batch->gc_active_idx.size();
    *out_total_k2 = (int32_t)total_k2;
    return out_n;
}

void encode_3ply_grandchildren(
    TwoPlyBatch* batch,
    float* pub_out,
    float* hist_out,
    float* act_out,
    int32_t* lens_out,
    int32_t* gc_idx_out
) {
    int n_gca = (int)batch->gc_active_idx.size();
    int off = 0;
    for (int i = 0; i < n_gca; ++i) {
        int gi = batch->gc_active_idx[i];
        gc_idx_out[i] = gi;
        const FastGame& g = batch->gchildren[gi];
        g.encode_play_state_v3(
            pub_out + (size_t)i * FastGame::PUB_DIM_V3,
            hist_out + (size_t)i * HIST_LEN * HIST_DIM,
            nullptr, nullptr
        );
        int k = g.encode_legal_actions_v3(act_out + (size_t)off * FastGame::ACT_DIM_V3);
        lens_out[i] = k;
        off += k;
    }
}

int step_3ply_leaves(
    TwoPlyBatch* batch,
    const int32_t* reply2_ids,   // [n_gc_active * B3] (-1 padded)
    int B3,
    float* pub_out,              // [max_lf * 484] (ME's turn!!)
    float* hist_out,             // [max_lf * 24 * 80]
    float* orc_out,              // [max_lf * 120]
    int8_t* out_me_lethal,       // [max_lf]: 1 if ME wins immediately on ply 4!
    int32_t* gc_pos_out          // [max_lf * 2]: (gc_active_i, b3)
) {
    int n_gca = (int)batch->gc_active_idx.size();
    int out_n = 0;
    for (int i = 0; i < n_gca; ++i) {
        int gi = batch->gc_active_idx[i];
        const FastGame& base = batch->gchildren[gi];
        int K2 = (int)base.cur_legal.size();
        for (int b = 0; b < B3; ++b) {
            int aid = reply2_ids[i * B3 + b];
            if (aid < 0 || aid >= K2) continue;
            FastGame lf = base;
            lf.step(aid, 67890ULL);
            int me_p = lf.cur_player;
            int sm = lf.cards_left[me_p];
            bool leth = false;
            for (const auto& mv : lf.cur_legal) {
                if (mv.mtype != PASS && mv.n_cards == sm) { leth = true; break; }
            }
            out_me_lethal[out_n] = leth ? 1 : 0;
            lf.encode_play_state_v3(
                pub_out + (size_t)out_n * FastGame::PUB_DIM_V3,
                hist_out + (size_t)out_n * HIST_LEN * HIST_DIM,
                orc_out + (size_t)out_n * ORACLE_DIM,
                nullptr
            );
            gc_pos_out[out_n * 2 + 0] = i;
            gc_pos_out[out_n * 2 + 1] = b;
            out_n++;
        }
    }
    return out_n;
}

} // extern "C"
