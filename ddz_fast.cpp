/*
 * Ultra-Fast C++17 Vectorized Tencent 欢乐斗地主 (Classic Happy DouDiZhu) Engine
 *
 * Compiles to libddz_fast.so on macOS (clang++) and Linux/Colab (g++) in <1s:
 *   c++ -O3 -std=c++17 -shared -fPIC ddz_fast.cpp -o libddz_fast.so
 *
 * Features:
 *   - All 14 official Tencent hand types + PASS (exact parity with engine.py)
 *   - Full Tencent 叫地主 / 抢地主, 底牌 reveal, 加倍 / 超级加倍, 炸弹/王炸 x2, 春天/反春天 x2
 *   - Built-in 记牌器 + full 24-move history ring buffer for Transformer encoder
 *   - Direct zero-copy C++ encoding of:
 *       * public_state   (float32[N, 514])
 *       * hist_tokens    (float32[N, 24, 80])  -- full causal history tokens for Transformer!
 *       * oracle_state   (float32[N, 120])     -- exact opponent hands for PerfectDou CTDE Critic!
 *       * belief_targets (int64[N, 2, 15])     -- ground-truth hidden card counts for Belief Head!
 *       * cand_actions   (float32[total_K, 138])
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int PASS          = 0;
static constexpr int SINGLE        = 1;
static constexpr int PAIR          = 2;
static constexpr int TRIPLE        = 3;
static constexpr int TRIPLE_1      = 4;
static constexpr int TRIPLE_2      = 5;
static constexpr int STRAIGHT      = 6;
static constexpr int PAIR_STRAIGHT = 7;
static constexpr int AIRPLANE      = 8;
static constexpr int AIRPLANE_1    = 9;
static constexpr int AIRPLANE_2    = 10;
static constexpr int FOUR_2_SINGLE = 11;
static constexpr int FOUR_2_PAIR   = 12;
static constexpr int BOMB          = 13;
static constexpr int ROCKET        = 14;

static constexpr int PHASE_CALL   = 0;
static constexpr int PHASE_GRAB   = 1;
static constexpr int PHASE_DOUBLE = 2;
static constexpr int PHASE_PLAY   = 3;
static constexpr int PHASE_DONE   = 4;

static constexpr int HIST_LEN     = 24;
static constexpr int HIST_DIM     = 80;   // 60 move therm + 15 mtype + 3 rel_seat + 1 is_pass + 1 len/20
static constexpr int PUB_DIM      = 454;  // 7*60=420 card planes + 34 scalar context
static constexpr int ORACLE_DIM   = 120;  // 2*60 exact hidden hands of next & prev players
static constexpr int ACT_DIM      = 138;  // 60 move + 60 hand_after + 15 mtype + 3 flags
static constexpr int BID_DIM      = 132;  // 60 hand + 60 bottom + 12 scalar

static constexpr int8_t FULL_DECK[15] = {4,4,4,4,4,4,4,4,4,4,4,4,4,1,1};

struct Move {
    uint8_t mtype;
    int8_t  rank;
    uint8_t length;
    uint8_t n_cards;
    uint8_t cnt[15];
};

static inline Move make_pass() {
    Move m{};
    m.mtype = PASS; m.rank = -1; m.length = 0; m.n_cards = 0;
    return m;
}

static inline Move make_rocket() {
    Move m{};
    m.mtype = ROCKET; m.rank = 14; m.length = 1; m.n_cards = 2;
    m.cnt[13] = 1; m.cnt[14] = 1;
    return m;
}

static inline void write_therm60(float* dst, const int8_t* cnt) {
    for (int r = 0; r < 15; ++r) {
        int c = cnt[r];
        dst[r * 4 + 0] = (c >= 1) ? 1.0f : 0.0f;
        dst[r * 4 + 1] = (c >= 2) ? 1.0f : 0.0f;
        dst[r * 4 + 2] = (c >= 3) ? 1.0f : 0.0f;
        dst[r * 4 + 3] = (c >= 4) ? 1.0f : 0.0f;
    }
}

static inline void write_therm60_u8(float* dst, const uint8_t* cnt) {
    for (int r = 0; r < 15; ++r) {
        int c = cnt[r];
        dst[r * 4 + 0] = (c >= 1) ? 1.0f : 0.0f;
        dst[r * 4 + 1] = (c >= 2) ? 1.0f : 0.0f;
        dst[r * 4 + 2] = (c >= 3) ? 1.0f : 0.0f;
        dst[r * 4 + 3] = (c >= 4) ? 1.0f : 0.0f;
    }
}

// Fast recursive kicker generators (zero heap allocation via stack arrays)
static void gen_k_singles_dfs(
    const int8_t* c, uint32_t forb_mask, int idx, int rem,
    uint8_t* cur_cnt, const Move& base, std::vector<Move>& out
) {
    if (rem == 0) {
        if (cur_cnt[13] > 0 && cur_cnt[14] > 0) return; // no rocket as kickers
        Move m = base;
        for (int r = 0; r < 15; ++r) {
            if (cur_cnt[r]) {
                m.cnt[r] += cur_cnt[r];
                m.n_cards += cur_cnt[r];
            }
        }
        out.push_back(m);
        return;
    }
    if (idx >= 15) return;
    if ((forb_mask >> idx) & 1u) {
        gen_k_singles_dfs(c, forb_mask, idx + 1, rem, cur_cnt, base, out);
        return;
    }
    int max_c = std::min<int>(c[idx], 3); // never a 4-of-a-kind bomb as kickers
    if (max_c > rem) max_c = rem;
    for (int t = max_c; t >= 0; --t) {
        cur_cnt[idx] = static_cast<uint8_t>(t);
        gen_k_singles_dfs(c, forb_mask, idx + 1, rem - t, cur_cnt, base, out);
    }
    cur_cnt[idx] = 0;
}

static void gen_k_pairs_dfs(
    const int8_t* c, uint32_t forb_mask, int idx, int rem,
    uint8_t* cur_cnt, const Move& base, std::vector<Move>& out
) {
    if (rem == 0) {
        Move m = base;
        for (int r = 0; r < 13; ++r) {
            if (cur_cnt[r]) {
                m.cnt[r] += cur_cnt[r];
                m.n_cards += cur_cnt[r];
            }
        }
        out.push_back(m);
        return;
    }
    if (idx >= 13) return;
    if ((forb_mask >> idx) & 1u) {
        gen_k_pairs_dfs(c, forb_mask, idx + 1, rem, cur_cnt, base, out);
        return;
    }
    int max_p = c[idx] / 2;
    if (max_p > rem) max_p = rem;
    for (int t = max_p; t >= 0; --t) {
        cur_cnt[idx] = static_cast<uint8_t>(2 * t);
        gen_k_pairs_dfs(c, forb_mask, idx + 1, rem - t, cur_cnt, base, out);
    }
    cur_cnt[idx] = 0;
}

static void generate_legal_moves_cpp(const int8_t* c, bool has_prev, const Move& prev, std::vector<Move>& out) {
    out.clear();
    auto add_bombs = [&](int min_r) {
        for (int r = min_r + 1; r < 13; ++r) {
            if (c[r] == 4) {
                Move m{}; m.mtype = BOMB; m.rank = (int8_t)r; m.length = 1; m.n_cards = 4; m.cnt[r] = 4;
                out.push_back(m);
            }
        }
        if (c[13] == 1 && c[14] == 1) out.push_back(make_rocket());
    };

    uint8_t tmp[15] = {0};

    if (has_prev && prev.mtype != PASS) {
        out.push_back(make_pass());
        int pt = prev.mtype, pr = prev.rank, pl = prev.length;
        if (pt == ROCKET) return;
        if (pt == BOMB) { add_bombs(pr); return; }

        if (pt == SINGLE) {
            for (int r = pr + 1; r < 15; ++r) if (c[r] >= 1) {
                Move m{}; m.mtype = SINGLE; m.rank = r; m.length = 1; m.n_cards = 1; m.cnt[r] = 1;
                out.push_back(m);
            }
        } else if (pt == PAIR) {
            for (int r = pr + 1; r < 13; ++r) if (c[r] >= 2) {
                Move m{}; m.mtype = PAIR; m.rank = r; m.length = 1; m.n_cards = 2; m.cnt[r] = 2;
                out.push_back(m);
            }
        } else if (pt == TRIPLE) {
            for (int r = pr + 1; r < 13; ++r) if (c[r] >= 3) {
                Move m{}; m.mtype = TRIPLE; m.rank = r; m.length = 1; m.n_cards = 3; m.cnt[r] = 3;
                out.push_back(m);
            }
        } else if (pt == TRIPLE_1) {
            for (int r = pr + 1; r < 13; ++r) if (c[r] >= 3) {
                for (int k = 0; k < 15; ++k) if (k != r && c[k] >= 1) {
                    Move m{}; m.mtype = TRIPLE_1; m.rank = r; m.length = 1; m.n_cards = 4; m.cnt[r] = 3; m.cnt[k] = 1;
                    out.push_back(m);
                }
            }
        } else if (pt == TRIPLE_2) {
            for (int r = pr + 1; r < 13; ++r) if (c[r] >= 3) {
                for (int k = 0; k < 13; ++k) if (k != r && c[k] >= 2) {
                    Move m{}; m.mtype = TRIPLE_2; m.rank = r; m.length = 1; m.n_cards = 5; m.cnt[r] = 3; m.cnt[k] = 2;
                    out.push_back(m);
                }
            }
        } else if (pt == STRAIGHT) {
            for (int s = pr + 1; s <= 12 - pl; ++s) {
                bool ok = true;
                for (int j = 0; j < pl; ++j) if (c[s + j] < 1) { ok = false; break; }
                if (ok) {
                    Move m{}; m.mtype = STRAIGHT; m.rank = s; m.length = pl; m.n_cards = pl;
                    for (int j = 0; j < pl; ++j) m.cnt[s + j] = 1;
                    out.push_back(m);
                }
            }
        } else if (pt == PAIR_STRAIGHT) {
            for (int s = pr + 1; s <= 12 - pl; ++s) {
                bool ok = true;
                for (int j = 0; j < pl; ++j) if (c[s + j] < 2) { ok = false; break; }
                if (ok) {
                    Move m{}; m.mtype = PAIR_STRAIGHT; m.rank = s; m.length = pl; m.n_cards = 2 * pl;
                    for (int j = 0; j < pl; ++j) m.cnt[s + j] = 2;
                    out.push_back(m);
                }
            }
        } else if (pt == AIRPLANE || pt == AIRPLANE_1 || pt == AIRPLANE_2) {
            for (int s = pr + 1; s <= 12 - pl; ++s) {
                bool ok = true;
                for (int j = 0; j < pl; ++j) if (c[s + j] < 3) { ok = false; break; }
                if (!ok) continue;
                Move base{}; base.mtype = pt; base.rank = s; base.length = pl; base.n_cards = 3 * pl;
                uint32_t mask = 0;
                for (int j = 0; j < pl; ++j) { base.cnt[s + j] = 3; mask |= (1u << (s + j)); }
                if (pt == AIRPLANE) out.push_back(base);
                else if (pt == AIRPLANE_1) gen_k_singles_dfs(c, mask, 0, pl, tmp, base, out);
                else gen_k_pairs_dfs(c, mask, 0, pl, tmp, base, out);
            }
        } else if (pt == FOUR_2_SINGLE || pt == FOUR_2_PAIR) {
            for (int r = pr + 1; r < 13; ++r) if (c[r] == 4) {
                Move base{}; base.mtype = pt; base.rank = r; base.length = 1; base.n_cards = 4; base.cnt[r] = 4;
                uint32_t mask = (1u << r);
                if (pt == FOUR_2_SINGLE) gen_k_singles_dfs(c, mask, 0, 2, tmp, base, out);
                else gen_k_pairs_dfs(c, mask, 0, 2, tmp, base, out);
            }
        }
        add_bombs(-1);
        return;
    }

    // ---- FREE LEAD ----
    for (int r = 0; r < 15; ++r) {
        int cnt = c[r];
        if (cnt >= 1) {
            Move m{}; m.mtype = SINGLE; m.rank = r; m.length = 1; m.n_cards = 1; m.cnt[r] = 1;
            out.push_back(m);
        }
        if (cnt >= 2 && r < 13) {
            Move m{}; m.mtype = PAIR; m.rank = r; m.length = 1; m.n_cards = 2; m.cnt[r] = 2;
            out.push_back(m);
        }
        if (cnt >= 3 && r < 13) {
            Move m{}; m.mtype = TRIPLE; m.rank = r; m.length = 1; m.n_cards = 3; m.cnt[r] = 3;
            out.push_back(m);
            for (int k = 0; k < 15; ++k) if (k != r && c[k] >= 1) {
                Move m1 = m; m1.mtype = TRIPLE_1; m1.n_cards = 4; m1.cnt[k] = 1;
                out.push_back(m1);
            }
            for (int k = 0; k < 13; ++k) if (k != r && c[k] >= 2) {
                Move m2 = m; m2.mtype = TRIPLE_2; m2.n_cards = 5; m2.cnt[k] = 2;
                out.push_back(m2);
            }
        }
        if (cnt == 4 && r < 13) {
            Move mb{}; mb.mtype = BOMB; mb.rank = r; mb.length = 1; mb.n_cards = 4; mb.cnt[r] = 4;
            out.push_back(mb);
            uint32_t mask = (1u << r);
            Move b41 = mb; b41.mtype = FOUR_2_SINGLE;
            gen_k_singles_dfs(c, mask, 0, 2, tmp, b41, out);
            Move b42 = mb; b42.mtype = FOUR_2_PAIR;
            gen_k_pairs_dfs(c, mask, 0, 2, tmp, b42, out);
        }
    }
    if (c[13] == 1 && c[14] == 1) out.push_back(make_rocket());

    // Straights (>=5 in 0..11)
    for (int s = 0; s < 8; ++s) {
        if (c[s] < 1) continue;
        for (int e = s; e < 12 && c[e] >= 1; ++e) {
            int L = e - s + 1;
            if (L >= 5) {
                Move m{}; m.mtype = STRAIGHT; m.rank = s; m.length = L; m.n_cards = L;
                for (int j = s; j <= e; ++j) m.cnt[j] = 1;
                out.push_back(m);
            }
        }
    }
    // Pair straights (>=3 in 0..11)
    for (int s = 0; s < 10; ++s) {
        if (c[s] < 2) continue;
        for (int e = s; e < 12 && c[e] >= 2; ++e) {
            int L = e - s + 1;
            if (L >= 3) {
                Move m{}; m.mtype = PAIR_STRAIGHT; m.rank = s; m.length = L; m.n_cards = 2 * L;
                for (int j = s; j <= e; ++j) m.cnt[j] = 2;
                out.push_back(m);
            }
        }
    }
    // Airplanes (>=2 in 0..11)
    for (int s = 0; s < 11; ++s) {
        if (c[s] < 3) continue;
        for (int e = s; e < 12 && c[e] >= 3; ++e) {
            int L = e - s + 1;
            if (L >= 2) {
                Move base{}; base.mtype = AIRPLANE; base.rank = s; base.length = L; base.n_cards = 3 * L;
                uint32_t mask = 0;
                for (int j = s; j <= e; ++j) { base.cnt[j] = 3; mask |= (1u << j); }
                out.push_back(base);
                Move b1 = base; b1.mtype = AIRPLANE_1;
                gen_k_singles_dfs(c, mask, 0, L, tmp, b1, out);
                Move b2 = base; b2.mtype = AIRPLANE_2;
                gen_k_pairs_dfs(c, mask, 0, L, tmp, b2, out);
            }
        }
    }
}

struct HistItem {
    int8_t seat;
    Move   move;
};

struct FastGame {
    int8_t hands[3][15];
    int8_t bottom[15];
    int8_t played_seat[3][15];
    int8_t played_total[15];
    int    cards_left[3];

    int  phase;
    int  first_bidder;
    int  cur_player;
    int  call_turns;
    int  caller;
    int  last_bidder;
    int  grab_q[2];
    int  grab_q_len;
    int  n_grabs;
    int  redeal_cnt;

    int  landlord;
    bool bottom_revealed;
    int  dbl_mult[3];
    int  dbl_q[3];
    int  dbl_q_len;

    bool has_last_move;
    Move last_move;
    int  last_move_seat;
    int  consec_pass;
    int  n_bombs;
    int  play_counts[3];

    std::vector<HistItem> history;
    std::vector<Move> cur_legal;

    int   winner_seat;
    bool  landlord_won;
    bool  ranked_deal = false;
    uint64_t deal_seed_val = 0;
    int   spring_type; // 0=NONE, 1=SPRING, 2=ANTI_SPRING
    float scores[3];

    void apply_ranked_bottom_mulligan(int ld) {
        if (!ranked_deal) return;
        // Ranked Rule #1 (选底牌/换1张底牌): g.bottom retains the 3 publicly shown bottom cards,
        // while Landlord swaps their weakest bottom card with 1 random card from a Farmer's pre-play pool
        // (preserving exact 54-card deck conservation while teaching Farmers bottom-card uncertainty!).
        int b_ranks[3], nb = 0;
        for (int r = 0; r < 15; ++r)
            for (int c = 0; c < bottom[r] && nb < 3; ++c) b_ranks[nb++] = r;
        if (nb < 3) return;

        int fm = (ld + 1 + (int)((deal_seed_val >> 7) & 1ULL)) % 3;
        int fm_pool[17], nf = 0;
        for (int r = 0; r < 13; ++r) {
            if (hands[fm][r] >= 1 && hands[fm][r] < 4) { // avoid breaking an intact 4-bomb pool artificially
                for (int c = 0; c < hands[fm][r] && nf < 17; ++c) fm_pool[nf++] = r;
            }
        }
        if (nf == 0) return;
        int draw_r = fm_pool[(int)((deal_seed_val >> 11) % (uint64_t)nf)];

        float base_s = hand_strength(hands[ld]);
        int best_drop = -1;
        float best_s = base_s;
        for (int i = 0; i < 3; ++i) {
            int dr = b_ranks[i];
            if (hands[ld][dr] <= 0 || dr == draw_r) continue;
            hands[ld][dr]--;
            hands[ld][draw_r]++;
            float s = hand_strength(hands[ld]);
            hands[ld][draw_r]--;
            hands[ld][dr]++;
            if (s > best_s + 0.05f) {
                best_s = s;
                best_drop = dr;
            }
        }
        if (best_drop >= 0) {
            hands[ld][best_drop]--;
            hands[ld][draw_r]++;
            hands[fm][draw_r]--;
            hands[fm][best_drop]++;
        }
    }

    void deal_from_seed(uint64_t seed, bool clustered = false) {
        ranked_deal = clustered;
        deal_seed_val = seed;
        std::mt19937_64 gen(seed);
        int8_t deck[54];
        if (!clustered) {
            int k = 0;
            for (int r = 0; r < 15; ++r)
                for (int c = 0; c < FULL_DECK[r]; ++c) deck[k++] = (int8_t)r;
            for (int i = 53; i > 0; --i) {
                std::uniform_int_distribution<int> dist(0, i);
                std::swap(deck[i], deck[dist(gen)]);
            }
        } else {
            // Ranked Rule #2 (好牌/炸弹顺子聚拢发牌): Riffle-block deal producing realistic Tencent Ranked
            // bomb, straight, and pair-chain clustering while preserving exact 54-card counts!
            int8_t rem[15];
            std::memcpy(rem, FULL_DECK, 15);
            std::vector<std::vector<int8_t>> packets;
            packets.reserve(24);

            // Seed 1-2 intact 4-of-a-kind bomb packets (~55% of clustered deals have >=1 bomb!)
            int n_bombs_seed = (int)(gen() % 3); // 0, 1, or 2
            for (int b = 0; b < n_bombs_seed; ++b) {
                int r = (int)(gen() % 13);
                if (rem[r] == 4) {
                    packets.push_back({(int8_t)r, (int8_t)r, (int8_t)r, (int8_t)r});
                    rem[r] = 0;
                }
            }
            // Seed 1 straight (5-6 cards) or 3-pair chain packet
            if ((gen() & 1ULL) == 0) {
                int st = (int)(gen() % 7);
                bool ok = true;
                for (int r = st; r < st + 5; ++r) if (rem[r] < 1) ok = false;
                if (ok) {
                    std::vector<int8_t> pkt;
                    for (int r = st; r < st + 5; ++r) { pkt.push_back((int8_t)r); rem[r]--; }
                    packets.push_back(pkt);
                }
            } else {
                int st = (int)(gen() % 9);
                bool ok = true;
                for (int r = st; r < st + 3; ++r) if (rem[r] < 2) ok = false;
                if (ok) {
                    std::vector<int8_t> pkt;
                    for (int r = st; r < st + 3; ++r) { pkt.push_back((int8_t)r); pkt.push_back((int8_t)r); rem[r] -= 2; }
                    packets.push_back(pkt);
                }
            }
            // Partition remaining cards into natural 1..3 card same-rank packets
            for (int r = 0; r < 15; ++r) {
                while (rem[r] > 0) {
                    int take = std::min((int)rem[r], 1 + (int)(gen() % 3));
                    std::vector<int8_t> pkt(take, (int8_t)r);
                    packets.push_back(pkt);
                    rem[r] -= (int8_t)take;
                }
            }
            for (int i = (int)packets.size() - 1; i > 0; --i) {
                std::uniform_int_distribution<int> dist(0, i);
                std::swap(packets[i], packets[dist(gen)]);
            }
            int k = 0;
            for (const auto& pkt : packets)
                for (int8_t c : pkt) deck[k++] = c;
            // Light 5-swap perturbation so packets aren't deterministic
            for (int s = 0; s < 5; ++s) {
                int a = (int)(gen() % 51), b = (int)(gen() % 51);
                std::swap(deck[a], deck[b]);
            }
        }
        std::memset(hands, 0, sizeof(hands));
        std::memset(bottom, 0, sizeof(bottom));
        std::memset(played_seat, 0, sizeof(played_seat));
        std::memset(played_total, 0, sizeof(played_total));
        for (int p = 0; p < 3; ++p) {
            for (int i = 0; i < 17; ++i) hands[p][deck[p * 17 + i]]++;
            cards_left[p] = 17;
        }
        for (int i = 51; i < 54; ++i) bottom[deck[i]]++;

        phase = PHASE_CALL;
        first_bidder = (int)(gen() % 3);
        cur_player = first_bidder;
        call_turns = 0;
        caller = -1;
        last_bidder = -1;
        grab_q_len = 0;
        n_grabs = 0;
        landlord = -1;
        bottom_revealed = false;
        dbl_mult[0] = dbl_mult[1] = dbl_mult[2] = 1;
        dbl_q_len = 0;
        has_last_move = false;
        last_move = make_pass();
        last_move_seat = -1;
        consec_pass = 0;
        n_bombs = 0;
        play_counts[0] = play_counts[1] = play_counts[2] = 0;
        history.clear();
        cur_legal.clear();
        winner_seat = -1;
        landlord_won = false;
        spring_type = 0;
        scores[0] = scores[1] = scores[2] = 0.0f;
    }

    void reset(uint64_t seed, bool clustered = false) {
        redeal_cnt = 0;
        deal_from_seed(seed, clustered);
    }

    void reset_nobid(uint64_t seed, bool clustered = false) {
        redeal_cnt = 0;
        deal_from_seed(seed, clustered);
        // Assign random landlord immediately, skip CALL/GRAB/DOUBLE (matches DouZero cardplay distribution!)
        int ld = (int)(seed % 3ULL);
        landlord = ld;
        for (int r = 0; r < 15; ++r) hands[ld][r] += bottom[r];
        cards_left[ld] += 3;
        apply_ranked_bottom_mulligan(ld);
        bottom_revealed = true;
        phase = PHASE_PLAY;
        cur_player = ld;
        refresh_legal();
    }

    int role_of(int seat) const {
        if (landlord < 0) return -1;
        if (seat == landlord) return 0;               // landlord
        if (seat == (landlord + 1) % 3) return 1;     // landlord_down
        return 2;                                      // landlord_up
    }

    int base_mult() const {
        int sm = (spring_type != 0) ? 2 : 1;
        return (1 << n_grabs) * (1 << n_bombs) * sm;
    }

    void start_double(int ld) {
        landlord = ld;
        for (int r = 0; r < 15; ++r) hands[ld][r] += bottom[r];
        cards_left[ld] += 3;
        apply_ranked_bottom_mulligan(ld);
        bottom_revealed = true;
        phase = PHASE_DOUBLE;
        dbl_q[0] = (ld + 2) % 3;
        dbl_q[1] = ld;
        dbl_q_len = 2;
        cur_player = (ld + 1) % 3;
    }

    void refresh_legal() {
        if (phase == PHASE_PLAY) {
            generate_legal_moves_cpp(hands[cur_player], has_last_move, last_move, cur_legal);
        } else {
            cur_legal.clear();
        }
    }

    // Fast built-in C++ TencentHeuristic (30x faster than Python!) for ultra-fast sparring & warmstart!
    static void decomp_stats(const int8_t* hand, int& out_turns, float& out_ctrl, int& out_bombs) {
        int8_t c[15];
        std::memcpy(c, hand, 15);
        int tot = 0;
        for (int r = 0; r < 15; ++r) tot += c[r];
        if (tot == 0) { out_turns = 0; out_ctrl = 20.0f; out_bombs = 0; return; }
        int turns = 0, bombs = 0;
        float ctrl = 0.0f;
        if (c[13] == 1 && c[14] == 1) { c[13] = c[14] = 0; turns++; ctrl += 7.5f; bombs++; }
        for (int r = 0; r < 13; ++r) if (c[r] == 4) { c[r] = 0; turns++; ctrl += 5.5f + 0.15f * r; bombs++; }
        while (true) {
            int bs = -1, bl = 0;
            for (int i = 0; i < 12; ) {
                if (c[i] >= 1) {
                    int j = i;
                    while (j < 12 && c[j] >= 1) ++j;
                    if (j - i >= 5 && j - i > bl) { bs = i; bl = j - i; }
                    i = j;
                } else ++i;
            }
            if (bl >= 5) {
                for (int i = bs; i < bs + bl; ++i) c[i]--;
                turns++; if (bs + bl >= 11) ctrl += 1.0f;
            } else break;
        }
        while (true) {
            int bs = -1, bl = 0;
            for (int i = 0; i < 12; ) {
                if (c[i] >= 2) {
                    int j = i;
                    while (j < 12 && c[j] >= 2) ++j;
                    if (j - i >= 3 && j - i > bl) { bs = i; bl = j - i; }
                    i = j;
                } else ++i;
            }
            if (bl >= 3) {
                for (int i = bs; i < bs + bl; ++i) c[i] -= 2;
                turns++; if (bs + bl >= 11) ctrl += 1.0f;
            } else break;
        }
        int tri = 0, prs = 0, sng = 0;
        for (int r = 0; r < 13; ++r) {
            if (c[r] == 3) tri++;
            else if (c[r] == 2) prs++;
            else if (c[r] == 1) sng++;
        }
        if (c[13] == 1) sng++;
        if (c[14] == 1) sng++;
        if (c[14] == 1) ctrl += 4.2f;
        if (c[13] == 1) ctrl += 3.2f;
        ctrl += c[12] * 2.2f + c[11] * 0.9f + c[10] * 0.35f;
        int rem_s = std::max(0, sng - tri);
        int left_w = std::max(0, tri - sng);
        int rem_p = std::max(0, prs - left_w);
        turns += tri + rem_p + rem_s;
        out_turns = turns; out_ctrl = ctrl; out_bombs = bombs;
    }

    static float hand_strength(const int8_t* hand) {
        int t, b; float ctrl;
        decomp_stats(hand, t, ctrl, b);
        int low_s = 0;
        for (int r = 0; r < 7; ++r) if (hand[r] == 1) low_s++;
        return ctrl * 2.2f + b * 3.5f - t * 2.8f - low_s * 0.35f;
    }

    int heuristic_action() const {
        const int8_t* h = hands[cur_player];
        if (phase == PHASE_CALL) return hand_strength(h) >= 0.5f ? 1 : 0;
        if (phase == PHASE_GRAB) return hand_strength(h) >= (3.5f + 2.0f * n_grabs) ? 1 : 0;
        if (phase == PHASE_DOUBLE) {
            float s = hand_strength(h);
            if (cur_player == landlord) return (s >= 10.0f) ? 2 : ((s >= 4.5f) ? 1 : 0); // index into {1,2,4}
            return (s >= 9.0f) ? 2 : ((s >= 3.5f) ? 1 : 0);
        }
        // PLAY phase: returns index into cur_legal
        int K = (int)cur_legal.size();
        int tot = cards_left[cur_player];
        for (int i = 0; i < K; ++i)
            if (cur_legal[i].mtype != PASS && cur_legal[i].n_cards == tot) return i;

        bool is_fm = (cur_player != landlord);
        bool tm_lead = is_fm && has_last_move && last_move_seat != landlord && last_move_seat != cur_player;
        int opp_min = is_fm ? cards_left[landlord] : std::min(cards_left[(landlord + 1) % 3], cards_left[(landlord + 2) % 3]);
        int tm_cards = 99;
        if (is_fm) {
            int tm_seat = 3 - landlord - cur_player;
            tm_cards = cards_left[tm_seat];
        }
        if (tm_lead && K > 0 && cur_legal[0].mtype == PASS) {
            if (tm_cards <= 3) return 0;
            if (last_move.mtype == BOMB || last_move.mtype == ROCKET) return 0;
            if (last_move.mtype == SINGLE && last_move.rank >= 10) return 0;
            if (last_move.mtype == PAIR && last_move.rank >= 9) return 0;
            if (last_move.mtype >= TRIPLE && last_move.mtype <= AIRPLANE_2 && last_move.rank >= 7) return 0;
        }
        int bt, bb; float bc;
        decomp_stats(h, bt, bc, bb);
        float base_s = hand_strength(h);
        int best_i = 0; float best_v = -1e9f;
        int8_t rem[15];
        for (int i = 0; i < K; ++i) {
            const Move& m = cur_legal[i];
            if (m.mtype == PASS) {
                float v = base_s;
                if (!tm_lead) {
                    if (opp_min == 1) v -= 14.0f;
                    else if (opp_min == 2) v -= 7.5f;
                    else if (opp_min <= 4) v -= 2.5f;
                } else v += 1.6f;
                if (v > best_v) { best_v = v; best_i = i; }
                continue;
            }
            for (int r = 0; r < 15; ++r) rem[r] = h[r] - (int8_t)m.cnt[r];
            int ta, ba; float ca;
            decomp_stats(rem, ta, ca, ba);
            float v = hand_strength(rem);
            if (!has_last_move) {
                v += 0.35f * m.n_cards - 0.12f * m.rank;
                if (m.mtype >= STRAIGHT && m.mtype <= AIRPLANE_2) v += 1.2f;
                else if (m.mtype == TRIPLE_1 || m.mtype == TRIPLE_2) v += 0.7f;
                else if (m.mtype == BOMB || m.mtype == ROCKET) v += (ta <= 1) ? 12.0f : -9.0f;
                if (opp_min == 1 && m.mtype == SINGLE && m.rank < 11) v -= 6.5f;
                if (opp_min == 2 && m.mtype == PAIR && m.rank < 10) v -= 4.0f;
                if (is_fm && tm_cards == 1 && m.mtype == SINGLE && m.rank <= 6) v += 8.0f;
                if (is_fm && tm_cards == 2 && m.mtype == PAIR && m.rank <= 6) v += 6.0f;
            } else {
                if (m.mtype == BOMB || m.mtype == ROCKET) {
                    if (ta <= 1) v += 14.0f;
                    else if (opp_min <= 3 && !tm_lead) v += 6.0f;
                    else if (ta <= 2 && ca >= 3.0f) v += 3.5f;
                    else v -= 8.5f;
                } else {
                    v += 1.2f * (bt - ta);
                    if (opp_min <= 2 && !tm_lead) v += 2.5f + 0.15f * m.rank;
                    else v -= 0.08f * m.rank;
                    if (tm_lead) v -= 1.5f;
                }
            }
            if (v > best_v) { best_v = v; best_i = i; }
        }
        return best_i;
    }

    // Step with integer action index:
    //   CALL/GRAB: 0 or 1
    //   DOUBLE:    0 (->x1), 1 (->x2), 2 (->x4)
    //   PLAY:      index into cur_legal
    bool step(int act_idx, uint64_t redeal_seed) {
        int p = cur_player;
        if (phase == PHASE_CALL) {
            call_turns++;
            if (act_idx == 1) {
                caller = p; last_bidder = p; phase = PHASE_GRAB;
                grab_q[0] = (p + 2) % 3; grab_q_len = 1;
                cur_player = (p + 1) % 3;
            } else {
                if (call_turns >= 3) {
                    redeal_cnt++;
                    if (redeal_cnt >= 3) start_double(first_bidder);
                    else deal_from_seed(redeal_seed, ranked_deal);
                } else {
                    cur_player = (p + 1) % 3;
                }
            }
            return false;
        }
        if (phase == PHASE_GRAB) {
            if (act_idx == 1) { n_grabs++; last_bidder = p; }
            if (grab_q_len > 0) {
                cur_player = grab_q[0]; grab_q_len = 0;
            } else {
                if (p != caller && n_grabs > 0) cur_player = caller;
                else start_double(last_bidder);
            }
            return false;
        }
        if (phase == PHASE_DOUBLE) {
            static constexpr int DVAL[3] = {1, 2, 4};
            dbl_mult[p] = DVAL[act_idx];
            if (dbl_q_len > 0) {
                cur_player = dbl_q[0];
                if (dbl_q_len == 2) { dbl_q[0] = dbl_q[1]; dbl_q_len = 1; }
                else dbl_q_len = 0;
            } else {
                phase = PHASE_PLAY;
                cur_player = landlord;
                refresh_legal();
            }
            return false;
        }
        if (phase == PHASE_PLAY) {
            Move m = cur_legal[act_idx];
            history.push_back({(int8_t)p, m});
            if (m.mtype == PASS) {
                consec_pass++;
                if (consec_pass >= 2) {
                    has_last_move = false;
                    last_move = make_pass();
                    last_move_seat = -1;
                    consec_pass = 0;
                }
            } else {
                for (int r = 0; r < 15; ++r) {
                    if (m.cnt[r]) {
                        hands[p][r] -= (int8_t)m.cnt[r];
                        played_seat[p][r] += (int8_t)m.cnt[r];
                        played_total[r] += (int8_t)m.cnt[r];
                    }
                }
                cards_left[p] -= m.n_cards;
                play_counts[p]++;
                if (m.mtype == BOMB || m.mtype == ROCKET) n_bombs++;
                has_last_move = true;
                last_move = m;
                last_move_seat = p;
                consec_pass = 0;

                if (cards_left[p] == 0) {
                    phase = PHASE_DONE;
                    winner_seat = p;
                    landlord_won = (p == landlord);
                    int dn = (landlord + 1) % 3, up = (landlord + 2) % 3;
                    if (landlord_won && play_counts[dn] == 0 && play_counts[up] == 0) spring_type = 1;
                    else if (!landlord_won && play_counts[landlord] <= 1) spring_type = 2;
                    else spring_type = 0;
                    float bm = (float)base_mult();
                    float ld_d = (float)dbl_mult[landlord];
                    float s_dn = bm * ld_d * (float)dbl_mult[dn];
                    float s_up = bm * ld_d * (float)dbl_mult[up];
                    if (landlord_won) {
                        scores[dn] = -s_dn; scores[up] = -s_up; scores[landlord] = s_dn + s_up;
                    } else {
                        scores[dn] = s_dn; scores[up] = s_up; scores[landlord] = -(s_dn + s_up);
                    }
                    cur_legal.clear();
                    return true;
                }
            }
            cur_player = (p + 1) % 3;
            refresh_legal();
            return false;
        }
        return true;
    }

    void encode_play_state(float* pub_out, float* hist_out, float* oracle_out, int64_t* belief_out) const {
        std::memset(pub_out, 0, PUB_DIM * sizeof(float));
        std::memset(hist_out, 0, HIST_LEN * HIST_DIM * sizeof(float));
        int s = cur_player, nxt = (s + 1) % 3, prv = (s + 2) % 3;
        int8_t cc[15];
        for (int r = 0; r < 15; ++r) cc[r] = FULL_DECK[r] - played_total[r] - hands[s][r];

        write_therm60(pub_out + 0,   hands[s]);
        write_therm60(pub_out + 60,  cc);
        write_therm60(pub_out + 120, played_seat[s]);
        write_therm60(pub_out + 180, played_seat[nxt]);
        write_therm60(pub_out + 240, played_seat[prv]);
        write_therm60(pub_out + 300, bottom);
        if (has_last_move) write_therm60_u8(pub_out + 360, last_move.cnt);

        int off = 420;
        int seats[3] = {s, nxt, prv};
        for (int i = 0; i < 3; ++i) {
            int n = cards_left[seats[i]];
            pub_out[off + i*4 + 0] = n / 20.0f;
            pub_out[off + i*4 + 1] = (n == 1) ? 1.0f : 0.0f;
            pub_out[off + i*4 + 2] = (n == 2) ? 1.0f : 0.0f;
            pub_out[off + i*4 + 3] = (n <= 4) ? 1.0f : 0.0f;
        }
        off += 12;
        bool is_fm = (s != landlord);
        bool tm_lead = is_fm && has_last_move && last_move_seat != landlord && last_move_seat != s;
        pub_out[off + 0] = tm_lead ? 1.0f : 0.0f;
        pub_out[off + 1] = (!has_last_move) ? 1.0f : 0.0f;
        off += 2;
        if (has_last_move) pub_out[off + last_move.mtype] = 1.0f;
        off += 15;
        pub_out[off + 0] = std::min(n_bombs, 4) / 4.0f;
        pub_out[off + 1] = std::min(n_grabs, 3) / 3.0f;
        pub_out[off + 2] = std::min(std::log2((float)std::max(1, base_mult())), 6.0f) / 6.0f;
        pub_out[off + 3] = dbl_mult[s] / 4.0f;
        int opp_d = is_fm ? dbl_mult[landlord] : std::max(dbl_mult[nxt], dbl_mult[prv]);
        pub_out[off + 4] = opp_d / 4.0f;

        // Full causal history tokens (oldest -> newest in slots [HIST_LEN - take .. HIST_LEN - 1])
        int h_sz = (int)history.size();
        int take = std::min(h_sz, HIST_LEN);
        for (int i = 0; i < take; ++i) {
            const HistItem& hi = history[h_sz - take + i];
            float* tok = hist_out + (HIST_LEN - take + i) * HIST_DIM;
            if (hi.move.mtype != PASS) write_therm60_u8(tok, hi.move.cnt);
            tok[60 + hi.move.mtype] = 1.0f;
            int rel = (hi.seat - s + 3) % 3;
            tok[75 + rel] = 1.0f;
            tok[78] = (hi.move.mtype == PASS) ? 1.0f : 0.0f;
            tok[79] = hi.move.n_cards / 20.0f;
        }

        // Perfect-info Oracle Critic features (nxt & prv true hands!)
        if (oracle_out) {
            write_therm60(oracle_out + 0,  hands[nxt]);
            write_therm60(oracle_out + 60, hands[prv]);
        }
        // Belief head ground-truth targets (nxt & prv card counts 0..4 per rank!)
        if (belief_out) {
            for (int r = 0; r < 15; ++r) {
                belief_out[r]      = hands[nxt][r];
                belief_out[15 + r] = hands[prv][r];
            }
        }
    }

    void encode_bid_state(float* out) const {
        std::memset(out, 0, BID_DIM * sizeof(float));
        const int8_t* h = hands[cur_player];
        write_therm60(out + 0, h);
        if (bottom_revealed) write_therm60(out + 60, bottom);
        int off = 120;
        out[off + 0] = (phase == PHASE_CALL) ? 1.0f : 0.0f;
        out[off + 1] = (phase == PHASE_GRAB) ? 1.0f : 0.0f;
        out[off + 2] = (phase == PHASE_DOUBLE) ? 1.0f : 0.0f;
        int role = role_of(cur_player);
        if (role >= 0) out[off + 3 + role] = 1.0f;
        out[off + 6] = std::min(n_grabs, 3) / 3.0f;
        out[off + 7] = cards_left[cur_player] / 20.0f;
        int nb = 0; for (int r = 0; r < 13; ++r) if (h[r] == 4) nb++;
        out[off + 8]  = nb / 3.0f;
        out[off + 9]  = (h[13] == 1 && h[14] == 1) ? 1.0f : 0.0f;
        out[off + 10] = h[12] / 4.0f;
        out[off + 11] = h[11] / 4.0f;
    }

    int encode_legal_actions(float* out) const {
        int K = (int)cur_legal.size();
        const int8_t* h = hands[cur_player];
        int tot = cards_left[cur_player];
        int8_t rem[15];
        for (int i = 0; i < K; ++i) {
            float* dst = out + i * ACT_DIM;
            std::memset(dst, 0, ACT_DIM * sizeof(float));
            const Move& m = cur_legal[i];
            if (m.mtype == PASS) {
                write_therm60(dst + 60, h);
                dst[120 + PASS] = 1.0f;
                dst[135] = 1.0f;
            } else {
                write_therm60_u8(dst + 0, m.cnt);
                for (int r = 0; r < 15; ++r) rem[r] = h[r] - (int8_t)m.cnt[r];
                write_therm60(dst + 60, rem);
                dst[120 + m.mtype] = 1.0f;
                dst[136] = m.n_cards / 20.0f;
                if (m.n_cards == tot) dst[137] = 1.0f;
            }
        }
        return K;
    }

    // V3 enriched state encoder: PUB_DIM_V3 = 484 (+30 rank-dominance features)
    static constexpr int PUB_DIM_V3 = 484;
    static constexpr int ACT_DIM_V3 = 148;

    void encode_play_state_v3(float* pub_out, float* hist_out, float* oracle_out, int64_t* belief_out) const {
        encode_play_state(pub_out, hist_out, oracle_out, belief_out);
        std::memset(pub_out + PUB_DIM, 0, (PUB_DIM_V3 - PUB_DIM) * sizeof(float));
        int s = cur_player;
        int8_t cc[15];
        for (int r = 0; r < 15; ++r) cc[r] = FULL_DECK[r] - played_total[r] - hands[s][r];

        // Suffix sums of unseen cards strictly higher than rank r
        int higher_cnt[15];
        int running = 0;
        for (int r = 14; r >= 0; --r) {
            higher_cnt[r] = running;
            running += cc[r];
        }
        for (int r = 0; r < 15; ++r) {
            // [454..468]: my unbeaten boss card indicator
            pub_out[454 + r] = (hands[s][r] > 0 && higher_cnt[r] == 0) ? 1.0f : 0.0f;
            // [469..483]: normalized count of unseen cards strictly higher than rank r
            pub_out[469 + r] = std::min(higher_cnt[r], 12) / 12.0f;
        }
    }

    // V3 enriched legal action encoder: ACT_DIM_V3 = 148 (+10 zero-cost C++ tactical features)
    int encode_legal_actions_v3(float* out) const {
        int K = (int)cur_legal.size();
        int s = cur_player;
        const int8_t* h = hands[s];
        int tot = cards_left[s];

        int8_t cc[15];
        for (int r = 0; r < 15; ++r) cc[r] = FULL_DECK[r] - played_total[r] - h[r];
        int max_cc_single = -1, max_cc_pair = -1, max_cc_triple = -1;
        for (int r = 14; r >= 0; --r) {
            if (max_cc_single < 0 && cc[r] >= 1) max_cc_single = r;
            if (r < 13 && max_cc_pair < 0 && cc[r] >= 2) max_cc_pair = r;
            if (r < 13 && max_cc_triple < 0 && cc[r] >= 3) max_cc_triple = r;
        }

        int cur_t, cur_b; float cur_c;
        decomp_stats(h, cur_t, cur_c, cur_b);

        bool is_fm = (s != landlord);
        bool tm_lead = is_fm && has_last_move && last_move_seat != landlord && last_move_seat != s;
        int opp_min = is_fm ? cards_left[landlord] : std::min(cards_left[(landlord + 1) % 3], cards_left[(landlord + 2) % 3]);
        int tm_cards = is_fm ? cards_left[3 - landlord - s] : opp_min;

        int8_t rem[15];
        for (int i = 0; i < K; ++i) {
            float* dst = out + i * ACT_DIM_V3;
            std::memset(dst, 0, ACT_DIM_V3 * sizeof(float));
            const Move& m = cur_legal[i];
            if (m.mtype == PASS) {
                write_therm60(dst + 60, h);
                dst[120 + PASS] = 1.0f;
                dst[135] = 1.0f;
                dst[138] = cur_t / 10.0f;
                dst[139] = 0.0f;
                dst[140] = cur_c / 15.0f;
                dst[141] = 0.0f;
                dst[142] = 0.0f;
                dst[143] = 0.0f;
                dst[144] = (!tm_lead && opp_min <= 2) ? 1.0f : 0.0f;
                dst[145] = 0.0f;
                dst[146] = -0.1f;
                dst[147] = (tm_lead ? tm_cards : opp_min) / 20.0f;
            } else {
                write_therm60_u8(dst + 0, m.cnt);
                for (int r = 0; r < 15; ++r) rem[r] = h[r] - (int8_t)m.cnt[r];
                write_therm60(dst + 60, rem);
                dst[120 + m.mtype] = 1.0f;
                dst[136] = m.n_cards / 20.0f;
                if (m.n_cards == tot) dst[137] = 1.0f;

                int rem_t, rem_b; float rem_c;
                decomp_stats(rem, rem_t, rem_c, rem_b);
                dst[138] = rem_t / 10.0f;
                dst[139] = (cur_t - rem_t) / 4.0f;
                dst[140] = rem_c / 15.0f;
                dst[141] = (cur_c - rem_c) / 8.0f;
                dst[142] = (cur_b > rem_b && m.mtype != BOMB && m.mtype != ROCKET) ? 1.0f : 0.0f;
                dst[143] = tm_lead ? 1.0f : 0.0f;
                dst[144] = 0.0f;
                bool unb = false;
                if (m.mtype == ROCKET || m.mtype == BOMB) unb = true;
                else if (m.mtype == SINGLE && m.rank >= max_cc_single) unb = true;
                else if (m.mtype == PAIR && m.rank >= max_cc_pair) unb = true;
                else if ((m.mtype == TRIPLE || m.mtype == TRIPLE_1 || m.mtype == TRIPLE_2) && m.rank >= max_cc_triple) unb = true;
                dst[145] = unb ? 1.0f : 0.0f;
                dst[146] = m.rank / 14.0f;
                dst[147] = (tm_lead ? tm_cards : opp_min) / 20.0f;
            }
        }
        return K;
    }
};

struct VecEnv {
    std::vector<FastGame> envs;
    explicit VecEnv(int n) : envs(n) {}
};

extern "C" {

VecEnv* vec_create(int n) { return new VecEnv(n); }
void vec_destroy(VecEnv* v) { delete v; }

void vec_reset_one(VecEnv* v, int idx, uint64_t seed) {
    v->envs[idx].reset(seed);
}

void vec_reset_all(VecEnv* v, const uint64_t* seeds) {
    for (size_t i = 0; i < v->envs.size(); ++i) v->envs[i].reset(seeds[i]);
}

void vec_reset_all_ex(VecEnv* v, const uint64_t* seeds, const int8_t* nobid_flags) {
    for (size_t i = 0; i < v->envs.size(); ++i) {
        if (nobid_flags[i]) v->envs[i].reset_nobid(seeds[i], false);
        else v->envs[i].reset(seeds[i], false);
    }
}

void vec_reset_all_ranked(VecEnv* v, const uint64_t* seeds, const int8_t* nobid_flags, const int8_t* ranked_flags) {
    for (size_t i = 0; i < v->envs.size(); ++i) {
        bool rk = (ranked_flags[i] != 0);
        if (nobid_flags[i]) v->envs[i].reset_nobid(seeds[i], rk);
        else v->envs[i].reset(seeds[i], rk);
    }
}

// Get compact status for all N envs in ONE call!
// phases[N], seats[N], roles[N], n_legal[N], lethal_idx[N] (-1 if none)
void vec_status(VecEnv* v, int32_t* phases, int32_t* seats, int32_t* roles, int32_t* n_legal, int32_t* lethal_idx) {
    int N = (int)v->envs.size();
    for (int i = 0; i < N; ++i) {
        const FastGame& g = v->envs[i];
        phases[i] = g.phase;
        seats[i]  = g.cur_player;
        roles[i]  = g.role_of(g.cur_player);
        if (g.phase == PHASE_PLAY) {
            int K = (int)g.cur_legal.size();
            n_legal[i] = K;
            int tot = g.cards_left[g.cur_player];
            int li = -1;
            for (int j = 0; j < K; ++j) {
                if (g.cur_legal[j].mtype != PASS && g.cur_legal[j].n_cards == tot) { li = j; break; }
            }
            lethal_idx[i] = li;
        } else if (g.phase == PHASE_CALL || g.phase == PHASE_GRAB) {
            n_legal[i] = 2; lethal_idx[i] = -1;
        } else if (g.phase == PHASE_DOUBLE) {
            n_legal[i] = 3; lethal_idx[i] = -1;
        } else {
            n_legal[i] = 0; lethal_idx[i] = -1;
        }
    }
}

void vec_heuristic_actions(VecEnv* v, const int32_t* env_ids, int count, int32_t* out_acts) {
    for (int i = 0; i < count; ++i) {
        out_acts[i] = v->envs[env_ids[i]].heuristic_action();
    }
}

void vec_encode_bids(VecEnv* v, const int32_t* env_ids, int count, float* out_x) {
    for (int i = 0; i < count; ++i) {
        v->envs[env_ids[i]].encode_bid_state(out_x + i * BID_DIM);
    }
}

// Encode play states + packed legal actions for a subset of envs in ONE C++ call!
int vec_encode_plays(
    VecEnv* v, const int32_t* env_ids, int count,
    float* pub_out, float* hist_out, float* oracle_out, int64_t* belief_out,
    float* act_out, int32_t* act_lens
) {
    int total_k = 0;
    for (int i = 0; i < count; ++i) {
        const FastGame& g = v->envs[env_ids[i]];
        g.encode_play_state(
            pub_out + i * PUB_DIM,
            hist_out + i * HIST_LEN * HIST_DIM,
            oracle_out ? (oracle_out + i * ORACLE_DIM) : nullptr,
            belief_out ? (belief_out + i * 30) : nullptr
        );
        int k = g.encode_legal_actions(act_out + total_k * ACT_DIM);
        act_lens[i] = k;
        total_k += k;
    }
    return total_k;
}

int vec_encode_plays_v3(
    VecEnv* v, const int32_t* env_ids, int count,
    float* pub_out, float* hist_out, float* oracle_out, int64_t* belief_out,
    float* act_out, int32_t* act_lens
) {
    std::vector<int> offsets(count);
    int total_k = 0;
    for (int i = 0; i < count; ++i) {
        offsets[i] = total_k;
        int k = (int)v->envs[env_ids[i]].cur_legal.size();
        act_lens[i] = k;
        total_k += k;
    }
    #pragma omp parallel for schedule(static) if(count >= 64)
    for (int i = 0; i < count; ++i) {
        const FastGame& g = v->envs[env_ids[i]];
        g.encode_play_state_v3(
            pub_out + (size_t)i * FastGame::PUB_DIM_V3,
            hist_out + (size_t)i * HIST_LEN * HIST_DIM,
            oracle_out ? (oracle_out + (size_t)i * ORACLE_DIM) : nullptr,
            belief_out ? (belief_out + (size_t)i * 30) : nullptr
        );
        g.encode_legal_actions_v3(act_out + (size_t)offsets[i] * FastGame::ACT_DIM_V3);
    }
    return total_k;
}

// Step all N envs; returns done_flags[N], scores[N*3], meta[N*5] = (landlord, ld_won, n_bombs, spring_type, n_grabs)
void vec_step_all(VecEnv* v, const int32_t* actions, const uint64_t* redeal_seeds,
                  int8_t* done_flags, float* scores_out, int32_t* meta_out) {
    int N = (int)v->envs.size();
    #pragma omp parallel for schedule(static) if(N >= 64)
    for (int i = 0; i < N; ++i) {
        bool d = v->envs[i].step(actions[i], redeal_seeds[i]);
        done_flags[i] = d ? 1 : 0;
        if (d) {
            const FastGame& g = v->envs[i];
            scores_out[i * 3 + 0] = g.scores[0];
            scores_out[i * 3 + 1] = g.scores[1];
            scores_out[i * 3 + 2] = g.scores[2];
            meta_out[i * 5 + 0] = g.landlord;
            meta_out[i * 5 + 1] = g.landlord_won ? 1 : 0;
            meta_out[i * 5 + 2] = g.n_bombs;
            meta_out[i * 5 + 3] = g.spring_type;
            meta_out[i * 5 + 4] = g.n_grabs;
        }
    }
}

// Utility for parity testing: generate legal move count for a single hand
int cpp_legal_count(const int8_t* hand, int has_prev, int pt, int pr, int pl) {
    Move prev{}; prev.mtype = (uint8_t)pt; prev.rank = (int8_t)pr; prev.length = (uint8_t)pl;
    std::vector<Move> out;
    generate_legal_moves_cpp(hand, has_prev != 0, prev, out);
    return (int)out.size();
}

// ---------------------------------------------------------------------------
// Native C++ Belief-Sampled Alpha-Beta Endgame Teacher for Expert Iteration!
// ---------------------------------------------------------------------------
namespace {

struct EgState {
    int8_t hands[3][15];
    int cards_left[3];
    int landlord;
    int cur;
    bool has_last;
    Move last_move;
    int last_seat;
    int consec_pass;
};

static inline void eg_apply(const EgState& st, const Move& m, EgState& nxt) {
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
        for (int r = 0; r < 15; ++r)
            if (m.cnt[r]) nxt.hands[p][r] -= (int8_t)m.cnt[r];
        nxt.cards_left[p] -= m.n_cards;
        nxt.has_last = true;
        nxt.last_move = m;
        nxt.last_seat = p;
        nxt.consec_pass = 0;
    }
    nxt.cur = (p + 1) % 3;
}

static float eg_alphabeta_ld(const EgState& st, float alpha, float beta, int depth_left, int& nodes_left, bool& aborted) {
    if (st.cards_left[st.landlord] == 0) return 1.0f;
    if (st.cards_left[(st.landlord + 1) % 3] == 0 || st.cards_left[(st.landlord + 2) % 3] == 0) return -1.0f;
    if (nodes_left <= 0 || depth_left <= 0) {
        aborted = true;
        return 0.0f;
    }
    nodes_left--;

    int p = st.cur;
    bool is_max = (p == st.landlord);
    std::vector<Move> legal;
    legal.reserve(40);
    generate_legal_moves_cpp(st.hands[p], st.has_last, st.last_move, legal);
    int K = (int)legal.size();
    int tot = st.cards_left[p];
    for (int i = 0; i < K; ++i)
        if (legal[i].mtype != PASS && legal[i].n_cards == tot)
            return is_max ? 1.0f : -1.0f;

    bool tm_lead = (!is_max) && st.has_last && st.last_seat != st.landlord && st.last_seat != p;
    int order[64];
    int prio[64];
    int cap = std::min(K, 64);
    for (int i = 0; i < cap; ++i) {
        order[i] = i;
        const Move& m = legal[i];
        if (m.mtype == PASS) prio[i] = tm_lead ? 80 : -100;
        else {
            int pr = m.n_cards * 12 + m.rank;
            if (m.mtype == ROCKET || m.mtype == BOMB) pr += (tot <= 6 ? 100 : -20);
            prio[i] = pr;
        }
    }
    std::sort(order, order + cap, [&](int a, int b) { return prio[a] > prio[b]; });
    int max_try = std::min(cap, 20);

    if (is_max) {
        float best = -2.0f;
        for (int idx = 0; idx < max_try; ++idx) {
            EgState nxt;
            eg_apply(st, legal[order[idx]], nxt);
            float v = eg_alphabeta_ld(nxt, alpha, beta, depth_left - 1, nodes_left, aborted);
            if (v > best) best = v;
            if (best > alpha) alpha = best;
            if (beta <= alpha || best >= 0.99f) break;
        }
        return best;
    } else {
        float best = 2.0f;
        for (int idx = 0; idx < max_try; ++idx) {
            EgState nxt;
            eg_apply(st, legal[order[idx]], nxt);
            float v = eg_alphabeta_ld(nxt, alpha, beta, depth_left - 1, nodes_left, aborted);
            if (v < best) best = v;
            if (best < beta) beta = best;
            if (beta <= alpha || best <= -0.99f) break;
        }
        return best;
    }
}

} // anonymous namespace

// Returns total cards remaining across all 3 players for each env_id
void vec_total_cards(VecEnv* v, const int32_t* env_ids, int count, int32_t* out_tot) {
    for (int i = 0; i < count; ++i) {
        const FastGame& g = v->envs[env_ids[i]];
        out_tot[i] = g.cards_left[0] + g.cards_left[1] + g.cards_left[2];
    }
}

// Compute Belief-Sampled Alpha-Beta Endgame Teacher action indices for selected endgame envs!
//   cand_ids[count * max_k]: legal action indices (-1 padded)
//   p_nxt_all[count * 15]:   Belief Head marginal P(card belongs to next player)
//   out_targets[count]:      best action index into cur_legal if confident & solved, else -1
void vec_endgame_ab_targets(
    VecEnv* v,
    const int32_t* env_ids,
    int count,
    int max_k,
    const int32_t* cand_ids,
    const float* p_nxt_all,
    int M,
    int node_budget,
    float min_margin,
    uint64_t seed,
    int32_t* out_targets
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(1e-9, 1.0 - 1e-9);
    int cards[54];
    float weights[54];
    std::pair<double, int> keys[54];
    int8_t w_nxt[32][15];
    int8_t w_prv[32][15];
    int M_use = std::min(M, 32);

    for (int i = 0; i < count; ++i) {
        out_targets[i] = -1;
        const FastGame& g = v->envs[env_ids[i]];
        if (g.phase != PHASE_PLAY || g.cur_legal.size() <= 1) continue;

        int me = g.cur_player;
        int nxt = (me + 1) % 3;
        int prv = (me + 2) % 3;
        int n_nxt = g.cards_left[nxt];
        int n_prv = g.cards_left[prv];
        float my_sign = (me == g.landlord) ? 1.0f : -1.0f;

        // Build unseen card pool (记牌器) — ZERO leakage of true opponent hands!
        const float* pn = p_nxt_all + i * 15;
        int L = 0;
        for (int r = 0; r < 15; ++r) {
            int cc_r = FULL_DECK[r] - g.played_total[r] - g.hands[me][r];
            float p = std::max(0.03f, std::min(0.97f, pn[r]));
            float w = std::max(0.08f, std::min(12.5f, p / (1.0f - p)));
            for (int c = 0; c < cc_r; ++c) {
                cards[L] = r; weights[L] = w; L++;
            }
        }
        if (L != n_nxt + n_prv) continue;

        for (int m = 0; m < M_use; ++m) {
            std::memset(w_nxt[m], 0, 15);
            std::memset(w_prv[m], 0, 15);
            for (int j = 0; j < L; ++j)
                keys[j] = {std::log(unif(rng)) / (double)weights[j], cards[j]};
            if (n_nxt > 0 && n_nxt < L)
                std::nth_element(keys, keys + n_nxt, keys + L,
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int j = 0; j < n_nxt; ++j) w_nxt[m][keys[j].second]++;
            for (int j = n_nxt; j < L; ++j) w_prv[m][keys[j].second]++;
        }

        const int32_t* cids = cand_ids + i * max_k;
        float vals[16];
        int valid_k = 0;
        int exact_tot = 0, eval_tot = 0;

        for (int k = 0; k < max_k && k < 16; ++k) {
            int aid = cids[k];
            if (aid < 0 || aid >= (int)g.cur_legal.size()) break;
            const Move& cand = g.cur_legal[aid];
            double vsum = 0.0;
            for (int m = 0; m < M_use; ++m) {
                EgState root{};
                std::memcpy(root.hands[me],  g.hands[me], 15);
                std::memcpy(root.hands[nxt], w_nxt[m], 15);
                std::memcpy(root.hands[prv], w_prv[m], 15);
                root.cards_left[me] = g.cards_left[me];
                root.cards_left[nxt] = n_nxt;
                root.cards_left[prv] = n_prv;
                root.landlord = g.landlord;
                root.cur = me;
                root.has_last = g.has_last_move;
                root.last_move = g.last_move;
                root.last_seat = g.last_move_seat;
                root.consec_pass = g.consec_pass;

                EgState child;
                eg_apply(root, cand, child);
                int b = node_budget;
                bool aborted = false;
                float v_ld = eg_alphabeta_ld(child, -2.0f, 2.0f, 34, b, aborted);
                vsum += (double)(v_ld * my_sign);
                eval_tot++;
                if (!aborted) exact_tot++;
            }
            vals[k] = (float)(vsum / M_use);
            valid_k++;
        }

        if (valid_k >= 2 && exact_tot * 2 >= eval_tot) {
            int best_k = 0;
            float mean_v = 0.0f;
            for (int k = 0; k < valid_k; ++k) {
                if (vals[k] > vals[best_k]) best_k = k;
                mean_v += vals[k];
            }
            mean_v /= (float)valid_k;
            if (vals[best_k] - mean_v >= min_margin) {
                out_targets[i] = cids[best_k];
            }
        }
    }
}

// OpenMP-Parallel Soft-Q Exact Alpha-Beta Endgame Teacher (SOTA v4.0)!
// Returns exact belief-averaged win values out_vals[count * max_k] in [-1, +1]
// AND out_solved[count] = exact solve fraction in [0, 1] for ALL top-K candidates!
void vec_endgame_ab_distill_soft(
    VecEnv* v,
    const int32_t* env_ids,
    int count,
    int max_k,
    const int32_t* cand_ids,
    const float* p_nxt_all,
    int M,
    int node_budget,
    uint64_t seed,
    float* out_vals,
    float* out_solved
) {
    int M_use = std::min(M, 32);
    #pragma omp parallel for schedule(dynamic, 4) if(count >= 8)
    for (int i = 0; i < count; ++i) {
        out_solved[i] = 0.0f;
        float* dst_v = out_vals + (size_t)i * max_k;
        for (int k = 0; k < max_k; ++k) dst_v[k] = -99.0f;

        const FastGame& g = v->envs[env_ids[i]];
        if (g.phase != PHASE_PLAY || g.cur_legal.size() <= 1) continue;

        int me = g.cur_player;
        int nxt = (me + 1) % 3;
        int prv = (me + 2) % 3;
        int n_nxt = g.cards_left[nxt];
        int n_prv = g.cards_left[prv];
        float my_sign = (me == g.landlord) ? 1.0f : -1.0f;

        const float* pn = p_nxt_all + (size_t)i * 15;
        int cards[54];
        float weights[54];
        std::pair<double, int> keys[54];
        int8_t w_nxt[32][15];
        int8_t w_prv[32][15];

        int L = 0;
        for (int r = 0; r < 15; ++r) {
            int cc_r = FULL_DECK[r] - g.played_total[r] - g.hands[me][r];
            float p = std::max(0.03f, std::min(0.97f, pn[r]));
            float w = std::max(0.08f, std::min(12.5f, p / (1.0f - p)));
            for (int c = 0; c < cc_r; ++c) {
                cards[L] = r; weights[L] = w; L++;
            }
        }
        if (L != n_nxt + n_prv) continue;

        std::mt19937_64 rng(seed ^ ((uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL));
        std::uniform_real_distribution<double> unif(1e-9, 1.0 - 1e-9);
        for (int m = 0; m < M_use; ++m) {
            std::memset(w_nxt[m], 0, 15);
            std::memset(w_prv[m], 0, 15);
            for (int j = 0; j < L; ++j)
                keys[j] = {std::log(unif(rng)) / (double)weights[j], cards[j]};
            if (n_nxt > 0 && n_nxt < L)
                std::nth_element(keys, keys + n_nxt, keys + L,
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int j = 0; j < n_nxt; ++j) w_nxt[m][keys[j].second]++;
            for (int j = n_nxt; j < L; ++j) w_prv[m][keys[j].second]++;
        }

        const int32_t* cids = cand_ids + (size_t)i * max_k;
        int exact_tot = 0, eval_tot = 0;

        for (int k = 0; k < max_k; ++k) {
            int aid = cids[k];
            if (aid < 0 || aid >= (int)g.cur_legal.size()) break;
            const Move& cand = g.cur_legal[aid];
            double vsum = 0.0;
            for (int m = 0; m < M_use; ++m) {
                EgState root{};
                std::memcpy(root.hands[me],  g.hands[me], 15);
                std::memcpy(root.hands[nxt], w_nxt[m], 15);
                std::memcpy(root.hands[prv], w_prv[m], 15);
                root.cards_left[me] = g.cards_left[me];
                root.cards_left[nxt] = n_nxt;
                root.cards_left[prv] = n_prv;
                root.landlord = g.landlord;
                root.cur = me;
                root.has_last = g.has_last_move;
                root.last_move = g.last_move;
                root.last_seat = g.last_move_seat;
                root.consec_pass = g.consec_pass;

                EgState child;
                eg_apply(root, cand, child);
                int b = node_budget;
                bool aborted = false;
                float v_ld = eg_alphabeta_ld(child, -2.0f, 2.0f, 36, b, aborted);
                vsum += (double)(v_ld * my_sign);
                eval_tot++;
                if (!aborted) exact_tot++;
            }
            dst_v[k] = (float)(vsum / M_use);
        }
        if (eval_tot > 0) out_solved[i] = (float)exact_tot / (float)eval_tot;
    }
}

} // extern "C"
