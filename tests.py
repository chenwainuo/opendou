"""Unit tests for Tencent 欢乐斗地主 engine (all 14 hand types, bidding, doubling, spring, 记牌器)."""
import numpy as np
from engine import (
    TencentDouDiZhuEnv, Move, generate_legal_moves, can_beat,
    PASS, SINGLE, PAIR, TRIPLE, TRIPLE_1, TRIPLE_2, STRAIGHT, PAIR_STRAIGHT,
    AIRPLANE, AIRPLANE_1, AIRPLANE_2, FOUR_2_SINGLE, FOUR_2_PAIR, BOMB, ROCKET,
    PASS_MOVE, ROCKET_MOVE, FULL_DECK_COUNTS,
)

def make_hand(*ranks):
    h = np.zeros(15, dtype=np.int8)
    for r in ranks:
        h[r] += 1
    return h

def test_all_14_hand_types():
    # Rich hand containing all 14 hand types!
    # 3333, 444, 555, 66, 7, 8, 9, BJ, RJ
    h = make_hand(0,0,0,0, 1,1,1, 2,2,2, 3,3, 4, 5, 6, 13, 14)
    moves = generate_legal_moves(h, None)
    types = {m.mtype for m in moves}
    expected = {
        SINGLE, PAIR, TRIPLE, TRIPLE_1, TRIPLE_2, STRAIGHT, PAIR_STRAIGHT,
        AIRPLANE, AIRPLANE_1, AIRPLANE_2, FOUR_2_SINGLE, FOUR_2_PAIR, BOMB, ROCKET
    }
    assert types == expected, f"Missing types: {expected - types}"
    # Verify NO straight includes rank 12 (2) or 13/14 (Jokers)
    h2 = make_hand(8, 9, 10, 11, 12, 13, 14)  # J, Q, K, A, 2, BJ, RJ
    m2 = generate_legal_moves(h2, None)
    assert all(m.mtype != STRAIGHT for m in m2), "2/Jokers must NOT form a straight!"
    # Verify 10-J-Q-K-A IS a valid straight
    h3 = make_hand(7, 8, 9, 10, 11)
    m3 = generate_legal_moves(h3, None)
    assert any(m.mtype == STRAIGHT and m.rank == 7 and m.length == 5 for m in m3)
    print("PASS: test_all_14_hand_types")

def test_dominance_and_bombs():
    m_3 = Move(SINGLE, 0, 1, (0,))
    m_A = Move(SINGLE, 11, 1, (11,))
    m_42 = Move(FOUR_2_SINGLE, 5, 1, (0, 1, 5, 5, 5, 5))
    m_b3 = Move(BOMB, 0, 1, (0, 0, 0, 0))
    m_b2 = Move(BOMB, 12, 1, (12, 12, 12, 12))
    assert can_beat(m_A, m_3) and not can_beat(m_3, m_A)
    assert not can_beat(m_42, m_A), "4+2 is NOT a bomb and cannot beat a single!"
    assert can_beat(m_b3, m_A) and can_beat(m_b3, m_42)
    assert can_beat(m_b2, m_b3) and not can_beat(m_b3, m_b2)
    assert can_beat(ROCKET_MOVE, m_b2) and not can_beat(m_b2, ROCKET_MOVE)
    # Responding to ROCKET: only PASS is legal
    h = make_hand(12, 12, 12, 12)
    resp = generate_legal_moves(h, ROCKET_MOVE)
    assert resp == [PASS_MOVE]
    print("PASS: test_dominance_and_bombs")

def test_bidding_doubling_spring_and_conservation():
    rng = np.random.default_rng(7)
    n_springs = 0
    n_anti = 0
    n_bombs_seen = 0
    for ep in range(300):
        env = TencentDouDiZhuEnv(seed=ep)
        done = False
        steps = 0
        while not done:
            obs = env.get_obs()
            # Check 54-card conservation & 记牌器 invariant at every single ply!
            if obs["phase"] == "PLAY":
                tot = env.hands[0] + env.hands[1] + env.hands[2] + env.played_total
                assert np.array_equal(tot, FULL_DECK_COUNTS), "54-card conservation violated!"
                p = obs["seat"]
                cc = obs["card_counter"]
                other_sum = env.hands[(p + 1) % 3] + env.hands[(p + 2) % 3]
                assert np.array_equal(cc, other_sum), "记牌器 mismatch!"
            acts = obs["legal_actions"]
            act = acts[int(rng.integers(0, len(acts)))]
            _, done = env.step(act)
            steps += 1
            assert steps < 400, "Episode did not terminate!"
        # Zero-sum score check!
        assert abs(float(env.scores.sum())) < 1e-9, f"Scores not zero-sum: {env.scores}"
        if env.spring_type == "SPRING": n_springs += 1
        if env.spring_type == "ANTI_SPRING": n_anti += 1
        n_bombs_seen += env.n_bombs
    print(f"PASS: 300 full Tencent random episodes verified (springs={n_springs}, anti={n_anti}, bombs={n_bombs_seen})")

if __name__ == "__main__":
    test_all_14_hand_types()
    test_dominance_and_bombs()
    test_bidding_doubling_spring_and_conservation()
    print("ALL ENGINE TESTS PASSED!")
