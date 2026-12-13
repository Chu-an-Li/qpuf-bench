import numpy as np
from mini_qpuf.qpuf import QPUF, enroll, verify, false_rejection_rate, frr_analytic
from mini_qpuf.noise import depolarizing_kraus


def test_noiseless_honest_device_always_accepted():
    puf = QPUF(4, rng=0)
    crps = enroll(puf, 5, rng=1)
    accepted, score = verify(puf, crps, shots=200, threshold=0.9, rng=2)
    assert accepted
    assert score == 1.0


def test_noisy_mean_score_matches_formula():
    d, p = 4, 0.3
    puf = QPUF(d, rng=0)
    crps = enroll(puf, 5, rng=1)
    rng = np.random.default_rng(2)
    # evaluate the expression 500 times and collect the results in a list
    scores = [verify(puf, crps, 100, 0.8, depolarizing_kraus(p, d), rng)[1] for _ in range(500)]
    assert np.isclose(np.mean(scores), 1 - p / 2 * (1 - 1 / d), atol=0.01)


def test_different_device_scores_like_random_guess():
    d = 4
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(2000):
        crps = enroll(QPUF(d, rng), 1, rng)   # a new genuine device each time (its response matches the stored one, so the overlap is high)
        fake = QPUF(d, rng)                   # a new fake each time (its unitary is different, so its response is unrelated random)
        scores.append(verify(fake, crps, 100, 0.8, rng=rng)[1])
    assert np.isclose(np.mean(scores), (1 + 1 / d) / 2, atol=0.01)   # (1 + 1/d)/2 is an average over random devices


def test_frr_analytic_known_value():
    assert np.isclose(frr_analytic(4, 0.3, 20, 0.8), 0.0661, atol=1e-3)


def test_no_noise_means_no_false_rejections():
    assert frr_analytic(4, 0.0, 20, 0.8) == 0.0
    assert false_rejection_rate(4, 0.0, 20, 0.8, trials=200, rng=0) == 0.0


def test_simulated_frr_matches_analytic():
    sim = false_rejection_rate(4, 0.3, 20, 0.8, trials=5000, rng=1)
    assert np.isclose(sim, frr_analytic(4, 0.3, 20, 0.8), atol=0.015)


def test_more_shots_lower_frr():
    assert frr_analytic(4, 0.3, 100, 0.8) < frr_analytic(4, 0.3, 20, 0.8)