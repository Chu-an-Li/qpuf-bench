import numpy as np

from mini_qpuf.qpuf import QPUF, enroll
from mini_qpuf.states import is_density_matrix
from mini_qpuf.attacks import (RandomGuessAttacker, SubspaceAttacker,
                               attack_acceptance_rate, random_guess_p0, subspace_p0)


def test_random_guess_mean_score():
    d = 4
    rng = np.random.default_rng(0)
    puf = QPUF(d, rng)
    crps = enroll(puf, 500, rng)
    attacker = RandomGuessAttacker(d, rng)
    _, mean_score = attack_acceptance_rate(attacker, crps, shots=100, threshold=0.9, trials=2000, rng=rng)
    assert abs(mean_score - random_guess_p0(d)) < 0.01


def test_subspace_full_knowledge_is_perfect_clone():
    d = 4
    rng = np.random.default_rng(1)
    puf = QPUF(d, rng)
    attacker = SubspaceAttacker(puf, k=d, rng=rng)
    for challenge, reference in enroll(puf, 20, rng):
        assert np.allclose(attacker.respond(challenge), reference)


def test_subspace_mean_score():
    d, k = 8, 4
    rng = np.random.default_rng(2)
    puf = QPUF(d, rng)
    crps = enroll(puf, 500, rng)
    attacker = SubspaceAttacker(puf, k, rng)
    _, mean_score = attack_acceptance_rate(attacker, crps, shots=100, threshold=0.9, trials=2000, rng=rng)
    assert abs(mean_score - subspace_p0(d, k)) < 0.01


def test_attackers_return_density_matrices():
    d = 4
    rng = np.random.default_rng(3)
    puf = QPUF(d, rng)
    challenge = enroll(puf, 1, rng)[0][0]
    assert is_density_matrix(RandomGuessAttacker(d, rng).respond(challenge))
    assert is_density_matrix(SubspaceAttacker(puf, 2, rng).respond(challenge))