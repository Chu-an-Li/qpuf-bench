import numpy as np
import pytest

from mini_qpuf.swap_test import (overlap_from_p0, p0_analytic, p0_circuit, sample_p0, swap_matrix)


def random_pure(d, rng):
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    return psi / np.linalg.norm(psi)


def random_mixed(d, rng):
    g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = g @ g.conj().T
    return rho / np.trace(rho)


def test_swap_exchanges_states():
    rng = np.random.default_rng(0)
    a, b = random_pure(3, rng), random_pure(3, rng)
    assert np.allclose(swap_matrix(3) @ np.kron(a, b), np.kron(b, a))


@pytest.mark.parametrize("p0", [p0_analytic, p0_circuit])
def test_known_values(p0):
    zero, one = np.array([1, 0]), np.array([0, 1])
    plus = np.array([1, 1]) / np.sqrt(2)
    assert np.isclose(p0(zero, zero), 1)
    assert np.isclose(p0(zero, plus), 0.75)
    assert np.isclose(p0(zero, one), 0.5)


@pytest.mark.parametrize("d", [2, 3, 4])
def test_circuit_matches_formula(d):
    rng = np.random.default_rng(d)
    for make_state in (random_pure, random_mixed):
        a, b = make_state(d, rng), make_state(d, rng)
        assert np.isclose(p0_circuit(a, b), p0_analytic(a, b))


def test_identical_mixed_states_do_not_always_pass():
    maximally_mixed = np.eye(2) / 2
    assert np.isclose(p0_circuit(maximally_mixed, maximally_mixed), 0.75)


def test_identical_pure_states_always_give_zero():
    psi = random_pure(4, np.random.default_rng(1))
    assert sample_p0(psi, psi, 1000) == 1


def test_shot_noise_shrinks_like_one_over_sqrt_n():
    rng = np.random.default_rng(2)
    zero, one = np.array([1, 0]), np.array([0, 1])  # P(0) = 1/2
    for shots in (100, 10_000):
        estimates = [sample_p0(zero, one, shots, rng) for _ in range(2000)]
        assert np.isclose(np.std(estimates), 0.5 / np.sqrt(shots), rtol=0.1)


def test_overlap_from_p0():
    rng = np.random.default_rng(3)
    a, b = random_pure(4, rng), random_pure(4, rng)
    assert np.isclose(overlap_from_p0(p0_analytic(a, b)),
                      abs(np.vdot(a, b)) ** 2)


def test_invalid_input():
    with pytest.raises(ValueError):
        p0_analytic(np.array([1, 0]), np.array([1, 0, 0]))
    with pytest.raises(ValueError):
        sample_p0(np.array([1, 0]), np.array([1, 0]), shots=0)