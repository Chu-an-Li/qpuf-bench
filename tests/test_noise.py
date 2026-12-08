import numpy as np
import pytest

from mini_qpuf.noise import apply_kraus, is_trace_preserving, depolarizing_kraus, amplitude_damping_kraus
from mini_qpuf.states import density_matrix, is_density_matrix
from mini_qpuf.haar import haar_state


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_depolarizing_kraus_is_trace_preserving(d, p):
    assert is_trace_preserving(depolarizing_kraus(p, d))


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_amplitude_damping_kraus_is_trace_preserving(gamma):
    assert is_trace_preserving(amplitude_damping_kraus(gamma))


@pytest.mark.parametrize("d", [2, 4])
def test_depolarizing_matches_closed_form(d):
    p = 0.3
    rho = density_matrix(haar_state(d, rng=0))
    out = apply_kraus(rho, depolarizing_kraus(p, d))
    assert np.allclose(out, (1 - p) * rho + p * np.eye(d) / d)


def test_full_depolarizing_gives_maximally_mixed_state():
    d = 4 # d = 2 is a special case that can hide bugs in the general construction.
    rho = density_matrix(haar_state(d, rng=1))
    assert np.allclose(apply_kraus(rho, depolarizing_kraus(1.0, d)), np.eye(d) / d)


def test_zero_noise_does_nothing():
    rho = density_matrix(haar_state(2, rng=2))
    assert np.allclose(apply_kraus(rho, depolarizing_kraus(0.0, 2)), rho)
    assert np.allclose(apply_kraus(rho, amplitude_damping_kraus(0.0)), rho)


def test_amplitude_damping_matches_closed_form():
    g = 0.4
    rho = density_matrix(haar_state(2, rng=3))
    out = apply_kraus(rho, amplitude_damping_kraus(g))
    assert np.isclose(out[0, 0], rho[0, 0] + g * rho[1, 1])
    assert np.isclose(out[1, 1], (1 - g) * rho[1, 1])
    assert np.isclose(out[0, 1], np.sqrt(1 - g) * rho[0, 1])


def test_full_amplitude_damping_decays_to_ground_state():
    rho = density_matrix(haar_state(2, rng=4))
    assert np.allclose(apply_kraus(rho, amplitude_damping_kraus(1.0)), np.diag([1, 0]))


@pytest.mark.parametrize("kraus", [depolarizing_kraus(0.2, 2), amplitude_damping_kraus(0.7)])
def test_channels_output_valid_states(kraus):
    rho = density_matrix(haar_state(2, rng=5))
    assert is_density_matrix(apply_kraus(rho, kraus))


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_invalid_parameters_raise(bad):
    with pytest.raises(ValueError):
        depolarizing_kraus(bad, 2)
    with pytest.raises(ValueError):
        amplitude_damping_kraus(bad)