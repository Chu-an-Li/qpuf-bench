import numpy as np
import pytest

from mini_qpuf.states import density_matrix, is_density_matrix, purity, fidelity
from mini_qpuf.haar import haar_state



@pytest.mark.parametrize("d", [2, 4, 8])
def test_pure_density_matrix_is_valid_and_pure(d):
    rho = density_matrix(haar_state(d, rng=1))
    assert is_density_matrix(rho)
    assert np.isclose(purity(rho), 1.0)


def test_maximally_mixed_state_has_purity_one_over_d():
    d = 4
    assert np.isclose(purity(np.eye(d) / d), 1 / d)


def test_is_density_matrix_rejects_bad_inputs():
    assert not is_density_matrix(np.eye(2))                        # trace 2
    assert not is_density_matrix(np.array([[1, 1], [0, 0]]))       # not Hermitian
    assert not is_density_matrix(np.diag([1.5, -0.5]))             # negative eigenvalue


def test_fidelity_with_itself_is_one():
    rho = density_matrix(haar_state(4, rng=2))
    assert np.isclose(fidelity(rho, rho), 1.0)


def test_fidelity_of_pure_states_is_squared_overlap():
    psi, phi = haar_state(4, rng=3), haar_state(4, rng=4)
    expected = abs(np.vdot(psi, phi)) ** 2
    assert np.isclose(fidelity(density_matrix(psi), density_matrix(phi)), expected)


def test_fidelity_of_orthogonal_states_is_zero():
    rho0, rho1 = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    assert np.isclose(fidelity(rho0, rho1), 0.0, atol=1e-8)


def test_fidelity_is_symmetric_and_bounded():
    rho = density_matrix(haar_state(3, rng=5))
    sigma = 0.5 * rho + 0.5 * np.eye(3) / 3
    f1, f2 = fidelity(rho, sigma), fidelity(sigma, rho)
    assert np.isclose(f1, f2)
    assert 0.0 <= f1 <= 1.0