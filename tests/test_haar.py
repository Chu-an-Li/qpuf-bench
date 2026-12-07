import numpy as np
import pytest

from mini_qpuf.haar import haar_unitary, haar_state

# run the defined test 4 times with d=2,4,8,16
@pytest.mark.parametrize("d", [2, 4, 8, 16])
def test_unitary_is_unitary(d):
    u = haar_unitary(d, rng=0) # seed 0, always pass the same rng to every call
    assert np.allclose(u.conj().T @ u, np.eye(d)) # U†U = 𝟙 (almost)


@pytest.mark.parametrize("d", [2, 4, 8])
def test_state_is_normalized(d):
    psi = haar_state(d, rng=1)
    assert np.isclose(np.linalg.norm(psi), 1.0) # ‖ψ‖ = 1 (almost)


@pytest.mark.parametrize("d", [2, 4, 8])
def test_mean_overlap_is_one_over_d(d):
    # Analytic result: average |<psi|phi>|^2 = 1/d for independent Haar states (maximally mixed)
    rng = np.random.default_rng(2)
    n = 20000 # number of random pairs to average over
    overlaps = [abs(np.vdot(haar_state(d, rng), haar_state(d, rng))) ** 2 for _ in range(n)]
    assert np.isclose(np.mean(overlaps), 1 / d, atol=0.01)


@pytest.mark.parametrize("d", [2, 4, 8])
def test_mean_abs_trace_squared_is_one(d):
    # Analytic result: average |Tr U|^2 = 1 for Haar U (fails without the phase fix)
    rng = np.random.default_rng(3)
    n = 20000
    values = [abs(np.trace(haar_unitary(d, rng))) ** 2 for _ in range(n)]
    assert np.isclose(np.mean(values), 1.0, atol=0.05)