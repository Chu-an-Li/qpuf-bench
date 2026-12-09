"""Swap test: compare two quantum states without learning what they are.

Every function accepts pure states (1D arrays) or density matrices (2D arrays).
"""

import numpy as np

# from mini_qpuf.states import density_matrix
# density_matrix is only meant for vectors. _prepare_pair also receives density matrices


def to_density_matrix(state):
    """Turn a state vector into |psi><psi|; leave a density matrix unchanged."""

    state = np.asarray(state, dtype=complex)
    if state.ndim == 1:
        return np.outer(state, state.conj())
    if state.ndim == 2 and state.shape[0] == state.shape[1]:
        return state
    raise ValueError("state must be a vector or a square matrix")


def _prepare_pair(state_a, state_b):
    """Convert both states to density matrices and check their dimensions."""

    rho = to_density_matrix(state_a)
    sigma = to_density_matrix(state_b)
    if rho.shape != sigma.shape:
        raise ValueError("both states must have the same dimension")
    return rho, sigma


# 1. Analytic version

def p0_analytic(state_a, state_b):
    """Probability of measuring 0: P(0) = 1/2 + 1/2 Tr(rho sigma)."""

    rho, sigma = _prepare_pair(state_a, state_b)
    overlap = np.trace(rho @ sigma).real
    return 0.5 + 0.5 * overlap


# 2. Circuit version

def swap_matrix(d):
    """SWAP on two d-dimensional systems: SWAP |i>|j> = |j>|i>."""

    swap = np.zeros((d**2, d**2)) # d^2 x d^2 matrix
    for i in range(d):
        for j in range(d):
            swap[j * d + i, i * d + j] = 1  # |i>|j> has index i*d + j
    return swap


def p0_circuit(state_a, state_b):
    """Probability of measuring 0, found by simulating the full circuit."""

    rho, sigma = _prepare_pair(state_a, state_b)
    d = rho.shape[0]
    identity = np.eye(d**2)

    # Projectors onto ancilla = 0 and ancilla = 1
    proj0 = np.diag([1, 0])
    proj1 = np.diag([0, 1])

    # Gates on (ancilla, state a, state b)
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    h_gate = np.kron(hadamard, identity) # tensor product: Hadamard on ancilla, identity on the rest
    cswap = np.kron(proj0, identity) + np.kron(proj1, swap_matrix(d)) # controlled-SWAP: if ancilla = 0, do nothing; if ancilla = 1, swap the two states
    circuit = h_gate @ cswap @ h_gate

    # Start with the ancilla in |0>, run the circuit, measure the ancilla (written as density matrix)
    initial = np.kron(proj0, np.kron(rho, sigma))
    final = circuit @ initial @ circuit.conj().T
    return np.trace(np.kron(proj0, identity) @ final).real


# 3. Finite number of shots

def sample_p0(state_a, state_b, shots, rng=None):
    """Estimate P(0) from `shots` runs, each using one fresh pair of states."""

    if shots < 1:
        raise ValueError("shots must be at least 1")
    rng = np.random.default_rng() if rng is None else rng # Use a fresh random number generator if none is provided, otherwise use the provided seed.
    p0 = np.clip(p0_analytic(state_a, state_b), 0, 1) # Rounding can push p slightly outside [0, 1].
    return rng.binomial(shots, p0) / shots # rng.binomial(n, p) draws a random number from the binomial distribution: it simulates n coin flips, each succeeding with probability p, and returns how many succeeded.


def overlap_from_p0(p0):
    """Invert the formula: Tr(rho sigma) = 2 P(0) - 1."""
    return 2 * p0 - 1