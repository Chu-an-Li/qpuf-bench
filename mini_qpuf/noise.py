"""Noise channels in Kraus form:  E(rho) = sum_k K_k rho K_k^dagger."""
import numpy as np


def apply_kraus(rho, kraus_ops):
    """Apply the channel given by a list of Kraus operators to rho."""
    
    Phi = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        phi = k @ rho @ k.conj().T
        Phi += phi
    return Phi


def is_trace_preserving(kraus_ops, atol=1e-10):
    """Completeness check: sum_k K_k^dagger K_k == I."""

    d = kraus_ops[0].shape[0]
    identity = np.eye(d)
    sum_kdagger_k = sum(k.conj().T @ k for k in kraus_ops)
    return np.allclose(sum_kdagger_k, identity, atol=atol)


# two specific kinds of noise:

def depolarizing_kraus(p, d=2):
    """
    Kraus operators of E(rho) = (1 - p) rho + p I/d, for any dimension d.

    Raise ValueError if p is outside [0, 1].
    """

    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")

    omega = np.exp(2j * np.pi / d)
    X = np.roll(np.eye(d), 1, axis=0)           # shift: |j> -> |j+1 mod d>
    Z = np.diag(omega ** np.arange(d))          # phase: |j> -> omega^j |j>

    kraus_ops = []
    for a in range(d):
        for b in range(d):
            W = np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)
            if a == 0 and b == 0:
                coeff = np.sqrt(1 - p + p / d**2)   # identity: "no error" part
            else:
                coeff = np.sqrt(p / d**2)
            kraus_ops.append(coeff * W)
    return kraus_ops


def amplitude_damping_kraus(gamma):
    """
    Qubit amplitude damping (|1> decays to |0> with probability gamma).

    K0 = [[1, 0], [0, sqrt(1-gamma)]],   K1 = [[0, sqrt(gamma)], [0, 0]]
    Raise ValueError if gamma is outside [0, 1].
    """

    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")

    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [K0, K1]