"""Sampling Haar-random unitaries and states."""
import numpy as np


def haar_unitary(d, rng=None):
    """Return a dxd unitary drawn from the Haar measure on U(d).

    Method: QR-decompose a complex Gaussian matrix,
    then fix the phases of R's diagonal so the result is truly Haar.
    """
    # take a Gaussian random number
    rng = np.random.default_rng(rng)
    # complex Gaussian matrix of shape (d, d)
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2)
    # apply QR decomposition to get a unitary matrix
    q, r = np.linalg.qr(z)
    # fix the phases of R's diagonal / back to Gram-Schmidt
    diag = np.diag(r)
    phases = diag / np.abs(diag)
    return q * phases  # multiply column j of q by phases[j]


def haar_state(d, rng=None):
    """Return a Haar-random pure state as a normalized vector of length d."""
    rng = np.random.default_rng(rng)
    psi = rng.standard_normal(d) + 1j * rng.standard_normal(d)
    return psi / np.linalg.norm(psi)