"""Quantum states, density matrices and fidelity."""
import numpy as np



def density_matrix(psi):
    """Return rho = |psi><psi| as a (d, d) complex array."""
    
    rho = np.outer(psi, psi.conj())
    return rho


def is_density_matrix(rho, atol=1e-10):
    """True if rho is square, Hermitian, has trace 1 and no negative eigenvalues."""

    rho = np.asarray(rho) # in case someone passes a plain Python list
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]: # first part: in case someone passes a vector instead of a matrix
        return False
    if not np.allclose(rho, rho.conj().T, atol=atol):
        return False
    if not np.allclose(np.trace(rho), 1, atol=atol):
        return False
    if not np.all(np.linalg.eigvalsh(rho) >= -atol):
        return False
    return True


def purity(rho):
    """Return Tr(rho^2) as a float: 1 for pure states, 1/d for the maximally mixed state."""
    
    return np.trace(rho @ rho).real


def _psd_sqrt(A):
    """
    Helper for fidelity.
    np.sqrt is not a matrix square root. np.sqrt(A) takes the square root of each entry separately.
    matrix square root comes from diagonalizing.
    """

    w, V = np.linalg.eigh(A)          # eigenvalues w, eigenvectors as columns of V
    w = np.clip(w, 0, None)           # remove tiny negative rounding errors
    return V @ np.diag(np.sqrt(w)) @ V.conj().T

def fidelity(rho, sigma):
    """
    Uhlmann fidelity F = (Tr sqrt( sqrt(rho) sigma sqrt(rho) ))^2, in [0, 1].
    Convention: the *squared* version, so for pure states F = |<psi|phi>|^2.
    """

    s = _psd_sqrt(rho)
    F = np.trace(_psd_sqrt(s @ sigma @ s)).real ** 2
    return float(np.clip(F, 0, 1))