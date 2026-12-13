"""QPUF device, enrollment and verification."""
import numpy as np
from math import comb

from mini_qpuf.haar import haar_unitary, haar_state
from mini_qpuf.noise import apply_kraus, depolarizing_kraus
from mini_qpuf.states import density_matrix
from mini_qpuf.swap_test import sample_p0


class QPUF:
    """
    A QPUF modeled as a secret Haar-random unitary U on C^d.
    A class bundles data (U) together with the functions that use it (respond).

    Method 1: remember the d and U as attributes of the object, so that later calls to respond() can use them.
    Method 2: apply the unitary U to the challenge, then apply the noise channel (if any) to the resulting density matrix.
    """

    def __init__(self, d, rng=None):
        self.d = d   # the d belonging to this device, stays attached to the object for later reading
        self.U = haar_unitary(d, rng)   # same, every later call to respond reuses this same U

    def respond(self, challenge, kraus_ops=None):
        """Return the response as a density matrix: E(U |phi><phi| U^dagger)."""

        challenge = np.asarray(challenge, dtype=complex)
        if challenge.shape != (self.d,):
            raise ValueError(f"challenge must be a vector of length {self.d}")

        rho = density_matrix(self.U @ challenge)   # ideal response |psi><psi|, psi = U phi
        if kraus_ops is not None:
            rho = apply_kraus(rho, kraus_ops)      # the device is noisy
        return rho


def enroll(device, n_crps, rng=None):
    """Query the device n_crps times in a trusted lab and store the challenge-response pairs."""

    rng = np.random.default_rng(rng)
    crps = []
    for _ in range(n_crps):
        challenge = haar_state(device.d, rng)   # draws a random challenge state of the right dimension
        response = device.respond(challenge)   # calls the device's method (enrollment happens in a trusted lab, so the stored reference is noise-free)
        crps.append((challenge, response))
    return crps


def verify(device, crps, shots, threshold, kraus_ops=None, rng=None):
    """
    Swap-test the device's response to one random stored challenge.

    1. The verifier picks one stored pair (φ, ψ) at random.
    2. It sends φ (challenge) to the device that claims to be genuine and gets back ρ.
    3. It runs the swap test of ρ against the stored ψ = U φ, shots times, and counts how often the ancilla reads 0.
    4. If the fraction of zeros (the score) is ≥ threshold, it accepts.

    Returns (accepted, score), where score is the fraction of swap tests giving 0.
    """
    rng = np.random.default_rng(rng)
    i = rng.integers(len(crps))   # pick one of the stored challenge-response pairs at random
    challenge, reference = crps[i]
    response = device.respond(challenge, kraus_ops=kraus_ops)
    score = sample_p0(response, reference, shots, rng)
    accepted = bool(score >= threshold)
    return accepted, score


def false_rejection_rate(d, p, shots, threshold, n_crps=10, trials=1000, rng=None):
    """Simulated FRR: fraction of verifications in which an honest device with depolarizing noise p is rejected."""

    rng = np.random.default_rng(rng)
    puf = QPUF(d, rng)
    crps = enroll(puf, n_crps, rng)
    noise = depolarizing_kraus(p, d)

    rejections = 0
    for _ in range(trials):
        accepted, _ = verify(puf, crps, shots, threshold, noise, rng)
        if not accepted:
            rejections += 1
    return rejections / trials


def frr_analytic(d, p, shots, threshold):
    """Exact FRR: P(k/shots < threshold) for k ~ Binomial(shots, P0), with P0 = 1 - (p/2)(1 - 1/d)."""

    p0 = 1 - p / 2 * (1 - 1 / d)
    total = 0.0
    for k in range(shots + 1):
        if k / shots < threshold:   # keeps only the outcomes that verify would reject
            total += comb(shots, k) * p0**k * (1 - p0)**(shots - k)   # probability of k successes in shots trials
    return total