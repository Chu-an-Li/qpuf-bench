"""Attacks on the QPUF: random guessing and subspace learning."""
import numpy as np

from mini_qpuf.haar import haar_state
from mini_qpuf.states import density_matrix
from mini_qpuf.qpuf import verify


class RandomGuessAttacker:
    """Knows nothing about U and answers every challenge with a fresh Haar-random state."""

    def __init__(self, d, rng=None):
        self.d = d
        self.rng = np.random.default_rng(rng)

    def respond(self, challenge, kraus_ops=None):
        guess = haar_state(self.d, self.rng)
        return density_matrix(guess)


def _top_eigenvector(rho):
    """
    Eigenvector with the largest eigenvalue: for rho = |v><v| this is |v> (up to a phase).

    A helper that turns a density matrix back into a vector.
    """

    # eigh sorts the eigenvalues from small to large, so the last column V[:, -1] belongs to the largest one.
    w, V = np.linalg.eigh(rho)
    return V[:, -1]


class SubspaceAttacker:
    """
    Before the attack, it queried k challenges and learned the outputs perfectly.
    But for n qubits the attacker needs about 2^n queries to clone.

    Learns U on span{e_1...e_k} by querying the device, then answers U P phi, normalized.
    """

    def __init__(self, puf, k, rng=None):
        self.d = puf.d
        self.rng = np.random.default_rng(rng)
        basis = np.eye(self.d, dtype=complex)    # row j is the basis vector e_j
        self.inputs = basis[:k]                  # the first k rows: e_1...e_k

        outputs = []
        if k > 0:
            v1 = _top_eigenvector(puf.respond(basis[0]))   # reference: U e_1, phase fixed by choice
            outputs.append(v1)
            for j in range(1, k):
                vj = _top_eigenvector(puf.respond(basis[j]))     # U e_j up to an unknown phase
                plus = (basis[0] + basis[j]) / np.sqrt(2)
                rho_plus = puf.respond(plus)                     # extra query to find the phase
                phase = np.conj(2 * (v1.conj() @ rho_plus @ vj))
                outputs.append(phase * vj)
        self.outputs = np.array(outputs)         # row j = U e_j, all with consistent phases

    def respond(self, challenge, kraus_ops=None):
        challenge = np.asarray(challenge, dtype=complex)
        coeffs = self.inputs.conj() @ challenge   # c_j = <e_j|phi>, one number per known direction
        guess = coeffs @ self.outputs             # sum_j c_j U e_j = U P phi
        norm = np.linalg.norm(guess)
        if norm < 1e-12:                          # challenge lies outside what we know: guess randomly
            return density_matrix(haar_state(self.d, self.rng))
        return density_matrix(guess / norm)


def attack_acceptance_rate(attacker, crps, shots, threshold, trials=1000, rng=None):
    """Run verify many times against an attacker. Returns (acceptance rate, mean score)."""
    
    rng = np.random.default_rng(rng)
    accepted_count = 0
    scores = []
    for _ in range(trials):
        accepted, score = verify(attacker, crps, shots, threshold, rng=rng)
        accepted_count += accepted      # True counts as 1, False as 0
        scores.append(score)
    return accepted_count / trials, float(np.mean(scores))


def random_guess_p0(d):
    """Average swap-test pass probability of a random guess: (1 + 1/d)/2."""
    return (1 + 1 / d) / 2


def subspace_p0(d, k):
    """Average pass probability of the subspace attack with k learned directions (k >= 1): (1 + k/d)/2."""
    return (1 + k / d) / 2