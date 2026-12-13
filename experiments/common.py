"""Shared setup for the experiment scripts."""
import numpy as np

from mini_qpuf.qpuf import QPUF, enroll, verify
from mini_qpuf.attacks import RandomGuessAttacker, SubspaceAttacker


def make_setup(d, n_crps=50, k=2, seed=0):
    """Build one PUF, enroll it, and return the CRPs plus the three provers to test."""

    rng = np.random.default_rng(seed)
    puf = QPUF(d, rng)
    crps = enroll(puf, n_crps, rng)
    provers = { # a dictionary: it maps a name to an object. All three objects have a respond method, so verify can use any of them
        "honest": puf,
        "random guess": RandomGuessAttacker(d, rng),
        f"subspace k={k}": SubspaceAttacker(puf, k, rng),
    }
    return crps, provers, rng


def collect_scores(prover, crps, shots, trials, kraus_ops=None, rng=None):
    """Run verify `trials` times and return all the scores as a NumPy array."""
    
    scores = np.empty(trials)
    for t in range(trials):
        _, scores[t] = verify(prover, crps, shots, threshold=0,
                              kraus_ops=kraus_ops, rng=rng)
    return scores