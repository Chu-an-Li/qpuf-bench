"""Acceptance rate vs number of shots, at a fixed threshold."""
import os
import numpy as np
import matplotlib.pyplot as plt

from mini_qpuf.noise import depolarizing_kraus
from mini_qpuf.qpuf import frr_analytic
from experiments.common import make_setup, collect_scores

d, p, threshold, trials = 4, 0.1, 0.85, 2000
shots_list = [1, 2, 5, 10, 20, 50, 100, 200, 500]
crps, provers, rng = make_setup(d)
noise = depolarizing_kraus(p, d)

fig, ax = plt.subplots()
for name, prover in provers.items():
    kraus = noise if name == "honest" else None
    rates = []
    for shots in shots_list:
        scores = collect_scores(prover, crps, shots, trials, kraus, rng)
        rates.append(np.mean(scores >= threshold))
    ax.plot(shots_list, rates, "o-", label=name)

honest_exact = [1 - frr_analytic(d, p, n, threshold) for n in shots_list]
ax.plot(shots_list, honest_exact, "k--", label="honest (analytic)")

plateau = (2 - 2 * threshold) ** (d - 1)
ax.axhline(plateau, color="gray", linestyle=":", label="random guess, infinite shots")

ax.set_xscale("log")
ax.set_xlabel("shots")
ax.set_ylabel("acceptance rate")
ax.set_title(f"d={d}, threshold={threshold}, depolarizing p={p}")
ax.legend()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/accept_vs_shots.png", dpi=150)