"""Acceptance rate vs threshold for the honest device and two attackers."""
import os
import numpy as np
import matplotlib.pyplot as plt

from mini_qpuf.noise import depolarizing_kraus
from experiments.common import make_setup, collect_scores

d, shots, p, trials = 4, 100, 0.1, 2000
crps, provers, rng = make_setup(d)
noise = depolarizing_kraus(p, d)
thresholds = np.linspace(0.5, 1.0, 101)

fig, ax = plt.subplots()
for name, prover in provers.items():
    kraus = noise if name == "honest" else None
    scores = collect_scores(prover, crps, shots, trials, kraus, rng)
    rates = [np.mean(scores >= t) for t in thresholds]
    ax.plot(thresholds, rates, label=name)

ax.set_xlabel("threshold t")
ax.set_ylabel("acceptance rate")
ax.set_title(f"d={d}, shots={shots}, depolarizing p={p}")
ax.legend()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/accept_vs_threshold.png", dpi=150)