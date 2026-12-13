"""Honest acceptance rate vs depolarizing noise, for several thresholds."""
import os
import numpy as np
import matplotlib.pyplot as plt

from mini_qpuf.noise import depolarizing_kraus
from mini_qpuf.qpuf import frr_analytic
from experiments.common import make_setup, collect_scores

d, shots, trials = 4, 100, 1000
p_sim = np.linspace(0, 1, 11)      # noise levels to simulate (dots)
p_fine = np.linspace(0, 1, 201)    # noise levels for the analytic curve (line)
crps, provers, rng = make_setup(d)
honest = provers["honest"]

fig, ax = plt.subplots()
for threshold in [0.7, 0.8, 0.9]:
    sim = []
    for p in p_sim:
        scores = collect_scores(honest, crps, shots, trials, depolarizing_kraus(p, d), rng)
        sim.append(np.mean(scores >= threshold))
    exact = [1 - frr_analytic(d, p, shots, threshold) for p in p_fine]

    line, = ax.plot(p_fine, exact, "-", label=f"t = {threshold}")
    color = line.get_color()
    ax.plot(p_sim, sim, "o", color=color)
    p_crit = 2 * (1 - threshold) / (1 - 1 / d)
    ax.axvline(p_crit, color=color, linestyle=":",
               label="p* (P0 = t)" if threshold == 0.7 else None)

ax.set_xlabel("depolarizing noise p")
ax.set_ylabel("honest acceptance rate")
ax.set_title(f"d={d}, shots={shots}  (lines: analytic, dots: simulated)")
ax.legend()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/accept_vs_noise.png", dpi=150)