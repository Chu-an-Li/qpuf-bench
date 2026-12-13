# qpuf-bench

A small NumPy simulator for quantum physical unclonable function (QPUF)
authentication: Haar-random unitaries, swap-test verification under noise,
and simple forging attacks. Every module is checked against known analytic results.

This is a self-study project to learn how QPUF protocols work.


## The protocol in one paragraph

A QPUF is modelled as a secret Haar-random unitary $U$ on $\mathbb{C}^d$.
In a trusted **enrollment** phase the verifier sends random challenge states
$|\phi_i\rangle$ and stores the pairs $(|\phi_i\rangle, |\psi_i\rangle = U|\phi_i\rangle)$.
To **verify** a device, the verifier picks a stored pair, sends $|\phi_i\rangle$,
gets back a state $\rho$, and runs a swap test of $\rho$ against $|\psi_i\rangle$:

$$P(0) = \tfrac12 + \tfrac12\,\langle\psi_i|\rho|\psi_i\rangle .$$

After `shots` repetitions the fraction of 0 outcomes is the score, and the device
is accepted if the score is at least a threshold $t$.

## Analytic values the code is tested against

| Prover | Mean $P(0)$ |
|---|---|
| Honest device, depolarizing noise $p$ | $1 - \tfrac{p}{2}\left(1 - \tfrac1d\right)$ |
| Random guess (Haar-random state) | $\tfrac12\left(1 + \tfrac1d\right)$ |
| Subspace attacker that learned $U$ on $k$ basis states | $\tfrac12\left(1 + \tfrac{k}{d}\right)$ |

The honest false rejection rate is a binomial tail,
$\mathrm{FRR} = \Pr[\mathrm{Bin}(N, P_0) < tN]$ with $N$ = shots.

## Results

All figures use $d = 4$ and 50 enrolled pairs. They are made by the scripts in
`experiments/` and shown step by step in [`demo.ipynb`](demo.ipynb).

**Acceptance vs threshold** ($N = 100$ shots, $p = 0.1$).
The honest device ($P_0 \approx 0.96$) is accepted almost always up to $t \approx 0.9$,
while the random guesser ($0.625$) and the $k = 2$ subspace attacker ($0.75$) fall off much earlier.
Any threshold around $0.85$–$0.9$ separates them.

![acceptance vs threshold](figures/accept_vs_threshold.png)

**Acceptance vs shots** ($t = 0.85$, $p = 0.1$).
With few shots attackers get lucky. With more shots
the honest rate goes to 1 and the analytic curve (dashed) matches the simulation.
The attackers do not go to 0: their overlap with the true response is itself random,
so some challenges are accepted even with infinite shots. For the random guess this
plateau is $(2 - 2t)^{d-1}$ (dotted line).

![acceptance vs shots](figures/accept_vs_shots.png)

**Honest acceptance vs noise** ($N = 100$).
Lines are $1 - \mathrm{FRR}$ from the binomial formula, dots are simulation.
The dotted lines mark the noise $p^*$ at which $P_0 = t$; beyond it the honest device is mostly rejected.

![acceptance vs noise](figures/accept_vs_noise.png)

## Install and run

```bash
git clone https://github.com/Chu-an-Li/qpuf-bench.git
cd qpuf-bench
pip install -r requirements.txt

python -m pytest                          # run the tests
python -m experiments.accept_vs_threshold # remake a figure in figures/
```

Short example:

```python
from mini_qpuf.qpuf import QPUF, enroll, verify
from mini_qpuf.noise import depolarizing_kraus

puf = QPUF(d=4, rng=0)
crps = enroll(puf, n_crps=50, rng=1)
accepted, score = verify(puf, crps, shots=100, threshold=0.85,
                         kraus_ops=depolarizing_kraus(0.1, 4), rng=2)
```

## Layout

```
mini_qpuf/
  haar.py        Haar-random unitaries and states
  states.py      density matrices, purity, fidelity
  noise.py       Kraus channels: depolarizing, amplitude damping
  swap_test.py   swap test: analytic formula, circuit simulation, shot sampling
  qpuf.py        QPUF device, enroll, verify, false rejection rate
  attacks.py     random-guess and subspace-learning attackers
experiments/     scripts that make the figures
tests/           pytest tests against the analytic values above
demo.ipynb       walkthrough notebook
```

## Limitations

The QPUF is an ideal Haar-random unitary, so it is a model of the protocol,
not of any physical device. Only single-copy, single-challenge verification is simulated,
and amplitude damping is implemented for qubits ($d = 2$) only.
