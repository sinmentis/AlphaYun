"""Proposition 3' with limits on counters: random rules solved with src/model/exact.py. The richer player must win.
Run from this folder: OMP_NUM_THREADS=1 python check_prop3.py [seed] [rules]   (a few seconds)"""
import sys; sys.path.insert(0, "../..")
import numpy as np
from src.model.env import Rule
from src.model.exact import solve

seed, rules = (list(map(int, sys.argv[1:])) + [5, 150][len(sys.argv) - 1:])[:2]
rng = np.random.default_rng(seed)
limits = [None, 0, 1, 2, 3]
states = cheap = 0; worst = 0.
for _ in range(rules):
    L = int(rng.integers(1, 4)); a = [int(x) for x in np.sort(rng.integers(1, 6, L))]; cap = int(rng.integers(a[-1], a[-1] + 6))
    d2 = [int(x + rng.integers(0, 3)) for x in a]                 # player 2: each counter costs at least the attack it stops
    d1 = [int(x) for x in rng.integers(0, 6, L)]                  # player 1: anything
    K1, K2 = limits[rng.integers(5)], limits[rng.integers(5)]
    if K2 == 0: d2 = [int(x) for x in rng.integers(0, 6, L)]      # no counter allowed: any cost
    r = Rule(cap, L, 0, attack_cost=a, defence_cost=d1, max_defence=K1, player2=dict(max_defence=K2, defence_cost=d2))
    s = solve(r, strict=False); cheap += any(x < a[-1] for x in d2)
    for i in range(r.n_states):
        n, m, _, _ = r.decode_state(i)
        if n > m: states += 1; worst = max(worst, 1 - s.lower[i])
print("rules", rules, " with a counter of player 2 cheaper than the top attack", cheap, " states with n>m", states,
      " largest shortfall of the lower bound of V from 1: %.1e" % worst)
