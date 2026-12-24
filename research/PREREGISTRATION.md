# Frozen test of the general energy-share law

Written 2026-12-24, before any run on the settings below. Do not edit; put deviations in the results file.

**Game.** Two players hold integer energy (n, m). Each round both choose at once: Charge (+1 energy), a weak
attack (cost 1), a top attack (cost c_i), or a counter to one named attack (flat cost d_i; a counter is available
only against an attack the opponent can afford). An unanswered attack wins. The top attack beats the weak one.
Equal attacks cancel. A counter stops only the attack it names. Endless play counts as one half each. Energy cap M.

**Claim under test (C2).** Let e_i = min(d_i, c_i), A = c_2 n - e_1 m, B = c_1 m - e_2 n. Unless d_1 >= c_1 and
d_2 >= c_2, player 1's win probability tends to clip(A/(A+B), 0, 1) as stocks grow.

**Known history.** The formula was changed once, from d_i to e_i, after the first version failed. Settings used
before this file are therefore excluded: every tuple appearing in the earlier scripts hat.py, asym.py, cert3.py and
abl.py, and the equal-cost pairs (3,1),(3,2),(4,1),(4,2),(4,3),(2,1),(3,3),(3,4) with c_1=c_2, d_1=d_2.

**Settings.** numpy default_rng(20261224); draw (c1,d1,c2,d2) with c in 1..6 and d in 0..6 by
`rng.integers([1,0,1,0],[7,7,7,7])`; skip duplicates, excluded tuples, and tuples with d1>=c1 and d2>=c2; keep the first 40.

**Measurement.** Stocks M = 60, 120, 240. Error E(M) = max over states with M-1 <= n+m <= M+1 of
|solved win probability - law|. Solver written from the rules without reading the earlier solver, with the duality
gap recorded at every state. States with a gap above 1e-6 are re-solved, never dropped silently.

**Decision rule.**
- Supported: E(60) > E(120) > E(240) in all 40 settings, and the median of E(240)/E(120) is below 0.75.
- Falsified as stated: any setting with E(240)/E(120) > 0.9 that survives re-solving with a second method.
- Otherwise: inconclusive. All 40 settings are reported in every case.
