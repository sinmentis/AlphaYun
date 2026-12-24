# Frozen test of the general law with limits on consecutive counters

Committed to git on 2026-12-24 before any run on the settings below. Do not edit; put deviations in the results file.

**Game.** As in `PREREGISTRATION.md` (charge +1, weak attack cost 1, top attack cost c_i, both counters of player i
cost d_i, a counter stops only the attack it names, endless play counts one half, energy cap M), with one more rule:
player i may play at most K_i counters in a row. K_i may be any whole number, or "none" for no limit. The state holds
both energies and both counter runs.

**Claim under test (Law KL, a conjecture at this time).** Let e_i = min(d_i, c_i),
f_i(p) = p / (1 - (1-p)^(K_i+1)) (f_i(p) = p without a limit, f_i(0) = 1/(K_i+1)), and
S_i(p) = c_i f_i(p) + e_i (1 - f_i(p)). As stocks grow at a fixed share, player 1's win probability tends to the
solution P of n/m = S_1(P)/S_2(1-P), set to 0 if n/m <= S_1(0)/S_2(1) and to 1 if n/m >= S_1(1)/S_2(0).
The counter runs at the start do not matter in the limit.

**Settings.** numpy default_rng(20261225). Each draw is
`c1,d1,c2,d2,k1,k2 = rng.integers([1,0,1,0,0,0],[7,7,7,7,7,7])`, where k = 6 means "none". Skip duplicates, any setting
whose (c1,d1,c2,d2,K1,K2) was solved before in `research/mechanism/`, settings in which neither player's spending depends
on p (for each i: d_i >= c_i or K_i = 0), and settings with no limit on either side. Keep the first 24.

**Measurement.** M = 40, 80, 160. E(M) = largest |solved win probability - law| over all states with
M-1 <= n+m <= M+1 and all legal starting runs. E0(M) is the same with both runs at 0. The solver is written from the rules,
with a duality gap recorded for every state and a check that the fixed point reached is the value of the game.

**Decision rule, applied to E.**
- Supported: E(40) > E(80) > E(160) in all 24 settings and the median of E(160)/E(80) is below 0.75.
- Falsified as stated: any setting with E(160)/E(80) > 0.9 that survives a second solution method.
- Otherwise inconclusive. All settings are reported in every case.

**Power.** The same rule is also applied to three wrong laws: the law without limits, the law with K_i+1 in place of K_i,
and the law with K_i-1 (at least 0) in place of K_i. The result is reported whether or not the rule rejects them.
