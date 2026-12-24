# Results of the frozen test of Law KL

The test is defined in `../PREREGISTRATION_LIMITS.md`. That file was committed to git before any run here.
All errors are in units of win probability. K is a parameter. No value of K, and no energy cap, is special here.

**Note of 24 December 2026.** After this test a proof of the law was written (`../COUNTER_LIMITS.md`, Theorem L). It has been checked by AI only. The verdict of the test does not change. The time of the commit comes from the local clock, so the order of registration and runs is self-reported.

**How to cite this test.** Always give both conditions: "The support condition was met (24 of 24 settings, median ratio 0.529), but the falsification condition was also met, by one setting (ratio 0.921)." At the time of the test the law was a conjecture. "Supported by a frozen test" alone would be false. The stocks 320 and 640 were added after the result and must be labelled so.

## Verdict

**The two conditions of the decision rule both hold, and the frozen file does not say which one wins.**

* *Supported* asks for a falling error in all 24 settings and a median of E(160)/E(80) below 0.75. Both hold: 24 of 24, and the median is 0.529.
* *Falsified as stated* asks for one setting with E(160)/E(80) above 0.9 that survives a second solution method. Setting 0, (c1,d1,c2,d2,K1,K2) = (6,1,1,0,0,5), has the ratio 0.921. The second method gives the same number.

So the law did not pass the frozen test cleanly. We do not call it "supported" without this remark. Read alone, the second condition says "falsified as stated".

**Why the ratio of setting 0 is uneven (seen after the result).** In setting 0 the law lies strictly between 0 and 1 only for 6 < n/m < 36, so player 2 holds little energy wherever the game is open. The state with the largest error is (n,m) = (38,1), (77,2), (156,5) at M = 40, 80, 160: player 2 has 1, 2 or 5 units.
The first two lie just outside that range, where the law is 1, and the third lies inside it. Both counter runs are 0 in the first two. In the third, player 2 has used all 5 of his counters. So the ratio compares states of different kinds, with very small whole numbers of energy. This describes the result. It does not remove it.

**Mean error (a measure chosen after the result).** The mean error of KL over the same states falls twice in all 24 settings. The median of its ratio from M = 80 to 160 is 0.503 and the largest is 0.590. The frozen rule does not use the mean.

**Later evidence, not part of the rule.** At stock 320 the error is smaller than at 160 in all 24 settings. At 640 it is smaller again in all 16 settings solved there. For setting 0 the error is
0.1379, 0.0625, 0.0576, 0.0197, 0.0113 at M = 40, 80, 160, 320, 640. This does not look like an error that stops falling. It suggests that the condition "one ratio above 0.9" is too sharp for a largest error, which moves unevenly from one stock to the next.
This was seen after the result, so it cannot change the verdict.

## All 24 settings

E is the largest error over all states with M-1 <= n+m <= M+1 and all starting runs. E0 takes only states with both runs at 0. "none" means no limit.

| # | c1 d1 c2 d2 | K1 | K2 | E(40) | E(80) | E(160) | E(320) | E(640) | E(160)/E(80) | E0(40) | E0(80) | E0(160) | mean error at 160 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 1 1 0 | 0 | 5 | 0.1379 | 0.0625 | 0.0576 | 0.0197 | 0.0113 | 0.921 | 0.1379 | 0.0625 | 0.0345 | 0.0013 |
| 1 | 3 2 6 5 | none | 1 | 0.1956 | 0.1461 | 0.0564 | 0.0307 | 0.0204 | 0.386 | 0.1956 | 0.1461 | 0.0564 | 0.0031 |
| 2 | 4 1 2 2 | 2 | 1 | 0.1222 | 0.0667 | 0.0482 | 0.0242 | 0.0141 | 0.724 | 0.1222 | 0.0667 | 0.0482 | 0.0021 |
| 3 | 5 0 6 0 | 4 | none | 0.1899 | 0.0987 | 0.0587 | 0.0308 |  | 0.595 | 0.1091 | 0.0533 | 0.0270 | 0.0101 |
| 4 | 3 5 5 2 | 5 | 5 | 0.1667 | 0.1069 | 0.0530 | 0.0298 |  | 0.495 | 0.1429 | 0.0942 | 0.0530 | 0.0025 |
| 5 | 5 0 5 0 | 2 | 5 | 0.1673 | 0.0879 | 0.0510 | 0.0265 |  | 0.580 | 0.0799 | 0.0445 | 0.0236 | 0.0064 |
| 6 | 6 4 2 3 | 5 | 3 | 0.2857 | 0.1781 | 0.0831 | 0.0695 | 0.0336 | 0.467 | 0.2857 | 0.1781 | 0.0831 | 0.0019 |
| 7 | 1 0 4 1 | none | 2 | 0.0483 | 0.0136 | 0.0108 | 0.0062 | 0.0030 | 0.796 | 0.0344 | 0.0136 | 0.0108 | 0.0009 |
| 8 | 6 3 2 0 | 0 | 4 | 0.1878 | 0.1272 | 0.0661 | 0.0358 | 0.0187 | 0.520 | 0.1096 | 0.0685 | 0.0476 | 0.0040 |
| 9 | 1 1 6 3 | 2 | 4 | 0.1666 | 0.0833 | 0.0435 | 0.0281 | 0.0147 | 0.522 | 0.1189 | 0.0733 | 0.0422 | 0.0013 |
| 10 | 2 0 3 6 | 2 | 1 | 0.1087 | 0.0549 | 0.0362 | 0.0209 | 0.0103 | 0.660 | 0.0881 | 0.0520 | 0.0362 | 0.0023 |
| 11 | 3 4 6 0 | 4 | 4 | 0.1860 | 0.0926 | 0.0463 | 0.0227 |  | 0.500 | 0.1051 | 0.0815 | 0.0434 | 0.0050 |
| 12 | 5 4 5 0 | 3 | 1 | 0.1567 | 0.1036 | 0.0460 | 0.0266 | 0.0124 | 0.444 | 0.0836 | 0.0844 | 0.0377 | 0.0033 |
| 13 | 6 1 4 4 | 1 | 0 | 0.2203 | 0.1579 | 0.0660 | 0.0415 | 0.0212 | 0.418 | 0.1667 | 0.1240 | 0.0629 | 0.0039 |
| 14 | 6 1 6 6 | 1 | 0 | 0.5443 | 0.3333 | 0.1451 | 0.0872 | 0.0421 | 0.435 | 0.2110 | 0.1333 | 0.0797 | 0.0060 |
| 15 | 5 3 2 5 | 4 | 5 | 0.1990 | 0.1436 | 0.0900 | 0.0507 |  | 0.627 | 0.1990 | 0.1436 | 0.0900 | 0.0018 |
| 16 | 5 0 5 2 | 3 | 2 | 0.1509 | 0.1112 | 0.0463 | 0.0233 |  | 0.416 | 0.0572 | 0.0559 | 0.0246 | 0.0041 |
| 17 | 5 4 2 2 | none | 2 | 0.2500 | 0.1333 | 0.0714 | 0.0364 | 0.0185 | 0.536 | 0.2500 | 0.1333 | 0.0714 | 0.0018 |
| 18 | 1 0 5 2 | 5 | none | 0.0835 | 0.0546 | 0.0222 | 0.0135 | 0.0066 | 0.406 | 0.0354 | 0.0335 | 0.0190 | 0.0013 |
| 19 | 4 5 6 3 | none | 4 | 0.2000 | 0.1246 | 0.0744 | 0.0502 | 0.0270 | 0.597 | 0.1667 | 0.1246 | 0.0744 | 0.0025 |
| 20 | 2 6 6 4 | 0 | 1 | 0.4333 | 0.2925 | 0.1607 | 0.1117 | 0.0590 | 0.549 | 0.4333 | 0.2925 | 0.1607 | 0.0018 |
| 21 | 4 0 4 2 | 4 | 1 | 0.1494 | 0.0792 | 0.0404 | 0.0211 |  | 0.510 | 0.0649 | 0.0406 | 0.0237 | 0.0036 |
| 22 | 1 0 1 2 | 1 | 0 | 0.1217 | 0.0654 | 0.0353 | 0.0181 | 0.0092 | 0.540 | 0.1217 | 0.0654 | 0.0353 | 0.0014 |
| 23 | 2 2 6 4 | 1 | 1 | 0.4333 | 0.2925 | 0.1607 | 0.1117 |  | 0.549 | 0.4333 | 0.2925 | 0.1607 | 0.0018 |

Settings 20 and 23 have equal errors at every stock. In both, player 1 has no counter that costs less than his top attack, and everything else that matters to the law is the same. So the test holds 23 different cases, not 24.

Setting 17, (5,4,2,2,none,2), cannot separate the four laws compared below. Player 1 has no limit, and player 2's counter costs as much as his top attack, so K2 drops out of the law. All four laws are then the same formula, with the same errors at every stock.
It still tests that formula. So 22 different cases can tell KL from the wrong laws.

## Power

The same rule was applied to three wrong laws. None of them meets the condition for "supported", and each meets the condition for "falsified".
The falsification condition does not separate KL from the wrong laws, because KL meets it too. Only the support condition does.

| Law | Settings where E falls twice | Median E(160)/E(80) | Settings with ratio above 0.9 | Settings where its E(160) is larger than that of KL |
|---|---|---|---|---|
| KL | 24 of 24 | 0.529 | 1 |  |
| no limits | 13 of 24 | 0.966 | 17 | 23 |
| K+1 | 18 of 24 | 0.878 | 9 | 21 |
| K-1 | 15 of 24 | 0.905 | 13 | 23 |

At M = 160 the law with K+1 has a smaller E than KL in settings 6 and 15 (0.0782 against 0.0831, and 0.0622 against 0.0900). Setting 17 is a tie for all three wrong laws. In every other setting KL has the smaller E.
At the stocks added later, K+1 is still ahead in setting 6 at 320 (0.0509 against 0.0695) but not at 640 (0.0512 against 0.0336), and it is behind in setting 15 at 320 (0.0715 against 0.0507).

The rule applied to E0 instead of E gives "inconclusive" for Law KL: E0 rises from 0.0836 to 0.0844 between M = 40 and 80 in setting 12. The frozen rule uses E, not E0.

## Is the solved number the value of the game?

* *Two-sided bounds.* The solver starts from +1 and from -1. Each iterate from above is an upper bound on the value, and each from below a lower bound. At M <= 160 they agree within 2.5e-10 at every state. The gap from the optimal mixes is at most 5e-14 and the residual at most 7.4e-12. The arithmetic is ordinary double precision.
* *Known states.* Without extra facts the two starts do not always meet. In 21 settings the values at energies (0,0) and (1,1) are proved by hand (`core.py`, function `pins`; the proof was checked once by a second AI reviewer, who found no error, and no person has checked it) and held fixed. Settings 3, 5 and 9 need no such fact.
* *Discount check.* At M = 40 discounted values, started from 0, approach the solved values as the discount factor tends to 1 (`discount.txt`).
* *Second program.* `reference.py` writes the rules again in plain Python and solves stage games with HiGHS. The residual of the stored solutions at 28,800 random states is at most 3.7e-8 on the scale from -1 to 1. It also solves small games of all settings alone (`reference_small_*.txt`).
* *Without the values held fixed* (added after the review). `unpinned.py` solves the 21 settings with fixed values at M = 10 without them, and `unpinned.txt` holds the output. The lower and the upper side both come within 1.0e-4 of the solved values at every state. In 14 of them the distance is at most 4e-8. In the other 7 (8, 10, 11, 12, 16, 21, 22) one side needs many sweeps: it is still moving after 100,000, and ten times as many sweeps make its distance about ten times smaller. The reviewer saw the same slow approach in these 7 settings at M = 14. This is a numerical check at a small stock. For larger stocks the result rests on the hand proof.
* *Check by the reviewer.* A second AI reviewer wrote the rules, the law and the solver again. This agrees with `results.csv` within its rounding (6 decimals) for E, E0 and the mean error of all four laws, in all 24 settings at M = 40, 80, 160, in 8 settings at 320 and in 3 at 640. These runs also held the values at (0,0) and (1,1) fixed in 21 settings. For setting 0 the reviewer also solved without them and found the ratio 0.921 again. That code is not kept in this directory.
* *Setting 0* was solved again in full by `second.py`, with the rules and stage games of `reference.py`, at M = 40, 80, 160 (`second_00_*.txt`). E is 0.137932, 0.062504, 0.057550, so the ratio is 0.921.

## Deviations and remarks

1. The first run used a stage-game solver that lost accuracy in setting 7 (gap 1.4e-4, bounds 3e-5 apart). A second way to solve nearly singular stage games was added to `solve.c`, and everything was run again. No E, E0 or mean error moved by more than 3e-8. The first output is in `first_run/`.
2. `decide.py` first printed "supported" and hid that the other condition also holds. It now reports both. `FROZEN.sha256` lists the files as they were before the first run. `solve.c` and `decide.py` differ from it for these two reasons.
3. The order of these steps, apart from the registration itself, rests on file times only.
4. Earlier solvers were not read. While extracting settings to exclude, the author of this test saw a few lines of driver scripts in `../mechanism/`, among them one line that writes out the payoff of a round, and that they restrict the range of total energy. This solver does not use that restriction.
5. The excluded list also holds games with an extra attack level, which are not the same game. No draw was removed for being on the list.
6. After the review, explanations were added to this file, and `unpinned.py` was added. No setting, law, rule, error value or verdict was changed.

## Files

`settings.py` draws the settings. `run.py M part parts` solves them. `run_more.py` adds stock 640. `decide.py` writes `results.csv`, `decision.json` and `decide.txt`. `results.csv` has one line for each setting, stock and law, with E, E0, mean error, bounds, gap and residual.
The gap and the residual at every state are in `states/`, which is not under version control and is made again by `run.py`.
`unpinned.py` prints the lines of `unpinned.txt`. It takes about ten minutes.
`make_figure.py` draws `fig_limits`. Its label was changed from "Law KL" to "Theorems L and L0" after the proof; the plotted numbers are the same. Its game (top attack cost 2, free counters, equal limits) was solved in earlier work for some K, so the figure is an illustration and not a test.
Compile first: `cc -O3 -march=native -shared -fPIC -o solve.so solve.c -lm`.
