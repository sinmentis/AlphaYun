"""Apply the frozen decision rule to results.csv and write decision.csv."""
import csv, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(f"{H}/results.csv"))); T = {}
for r in R: T.setdefault((int(r["idx"]), *(int(r[c]) for c in ("c1","d1","c2","d2"))), {})[int(r["M"])] = (float(r["E_max"]), float(r["E_mean"]))
rows = []
for k, e in sorted(T.items()):
    a, b, c = (e[M][0] for M in (60,120,240)); rows.append([*k, a, b, c, b/a, c/b, e[240][1]/e[120][1], a > b > c, c/b > .9])
    print("%2d c1=%d d1=%d c2=%d d2=%d  E %.4f %.4f %.4f  ratios %.3f %.3f  mean-ratio %.3f %s%s" % (*rows[-1][:11], "" if rows[-1][11] else "NOT-DECREASING ", "RATIO>0.9" if rows[-1][12] else ""))
rt = np.array([r[9] for r in rows]); dec = sum(r[11] for r in rows); bad = [r[:5] for r in rows if r[12]]
print("settings %d, decreasing %d, median E240/E120 %.4f (min %.3f max %.3f), ratio>0.9: %s" % (len(rows), dec, np.median(rt), rt.min(), rt.max(), bad))
verdict = "FALSIFIED if a second method confirms" if bad else "SUPPORTED" if dec == 40 and len(rows) == 40 and np.median(rt) < .75 else "INCONCLUSIVE"
print("Verdict under the frozen rule:", verdict)
with open(f"{H}/decision.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("idx c1 d1 c2 d2 E60 E120 E240 E120_over_E60 E240_over_E120 meanE240_over_meanE120 decreasing ratio_gt_0.9".split()); w.writerows(rows); w.writerow(["verdict", verdict, "median_E240_over_E120", np.median(rt), "decreasing", dec])
notes = ["Deviations and clarifications (the frozen text leaves these open):",
 "cap M is per player; both counters of player i cost d_i; states are 0<=n,m<=M with |n+m-M|<=1",
 "where A+B=0 the law is read as its limit (1 if A>0, 0 if A<0); at most 2 shell states in 21 settings, error there 0",
 "a first full run was stopped before its results were read: the matrix-game routine lost accuracy (stage gaps up to 1.6e-4) on near-degenerate stages; it was given an exact support-enumeration fallback and all 120 cases were run afresh",
 "a two-sided start from +1/-1 closes quickly in 6 settings, slowly (about 1/sweeps) in 18 settings with one free counter, and never in 16 of the 21 settings where both counters cost energy, because the one-round equation has several solutions there; certified safe-set and hide-or-run starts were used instead (lib.py start)",
 "while the solver was being timed, E(30) and E(60) of settings 0, 2, 12 and 27 were printed; nothing about the settings or the rule was changed afterwards",
 "no state had a gap above 1e-6, so none was re-solved; no ratio exceeded 0.9, so no second method was triggered",
 "timing: PREREGISTRATION.md is not committed to git. That it came first rests on file timestamps only (13:49:01, before every file in this folder; sha1 2cebdee4652c5aabc69c53969db6f6d27fa5d4e9). The stopped first run and the timing peek are self-reported and cannot be checked from outside",
 "the 40 settings are 38 new games: a counter costing at least the top attack is never needed (proof in robust.py), so (3,6,3,1) and (3,5,3,1) are one game, and (1,3,5,4) is the same game as the excluded (1,5,5,4). The frozen exclusion rule works on tuples and was followed. On the 38 the criteria still hold, median 0.5208, maximum 0.6699",
 "power (post hoc, robust.py): the rule cannot tell the law from close wrong laws. It still returns SUPPORTED when the odds A/B are raised to a power from 0.95 to 1.02 or shifted by -0.05 or +/-0.02 in log odds, that is for changes of up to 0.0125 in win probability; it rejects powers 0.90, 1.03, 1.05 and 1.10 and shifts +0.05, +/-0.07, +/-0.10 and +/-0.20. SUPPORTED therefore does not mean the law is exact"]
with open(f"{H}/decision.csv", "a", newline="") as f:
    w = csv.writer(f)
    for t in notes: w.writerow(["note", t])
