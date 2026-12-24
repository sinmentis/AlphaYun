"""Post hoc, outside the frozen rule (added after refereeing).
(1) Which of the 40 settings are the same game?  (2) How small an error in the law would the frozen rule have caught?

Same game: if d_i >= c_i, player i never needs a counter, so d_i can be replaced by any other value >= c_i.
Proof. In the discounted game the values of T^k(0) are nondecreasing in n and nonincreasing in m (induction on k: with
one more unit, copy the poorer self's play; the only new replies are counters to an attack never made, and the opponent
does at least as well by charging instead). Whenever a counter is available so is the top attack, which costs no more
and does at least as well against every reply: it wins or cancels wherever the counter stops or meets nothing. So
both counters can be deleted without changing any discounted value, nor the limit as the discount goes to 1, which is
the value of the game. What is left does not depend on d_i."""
import csv, glob, sys
sys.dont_write_bytecode = True
from lib import *
from settings import settings, excluded
Q = settings(); D = {(int(r["idx"]), int(r["M"])): float(r["E_max"]) for r in csv.DictReader(open(f"{HERE}/results.csv"))}
def canon(q): a = (q[0], min(q[0],q[1])); b = (q[2], min(q[2],q[3])); return min(a+b, b+a)      # also up to player swap
def load(k, M): return np.load(glob.glob(f"{HERE}/states/M{M}_{k:02d}_*.npz")[0])["P"].astype(float)
def rule(E):   # E: array settings x (60,120,240); the frozen rule, returns verdict, number decreasing, median and max ratio
    r = E[:,2]/E[:,1]; d = int(((E[:,0] > E[:,1]) & (E[:,1] > E[:,2])).sum())
    return ("FALSIFIED" if (r > .9).any() else "SUPPORTED" if d == len(E) and np.median(r) < .75 else "INCONCLUSIVE"), d, np.median(r), r.max()

groups = {}
for q in excluded(): groups.setdefault(canon(q), []).append(("excluded", q))
for q in Q: groups.setdefault(canon(q), []).append(("kept", q))
print("== same game under two names (d_i >= c_i interchangeable, or players swapped)")
drop = []
for v in groups.values():
    kept = [q for s, q in v if s == "kept"]; old = [q for s, q in v if s == "excluded"]
    if kept and len(v) > 1: print("  kept", kept, "excluded", old); drop += kept if old else kept[1:]
new = [k for k, q in enumerate(Q) if q not in drop]; E = np.array([[D[k,M] for M in (60,120,240)] for k in range(40)])
print("  distinct games not seen before: %d" % len(new))
i, j = Q.index((3,6,3,1)), Q.index((3,5,3,1)); print("  (3,6,3,1) against (3,5,3,1): max |P difference|, all states, caps 60/120/240:", *("%.1e" % np.abs(load(i,M)-load(j,M)).max() for M in (60,120,240)))
def fresh(M, q): hi, lo = start(M, q); hi, lo, _, w = bracket(M, q, tol=1e-12, maxit=3000, hi=hi, lo=lo); return (1+(hi+lo)/2)/2
print("  (1,3,5,4) against excluded (1,5,5,4), cap 60: max |P difference| %.1e" % np.abs(fresh(60,(1,3,5,4))-fresh(60,(1,5,5,4))).max())
print("  frozen rule on all 40:          %s decreasing %d median %.4f max %.4f" % rule(E))
print("  same criteria on the %d:        %s decreasing %d median %.4f max %.4f" % (len(new), *rule(E[new])))

print("== power: the frozen rule applied to wrong laws, odds A/B replaced by exp(shift)*(A/B)^power")
print("   sup|change| = largest change of the law in win probability; last column: settings with E480/E240 > 0.9 (not part of the rule)")
P = {(k,M): load(k,M) for k in range(40) for M in (60,120,240,480)}; geo = {M: (grid(M), shell(M)) for M in (60,120,240,480)}
def test(g, h):
    F = np.zeros((40,4)); x = np.linspace(1e-4, 1-1e-4, 9999); f = lambda p: 1/(1+np.exp(-h)*((1-p)/p)**g)
    for k, q in enumerate(Q):
        for c, M in enumerate((60,120,240,480)):
            (n,m), s = geo[M]; p = law(q, n[s], m[s]).copy(); z = (p > 0) & (p < 1); p[z] = f(p[z]); F[k,c] = np.abs(P[k,M][s]-p).max()
    v = rule(F[:,:3]); print("   power %.2f shift %+.2f sup|change| %.4f  %-12s decreasing %2d median %.3f max %.3f | ratio>0.9: %2d | E480/E240>0.9: %2d"
        % (g, h, np.abs(f(x)-x).max(), v[0], v[1], v[2], v[3], (F[:,2] > .9*F[:,1]).sum(), (F[:,3] > .9*F[:,2]).sum()), flush=True)
test(1, 0)
for g in (.9,.95,.97,.98,.99,1.01,1.02,1.03,1.05,1.1): test(g, 0)
for h in (.02,.05,.07,.1,.2): test(1, h); test(1, -h)
