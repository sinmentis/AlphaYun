"""The 24 settings, drawn as PREREGISTRATION_LIMITS.md says. A setting is (c1,d1,c2,d2,K1,K2); K=None means no limit."""
import json, os
import numpy as np
NONE = 6
# Settings with a counter limit found in research/mechanism/ (run_limit.py, run_repair.py, check_limit.py, check_solver.py,
# check_variants.py), as (c, d, K) of each player with c the TOP attack cost. Games with an extra attack level are listed
# too, although they are not the same game: excluding more is the careful side.
SYM = [(2,0,K) for K in (0,1,2,4)] + [(3,0,K) for K in (1,2,4,8)] + [(3,1,2),(1,0,1),(1,0,2),(3,0,2),(1,0,0),(2,0,8)]
PAIR = [((2,1,3),(3,0,1)), ((4,1,2),(3,2,None)), ((2,3,2),(3,0,2)), ((4,0,3),(3,1,1))]
def join(a, b): return (a[0], a[1], b[0], b[1], a[2], b[2])
OLD = {join(a, a) for a in SYM} | {join(a, b) for a, b in PAIR} | {join(b, a) for a, b in PAIR}
def fixed(c, d, K): return d >= c or K == 0       # spending does not depend on p
def draw(n=24, verbose=False):
    rng = np.random.default_rng(20261225); keep, seen, log, i = [], set(), [], 0
    while len(keep) < n:
        c1,d1,c2,d2,k1,k2 = (int(x) for x in rng.integers([1,0,1,0,0,0],[7,7,7,7,7,7])); i += 1
        q = (c1,d1,c2,d2,None if k1==NONE else k1,None if k2==NONE else k2)
        why = ('duplicate' if q in seen else 'solved before' if q in OLD else
               'spending never depends on p' if fixed(c1,d1,q[4]) and fixed(c2,d2,q[5]) else
               'no limit on either side' if q[4] is None and q[5] is None else None)
        seen.add(q)
        if why: log.append((i, q, why))
        else: keep.append(q)
    if verbose:
        print(i, 'draws,', len(log), 'skipped')
        for l in log: print('  draw %d %s: %s' % l)
    return keep
if __name__ == '__main__':
    S = draw(verbose=True)
    for j, q in enumerate(S): print(j, q, 'states at 160:', 161**2*((q[4] or 0)+1)*((q[5] or 0)+1))
    json.dump(S, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settings.json'), 'w'))
