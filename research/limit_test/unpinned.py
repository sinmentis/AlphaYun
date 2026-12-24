"""Added after the review. Checks the values that core.py holds fixed (function pins) at a small stock, without using them.
The game is first solved with discount factor 1-1e-6 from a start at 0. Then sweeps of mode 2 lead to a lower bound on the value and
sweeps of mode 3 to an upper bound (Everett 1957, see core.squeeze). An iterate is a bound only once it has stopped moving, so the last
change is printed too. All numbers are win probabilities. usage: unpinned.py [setting ...]"""
import json, os, sys
import numpy as np, core
S = [tuple(q) for q in json.load(open(os.path.join(core.HERE, 'settings.json')))]; M = 10
for i in map(int, sys.argv[1:] or range(24)):
    q = S[i]
    if not core.pins(q, M)[0].any(): print(i, q, 'nothing is held fixed'); continue
    X = sum(core.two_sided(q, M, tol=1e-12)[:2])/2; V = np.zeros(core.shape(q, M)); o = []; t = 0
    core.sweep(q, M, V, 1000, mode=1, lam=1-1e-6); lo, up = V.copy(), V.copy()
    for n in (1000, 9000, 90000):
        e = [core.sweep(q, M, W, n, mode=k, lam=1-1e-8)[0]/2 for W, k in ((lo, 2), (up, 3))]; t += n
        o.append('%d sweeps %.1e %.1e (last change %.0e %.0e)' % (t, abs(lo-X).max()/2, abs(up-X).max()/2, *e))
        if max(e) < 1e-13: break
    print(i, q, 'largest distance of lower and upper side from the pinned solution:', '; '.join(o), flush=True)
