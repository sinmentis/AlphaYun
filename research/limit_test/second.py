"""Second solution of one setting at one stock, with the rules and the LP of reference.py: discounted values from a start at 0, states in
order of rising total energy. usage: second.py setting M. Compares with the stored solution."""
import json, os, sys, time
import numpy as np
from reference import stage, lp
here = os.path.dirname(os.path.abspath(__file__)); i, M = int(sys.argv[1]), int(sys.argv[2]); lam = 1-1e-6
q = tuple(json.load(open(os.path.join(here, 'settings.json')))[i]); X = np.load(os.path.join(here, 'states', 'M%d_%02d.npz' % (M, i)))['V']
V = np.zeros(X.shape); order = sorted(np.ndindex(V.shape), key=lambda s: (s[0]+s[1], -s[2]-s[3], s[0])); t0 = time.time()
n, m = np.mgrid[:M+1, :M+1]; k = abs(n+m-M) <= 1
for t in range(40):
    e = 0
    for s in order:
        A = stage(s, q, M, V); lo, hi = A.min(1).max(), A.max(0).min(); v = lam*(lo if lo >= hi else lp(A)); e = max(e, abs(v-V[s])); V[s] = v
    print('setting', i, q, 'M', M, 'sweep', t+1, 'last change %.1e' % e, 'distance to first solver (win probability): band %.1e, all %.1e' % (abs(V-X)[k].max()/2, abs(V-X).max()/2), '%.0fs' % (time.time()-t0), flush=True)
    if e < 1e-7: break
from laws import law
P = (1+V[k])/2; w = np.array([law(int(a), int(b), q) for a, b in zip(n[k], m[k])]); print('E(%d) from this solution: %.6f' % (M, abs(P-w[:, None, None]).max()))
