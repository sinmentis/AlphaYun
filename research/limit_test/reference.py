"""Second solution method, in plain Python, sharing no code with solve.c: the rules are written out again, stage games are solved by
HiGHS, and the game is iterated with a discount from 0. The value of the game with endless play worth 0 is the limit of the discounted
values as the discount factor lam tends to 1 (Mertens and Neyman 1981). usage: reference.py residual, or reference.py small part nparts"""
import json, os, sys
import numpy as np
from scipy.optimize import linprog
def moves(x, y, r, c, d, K, cy):
    out = [('charge', 0, -1)]
    if x >= 1: out.append(('attack', 1, 1))
    if x >= c: out.append(('attack', 2, c))
    if (K is None or r < K) and x >= d: out += [('counter', w, d) for w, cost in ((1, 1), (2, cy)) if y >= cost]
    return out
def play(state, q, M, u, v):
    """+1, -1 or the next state after player 1's move u and player 2's move v"""
    (n, m, a, b), (c1, d1, c2, d2, K1, K2) = state, q
    def lands(x, y):       # does attack x get past y?
        if x[0] != 'attack': return False
        if y[0] == 'charge': return True
        if y[0] == 'attack': return x[1] > y[1]
        return y[1] != x[1]
    if lands(u, v): return 1.
    if lands(v, u): return -1.
    f = lambda r, z, K: r+1 if z[0] == 'counter' and K is not None else 0
    return (min(M, n-u[2]), min(M, m-v[2]), f(a, u, K1), f(b, v, K2))
def lp(A):
    k, l = A.shape
    r = linprog(np.r_[np.zeros(k), -1.], A_ub=np.c_[-A.T, np.ones(l)], b_ub=np.zeros(l), A_eq=[np.r_[np.ones(k), 0.]], b_eq=[1.],
                bounds=[(0, None)]*k+[(None, None)], method='highs')
    return -r.fun
def stage(state, q, M, V):
    (n, m, a, b), (c1, d1, c2, d2, K1, K2) = state, q
    A = [[play(state, q, M, u, v) for v in moves(m, n, b, c2, d2, K2, c1)] for u in moves(n, m, a, c1, d1, K1, c2)]
    return np.array([[z if isinstance(z, float) else V[z] for z in r] for r in A])
if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); S = [tuple(q) for q in json.load(open(os.path.join(here, 'settings.json')))]
    if sys.argv[1] == 'residual':          # |val(V)-V| at random states of the stored solutions, by the second code
        rng = np.random.default_rng(1)
        for M in (40, 80, 160):
            for i, q in enumerate(S):
                V = np.load(os.path.join(here, 'states', 'M%d_%02d.npz' % (M, i)))['V']; w = 0
                for _ in range(400):
                    s = tuple(int(rng.integers(0, x)) for x in V.shape); w = max(w, abs(lp(stage(s, q, M, V))-V[s]))
                print(M, i, q, 'largest residual at 400 random states %.1e' % w, flush=True)
    else:                                  # whole small games
        from core import two_sided, shape
        for i, q in list(enumerate(S))[int(sys.argv[2])::int(sys.argv[3])]:
            M = max(q[0], q[2])+1; U, L, _, _ = two_sided(q, M); X = (U+L)/2; out = []      # cap: both top attacks can be paid for
            for lam in (.99, .999):
                V = np.zeros(X.shape)      # discounted values are unique, so any start will do. This one uses nothing known
                for t in range(3000):
                    e = 0
                    for s in np.ndindex(V.shape):
                        A = stage(s, q, M, V); lo, hi = A.min(1).max(), A.max(0).min(); v = lam*(lo if lo >= hi else lp(A)); e = max(e, abs(v-V[s])); V[s] = v
                    if e < 1e-8: break
                out.append((lam, t+1, e, abs(V-X).max()))
            print(i, q, "cap", M, 'solver bracket %.0e' % (U-L).max(), ' '.join('lam %g: %d sweeps, last change %.0e, distance to solver %.1e' % o for o in out), flush=True)
