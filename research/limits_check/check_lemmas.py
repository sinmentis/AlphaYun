"""Lemma 1 of COUNTER_LIMITS.md and the bound f(a)-a <= 1/(K+1) in exact rational arithmetic. Written from the text of that file, not from kl.py.
usage: check_lemmas.py [largest limit]"""
import sys
from fractions import Fraction as F
from itertools import product
sys.dont_write_bytecode = True
Kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 14
A = sorted({F(i, 40) for i in range(41)} | {F(1, 10**k) for k in (2, 4, 9)} | {1-F(1, 10**k) for k in (2, 4, 9)})
n = bad = 0; lo, hi, big2, bigu = F(9), F(0), F(0), F(0)
def ok(c, *w):
    global n, bad
    n += 1
    if not c: bad += 1; print('FAILS', *w)
for K, a in product(range(1, Kmax+1), A):
    y = 1-a; w = [y**k for k in range(K+1)]; G = sum(w)
    G1 = sum(k*y**(k-1) for k in range(1, K+1)); G2 = sum(k*(k-1)*y**(k-2) for k in range(2, K+1))
    f = 1/G; f1 = G1/G**2; f2 = 2*G1**2/G**3-G2/G**2; cap = min(F(K+1), 1/a if a else F(K+1))
    ok(F(1, 4) <= f1 <= 1, 'f1', K, a); ok(abs(f2) <= 2*cap, 'f2', K, a); ok(0 <= f-a <= F(1, K+1), 'f-a', K, a)
    lo, hi, big2 = min(lo, f1), max(hi, f1), max(big2, abs(f2)/(2*cap))
    for c, d in ((1, 0), (3, 0), (5, 2), (7, 6)):
        de = c-d; S = d+de*f
        u = [de*sum(w[K-j+1:])/G for j in range(K+1)]
        th = [de*sum(w[:K-j])/G for j in range(K+1)]
        for j in range(K+1):
            ok(0 <= u[j] <= de and 0 <= th[j] <= de, 'range')
            if j < K:
                ok(a*c+y*(d+u[j+1])-u[j] == S, 'mean', K, a, j); ok(S-d-(u[j+1]-u[j]) == a*th[j], 'price D', K, a, j)
                ok(0 <= u[j+1]-u[j] <= de*f, 'step'); ok(0 <= d+u[j+1]-u[j] <= c, 'bracket D')
            else: ok(c-u[K] == S and th[K] == 0, 'mean at limit', K, a)
            ok(c-u[j]-S == y*th[j], 'price T', K, a, j); ok(0 <= c-u[j] <= c, 'bracket T')
            t = sum(w[K-j+1:]); t1 = sum(k*y**(k-1) for k in range(K-j+1, K+1) if k); du = de*(t1/G-t*G1/G**2)
            ok(0 <= du <= de*cap, 'du', K, a, j); bigu = max(bigu, du/(de*cap))
print('exact checks', n, 'failures', bad, "| f' in [%.4f, %.4f]" % (lo, hi), "largest |f''|/bound %.3f" % big2, 'largest |du|/bound %.3f' % bigu)
