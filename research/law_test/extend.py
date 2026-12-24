"""Supplement, outside the frozen rule: larger stocks for one setting. Usage: extend.py c1 d1 c2 d2 M..."""
import sys; sys.dont_write_bytecode = True
from lib import *
q = tuple(int(a) for a in sys.argv[1:5])
for M in map(int, sys.argv[5:]):
    hi, lo = start(M, q); hi, lo, it, w = bracket(M, q, tol=1e-11, maxit=3000, hi=hi, lo=lo); P = (1+(hi+lo)/2)/2
    for h in ([M//4, M//2, M] if M > 480 else [M]):
        n, m = grid(M); s = np.abs(n+m-h) <= 1; e = np.where(s, np.abs(P-law(q,n,m)), 0); i = e.argmax()
        print(q, "cap %d stock %d E_max %.5f E_mean %.5f stock*E %.2f worst (%d,%d) P %.4f law %.4f bracket %.0e sweeps %d" % (M, h, e.max(), e[s].mean(), h*e.max(), n[i], m[i], P[i], law(q,n,m)[i], w/2, it), flush=True)
