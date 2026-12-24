"""Law KL and the three wrong laws used for the power check, written from PREREGISTRATION_LIMITS.md."""
import math
def f(p, K):
    if K is None: return p
    return 1/(K+1) if p <= 0 else p/(1-(1-p)**(K+1)) if p > 1e-9 else 1/(K+1) + p*K/(2*(K+1))
def S(p, c, d, K):
    x = f(p, K); return c*x + min(c, d)*(1-x)
def law(n, m, q):
    c1,d1,c2,d2,K1,K2 = q
    if n*S(1,c2,d2,K2) <= m*S(0,c1,d1,K1): return 0.0     # n/m <= S1(0)/S2(1)
    if n*S(0,c2,d2,K2) >= m*S(1,c1,d1,K1): return 1.0     # n/m >= S1(1)/S2(0)
    lo, hi = 0.0, 1.0
    for _ in range(60):                                   # S1(P) m - S2(1-P) n rises with P
        p = (lo+hi)/2
        if S(p,c1,d1,K1)*m < S(1-p,c2,d2,K2)*n: lo = p
        else: hi = p
    return (lo+hi)/2
def change(q, g): return q[:4] + tuple(None if K is None else g(K) for K in q[4:])
LAWS = {'KL': lambda q: q,
        'no limits': lambda q: change(q, lambda K: None),
        'K+1': lambda q: change(q, lambda K: K+1),
        'K-1': lambda q: change(q, lambda K: max(K-1, 0))}
