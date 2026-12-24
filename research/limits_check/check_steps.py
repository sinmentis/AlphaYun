"""Intermediate bounds of the proof of Theorem L (COUNTER_LIMITS.md, Sections 4 and 5), at the stated constants, 80 digits.
check_stated.py tests the final inequality. Here every step is tested by itself. usage: check_steps.py L|U seed states"""
import sys, random
sys.dont_write_bytecode = True
from kl import *
mode, seed, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(seed); bad = {}; worst = {}; done = 0
def need(name, x, bound):
    r = float(x/bound) if bound else (0. if x <= 0 else 9.); worst[name] = max(worst.get(name, -9), r)
    if x > bound: bad[name] = bad.get(name, 0)+1
def side():
    c = R.randint(1, 6); return c, R.choice([0, 0, R.randint(0, 7), R.randint(0, c)]), R.choice([0, 1, 1, 2, 3, 7, 50, 1000, None] if mode == 'L' else [0, 1, 2, 5, 100, 10**6, 10**13, None])
while done < N:
    try: g = Game(side(), side(), 'log' if mode == 'L' else 'sqrt')
    except AssertionError: continue
    A, B, C = g.p1, g.p2, g.C; run = lambda P: 0 if not P.K else R.choice([0, P.K, P.K-1, R.randint(0, P.K)])
    i, j = run(A), run(B); p = D(repr(R.choice([R.random(), 10**R.uniform(-8, 0), 1-10**R.uniform(-6, 0)])))
    m = int((2**20*C**4*(g.kap if mode == 'L' else 1))*10**R.uniform(-1, 7)); n = int(m*A.S(p)/B.S(1-p))
    for _ in range(4): n = int((m*A.S(p)+g.psi(D(n+m)))/B.S(1-p))
    z = (n, m, i, j)
    if g.win(z): continue
    p = g.root(z)
    if p is None: continue
    done += 1; s = n+m; t = g.t(s); kap = g.kap if mode == 'L' else 1/t; q = B.del_*n+A.del_*m; Q0 = g.Q(z, p)
    sig = lambda w, x: w[0]+w[1]-A.u(w[2], x)/2
    need('E1 slope of penalty', g.dpsi(sig(z, p)), D('.51')*C); need('E2 q against s', D(s), 4*C*D(q)); need('E2 q large', 1000*C*C*kap, D(q))
    need('E3 upper', Q0, D('1.01')*q); need('E3 lower', D(q)/5, Q0); need('E4 right end', 15*C*C/D(q), 1-p)
    need('Lemma 2 bound', n*B.S(Z)-A.c*(m-B.u(j, Z)), D(2*C*C))
    if m < B.c: continue
    for nx, x, i2 in (('T', A.c, 0), ('D', A.d, i+1)):
        if nx == 'D' and (A.plain or i == A.K): continue
        if A.K is None: i2 = 0
        for ny, y, j2 in (('T', B.c, 0), ('D', B.d, j+1)):
            if ny == 'D' and (j == B.K or m < B.d): continue
            if B.K is None: j2 = 0
            w = (n-x, m-y, i2, j2); X = g.Psi(w, p)
            need('|X|', abs(X), D(3*C*C))
            formula = -(x+A.u(i2, p)-A.u(i, p))*B.S(1-p)+(y+B.u(j2, 1-p)-B.u(j, 1-p))*A.S(p)+g.psi(sig(z, p))-g.psi(sig(w, p))
            need('(5.1) exact', abs(X-formula), D(10)**-40)
            if g.win(w): continue
            ph = g.root(w, p); t2 = g.t(w[0]+w[1])
            if ph is None: continue
            xi_Q = X/(ph-p) if abs(ph-p) > D(10)**-45 else Q0
            need('(5.2) shift of the zero', abs(ph-p), 15*C*C/D(q)); need('(5.3) denominator', abs(1/xi_Q-1/Q0), 875*C*C*kap/D(q)**2)
print(mode, seed, 'states', done, 'violations', bad or 0); print('  largest value/bound:', {k: float('%.3g' % v) for k, v in worst.items()})
