"""Checks on the frozen-test solution (run after run.py). Prints one block per check.
All widths and differences are printed in win-probability units P = (1+V)/2, i.e. half the difference in V."""
import csv, glob, sys, time
sys.dont_write_bytecode = True
from lib import *
from settings import settings
from scipy.optimize import linprog
Q = settings(); part = sys.argv[1]
def solve(M, q, tol=1e-12): hi, lo = start(M, q); hi, lo, it, w = bracket(M, q, tol=tol, maxit=3000, hi=hi, lo=lo); return (hi+lo)/2, w

if part == "plain":      # raw +1/-1 starts: no safe sets, no lemma
    M = 60
    for q in Q:
        V, w = solve(M, q); hi, lo, it, wr = bracket(M, q, tol=1e-9, maxit=3000); d = hi-lo; s = shell(M)
        print(q, "raw width all %.1e shell %.1e sweeps %d" % (wr/2, d[s].max()/2, it), "certified value inside raw bracket:", bool((V <= hi+1e-11).all() and (V >= lo-1e-11).all()), "| lower end off by %.1e, upper end by %.1e" % (np.abs(lo-V).max()/2, np.abs(hi-V).max()/2), flush=True)
if part == "rate":       # how fast the raw bracket closes with one free counter
    for q in Q:
        if q[1]*q[3] == 0: print(q, "raw width x sweeps at 750, 1500, 3000:", *("%.2f" % (T*bracket(40, q, tol=1e-9, maxit=T)[3]/2) for T in (750,1500,3000)), flush=True)
if part == "discount":   # value of the game that stops (payoff 0) with probability 1-g each round; T_g(V)=T(gV)
    M = 30
    for q in Q:
        V, _ = solve(M, q); s = shell(M); U = np.zeros_like(V); out = []; er = []
        for g in (.9,.99,.999,.9999):
            for it in range(10**6):
                a, b = tbounds(M, q, g*U); W = (a+b)/2; e = np.abs(W-U).max(); U = W
                if e*g/(1-g) < 1e-6: break
            er.append(np.abs(U-V).max()/2); out.append("g=%g: all %.1e shell %.1e (it %d)" % (g, er[-1], np.abs(U-V)[s].max()/2, it+1))
        print(q, "both costly" if q[1]*q[3] else "one free   ", " | ".join(out), "| order in 1-g over the last step %.2f" % np.log10(er[-2]/er[-1]), flush=True)
if part == "lp":         # independent statement of the rules + HiGHS, random states
    def moves(e, opp, c, d, copp):
        L_ = [("charge",)]
        if e >= 1: L_.append(("hit","weak"))
        if e >= c: L_.append(("hit","top"))
        if e >= d: L_ += [("stop",k) for k,p in (("weak",1),("top",copp)) if opp >= p]
        return L_
    def left(e, mv, c, d, M): return min(M, e+1) if mv[0]=="charge" else e-({"weak":1,"top":c}[mv[1]] if mv[0]=="hit" else d)
    def hits(a, b):  # does a's attack land on b (b's own attack aside)?
        return a[0]=="hit" and b != ("stop",a[1]) and not (b[0]=="hit" and (b[1]==a[1] or b[1]=="top"))
    rng = np.random.default_rng(1); worst = 0; cnt = 0
    for M, k in ((60,40),(240,40)):
        for q in Q:
            c1,d1,c2,d2 = q; V, _ = solve(M, q); G = V.reshape(M+1,M+1)
            for z in range(k):
                if z < k//2: n = int(rng.integers(0,M+1)); m = M-n
                else: n, m = (int(v) for v in rng.integers(0,M+1,2)) if z % 2 else (int(v) for v in rng.integers(0,9,2))
                R, C = moves(n,m,c1,d1,c2), moves(m,n,c2,d2,c1)
                A = np.array([[1. if hits(a,b) else -1. if hits(b,a) else G[left(n,a,c1,d1,M), left(m,b,c2,d2,M)] for b in C] for a in R])
                r = linprog([0]*len(R)+[-1], A_ub=np.c_[-A.T, np.ones(len(C))], b_ub=np.zeros(len(C)), A_eq=[[1]*len(R)+[0]], b_eq=[1], bounds=[(0,None)]*len(R)+[(None,None)])
                worst = max(worst, abs(-r.fun-G[n,m])/2); cnt += 1
        print("M=%d done; states so far %d; worst |LP value - solver| %.1e" % (M, cnt, worst), flush=True)
if part == "law":        # edge convention, player swap, other caps, and the earlier formula with d_i in place of e_i
    n0 = {}; M = 60; sw = 0; rat = []; old = []; cap = []
    for k, q in enumerate(Q):
        q2 = (q[2],q[3],q[0],q[1]); V, _ = solve(M, q); W, _ = solve(M, q2); sw = max(sw, np.abs(V.reshape(M+1,-1)+W.reshape(M+1,-1).T).max()/2)
        c1,d1,c2,d2 = q; E = {}; Eo = {}; Ec = {}
        for K in (60,120,240):
            P = np.load(glob.glob(f"{HERE}/states/M{K}_{k:02d}_*.npz")[0])["P"].astype(float); n, m = grid(K); s = shell(K)
            z = (c2-min(d2,c2))*n+(c1-min(d1,c1))*m == 0
            if (z & s).any(): n0[q,K] = (int((z&s).sum()), float(np.abs(P-law(q,n,m))[z&s].max()))
            A = c2*n-d1*m; B = c1*m-d2*n
            with np.errstate(all="ignore"): lo_ = np.where((A<=0)&(B<=0), np.nan, np.where(B<=0, 1., np.where(A<=0, 0., A/(A+B))))
            Eo[K] = np.nanmax(np.where(s, np.abs(P-lo_), np.nan)); E[K] = np.abs(P-law(q,n,m))[s].max()
            if K == 240:
                for h in (60,120,240): t = np.abs(n+m-h) <= 1; Ec[h] = np.abs(P-law(q,n,m))[t].max()
        cap.append((Ec[60],E[60],Ec[120],E[120])); r = Eo[240]/Eo[120]
        if (min(d1,c1),min(d2,c2)) != (d1,d2): old.append((q, round(Eo[60],3), round(Eo[120],3), round(Eo[240],3)))
    print("player swap: worst |P(n,m)+P_swapped(m,n)-1| %.1e" % sw)
    print("shell states with A+B=0 (limit convention used): settings", sorted({q for q,_ in n0}), "max error there", max([v[1] for v in n0.values()], default=0), "states", max([v[0] for v in n0.values()], default=0))
    cap = np.array(cap); print("shell 60 and 120 solved with cap 240 instead of 60/120: E ratio (cap240/own cap) shell60 min %.3f max %.3f; shell120 min %.3f max %.3f; decreasing in shell with cap 240: %d/40" % (*(cap[:,0]/cap[:,1])[[(cap[:,0]/cap[:,1]).argmin(),(cap[:,0]/cap[:,1]).argmax()]], *(cap[:,2]/cap[:,3])[[(cap[:,2]/cap[:,3]).argmin(),(cap[:,2]/cap[:,3]).argmax()]], int((cap[:,0]>cap[:,2]).sum())))
    print("first version of the formula (d_i, not min(d_i,c_i)) on the %d settings where they differ, E60/E120/E240:" % len(old))
    for o in old: print("  ", *o)
