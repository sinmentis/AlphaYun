import ctypes, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); L = ctypes.CDLL(os.path.join(HERE, "solve.so"))
D = np.ctypeslib.ndpointer(np.float64, flags="C"); I = ctypes.c_int
L.bracket.argtypes = [I]*5 + [D, D, ctypes.c_double, I, D]; L.bracket.restype = I
L.stage.argtypes = [I]*5 + [D]*5; L.stage.restype = None
L.sweep.argtypes = [I]*5 + [D, I, I]; L.sweep.restype = ctypes.c_double

def bracket(M, q, tol=2e-7, maxit=10**6, hi=None, lo=None):
    """hi/lo bracket of V=2P-1. Returns hi, lo, sweeps, width (V units)."""
    S = (M+1)**2; hi = np.ones(S) if hi is None else hi; lo = -np.ones(S) if lo is None else lo
    w = np.array([2.0]); it = L.bracket(M, *q, hi, lo, tol, maxit, w); return hi, lo, it, w[0]

def stage(M, q, V):
    S = (M+1)**2; g, r, X, Y = np.zeros(S), np.zeros(S), np.zeros(5*S), np.zeros(5*S)
    L.stage(M, *q, V, g, r, X, Y); return g, r, X.reshape(S,5), Y.reshape(S,5)

def law(q, n, m):
    """clip(A/(A+B),0,1) with e_i=min(d_i,c_i); A+B=(c2-e2)n+(c1-e1)m >= 0. If A+B=0 the limiting value: 1 if A>0, 0 if A<0, 1/2 if A=0."""
    c1, d1, c2, d2 = q; e1, e2 = min(d1,c1), min(d2,c2); A = c2*n-e1*m; B = c1*m-e2*n; s = A+B
    with np.errstate(all="ignore"): p = np.clip(A/s, 0, 1)
    return np.where(s > 0, p, np.where(A > 0, 1.0, np.where(A < 0, 0.0, 0.5)))

def grid(M): return np.divmod(np.arange((M+1)**2), M+1)
def shell(M): n, m = grid(M); return np.abs(n+m-M) <= 1

L.tbounds.argtypes = [I]*5 + [D]*3; L.tbounds.restype = None
Di = np.ctypeslib.ndpointer(np.int32, flags="C"); L.safe.argtypes = [I]*5 + [Di, Di]; L.safe.restype = None

def tbounds(M, q, V):
    a, b = np.zeros((M+1)**2), np.zeros((M+1)**2); L.tbounds(M, *q, V, a, b); return a, b

def start(M, q):
    """Certified starting bracket: lo = 0 where player 1 can surely never lose, else -1; hi mirrored."""
    a, b = np.zeros((M+1)**2, np.int32), np.zeros((M+1)**2, np.int32); L.safe(M, *q, a, b)
    hi, lo = 1.0-b, a-1.0; c1, d1, c2, d2 = q
    # Hide-or-run lemma: d1=0, d2>=1, min(c1,c2)>=2  =>  value exactly 1 at (k,k) for k < min(c1,c2,max(2,d2)).
    # Player 1 plays Weak w.p. 1-eps and the free counter to Weak w.p. eps.  Mirror for player 2 (value -1).
    # Proof: k=1: Charge loses w.p. 1-eps; Weak or the counter to Weak (if d2=1) either returns to (0,0)->(1,1) or,
    # w.p. eps, reaches (1,0), where Weak wins at once.  k>=2: then d2>k, so player 2 can only Charge or play Weak;
    # Weak leads to (k-1,k-1) or, w.p. eps, to (k,k-1), where Weak every round wins surely (player 2 cannot counter).
    # Hence player 1 wins with probability >= 1-eps for every eps>0.  (k=0: both must charge.)  Checked line by line by a
    # second reader.  It needs min(c1,c2)>=2, so it says nothing about settings such as (5,2,1,0).
    K = min(c1, c2, max(2, d2))
    if d1 == 0 and d2 >= 1 and min(c1, c2) >= 2:
        for k in range(K): lo[k*(M+1)+k] = 1.0
    K = min(c1, c2, max(2, d1))
    if d2 == 0 and d1 >= 1 and min(c1, c2) >= 2:
        for k in range(K): hi[k*(M+1)+k] = -1.0
    return hi, lo

import scipy.sparse as sp, scipy.sparse.linalg as sl
def evaluate(M, q, X, Y, beta=1-1e-13):
    """Exact win-minus-loss probability of the stationary pair (X,Y); beta<1 only makes endless classes worth 0."""
    c1, d1, c2, d2 = q; S = (M+1)**2; n, m = grid(M); r = np.zeros(S); R, C, W = [], [], []
    k1, k2 = (-1, 1, c1, d1, d1), (-1, 1, c2, d2, d2)
    for a in range(5):
        for b in range(5):
            p = X[:,a]*Y[:,b]; k = np.nonzero(p)[0]
            if not len(k): continue
            at, bt = a in (1,2), b in (1,2)
            o = np.sign(a-b) if at and bt else (0 if b == a+2 else 1) if at else (0 if a == b+2 else -1) if bt else 0
            if o: r[k] += o*p[k]; continue
            R.append(k); C.append(np.minimum(n[k]-k1[a], M)*(M+1)+np.minimum(m[k]-k2[b], M)); W.append(p[k])
    P = sp.csc_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))), shape=(S, S))
    return sl.splu(sp.identity(S, format="csc")-beta*P).solve(r), P, r

def newton(M, q, V, tol=1e-13, maxit=60, log=None):
    """Strategy iteration (both players): stage-optimal strategies at V, then exact evaluation. Keeps the best residual."""
    best = V; _, r, X, Y = stage(M, q, V); br = r.max()
    for it in range(maxit):
        V = np.clip(evaluate(M, q, X, Y)[0], -1, 1); _, r, X, Y = stage(M, q, V); e = r.max()
        if log is not None: log.append(e)
        if e < br: best, br = V, e
        if e < tol: break
    return best, br, it+1

def certify(M, q, V, delta):
    """Everett test. u=V-delta: Tu>=u everywhere, > where u>0  =>  value >= u.  Mirror for V+delta.
    Returns worst margins (must be >0 where strictness is needed, >=0 elsewhere)."""
    u = V-delta; w = V+delta; lb, _ = tbounds(M, q, u); _, ub = tbounds(M, q, w); a, b = lb-u, w-ub
    return dict(strict_lo=a[u > 0].min(initial=9), weak_lo=a[u <= 0].min(initial=9), strict_hi=b[w < 0].min(initial=9), weak_hi=b[w >= 0].min(initial=9)), a, b
