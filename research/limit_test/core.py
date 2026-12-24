"""Python side of the solver: ctypes calls and the two-sided solution."""
import ctypes, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, 'solve.so'))
D, B, I = (np.ctypeslib.ndpointer(t, flags='C') for t in (np.float64, np.uint8, np.int32))
lib.sweep.argtypes = [I, D, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, D]
lib.sweep.restype = ctypes.c_double
lib.check.argtypes = [I, D, D, D, ctypes.c_void_p]; lib.check.restype = None
def pack(q, M): return np.array([M, *q[:4], *(-1 if K is None else K for K in q[4:])], np.int32)
def shape(q, M): return (M+1, M+1, (q[4] or 0)+1, (q[5] or 0)+1)
def sweep(q, M, V, n=1, mode=0, lam=1.0, smin=0, smax=None, pin=None, down=0):
    b = np.zeros(1)
    e = lib.sweep(pack(q, M), V, None if pin is None else pin.ctypes.data, n, mode, lam, smin, 2*M if smax is None else smax, down, b)
    return e, b[0]
def check(q, M, V, pol=False):
    g, r = np.zeros_like(V), np.zeros_like(V); p = np.zeros(V.shape+(10,)) if pol else None
    lib.check(pack(q, M), V, g, r, p.ctypes.data if pol else None)
    return (g, r, p) if pol else (g, r)
def pins(q, M):
    """Known values at energies (0,0) and (1,1), for all counter runs. Returns (mask, V). Say that a player has a free counter if
    d=0 and K is not 0. At (0,0) both can only charge, which leads to (1,1) with both runs at 0. Let X be the weak attack if
    c1,c2>=2, and the top attack if c1=c2=1. At (1,1) an attack X wins unless it meets X or the counter to X.
    (i) Neither has a free counter, and c1,c2>=2 or c1=c2=1: V=0. If both spend their unit, the state is (0,0) again. So by playing
        X at (1,1) each player can force a win or endless play.
    (ii) Only player 2 has a free counter, and c1>=2 or c1=c2=1: V=-1. (If c1>=2, let X be the weak attack.) At (1,1) player 2 plays X,
        but the counter to X with probability eps if his run allows it, which it does after (0,0). If player 1 charges or plays
        another attack, he loses with probability at least 1-eps. If he plays X or pays 1 for a counter, the next state is (0,0), or,
        when player 2 countered, (0,1), where player 1 can only charge and loses to the weak attack. So in the end he loses with
        probability at least 1-eps, for every eps>0. The mirror case gives V=1."""
    p, V = np.zeros(shape(q, M), np.uint8), np.zeros(shape(q, M))
    f1, f2 = (q[1] == 0 and q[4] != 0), (q[3] == 0 and q[5] != 0)
    ones = q[0] == q[2] == 1
    v = (0 if not f1 and not f2 and (ones or min(q[0], q[2]) >= 2) else -1 if f2 and not f1 and (ones or q[0] >= 2) else
         1 if f1 and not f2 and (ones or q[2] >= 2) else None)
    if v is not None: p[0, 0] = p[1, 1] = 1; V[0, 0] = V[1, 1] = v
    return p, V
def band(M):
    n, m = np.mgrid[:M+1, :M+1]; return abs(n+m-M) <= 1
def two_sided(q, M, tol=1e-9, nmax=4000, start=None, modes=(0, 0), lam=1.0):
    """Upper and lower bounds on V, iterated from +1 and -1 (known states set to their value) until the band is closed or both stop moving.
    Every iterate is a bound: from +1 it is the value of a game cut off after some rounds with the rest counted as a win."""
    p, known = pins(q, M); k = band(M)
    U, L = start if start else (np.where(p, known, 1.), np.where(p, known, -1.))
    for t in range(1, nmax+1):
        eu, el = sweep(q, M, U, mode=modes[0], lam=lam, pin=p)[0], sweep(q, M, L, mode=modes[1], lam=lam, pin=p)[0]
        if (U-L)[k].max() < tol and max(eu, el) < 1e-10 or max(eu, el) < 1e-14: break
    return U, L, t, max(eu, el)
def squeeze(q, M, U, L, lam, **k):
    """Tighter bounds when the two sides do not meet (Everett 1957). The largest w with w = lam*val(w) where positive and
    w = val(w) where negative is a lower bound on the value, and it tends to the value as lam -> 1. It is found by going down from
    U. The mirror image going up from L is an upper bound. Returns (upper, lower, sweeps, last change)."""
    a, b, t, e = two_sided(q, M, start=(L.copy(), U.copy()), modes=(3, 2), lam=lam, **k)
    return np.minimum(a, U), np.maximum(b, L), t, e
