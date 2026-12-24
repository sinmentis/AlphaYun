"""How much an energy cap changes the solved win probability (COUNTER_LIMITS.md, Section 7).
Uses the solver of ../limit_test, which returns an upper and a lower bound at every state. usage: caps.py part parts
Build ../limit_test/solve.so first (command in ../limit_test/RESULTS.md)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'limit_test'))
from core import *
CAPS, REF = (5, 7, 10, 14, 20, 28, 40, 56, 80), 120
GAMES = [(2,0,2,0,1,1), (2,0,2,0,4,4), (2,0,2,0,None,None), (3,0,3,0,2,2), (3,1,3,1,3,3), (3,1,3,1,None,None), (5,2,4,0,3,5), (6,1,1,0,0,5),
         (4,1,2,2,2,1), (2,0,3,1,7,None), (2,0,2,0,None,4), (6,0,5,0,1,7), (6,2,3,0,None,2)]
def charging(q, M, V):
    """Theorem N: with eta the largest change of P in one round, player 2 never charges where P^2 (1-P) > eta and player 1 never
    where P (1-P)^2 > eta. Compares the optimal mixes found by the solver with this, at every state with cap M."""
    c1, d1, c2, d2, K1, K2 = q; U, L, *_ = two_sided(q, M); P = (U+L)/4+.5; pol = check(q, M, 2*P-1, True)[2]
    n, m, i, j = np.indices(P.shape); eta = np.zeros(P.shape)
    moves = lambda x, r, c, d, K: [(np.minimum(x+1, M), 0*r, x >= 0), (x-1, 0*r, x >= 1), (x-c, 0*r, x >= c), (x-d, 0*r if K is None else np.minimum(r+1, K), (x >= d) & (K is None or r < K))]
    for x, r, ok in moves(n, i, c1, d1, K1):
        for y, t, ok2 in moves(m, j, c2, d2, K2): eta = np.maximum(eta, np.where(ok & ok2, abs(P[x, y, r, t]-P), 0))
    inside = (n < M) & (m < M) & (n >= max(c1, 1)) & (m >= max(c2, 1)); two = inside & (P**2*(1-P) > eta+1e-9); one = inside & (P*(1-P)**2 > eta+1e-9)
    print('   Theorem N at cap %d: applies to player 2 at %d and to player 1 at %d of %d states; largest charge there %.0e' %
          (M, two.sum(), one.sum(), P.size, max(pol[..., 5][two].max(initial=0), pol[..., 0][one].max(initial=0))), flush=True)
if __name__ == '__main__':
    for q in GAMES[int(sys.argv[1])::int(sys.argv[2])]:
        t = time.time(); V, w = {}, 0
        for M in CAPS+(REF,):
            U, L, *_ = two_sided(q, M); V[M] = (U+L)/4+.5; w = max(w, (U-L).max()/2)
        d = {M: abs(V[M]-V[REF][:M+1, :M+1]) for M in CAPS}
        print(q, 'upper and lower bound apart by at most %.0e, %.0fs' % (w, time.time()-t))
        print('   largest change over all states, cap against %d:' % REF, ' '.join('%d: %.0e' % (M, d[M].max()) for M in CAPS))
        charging(q, 60, V)
