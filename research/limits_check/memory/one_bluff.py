"""Both counters free, no limit, no cap, and only player 1 has a weaker attack that the opponent's top counter does not stop.
COUNTER_LIMITS.md, Section 8.5, says that his win probability tends to 1 at every share. Bounds without a cap (states above S frozen at 0 or 1)."""
from core import *
free = lambda c, cover: Player(1, lambda j, x: x != WAIT, base(c, 0), lambda j, x, y: 0, cover=cover)
for c1, c2_ in ((2, 2), (2, 5), (5, 2)):
    t = table(free(c1, True), free(c2_, False)); print('top attack costs', c1, c2_)
    Lo, i0, r0 = solve(t, 248, 0, 1e-9, 3000); Hi, i1, r1 = solve(t, 248, 1, 1e-9, 3000); print('  sweeps', i0, i1, 'last change %.0e %.0e' % (r0, r1))
    for s in (30, 60, 120, 240): print('  s', s, 'lower, upper bound at shares .1 .3 .5:', [tuple(round(float(X[round(z*s), s-round(z*s), 0]), 4) for X in (Lo, Hi)) for z in (.1, .3, .5)], flush=True)
