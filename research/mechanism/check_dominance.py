r"""Added after refereeing: why a counter with d1>=c1 plays no role (claim M2). Two proofs and a check. No counter limit here.

MONOTONICITY. The value does not fall when player 1's energy rises or player 2's falls (finite or no cap, any costs, gains, covering rules).
Proof by coupling. Real energies (n,m), imagined (n^,m^) with n>=n^, m<=m^. Player 1 follows in the real game a strategy written for the imagined
one. His attacks are affordable. If he should counter an attack player 2 cannot really afford, he instead counters the best attack player 2 can
afford if his counters cover weaker ones, and else charges: against every attack player 2 can really make this does at least as well, and it costs no more. Real
actions of player 2 are copied, except a counter to an attack player 1 has only in the real game: it is read as a charge (as the counter to player 1's best
imagined attack, if counters cover and he has one). It stops nothing player 1 plays, or the same attacks. So the outcome of each round is
the same or better for player 1 and the order n>=n^, m<=m^ is kept (caps and gains keep it too). So every guarantee of player 1 at (n^,m^) is one
at (n,m); exchanging the players gives the same for player 2. []

DOMINANCE. If d1>=c1, player 1's counters can be removed without changing the value. Consequences: whether player 1's counter also stops weaker attacks
(variant 'cover P1') is irrelevant, exactly, at every state.
Proof. Couple as above and replace each counter by the top attack T, legal since n>=n^>=d1>=c1. Player 2 charges, plays a weaker attack or
counters something else: T wins. He plays T: the real game goes to (n-c1,m-c2), the imagined one to (n^-d1,m^-c2) or is lost. He plays D_T: (n-c1,m-d2)
against (n^-d1,m^-d2). The order is kept. []

So in the grid the cell (2,3,4,1) 'cover P1 only' is the SAME GAME VALUE as 'base' and is no separate evidence against C4. The separate evidence is
the family 'weak P1 only' with d1>=c1 (run_repair.py cells); that C2 holds there is Case 0 of proof_lk.py.
Check: largest |difference| of the values from starts 0,+1,-1, and largest violation of monotonicity."""
import sys; sys.dont_write_bytecode=True
from run_grid import *
s=60
def three(p1,p2):return [solve(p1,p2,st,tol=1e-13,maxit=120)[0] for st in (0.,1.,-1.)]
D=lambda X,Y:' '.join('%.0e'%abs(x-y).max() for x,y in zip(X,Y))
for q in ((2,3,4,1),(3,3,4,1),(2,2,3,1),(2,5,3,0),(4,4,3,2)):
    v=VAR['base'];b=three(*players(q,v,s));c=three(*players(q,VAR['cover P1 only'],s));w=VAR['cover P1 only'];r=three(*players((q[0],ABSENT)+q[2:],v,s))
    print(q,'cover P1 against base',D(b,c),'| player 1 counters removed against base',D(b,r),flush=True)
for q,k in (((2,3,4,1),'base'),((3,1,3,1),'base'),((3,1,3,2),'weak P1 only'),((4,1,4,1),'cover both'),((5,0,2,1),'weak cost 1,3'),((4,2,4,2),'gain 4,1')):
    Z=three(*players(q,VAR[k],s));print(q,k,'monotone violations',' '.join('%.0e'%max(0,-np.diff(x,axis=0).min(),np.diff(x,axis=1).max()) for x in Z),flush=True)
