"""Free counters, weak attack for player 1 only. Player 1 can always counter the only opposing attack, so his value is >=0 and the
undiscounted iterates from 0 are lower bounds on it at every sweep. Prediction LK: P -> 1 at every share.
Now proved for finite caps: Theorem W(iii) and Theorem A in proof_lk.py. These runs stop before convergence, so they are lower bounds only."""
import sys; sys.dont_write_bytecode=True
from run_grid import *
for q,k in (((3,0,3,0),'weak P1 only'),((3,0,3,0),'cover P1 only'),((5,0,2,1),'no weak'),((5,0,2,1),'weak P1 only'),((5,0,2,1),'cover both'),((5,0,2,1),'cover both weak 2,2'),((5,0,2,1),'no weak gain 3,3'),((5,0,2,1),'cover P1 only')):
    if len(sys.argv)>1 and k not in sys.argv[1:]:continue
    for s in (15,30,60,120):
        p1,p2=players(q,VAR[k],s);V=0.;N=0;out=[]
        for C in ((100,300,1200) if s<100 else (100,300,600)):
            V,_,i=solve(p1,p2,V,tol=1e-9,maxit=C,smax=s+20);N+=C;out.append((N,[round(float((1+V[round(z*s),s-round(z*s)])/2),4) for z in(.1,.2,.3,.5,.7)]))
        print(q,k,'s',s,'lower bound on P at share .1 .2 .3 .5 .7:',out,'gap %.0e'%i['gap'],flush=True)
