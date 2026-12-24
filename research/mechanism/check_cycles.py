"""Where the +1/-1 bracket stays open (weak attack cost = charge gain = counter cost 1) the cause is an endless low-energy cycle.
Endless play is worth 1/2, so the true value is the discount->1 limit. Compare it with the value iterated from 0 used in the grid.
All numbers printed are in win probability P. Only 6 cells at cap 16 here; run_repair.py cycles0|cycles1 repeats it at stock 40 in every cell where it matters."""
import sys; sys.dont_write_bytecode=True
from run_grid import *; import mech
G=ctypes.c_double.in_dll(mech._l,'GAM')
for q,k in(((3,1,3,1),'base'),((4,1,4,1),'base'),((3,1,3,2),'base'),((2,1,4,1),'base'),((3,1,3,1),'cover both'),((3,1,3,1),'cover P1 only')):
    s=16;p1,p2=players(q,VAR[k],s);G.value=1;U,L,_,_,_=bracket(p1,p2,tol=1e-12,maxit=400);Z,_,_=solve(p1,p2,0.,tol=1e-12,maxit=400);r=[]
    for g in(1e-2,1e-3,1e-4):
        G.value=1-g;D,_,i=solve(p1,p2,Z,tol=g*1e-7,maxit=int(25/g));r.append((g,float('%.2g'%(abs(D-Z).max()/2)),float('%.1g'%i['res'])))
    print(q,k,'max half-bracket (all states)',round((U-L).max()/2,4),'max |P_disc - P_from0| by 1-gamma',r,flush=True)
