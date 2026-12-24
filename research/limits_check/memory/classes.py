"""Tables 6 (more sweeps), 12, 14: closed sets of memory states under active play, and the law started inside each one."""
import rand,sys
from core import *
T=rand.tabs()
def sub(t,C):
    C=list(C);m={k:i for i,k in enumerate(C)};u=dict(t);u['nk']=len(C)
    for q in('a','b','D1','D2','Q','r1','r2'): u[q]=np.ascontiguousarray(t[q][C])
    u['Q']=np.ascontiguousarray(np.array([[[m.get(int(x),0) for x in r] for r in R] for R in u['Q']],np.int32));return u
for i in (12,14):
    t=T[i];act={}
    for k in range(t['nk']):
        I=[2]+([4] if t['r1'][k,4]>=0 else []);J=[2]+([4] if t['r2'][k,4]>=0 else [])
        act[k]=sorted({int(t['Q'][k,x,y]) for x in I for y in J})
    allq={k:sorted({int(t['Q'][k,x,y]) for x in range(5) for y in range(5) if t['r1'][k,x]>=0 and t['r2'][k,y]>=0 and t['a'][k,x,y]+t['b'][k,x,y]<1}) for k in range(t['nk'])}
    print('table',i,'next memory under active play',act,'under any play',allq)
    for k in act:
        C={k}
        while True:
            N=C|{q for x in C for q in act[x]}
            if N==C: break
            C=N
        print('  from',k,'active closure',sorted(C),'law there at .5+-,.55,.6,.65:',[tuple(float(x) for x in np.round(curve(sub(t,sorted(C)),z),3)) for z in (.499,.501,.55,.6,.65)])
t=T[6];S=248;Hi,b,r=solve(t,S,1,1e-9,2500)
for s in (60,120,240): print('table 6 upper bound, s',s,'sweeps',b,'residual %.1e'%r,'largest over shares .1-.9 by memory',Hi[[n for n in range(s//10,9*s//10+1)],[s-n for n in range(s//10,9*s//10+1)]].max(0).round(3))
