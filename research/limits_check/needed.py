"""Asymptotic least penalty: with k=0 and s=1e14, k_need = max over p, runs, columns of (f-E f) Q s / Y, where the penalty k log s
earns k Y/(Q s). Shows how the needed constant grows with the limit K."""
import sys;sys.dont_write_bytecode=True
from kl import *
def need(p1,p2,ps,full=30):
    g=Game(p1,p2,'log',(Z,D(1000))); A,B=g.p1,g.p2; best=(-9,)
    rg=lambda K:[0] if K is None else sorted({0,1,2,K//4,K//2,3*K//4,K-2,K-1,K}&set(range(K+1)))
    for p0 in ps:
        for i in rg(A.K):
            for j in rg(B.K):
                p=D(repr(p0)); m=10**14; n=int((m*A.S(p)+1000)/B.S(1-p)); z=(n,m,i,j)
                if g.win(z): continue
                p=g.root(z); 
                if p is None: continue
                Q=g.Q(z,p); ex=(1 if (i==A.K or A.plain) else p); ex=ex*A.c+(1-ex)*A.d
                for nm,e in g.columns(z,p).items():
                    Y=(ex+A.S(p))/2+(B.c if nm=='T' else B.d); r=float((p-e)*Q*(n+m)/Y)
                    if r>best[0]: best=(r,p0,i,j,nm)
    return best
if __name__=='__main__':
    ps=[1e-4,3e-4,1e-3,3e-3,.01,.02,.04,.07,.1,.15,.2,.3,.4,.5,.6,.7,.8,.85,.9,.93,.96,.98,.99,.997,.999,.9997,.9999]
    print('free counters, attack cost 2, equal limits')
    for K in (1,2,4,8,16,32,64,128,None):
        r=need((2,0,K),(2,0,K),ps); print(' K',K,'needed k %.3g'%r[0],'at p,j1,j2,column',r[1:],flush=True)
    for a,b in (((3,1,4),(3,1,4)),((6,0,3),(1,0,3)),((1,0,3),(6,0,3)),((4,1,2),(3,2,None)),((3,0,0),(3,0,4)),((5,2,3),(4,0,5)),((2,0,4),(2,0,None)),((2,0,None),(2,0,4))):
        r=need(a,b,ps); print(' ',a,b,'needed k %.3g'%r[0],'C^2=%d'%max(a[0],b[0],a[1],b[1])**2,r[1:],flush=True)
