"""Rule tables with memory: builder, predictor (linear programs), certified solver."""
import ctypes,os,numpy as np
from numpy.ctypeslib import ndpointer as P
L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mem.so'));d=P(np.float64,flags='C');i=P(np.int32,flags='C');c_i=ctypes.c_int;c_d=ctypes.c_double
L.solve.argtypes=[c_i]*4+[d,d,i,i,i,i,i,c_i,c_d,c_i,d,d];L.drift.argtypes=[c_i]*3+[d,d,i,i,i,i,i]+[c_d]*5+[c_i,c_i,d,d,d,i];L.fast.argtypes=[c_i]*3+[d,d,i,i,i,c_d,c_i,d]
C,W,T,DW,DT,WAIT=range(6);NAMES=['charge','weak','top','cW','cT','wait']
class Player:
    """own memory 0..n-1; legal(j,act)->bool; cost(j,act)->int (negative=income); nxt(j,act,opp)->j'"""
    def __init__(s,n,legal,cost,nxt,cover=False,start=0): s.n,s.legal,s.cost,s.nxt,s.cover,s.start=n,legal,cost,nxt,cover,start
def base(c,d,w=1,g=1): return lambda j,x:{C:-g,W:w,T:c,DW:d,DT:d,WAIT:0}[x]
def clash(x,y,cov1,cov2):
    """+1 player 1 wins, -1 player 2 wins, 0 play goes on"""
    r=lambda q:{W:1,T:2}.get(q,0)
    stop=lambda D,A,cov:(D==DW and A==W) or (D==DT and (A==T or (cov and A==W)))
    if r(x)>r(y) and not stop(y,x,cov2): return 1
    if r(y)>r(x) and not stop(x,y,cov1): return -1
    return 0
def table(p1,p2,acts=5):
    nk=p1.n*p2.n;sh=(nk,acts,acts);a=np.zeros(sh);b=np.zeros(sh);D1=np.zeros(sh,np.int32);D2=D1.copy();Q=D1.copy();r1=-np.ones((nk,acts),np.int32);r2=r1.copy()
    for u in range(p1.n):
        for v in range(p2.n):
            k=u*p2.n+v
            for x in range(acts):
                if p1.legal(u,x): r1[k,x]=max(0,p1.cost(u,x))
                if p2.legal(v,x): r2[k,x]=max(0,p2.cost(v,x))
            for x in range(acts):
                for y in range(acts):
                    w=clash(x,y,p1.cover,p2.cover);a[k,x,y]=w==1;b[k,x,y]=w==-1
                    D1[k,x,y]=p1.cost(u,x);D2[k,x,y]=p2.cost(v,y);Q[k,x,y]=p1.nxt(u,x,y)*p2.n+p2.nxt(v,y,x)
    return dict(nk=nk,A=acts,a=a,b=b,D1=D1,D2=D2,Q=Q,r1=r1,r2=r2)
def drift(t,p,z,h=None,tol=1e-6,maxit=4000,sign=False,eps=1e-6,tau=.5):
    h=np.zeros(t['nk']) if h is None else h;lo=np.zeros(1);hi=np.zeros(1);bad=np.zeros(1,np.int32)
    it=L.drift(t['nk'],t['A'],t['A'],t['a'],t['b'],t['D1'],t['D2'],t['Q'],t['r1'],t['r2'],p,z,eps,tau,tol,maxit,int(sign),h,lo,hi,bad)
    return lo[0],hi[0],int(bad[0]),it,h
def fast(t,maxit=20000):
    o=[]
    for s in (0.,1.):
        V=np.zeros(t['nk']);L.fast(t['nk'],t['A'],t['A'],t['a'],t['b'],t['Q'],t['r1'],t['r2'],s,maxit,V);o.append(V)
    return o
def curve(t,z,n=24):
    """bisection for rho_-, rho_+ at share z. Returns (rho-,rho+)"""
    out=[]
    for side in (0,1):
        lo,hi=1e-6,1-1e-6
        def up(p):  # side 0: is H_- > 0 ; side 1: is H_+ >= 0
            l,u,bad,it,h=drift(t,p,z,sign=True)
            if bad: return None
            return l>0 if side==0 else u>=0
        r=up(.5)
        if r is None: return (np.nan,np.nan)
        for _ in range(n):
            m=(lo+hi)/2
            if up(m): lo=m
            else: hi=m
        out.append((lo+hi)/2)
    return tuple(0. if x<2e-6 else 1. if x>1-2e-6 else x for x in out)
def solve(t,S,side,tol=1e-6,maxit=400):
    V=np.full((S+1,S+1,t['nk']),float(side));res=np.zeros(1)
    it=L.solve(S,t['nk'],t['A'],t['A'],t['a'],t['b'],t['D1'],t['D2'],t['Q'],t['r1'],t['r2'],side,tol,maxit,V,res);return V,it,res[0]
def c2(z,c1,d1,c2_,d2):
    e1,e2=min(c1,d1),min(c2_,d2);A=c2_*z-e1*(1-z);B=c1*(1-z)-e2*z
    if e1==c1 and e2==c2_: return np.where(A>1e-12,1.,np.where(A<-1e-12,0.,.5))
    return np.clip(A/(A+B),0,1)
