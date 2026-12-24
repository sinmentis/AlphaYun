"""How small can the penalty be? For psi(x)=k(2+log x), test ALL states with n+m<=S (double precision) and find by bisection
the least k for which every column holds. Then compare f with the solved value of the game."""
import sys,time;sys.dont_write_bytecode=True
import numpy as np
from kl import Side
class V:
    def __init__(s,c,d,K): s.x=Side(c,d,K); s.c,s.d,s.K,s.e,s.D=c,d,K,s.x.e,s.x.del_; s.run=0 if K is None else K
    def G(s,y,k):  # 1+y+...+y^(k-1)
        a=1-y; k=np.asarray(k)*1.; return np.where(a>1e-6,(1-np.maximum(y,0)**k)/np.where(a>1e-6,a,1),k-k*(k-1)/2*a)
    def S(s,a): return s.e+(0 if s.D==0 else s.D*(a if s.K is None else 1/s.G(1-a,s.K+1)))
    def u(s,j,a):
        if s.D==0 or s.K is None: return 0*a
        y=1-a; return s.D*y**(s.K-j+1)*s.G(y,j)/s.G(y,s.K+1)
    def th(s,j,a):
        if s.D==0: return 0*a
        if s.K is None: return 0*a+s.D
        y=1-a; return s.D*s.G(y,s.K-j)/s.G(y,s.K+1)
def setup(p1,p2,S):
    A,B=V(*p1),V(*p2); n,m,i,j=np.meshgrid(np.arange(S+1),np.arange(S+1),np.arange(A.run+1),np.arange(B.run+1),indexing='ij')
    rho=np.array([[(lambda r:10**9 if r is None else r)(B.x.rho(mm,jj)) for jj in range(B.run+1)] for mm in range(S+1)])
    return A,B,n,m,i,j,(n//A.c)>rho[m,j]
def Psi(G,k,p):
    A,B,n,m,i,j,W=G; u1=A.u(i,p); return (n-u1)*B.S(1-p)-(m-B.u(j,1-p))*A.S(p)-k*(2+np.log(np.maximum(n+m-u1/2,1)))
def build(G,k):
    A,B,n,m,i,j,W=G; lo=np.zeros(n.shape);hi=np.ones(n.shape); z=Psi(G,k,lo)<=0
    for _ in range(48):
        x=(lo+hi)/2; v=Psi(G,k,x)>0; lo=np.where(v,x,lo);hi=np.where(v,hi,x)
    return np.where(W,1.,np.where(z,0.,lo))
def test(G,k,S,full=False):
    A,B,n,m,i,j,W=G; F=build(G,k); ok=(F>0)&~W&(n+m<=S); n,m,i,j=(x[ok] for x in(n,m,i,j)); p=F[ok]
    if len(p)==0: return (0,F) if full else 0
    g=(A,B,n,m,i,j,None); h=1e-6; pl,ph=np.maximum(p-h,0),np.minimum(p+h,1); Q=(Psi(g,k,pl)-Psi(g,k,ph))/(ph-pl)
    big=m>=B.c; ep=np.where(big,A.S(p)*B.th(j,1-p)/Q,0); lim=(i==A.K) if A.K is not None else np.zeros(len(p),bool)
    if A.D==0: lim=lim|True
    T=np.where(big,np.where(lim,1-ep,p),p); w=np.where(big,ep,1-p); H=np.where(big&~lim,1-p-ep,0)
    bad=(w<-1e-12)|(H<-1e-12)|(T<p-1e-9)|(n<A.c)|((H>1e-12)&(n<A.d))|~(Q>0)
    for nm,y in(('T',B.c),('D',B.d)):
        leg=(m>=y) if nm=='T' else (m>=y)&((j<B.K) if B.K is not None else True)
        j2=np.where((nm=='D')&(B.K is not None),np.minimum(j+1,B.run),0); i2=np.minimum(i+1,A.run) if A.K is not None else 0*i
        e=T*F[np.maximum(n-A.c,0),np.maximum(m-y,0),0,j2]+H*F[np.maximum(n-A.d,0),np.maximum(m-y,0),i2,j2]+(w if nm=='D' else 0)
        bad|=leg&(e<p-1e-10)
    return (int(bad.sum()),F) if full else int(bad.sum())
def least(G,S):
    lo,hi=0.,1.
    while test(G,hi,S): lo,hi=hi,hi*2
    while hi-lo>.02*hi:
        x=(lo+hi)/2
        if test(G,x,S): lo=x
        else: hi=x
    return hi
if __name__=='__main__':
    games=[((2,0,1),(2,0,1)),((2,0,2),(2,0,2)),((2,0,4),(2,0,4)),((2,0,8),(2,0,8)),((2,0,16),(2,0,16)),((3,0,4),(3,0,4)),((2,1,3),(3,0,1)),((4,1,2),(3,2,None)),((2,3,2),(3,0,2)),((4,0,3),(3,1,1)),((2,0,None),(2,0,None)),((3,1,0),(3,1,4)),((2,0,2),(2,0,None)),((5,2,3),(4,0,5))]
    for a,b in games[int(sys.argv[1])::int(sys.argv[2])]:
        t=time.time(); r=[]
        for S in (60,120,240):
            if S==240 and ((a[2] or 0)+1)*((b[2] or 0)+1)>30: continue
            r.append((S,round(least(setup(a,b,S),S),3)))
        C=max(a[0],a[1],b[0],b[1]); print(a,b,'C^2=%d'%C**2,'least k at S:',r,'%.0fs'%(time.time()-t),flush=True)
