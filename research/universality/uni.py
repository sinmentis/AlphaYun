"""Rule tables, limit-law predictor (linear programs only, no use of the solver) and solver wrapper."""
import ctypes, numpy as np, os
from scipy.optimize import linprog
HERE=os.path.dirname(os.path.abspath(__file__)); _l=ctypes.CDLL(HERE+'/libuni.so')
class Game:
    def __init__(s,a,b,D1,D2,rq1=None,rq2=None,nd1=None,nd2=None,name=''):
        s.a,s.b=np.array(a,float),np.array(b,float); s.D1,s.D2=np.array(D1,int),np.array(D2,int); s.name=name
        s.rq1=np.maximum(0,s.D1.max(1)) if rq1 is None else np.array(rq1,int)
        s.rq2=np.maximum(0,s.D2.max(0)) if rq2 is None else np.array(rq2,int)
        s.nd1=np.zeros(len(s.rq1),int) if nd1 is None else np.array(nd1,int); s.nd2=np.zeros(len(s.rq2),int) if nd2 is None else np.array(nd2,int)
    def flip(s): return Game(s.b.T,s.a.T,s.D2.T,s.D1.T,s.rq2,s.rq1,s.nd2,s.nd1,s.name+'~')
def val(T):
    m,n=T.shape
    r=linprog(np.r_[np.zeros(m),-1],A_ub=np.c_[-T.T,np.ones(n)],b_ub=np.zeros(n),A_eq=[np.r_[np.ones(m),0]],b_eq=[1],bounds=[(0,None)]*m+[(None,None)],method='highs')
    return r.x[-1]
def H(G,p,z,sol=False):
    """Directional value: lim val(T(p)+eps N(z))/eps, by one LP in (x,lam,t)."""
    T=G.a*(1-p)-G.b*p; S=1-G.a-G.b; N=S*(-(1-z)*G.D1+z*G.D2); m,n=T.shape
    v=val(T)
    if v>1e-9: return np.inf
    if v<-1e-9: return -np.inf
    c=np.r_[np.zeros(2*m),-1.]
    A=np.r_[np.c_[-T.T,np.zeros((n,m)),np.zeros(n)],np.c_[-N.T,-T.T,np.ones(n)]]
    r=linprog(c,A_ub=A,b_ub=np.r_[np.full(n,1e-11),np.zeros(n)],A_eq=[np.r_[np.ones(m),np.zeros(m+1)]],b_eq=[1],bounds=[(0,None)]*(2*m)+[(None,None)],method='highs')
    if r.status!=0: return np.nan
    return (r.x[-1],r.x[:m],r.x[m:2*m]) if sol else r.x[-1]
def R(G,z,eps=1e-7,n=22):
    """(R_minus,R_plus): sup{p: H>0} and inf{p: H<0}; equal iff the law is determined at share z."""
    out=[]
    for sgn in (1,-1):
        lo,hi=1e-4,1-1e-4
        f=lambda p:(H(G,p,z)>eps) if sgn==1 else not (H(G,p,z)<-eps)
        if not f(lo): out.append(0.);continue
        if f(hi): out.append(1.);continue
        for _ in range(n):
            q=(lo+hi)/2
            if f(q): lo=q
            else: hi=q
        out.append((lo+hi)/2)
    return out
def solve(G,M,start=.5,tol=1e-10,maxit=400,pol=False):
    A1,A2=G.a.shape; V=np.full((M+1,M+1),float(start)); X=np.zeros((M+1,M+1,A1)) if pol else None; Y=np.zeros((M+1,M+1,A2)) if pol else None
    d=lambda q:None if q is None else q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)); 
    ii=[np.ascontiguousarray(q,dtype=np.int32) for q in (G.D1,G.D2,G.rq1,G.nd1,G.rq2,G.nd2)]; a=np.ascontiguousarray(G.a);b=np.ascontiguousarray(G.b)
    r,g=ctypes.c_double(),ctypes.c_double(); ip=lambda q:q.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    it=_l.solve(M,A1,A2,d(a),d(b),*[ip(q) for q in ii],ctypes.c_double(tol),maxit,d(V),d(X),d(Y),ctypes.byref(r),ctypes.byref(g))
    return (V,X,Y,(it,r.value,g.value)) if pol else (V,(it,r.value,g.value))
def bozan(c1,d1,c2,d2,h1=None,h2=None,leak1=0,leak2=0,g=(1,1),cover=False,aff=False,clash=None,name=''):
    """Ordered attacks. c_i: attack costs by level; d_i: counter costs by the opponent level countered; h_i[k]: hit probability of an unanswered attack;
    leak_i: chance that player i's attack passes its exact counter (on top of h). clash: (prob, P1 share) of a decisive equal clash."""
    K1,K2=len(c1),len(c2); d1=[d1]*K2 if np.isscalar(d1) else d1; d2=[d2]*K1 if np.isscalar(d2) else d2
    h1=h1 or [1]*K1; h2=h2 or [1]*K2
    act1=[('C',0)]+[('A',k) for k in range(1,K1+1)]+[('D',k) for k in range(1,K2+1)]; act2=[('C',0)]+[('A',k) for k in range(1,K2+1)]+[('D',k) for k in range(1,K1+1)]
    a=np.zeros((len(act1),len(act2)));b=a*0;D1=np.zeros(a.shape,int);D2=D1*0
    cost=lambda u,c,d,g:-g if u[0]=='C' else c[u[1]-1] if u[0]=='A' else d[u[1]-1]
    for i,u in enumerate(act1):
        for j,w in enumerate(act2):
            D1[i,j]=cost(u,c1,d1,g[0]);D2[i,j]=cost(w,c2,d2,g[1])
            k1=u[1] if u[0]=='A' else 0;k2=w[1] if w[0]=='A' else 0
            if k1>k2: ok=w[0]=='D' and (w[1]>=k1 if cover else w[1]==k1); a[i,j]=h1[k1-1]*(leak1 if ok else 1)
            elif k2>k1: ok=u[0]=='D' and (u[1]>=k2 if cover else u[1]==k2); b[i,j]=h2[k2-1]*(leak2 if ok else 1)
            elif k1 and clash and k1==K1: a[i,j]=clash[0]*clash[1]; b[i,j]=clash[0]*(1-clash[1])
    nd1=[0]*(1+K1)+list(c2) if aff else None; nd2=[0]*(1+K2)+list(c1) if aff else None
    G=Game(a,b,D1,D2,nd1=nd1,nd2=nd2,name=name); G.act1,G.act2=act1,act2; return G
