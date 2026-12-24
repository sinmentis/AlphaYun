"""Candidate laws. All return player 1's win probability."""
import numpy as np
def ratio(A,B):
    S=A+B;return np.where((A<=0)&(B<=0),.5,np.where(A<=0,0.,np.where(B<=0,1.,A/np.where(S==0,1,S))))
def c2law(n,m,c1,d1,c2,d2):
    e1,e2=min(c1,d1),min(c2,d2);return ratio(c2*n-e1*m,c1*m-e2*n)
def klaw(n,m,c1,d1,c2,d2,w1,w2):
    """w_i=1 if player i owns a weaker attack that the opponent's top counter does not stop.
    A counter by player 1 is risky only if w2=1; otherwise his top attack counts as costing e1 (same for player 2)."""
    e1,e2=min(c1,d1),min(c2,d2);k1=c1 if w2 else e1;k2=c2 if w1 else e2
    return ratio(k2*n-e1*m,k1*m-e2*n)
def jumps(f):
    z=np.linspace(1e-6,1-1e-6,20001);p=f(z,1-z);i=np.flatnonzero(abs(np.diff(p))>.2);j=[0.] if p[0]>.2 else [];j+=[1.] if p[-1]<.8 else []
    return j+[float(z[k]) for k in i]
def H(p,c,d,g,w=None):
    """value of the local LP for equal costs: no weak attack (w None) or fully blocked weak attack of cost w"""
    if w is None:return (c-d)*(g+d)*(1/p-1/(1-p))
    from scipy.optimize import linprog
    q=1-p;r=linprog([c-d,w-d,-(g+d)],A_ub=[[-1,-1,0],[-p/q,0,1],[0,1,1]],b_ub=[-(g+d)/p,(w-d)/q,(c-d)/q],bounds=[(0,None)]*3,method='highs')
    return r.fun if r.status==0 else np.nan
def layer(c,d,g,w=None,N=400):
    """boundary layer: returns arrays (x,P), x=(n-m)/sqrt(n+m), P>=1/2; x^2 = (2/d) int_{1/2}^P -H"""
    P=.5+.5*np.sin(np.linspace(0,np.pi/2,N+1))[:-1];mid=(P[1:]+P[:-1])/2;h=np.array([-H(q,c,d,g,w) for q in mid])
    return np.r_[0,np.sqrt(np.maximum(np.cumsum(h*np.diff(P)),0)*2/d)],P
def f(p,K):
    """top-attack frequency of a player who attacks w.p. p and must attack after K counters in a row"""
    return p/(1-(1-p)**(K+1)) if p>0 else 1/(K+1)
def limlaw(z,K,c=(1,1),d=(0,0)):
    """share z of player 1 -> P with limit K: z/(1-z)=B1(P)/B2(1-P), B=c f+d(1-f); clipped"""
    from scipy.optimize import brentq
    B=lambda u,i:c[i]*f(u,K)+d[i]*(1-f(u,K));G=lambda p:B(p,0)*(1-z)-B(1-p,1)*z
    return 0. if G(0.)>=0 else 1. if G(1.)<=0 else brentq(G,0,1)
# ---- added after refereeing (laws above unchanged) ----
def layer2(n,m,q,g=(1,1)):
    """Boundary layer with no effective weak attack, ANY costs 0<d_i<c_i and ANY gains (formal derivation, see run_repair.py).
    a=(c1-d1)(g2+d2), b=(c2-d2)(g1+d1), F=V, F0=(b-a)/(a+b), Phi(F)=-a ln(1-F)-b ln(1+F),
    xi=(d2 n-d1 m)/sqrt(T), T=(n/d1+m/d2)/2:  xi^2/4 = d1 d2 (Phi(F)-Phi(F0)), sign(xi)=sign(F-F0).
    On the line n/d1=m/d2 P is b/(a+b), not 1/2, unless a=b. Equal costs and gains give back layer()."""
    c1,d1,c2,d2=q;a=(c1-d1)*(g[1]+d2);b=(c2-d2)*(g[0]+d1);F0=(b-a)/(a+b)
    F=np.r_[-1+np.geomspace(1e-14,1+F0,4000),1-np.geomspace(1-F0,1e-14,4000)[1:]];Ph=-a*np.log1p(-F)-b*np.log1p(F)
    xi=np.sign(F-F0)*2*np.sqrt(np.maximum(d1*d2*(Ph-Ph[3999]),0));n,m=np.asarray(n,float),np.asarray(m,float)
    return (1+np.interp((d2*n-d1*m)/np.sqrt((n/d1+m/d2)/2),xi,F,left=-1,right=1))/2
def limlaw2(z,K,c,d):
    """limlaw with a separate limit for each player (None = no limit) and d_i>=c_i allowed (then the counter is never used)"""
    from scipy.optimize import brentq
    ff=lambda p,k:p if k is None else f(p,k)
    B=lambda u,i:c[i]*ff(u,K[i])+min(d[i],c[i])*(1-ff(u,K[i]));G=lambda p:B(p,0)*(1-z)-B(1-p,1)*z
    return 0. if G(0.)>=0 else 1. if G(1.)<=0 else brentq(G,0,1)
