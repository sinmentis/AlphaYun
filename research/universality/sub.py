"""Floating-point sampled check of the explicit sub-solution for C2 with the ORIGINAL legality (counter only against an affordable attack).
W=max(Q,0), Q=g(z)-K/s^a, g a strictly increasing smooth function below the law; strategy: top attack p, bluff lam, else counter (top attack if d1>=c1)."""
import numpy as np
rng=np.random.default_rng(5)
def run(c1,d1,c2,d2,w1=1,w2=1,th=.12,a=.05,s0=3000.):
    e1,e2=min(d1,c1),min(d2,c2)
    if e1==c1 and e2==c2: return None
    # law F(z)=A/(A+B) on (z0,z1); smooth strictly increasing g with g<F: F evaluated at shifted share, compressed
    z0,z1=e1/(c2+e1),c1/(c1+e2)
    def F(z): A=c2*z-e1*(1-z);B=c1*(1-z)-e2*z;return A/(A+B)
    # g(z)=(1-th)*F(zeta(z)) with zeta in (z0,z1) increasing; zeta(z)=z0+(z1-z0)*softclip
    def g(z):
        t=(z-th/2-z0)/(z1-z0); w=.04; q=1-w*np.logaddexp(0,(1-t)/w)   # smooth min(t,1), strictly increasing, <min(t,1)
        q=np.maximum(q,-.2); return (1-th)*np.where(q>0,F(z0+(z1-z0)*np.minimum(q,1)),q)+th/2*(z-1)
    K=0.
    def W(n,m):
        s=np.maximum(n+m,1.);return np.maximum(g(n/s)-K/s**a,0)
    worst=np.inf;tot=0
    for lo,hi in ((1e4,1e5),(1e5,1e7),(1e7,1e9)):
        N=80000;s=np.floor(np.exp(rng.uniform(np.log(lo),np.log(hi),N)));n=np.floor(rng.random(N)*(s+1));m=s-n;m[:N//4]=rng.integers(0,8,N//4)
        p=W(n,m);k=(p>0)&(n+m>=lo);n,m,p=n[k],m[k],p[k];s=n+m
        if not len(n): continue
        atk=np.where(d1>=c1,1.,np.maximum(p,.01)); lam=np.full(len(n),0.)
        C=lambda i,j:W(n-i,m-j)
        # columns with bluff lam (probability taken from the remainder, or from the top attack when remainder is 0)
        dcost=d1;q=1-atk
        def cols(lam):
            A=atk-np.where(q<=0,lam,0);D=1-A-lam
            aff=m>=c2; affw=m>=w2
            # when P2 cannot afford its top attack P1 counters the weak one; when it can afford no attack P1 attacks instead of countering
            A2=np.where(aff|affw,A,1-lam);D2=np.where(aff|affw,D,0);out=[]
            out.append(np.where(aff,A2*C(c1,c2)+D2*C(dcost,c2)-p,np.inf))                      # top attack
            wk=np.where(aff,A2+lam*C(w1,w2)-p,A2+lam*C(w1,w2)+D2*C(dcost,w2)-p);out.append(np.where(affw,wk,np.inf)) # weak attack
            out.append(np.where(m>=d2,A2*C(c1,d2)+lam*1+D2*C(dcost,d2)-p,np.inf))              # counters the top attack
            out.append(np.where(m>=d2,A2+lam*C(w1,d2)+D2*C(dcost,d2)-p,np.inf))                # counters the weak attack
            out.append(A2+lam+D2*C(dcost,-1)-p)                                               # charge
            return np.array(out)
        # choose lam to equalise the two binding columns, via vectorised bisection on (top - counter)
        l,h=np.zeros(len(n)),np.full(len(n),.05)
        for _ in range(52):
            x=(l+h)/2;c=cols(x);up=np.minimum(c[1],c[2])<c[0];l=np.where(up,x,l);h=np.where(up,h,x)
        sl=cols((l+h)/2).min(0)*s;tot+=len(n);worst=min(worst,sl.min());print("   s in [%.0e,%.0e]"%(lo,hi),len(n),"min slack*s %.4f"%sl.min(),"violations",int((sl<0).sum()))
    return tot,worst
for q in ((3,1,3,1),(3,0,3,0),(3,1,3,2),(2,1,4,1),(5,2,3,1),(2,3,4,1),(4,1,2,5),(3,0,2,1),(5,4,6,3),(6,5,6,5),(1,0,6,5),(2,6,5,4)):
    print(q,'positive states tested, min slack*s:',run(*q),flush=True)
