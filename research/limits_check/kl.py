"""Exact-arithmetic (80 digits) implementation of the strategy of COUNTER_LIMITS.md. K=None means no limit.
Everything is written from COUNTER_LIMITS.md, Sections 1 to 4 (g.kap = 1 + the largest limit that matters); expectations are formed outcome by outcome, not from simplified formulas."""
from decimal import Decimal as D, getcontext
getcontext().prec=80
Z,I=D(0),D(1); INF=None
def pw(y,k): return I if k==0 else (Z if y==0 else y**k)
class Side:
    """one player: top cost c, counter cost d, limit K"""
    def __init__(s,c,d,K):
        s.c,s.d,s.K=c,d,K
        s.e=c if (K==0 or d>=c) else d      # K=0 counts as "holding means attacking"
        s.del_=c-s.e
        s.plain=s.del_==0                    # spending does not depend on p
    def f(s,a):
        if s.K is None: return a
        if s.K==0: return I
        N=s.K+1
        return I/N if a==0 else a/(1-pw(1-a,N))
    def df(s,a):
        if s.K is None: return I
        if s.K==0: return Z
        N=s.K+1
        if a==0: return D(N-1)/(2*N)
        y=1-a; q=1-pw(y,N); return (q-a*N*pw(y,N-1))/(q*q)
    def S(s,a): return D(s.e) if s.plain else s.e+s.del_*s.f(a)
    def u(s,j,a):
        if s.plain or s.K is None or j==0: return Z
        N=s.K+1
        if a==0: return D(s.del_*j)/N
        y=1-a; return s.del_*(pw(y,N-j)-pw(y,N))/(1-pw(y,N))
    def du(s,j,a):
        """|du/da|"""
        if s.plain or s.K is None or j==0: return Z
        N=s.K+1
        if a==0: # y=1: tail fraction t=j/N, t'=t(1-t)(E_tail-E_rest)=t(1-t)N/2
            return s.del_*D(j*(N-j))/(2*N)
        y=1-a; q=1-pw(y,N); T=pw(y,N-j)-pw(y,N)
        return s.del_*(((N-j)*pw(y,N-j-1)-N*pw(y,N-1))/q+T*N*pw(y,N-1)/(q*q))
    def theta(s,j,a):
        if s.plain: return Z
        if s.K is None: return D(s.del_)
        y=1-a; N=s.K+1; return s.del_*(1-pw(y,s.K-j))/(1-pw(y,N))
    def rho(s,m,j):
        """largest number of consecutive top attacks this player can survive with stock m and run j. None = infinite"""
        if s.plain: return m//s.c
        if s.K is None: return None if s.d==0 else m//s.d
        g=lambda a: a+min((m-s.c*a)//s.d if s.d else 10**40, s.K*(a+1)-j)
        amax=m//s.c
        x=(m+s.d*j)//(s.c+s.K*s.d)
        return max(g(a) for a in range(max(0,x-3),min(amax,x+3)+1)) if x-3<=amax else g(amax)
class Game:
    def __init__(g,p1,p2,mode='log',const=None):
        g.p1,g.p2=Side(*p1),Side(*p2); assert not(g.p1.plain and g.p2.plain)
        g.C=max(p1[0],p1[1],p2[0],p2[1],1); C=g.C
        g.kap=1+max([0]+[x.K for x in(g.p1,g.p2) if x.K is not None and not x.plain])
        g.mode=mode
        if mode=='log': g.k,g.b=const or (D(2**15*C**5*g.kap),D(2**12*C**4*g.kap))
        else: g.A,g.D=const or (D(2**10*C**3),D(2**7*C**2))
    def psi(g,x):
        x=max(x,I); return g.k*x.ln()+g.b if g.mode=='log' else g.A*x.sqrt()
    def dpsi(g,x): return g.k/x if g.mode=='log' else g.A/(2*x.sqrt())
    def t(g,s): return Z if g.mode=='log' else g.D/D(s).sqrt()
    def Psi(g,z,p):
        n,m,i,j=z; u1=g.p1.u(i,p); u2=g.p2.u(j,1-p)
        return (n-u1)*g.p2.S(1-p)-(m-u2)*g.p1.S(p)-g.psi(n+m-u1/2)
    def Q(g,z,p):
        n,m,i,j=z; a,b=g.p1,g.p2; r=1-p; u1=a.u(i,p); u2=b.u(j,r); d1=a.du(i,p)
        return (n-u1)*b.del_*b.df(r)+(m-u2)*a.del_*a.df(p)-d1*b.S(r)-b.du(j,r)*a.S(p)+g.dpsi(n+m-u1/2)*d1/2
    def win(g,z):
        n,m,i,j=z; r=g.p2.rho(m,j); return r is not None and n//g.p1.c>r
    def root(g,z,guess=None):
        """root of Psi in [t,1-t], or None if Psi(t)<=0"""
        lo=g.t(z[0]+z[1]); hi=1-lo
        if lo>=hi or g.Psi(z,lo)<=0: return None
        fh=g.Psi(z,hi); assert fh<0,('Psi at right end not negative',z)
        p=guess if guess is not None and lo<guess<hi else (lo+hi)/2
        for k in range(400):
            v=g.Psi(z,p)
            if v>0: lo=p
            else: hi=p
            if hi-lo<D(10)**-70: break
            q=g.Q(z,p); x=p+v/q if q>0 else (lo+hi)/2
            if abs(x-p)<D(10)**-66: p=x;break
            p=x if lo<x<hi else (lo+hi)/2
        return p
    def val(g,z,guess=None):
        if g.win(z): return I
        p=g.root(z,guess); return Z if p is None else p-g.t(z[0]+z[1])
    def strategy(g,z,p):
        """dict action->prob; actions T,w,D"""
        n,m,i,j=z; a,b=g.p1,g.p2
        if m<b.c: return dict(T=p,w=1-p,D=Z),Z
        ep=a.S(p)*b.theta(j,1-p)/g.Q(z,p)
        if i==(a.K if a.K is not None else -1) or a.plain: return dict(T=1-ep,w=ep,D=Z),ep
        return dict(T=p,w=ep,D=1-p-ep),ep
    def columns(g,z,p):
        """expected value of f after one round, for player 2's T and D (when legal)"""
        n,m,i,j=z; a,b=g.p1,g.p2; pr,ep=g.strategy(z,p); out={}
        assert min(pr.values())>=0,('negative probability',z,pr)
        assert n>=a.c and (pr['D']==0 or n>=a.d); assert pr['T']>=p
        cols=[]
        if m>=b.c: cols.append(('T',b.c,0))
        if m>=b.d and (b.K is None or j<b.K): cols.append(('D',b.d,0 if b.K is None else j+1))
        for name,y,j2 in cols:
            e=pr['w'] if name=='D' else Z
            if pr['T']: e+=pr['T']*g.val((n-a.c,m-y,0,j2),p)
            if pr['D']: e+=pr['D']*g.val((n-a.d,m-y,0 if a.K is None else i+1,j2),p)
            out[name]=e
        return out
    def law(g,n,m):
        h=lambda p:n*g.p2.S(1-p)-m*g.p1.S(p)
        if h(Z)<=0: return Z
        if h(I)>=0: return I
        lo,hi=Z,I
        for _ in range(200):
            x=(lo+hi)/2
            if h(x)>0: lo=x
            else: hi=x
        return lo
