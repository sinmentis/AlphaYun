"""Column inequalities at the constants stated in COUNTER_LIMITS.md, random games, limits, runs and stocks.
usage: check_stated.py mode seed seconds"""
import sys,time,random; sys.dont_write_bytecode=True
from kl import *
mode,seed,T=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); R=random.Random(seed)
st=dict(states=0,games=0,cols=0,W1next=0,smallm=0,atlimit1=0,atlimit2=0,K0=0,dgec=0,free=0,skip=0)
worst=dict(margin=9,Qlo=9,Qhi=0,err=0,eps=0); pmin,pmax=I,Z; t0=time.time()
def side():
    c=R.randint(1,6); d=R.choice([0,0,R.randint(0,7),R.randint(0,c)])
    K=R.choice([0,1,1,2,3,4,7,20,1000,None]) if mode=='log' else R.choice([0,1,2,5,100,10**4,10**6,10**9,10**13,None])
    return c,d,K
while time.time()-t0<T:
    a,b=side(),side()
    try: g=Game(a,b,mode)
    except AssertionError: continue
    st['games']+=1; C=g.C; A,B=g.p1,g.p2
    st['K0']+=a[2]==0 or b[2]==0; st['dgec']+=a[1]>=a[0] or b[1]>=b[0]; st['free']+=a[1]==0 and b[1]==0
    for _ in range(12):
        run=lambda P:0 if P.K in(None,0) else R.choice([0,P.K,P.K-1,R.randint(0,P.K)])
        i,j=run(A),run(B); base=float(2**15*C**6*g.kap*20/C**2 if mode=='log' else 2.0**20*C**4)
        m=int(base*10**R.uniform(-2,8)); kind=R.random()
        if kind<.12 and B.K is None and B.d==0 or kind<.12 and mode=='sqrt' and B.d==0 and B.K and B.K>10**6:
            m=R.randint(0,C); n=int(base*10**R.uniform(0,8))
        elif kind<.35 and B.rho(m,j) is not None: n=A.c*(B.rho(m,j)+1)-1-R.choice([0,0,1,5,R.randint(0,m)//10**R.randint(0,9)])
        else:
            u=R.random(); p=D(repr(R.random() if u<.4 else 10**R.uniform(-12,0) if u<.7 else 1-10**R.uniform(-9,0)))
            s2=B.S(1-p); n=int(m*A.S(p)/s2)
            for _ in range(4): n=int((m*A.S(p)+g.psi(D(n+m)))/s2)
            n+=R.randint(0,5)
        z=(n,m,i,j)
        if n<0 or g.win(z): st['skip']+=1; continue
        p=g.root(z)
        lam=g.law(n,m); s=n+m; 
        E=(D(2**20*C**6*g.kap)*(1+D(s).ln())/s if mode=='log' else D(2**15*C**4)/D(s).sqrt())
        f=Z if p is None else p-g.t(s)
        worst['err']=max(worst['err'],float((lam-f)/E))
        if p is None: st['skip']+=1; continue
        q=B.del_*n+A.del_*m; Q=g.Q(z,p); kapeff=g.kap if mode=='log' else D(s).sqrt()/g.D
        worst['Qlo']=min(worst['Qlo'],float(Q/q)); worst['Qhi']=max(worst['Qhi'],float(Q/q))
        assert q>=2**10*C*C*kapeff and 4*C*q>=s
        assert Q>=q/5 and Q<=q*D('1.01')
        pr,ep=g.strategy(z,p); worst['eps']=max(worst['eps'],float(ep/(1-p)))
        for nm,e in g.columns(z,p).items():
            st['cols']+=1; p1=g.strategy(z,p)[0]; ex=(1 if (i==A.K or A.plain) else p); ex=ex*A.c+(1-ex)*A.d; Y=(ex+A.S(p))/2+(B.c if nm=='T' else B.d); mg=float((e-f)*Q/(g.dpsi(D(s))*Y)) if m>=B.c else float((e-f)/(1-p)**2)
            worst['margin']=min(worst['margin'],mg)
            if e<f: print('VIOLATION',a,b,z,nm,float(e-f),flush=True)
        st['states']+=1; st['smallm']+=m<B.c; st['atlimit1']+=i==A.K; st['atlimit2']+=j==B.K; pmin=min(pmin,f); pmax=max(pmax,f)
        st['W1next']+=g.win((n-A.c,m-B.c,0,0)) if m>=B.c else 0
print(mode,seed,st,{k:float('%.3g'%v) for k,v in worst.items()},'f range %.2e 1-%.2e'%(pmin,1-pmax))
