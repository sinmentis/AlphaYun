"""High-precision check of the C2 sub-solution, every opponent action, straight from the rules.
Weak attack level 1 (cost a), top attack level 2 (cost c), flat counter cost d. Usage: check_c2.py seed n_settings n_states [nolog|low]
Stocks s run over 1e5..1e14; with 'low' they run over s0..30*s0, where s0 is (about) the smallest stock at which f>0 is possible,
and all costs of a setting are at most 1, 2, 3 or 7 (drawn at random).
With 'nolog' the K log s term is dropped; the check should then report violations (sanity test of the checker)."""
import sys, random
from decimal import Decimal as mpf, getcontext
getcontext().prec=60
log=lambda x: mpf(x).ln()
ns_=lambda v,k: "%.*g"%(k,v)
def acts(own,opp,a,c,d,ao,co):
    r=['C']
    if own>=a: r.append('A1')
    if own>=c: r.append('A2')
    if own>=d:
        if opp>=ao: r.append('D1')
        if opp>=co: r.append('D2')
    return r
def step(n,m,i,j,p1,p2,gain):
    a1,c1,d1=p1;a2,c2,d2=p2
    cost=lambda t,a,c,d:{'C':-gain,'A1':a,'A2':c,'D1':d,'D2':d}[t]
    k1=int(i[1]) if i[0]=='A' else 0; k2=int(j[1]) if j[0]=='A' else 0
    if k1>k2 and j!='D%d'%k1: return 'W'
    if k2>k1 and i!='D%d'%k2: return 'L'
    return (n-cost(i,*p1),m-cost(j,*p2))
class Sub:
    def __init__(s,p1,p2,K=None,b=None):
        a1,c1,d1=p1;a2,c2,d2=p2
        s.p1,s.p2=p1,p2; s.e1,s.e2=min(d1,c1),min(d2,c2); s.c1,s.c2,s.d1,s.d2,s.a1=c1,c2,d1,d2,a1
        s.al,s.be=c2-s.e2,c1-s.e1; C=max(p1+p2); s.C=C
        s.K=48*C**5 if K is None else K; s.b=16*C**4 if b is None else b
    def R1(s,n,m): return s.e2>0 and n//s.c1>m//s.e2
    def g(s,n,m):
        q=s.al*n+s.be*m; return (s.c2*n-s.e1*m-s.K*log(mpf(n+m))-s.b)/q
    def f(s,n,m):
        if s.R1(n,m): return mpf(1)
        if n+m==0 or s.c2*n-s.e1*m<=0: return mpf(0)
        g=s.g(n,m); assert g<1; return max(g,mpf(0))
    def strat(s,n,m):
        g=s.f(n,m)
        if m>=s.c2:
            e=mpf(s.al*(s.e1+s.be*g))/(s.al*n+s.be*m); h='D2' if s.d1<s.c1 else 'A2'
        else: e=1-g;h='A1'
        x={}
        for k,v in (('A2',g),('A1',e),(h,1-g-e)): x[k]=x.get(k,mpf(0))+v
        return x
    def slack(s,n,m,gain):
        x=s.strat(n,m);g=s.f(n,m)
        L1=acts(n,m,*s.p1,s.p2[0],s.p2[1]); assert min(x.values())>=0,(n,m,x); assert all(k in L1 for k,v in x.items() if v>0),(s.p1,s.p2,n,m,x)
        out={}
        for j in acts(m,n,*s.p2,s.p1[0],s.p1[1]):
            t=mpf(0)
            for i,v in x.items():
                r=step(n,m,i,j,s.p1,s.p2,gain); t+=v*(1 if r=='W' else 0 if r=='L' else s.f(*r))
            out[j]=t-g
        return out
if __name__=='__main__':
    seed,ns,nt=map(int,sys.argv[1:4]); rnd=random.Random(seed); tot=0;worst=None;smallm=0;R=0;kinds={}
    for _ in range(ns):
        while 1:
            c1,c2=rnd.randint(1,6),rnd.randint(1,6);d1,d2=rnd.choice([0,0,1,2,3,4,5,6,7]),rnd.choice([0,0,1,2,3,4,5,6,7])
            if not(d1>=c1 and d2>=c2):break
        w=6
        if 'low' in sys.argv:
            w=rnd.choice([1,2,3,7])
            while 1:
                c1,c2,d1,d2=rnd.randint(1,w),rnd.randint(1,w),rnd.randint(0,w),rnd.randint(0,w)
                if not(d1>=c1 and d2>=c2):break
        S=Sub((rnd.randint(0,w),c1,d1),(rnd.randint(0,w),c2,d2),K=0 if 'nolog' in sys.argv else None); e1,e2=S.e1,S.e2; cnt=0;tries=0
        s0=2
        while c2*s0<=S.K*float(log(s0))+S.b: s0=int(s0*1.02)+1
        low='low' in sys.argv; smin=10**15 if _==0 else smin
        while cnt<nt and tries<40*nt:
            tries+=1
            s=int(s0*30**rnd.random()) if low else int(10**rnd.uniform(5,14)); u=rnd.random()
            if u<.4: n=rnd.randint(0,s)
            elif u<.55: n=s-rnd.randint(0,3*S.C)                      # small m
            elif u<.8: n=(c1*s)//(c1+e2)+rnd.randint(-40,40)            # near clip at 1
            else: n=int((e1*s+S.K*float(log(s))+S.b)/(c2+e1)*(1+10**rnd.uniform(-6,0)))  # near g=0
            n=max(0,min(s,n)); m=s-n
            if S.R1(n,m): R+=1;continue
            if S.f(n,m)<=0: continue
            sl=S.slack(n,m,rnd.choice([1,1,2,5])); cnt+=1;tot+=1; smin=min(smin,s); smallm+=m<max(c2,d2)
            for j,v in sl.items():
                w=v*mpf(s)**2
                if v<-mpf(10)**-50: print('VIOLATION',S.p1,S.p2,n,m,j,ns_(v,5))
                if j in('A2','D2') and (worst is None or w<worst[0]): worst=(w,S.p1,S.p2,n,m,j)
        kinds[(d1>=c1,d2>=c2,e1==0,e2==0)]=kinds.get((d1>=c1,d2>=c2,e1==0,e2==0),0)+cnt
    print('states',tot,'smallest s',smin,'small m',smallm,'worst slack*s^2',ns_(worst[0],6),worst[1:],'types(d1>=c1,d2>=c2,e1=0,e2=0)',kinds)
