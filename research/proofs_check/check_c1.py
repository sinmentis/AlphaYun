# C1 strategy, all columns from the rules, every state with s<=smax; decimal arithmetic
import sys
from decimal import Decimal as D, getcontext
getcontext().prec=40
smax=int(sys.argv[1]); worst={}
for L in (2,3,4,5,7):
    ph=[None]+[D(L)*(2+D(s).ln())/2 for s in range(1,smax+2)]
    f=lambda n,m: max(D(0),(n-ph[n+m])/(n+m)) if n+m else D(0)
    mn=None;cnt=0;bad=0
    for s in range(1,smax+1):
        for n in range(s+1):
            m=s-n; g=f(n,m)
            if g<=0: continue
            cnt+=1; e=g*L/(s-L) if m>=L else 1-g; h=('D',L) if m>=L else ('A',1)
            assert n>=L and 0<=e<=1-g
            x=[(('A',L),g),(('A',1),e),(h,1-g-e)]
            for j in [('C',0)]+[('A',k) for k in range(1,min(L,m)+1)]+[('D',k) for k in range(1,min(L,n)+1)]:
                t=D(0)
                for i,p in x:
                    a=i[1] if i[0]=='A' else 0;b=j[1] if j[0]=='A' else 0
                    if a>b and j!=('D',a): t+=p
                    elif b>a and i!=('D',b): pass
                    else: t+=p*f(n-a,m-b+(j[0]=='C'))
                sl=t-g
                if sl<-D(10)**-35: bad+=1
                if mn is None or sl<mn: mn=sl
    print('L',L,'states',cnt,'violations',bad,'min slack %.3g'%mn,flush=True)
