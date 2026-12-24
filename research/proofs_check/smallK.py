# smallest multiplier t with psi = t*C*(log s + 2)... such that the C2 sub-solution inequalities hold at every state s<=N (double precision)
import numpy as np,sys
def ok(p,K,b,N,step=1):
    c1,d1,c2,d2=p;e1,e2=min(c1,d1),min(c2,d2);al,be=c2-e2,c1-e1
    def f(n,m):
        s=np.maximum(n+m,1.);q=np.maximum(al*n+be*m,1e-9)
        g=np.maximum((c2*n-e1*m-K*np.log(s)-b)/q,0)
        g=np.where(c2*n-e1*m<=0,0,g)
        if e2: g=np.where(n//c1>m//e2,1.,g)
        return g
    for s in range(1,N+1,step):
        n=np.arange(0,s+1);m=s-n;g=f(n,m);k=(g>0)
        if e2:k&=~(n//c1>m//e2)
        n,m,g=n[k],m[k],g[k]
        if not len(n):continue
        if (g>=1).any() or (n<c1).any(): return False
        big=m>=c2; e=np.where(big,al*(e1+be*g)/(al*n+be*m),1-g)
        if (e>1-g+1e-12).any(): return False
        h=1-g-e
        T=g*f(n-c1,m-c2)+h*f(n-e1,m-c2)-g
        if (T[big]<-1e-12).any(): return False
        k=m>=d2
        Dd=g*f(n-c1,m-d2)+e+h*f(n-e1,m-d2)-g
        if (Dd[k]<-1e-12).any(): return False
    return True
for p in eval(sys.argv[1]):
    c1,d1,c2,d2=p;C=max(p)
    lo,hi=0.,None;t=C*.25
    grid=[C*C*x for x in (.05,.1,.15,.2,.3,.4,.5,.7,1,1.4,2,3,4,6)]
    for K in grid:
        if ok(p,K,2*K,1500):
            e1,e2=min(c1,d1),min(c2,d2);al,be=c2-e2,c1-e1;err=[]
            for s in (240,1500,10**4,10**6):
                n=np.arange(0,s+1,max(1,s//2000));m=s-n;q=al*n+be*m;A=c2*n-e1*m;B=c1*m-e2*n;j=(A>0)&(B>0);err.append(round(float(((K*np.log(s)+2*K)/q[j]).max()),4))
            print(p,'K=%.2f'%K,'K/C^2=%.2f'%(K/C/C),'max error bound at s=240,1500,1e4,1e6',err,flush=True);break
    else: print(p,'none in grid')
