from uni import *; from scipy.optimize import brentq
import json
# closed form for ordered attacks with hit chances: p solves n/m = (c1 x+e1(1-x))/(c2 y+e2(1-y))
def formula(z,c1,e1,c2,e2,h1T,h1w,h2T,h2w):
    def rat(p):
        x=max([h*p/(h*p+h1T*(1-p)) for h in h2w]);y=max([h*(1-p)/(h*(1-p)+h2T*p) for h in h1w]);return (c1*x+e1*(1-x))/(c2*y+e2*(1-y))
    r=z/(1-z);f=lambda p:rat(p)-r
    return 0. if f(1e-12)>0 else 1. if f(1-1e-12)<0 else brentq(f,1e-12,1-1e-12)
rng=np.random.default_rng(4);w=0;cnt=0
for t in range(40):
    K=int(rng.integers(2,5));c1,c2=rng.integers(2,8,(2,K));d1,d2=rng.integers(0,8,(2,K));h1,h2=rng.uniform(.1,1,(2,K))
    if d1[-1]>=c1[-1] and d2[-1]>=c2[-1]: continue
    G=bozan(list(c1),list(d1),list(c2),list(d2),h1=list(h1),h2=list(h2))
    for z in rng.uniform(.05,.95,3):
        a=formula(z,c1[-1],min(d1[-1],c1[-1]),c2[-1],min(d2[-1],c2[-1]),h1[-1],h1[:-1],h2[-1],h2[:-1]);r=R(G,z);w=max(w,abs(a-r[0]),abs(a-r[1]));cnt+=1
print('closed form (ordered attacks, any costs, any hit chances, 2-4 levels) vs LP predictor: max diff',w,'over',cnt)
Z=np.arange(6,55)/60
pred=.4+.2*Z;open('pred_income2.txt','w').write('income 2, attack 3, both: P=(3n+2m)/(5(n+m))\n'+str(pred.tolist()))
from enc_cert import enc
G=bozan([1,3],-2,[1,3],-2)
lo,i=enc(G,560,0,1e-6,300);hi,j=enc(G,560,1,1e-6,300)
for s in (60,120,240,480):
    n=np.round(Z*s).astype(int);print(s,'width',(hi-lo)[n,s-n].max().round(4),'max err of midpoint',abs((hi+lo)[n,s-n]/2-pred).max().round(4))
for aff in (False,True):
    V,i=solve(bozan([1,3],1,[1,3],1,aff=aff),480);print('affordability rule',aff,V[[48,144,240,336],[432,336,240,144]].round(4))
