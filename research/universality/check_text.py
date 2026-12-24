"""Checks the closed forms of GENERAL_THEOREM.md, Sections 5 and 6, against the linear-program predictor on random costs,
and the mixtures of Section 5.3 against every legal column (three levels, affordability rule, s=1e7, linear test function)."""
from uni import *
rng=np.random.default_rng(3);clip=lambda x:min(1,max(0,x))
def cmp(G,f,z,w,k): 
    r=R(G,z);w[k]=max(w.get(k,0),abs(r[0]-f),abs(r[1]-f));cnt[k]=cnt.get(k,0)+1
w={};cnt={}
for t in range(40):
    c1,c2=map(int,rng.integers(2,8,2));w1,w2=map(int,rng.integers(0,8,2));d1,d2=map(int,rng.integers(0,8,2));z=rng.uniform(.05,.95);r=z/(1-z);e1,e2=min(c1,d1),min(c2,d2)
    A=c2*z-e1*(1-z);B=c1*(1-z)-e2*z
    if e1<c1 or e2<c2: cmp(bozan([w1,c1],d1,[w2,c2],d2),clip(A/(A+B)),z,w,'C2')
    if abs(c2*z-c1*(1-z))>.05: cmp(bozan([w1,c1],d1,[w2,c2],d2,leak1=.2,leak2=.1),float(c2*z>c1*(1-z)),z,w,'leak both')
    if d1<c1: cmp(bozan([w1,c1],d1,[w2,c2],d2,leak1=.2),clip((c2*r-e1)/(c1-e1)),z,w,'leak one')
    i1,i2=-int(rng.integers(0,8)),-int(rng.integers(0,8))
    if c1*c2>i1*i2: a=c2*z-i1*(1-z);b=c1*(1-z)-i2*z;cmp(bozan([w1,c1],i1,[w2,c2],i2),clip(a/(a+b)),z,w,'income')
    if abs(e2*z-e1*(1-z))>.05:
        cmp(bozan([w1,c1],d1,[w2,c2],d2,cover=True),float(e2*z>e1*(1-z)),z,w,'cover');cmp(bozan([c1],d1,[c2],d2),float(e2*z>e1*(1-z)),z,w,'single')
    ph=rng.uniform(.1,.9);cmp(bozan([w1,c1],d1,[w2,c2],d2,clash=(rng.uniform(.1,1),ph)),ph,z,w,'clash')
print('largest difference',w);print('comparisons',cnt)
# Section 5.3 mixtures: gain*s against every legal column, W linear (g'=const), three levels, affordability rule
bad=0;mn=9;nb=nsm=0
for t in range(4000):
    c1,c2=map(int,rng.integers(1,8,2));d1,d2=map(int,rng.integers(0,9,2));wk1=list(map(int,rng.integers(0,9,2)));wk2=list(map(int,rng.integers(0,9,2)))
    if d1>=c1 and d2>=c2: continue
    G=bozan(wk1+[c1],[int(rng.integers(0,9)),int(rng.integers(0,9)),d1],wk2+[c2],[int(rng.integers(0,9)),int(rng.integers(0,9)),d2],g=tuple(map(int,rng.integers(1,6,2))),aff=True)
    s=1e7;e1,e2=min(c1,d1),min(c2,d2);small=rng.random()<.5
    m=float(rng.integers(0,c2)) if small else np.floor(rng.uniform(.02,.98)*s);n=s-m;z=n/s;A=c2*z-e1*(1-z);B=c1*(1-z)-e2*z;top=1. if small else clip(A/(A+B))
    if top<.1: continue
    p=rng.uniform(.05,min(top,1)-.02) if not small else rng.uniform(.05,.9);H_=A*(1-p)-B*p;sl=1.;mu=.01;x=np.zeros(7);wi=1+int(rng.integers(0,2))  # acts C,A1,A2,A3,D1,D2,D3
    if m>=c2:
        lam=sl*z*max(c2-d2,0)
        if d1<c1: x[3]=p+mu/s;x[wi]+=lam/s;x[6]=1-x[3]-x[wi]
        else: x[3]=1-lam/s;x[wi]=lam/s
    else: x[3]=1-1/s;x[wi]=1/s
    nb+=not small;nsm+=small
    for i in range(7):
        if x[i]>0: assert G.rq1[i]<=n and G.nd1[i]<=m
    for j in range(7):
        if G.rq2[j]<=m and G.nd2[j]<=n:
            g=0
            for i in range(7):
                S=1-G.a[i,j]-G.b[i,j];n2=n-G.D1[i,j];m2=m-G.D2[i,j];g+=x[i]*(G.a[i,j]*(1-p)-G.b[i,j]*p+S*sl*(n2/(n2+m2)-z))
            tgt=(1-p) if small else min(sl*H_,mu);
            if g*s<tgt-1e-3: bad+=1;print('BAD',c1,d1,c2,d2,p,z,j,g*s,tgt)
            mn=min(mn,g*s-tgt)
print('mixture check: states with m>=c2 or drawn large',int(nb),'states with m<c2',int(nsm),'violations',bad,'min excess',mn)
