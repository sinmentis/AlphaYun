"""Tests added after refereeing. usage: run_repair.py layer|limit|unclear|cells|cycles0|cycles1. Predictions: PREDICTIONS2.txt.
layer2 derivation. Near (counter,counter) with V=F: player 1 is indifferent between counter and T if player 2 charges with probability (c1-d1)V_n/(1-V),
between counter and charge if player 2 attacks with probability (g1+d1)V_n/(1+V). The value equation of the counter row becomes
d1 V_n+d2 V_m = V_n V_m [a/(1-V)-b/(1+V)], a=(c1-d1)(g2+d2), b=(c2-d2)(g1+d1); V=F(xi) gives xi/2 = d1 d2 F' [a/(1-F)-b/(1+F)]. Formal only."""
import sys,json,time; sys.dont_write_bytecode=True
from run_grid import *; from write_predictions2 import LAYER,LIM; import mech
mode=sys.argv[1];o=open('repair_%s.jsonl'%mode,'w')
def line(q,v,s,**k):
    p1,p2=players(q,v,s);n=np.arange(s+1);m=s-n;N,M=np.mgrid[0:p1.M+1,0:p2.M+1];U,L,Z,i=bracket_on(p1,p2,N+M==s,chunk=10,**k)
    ok=(n<=p1.M)&(m<=p2.M);n,m=n[ok],m[ok];return n,m,(1+Z[n,m])/2,i
if mode=='layer':
    for q,g in LAYER:
        for s in (60,120,240,480,960):
            t=time.time();n,m,pr,i=line(q,{**B,'w':(None,None),'g':g},s,wtol=1e-3,maxit=160,smax=s+12);l=layer2(n,m,q,g);e=abs(pr-l);z=n/s
            zz=np.linspace(0,1,20001);r=dict(q=q,g=g,s=s,E=e.max(),width=i['width'],half=float(np.interp(.5,pr,z)),half_pred=float(np.interp(.5,layer2(zz*s,(1-zz)*s,q,g),zz)));o.write(json.dumps(r)+'\n')
            print(q,g,s,'max err %.4f'%r['E'],'P=1/2 at share %.4f, predicted %.4f'%(r['half'],r['half_pred']),'P width %.0e'%i['width'],'%.0fs'%(time.time()-t),flush=True)
if mode=='limit':
    for x,y in LIM:
        for s in (30,60,120,240):
            if s==240 and max(k or 0 for k in(x[2],y[2]))>2:continue
            t=time.time();p,r=[P(s,c,d,K=-1 if k is None else k) for c,d,k in (x,y)];n,m=np.mgrid[0:s+1,0:s+1];k=n+m==s
            U,L,Z,i=bracket_on(p,r,k,wtol=2e-4,chunk=15,maxit=300,smax=s+12);pr=(1+Z[k])/2;l=np.array([limlaw2(a/s,(x[2],y[2]),(x[0][-1],y[0][-1]),(x[1],y[1])) for a in range(s+1)])
            e=abs(pr-l[:,None,None]);R=dict(p1=x,p2=y,s=s,E=e[:,0,0].max(),Eall=e.max(),width=i['width']);o.write(json.dumps(R)+'\n');print(x,y,s,'max err at zero counters %.4f, over all counters %.4f, P width %.0e, %.0fs'%(R['E'],R['Eall'],R['width'],time.time()-t),flush=True)
if mode=='unclear':
    for q,k in (((3,1,3,2),'weak P1 only'),((3,1,3,2),'weak P2 only'),((3,1,3,2),'cover P1 only'),((4,2,4,2),'weak P1 only'),((4,3,3,1),'weak P1 only'),((4,3,3,1),'cover P1 only'),((4,3,3,1),'cover P2 only'),((4,3,3,1),'weak P2 only')):
        v=VAR[k];w=eff(v);J=jumps(lambda n,m:klaw(n,m,*q,*w));E=[]
        for s in (240,480,960):
            t=time.time();n,m,pr,i=line(q,v,s,wtol=1e-3,maxit=120,smax=s+12);l=klaw(n*1.,m,*q,*w);z=n/s;keep=np.all([abs(z-j)>.1 for j in J],axis=0) if J else z>-1;e=abs(pr-l)[keep];E.append(e.max())
            up=float((pr-l).max());print(q,k,s,'LK err %.4f'%E[-1],'largest P-LK %.4f, largest LK-P %.4f'%(up,(l-pr).max()),'P width %.0e'%i['width'],'%.0fs'%(time.time()-t),flush=True);o.write(json.dumps(dict(q=q,variant=k,s=s,E=E[-1],width=i['width'],over=up))+'\n')
if mode=='cells':
    # more settings with d1>=c1 (first four after the referee, last two new), more costs, gains, caps
    T=[(q,k) for q in ((3,3,4,1),(5,5,3,1),(3,3,3,0),(2,2,3,1),(2,4,5,2),(4,6,3,2)) for k in ('weak P1 only','weak P2 only')]
    T+=[((3,1,3,1),{'g':(1,6)}),((3,1,3,1),{'w':(30,30)}),((3,1,3,1),{'w':(0,0)}),((5,1,3,2),{'cap':(1,.4)}),((5,2,4,1),{'w':(7,2),'g':(2,5)}),((2,1,5,2),{'g':(5,1),'cap':(.7,1)})]
    for q,k in T:
        v=VAR[k] if isinstance(k,str) else {**B,**k};E=[];W=[]
        for s in (60,120,240):
            n,m,pr,i=line(q,v,s,wtol=1e-3,maxit=300,smax=s+20);E.append(abs(pr-c2law(n*1.,m,*q)).max());W.append(i['width'])
        o.write(json.dumps(dict(q=q,v=k,E=E,width=W))+'\n');print(q,k,'C2 err',np.round(E,4),'P width',['%.0e'%x for x in W],flush=True)
if mode[:-1]=='cycles':
    # discounted value against the iterate from 0 in every C2 cell whose bracket at s=240 is at least as wide as its reported error
    G=ctypes.c_double.in_dll(mech._l,'GAM');rows={}
    for f in ['grid_done_a.jsonl','grid_0.jsonl','grid_1.jsonl']:
        for l in open(f):r=json.loads(l);rows[tuple(r['q']),r['variant']]=r
    T=[(q,k) for q in SET for k in VAR if predict(q,VAR[k])['mine']=='HOLDS' and rows[q,k]['width'][2]>=rows[q,k]['E'][2]];print(len(T),'cells')
    for q,k in T[int(mode[-1])::2]:
        s=40;p1,p2=players(q,VAR[k],s);N,M=np.mgrid[0:p1.M+1,0:p2.M+1];K_=N+M<=s;G.value=1;Z,_,i0=solve(p1,p2,0.,tol=1e-13,maxit=600);r=[]
        for g in (1e-2,1e-3,1e-4):
            G.value=1-g;D,_,i=solve(p1,p2,Z,tol=g*1e-3,maxit=3000);r.append((float('%.2g'%(abs(D-Z)[K_].max()/2)),float('%.0e'%(i['res']/g/2))))
        G.value=1;o.write(json.dumps(dict(q=q,variant=k,r=r))+'\n');print(q,k,'from-0 residual %.0e'%i0['res'],'(max |P_disc-P_from0|, bound on its solver error) at 1-gamma=1e-2,1e-3,1e-4:',r,flush=True)
