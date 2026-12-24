"""Part (b): solved stage strategies against predicted mixing. For each state the full range of each action's probability over ALL
optimal stage strategies (value tolerance 1e-9) is computed with HiGHS on a matrix rebuilt in Python.
What was frozen beforehand in PREDICTIONS.txt for the one-sided cell: player 1's top attack O(1/s), his counter 1-O(1/s), player 2 attacks with
probability 1-P. The frozen line "if d1>=c1 player 1 plays the top attack with probability 1-O(1/s)" is right for d1>c1 only: for d1=c1 the
top attack and the counter tie, and mixing_more.log shows optimal strategies with top attack anywhere between about P and 1-O(1/s). That player 2 CHARGES there with small positive probability was found by the solver, not predicted.
usage: run_mixing.py (the seven original cells) | run_mixing.py more (second settings for the exceptions, added after refereeing)"""
import sys,json; sys.dont_write_bytecode=True
from run_grid import *; from scipy.optimize import linprog
NAME=['charge','A1','A2','D1','D2']
def matrix(p,q,V,s,o,u=None,w=None):
    def acts(a,b,s,o,u):
        return [(0,0)]+[(1,i) for i in range(1,a.L+1) if a.c[i]<=s]+[(2,i) for i in range(1,b.L+1) if a.d<=s and b.c[i]<=o and (a.K<0 or u<a.K)]
    X,Y=acts(p,q,s,o,u),acts(q,p,o,s,w);M=np.zeros((len(X),len(Y)))
    for i,(t1,k1) in enumerate(X):
        for j,(t2,k2) in enumerate(Y):
            a1,a2=k1*(t1==1),k2*(t2==1);b2=t2==2 and (k2>=a1 if q.cover else k2==a1);b1=t1==2 and (k1>=a2 if p.cover else k1==a2)
            if a1>a2 and not b2:M[i,j]=1
            elif a2>a1 and not b1:M[i,j]=-1
            else:
                ns=min(p.M,s+(p.g if t1==0 else -p.c[k1] if t1==1 else -p.d));no=min(q.M,o+(q.g if t2==0 else -q.c[k2] if t2==1 else -q.d))
                M[i,j]=V[ns,no] if u is None else V[ns,no,u+1 if t1==2 else 0,w+1 if t2==2 else 0]
    return M,X,Y
def ranges(M,tol=1e-9):
    m,n=M.shape;r=linprog(np.r_[np.zeros(m),-1],A_ub=np.c_[-M.T,np.ones(n)],b_ub=np.zeros(n),A_eq=np.r_[np.ones(m),0][None],b_eq=[1],bounds=[(0,None)]*m+[(None,None)],method='highs');v=-r.fun
    out=[]
    for i in range(m):
        e=np.eye(m)[i];a=[linprog(sg*e,A_ub=-M.T,b_ub=np.full(n,-(v-tol)),A_eq=np.ones((1,m)),b_eq=[1],bounds=[(0,1)]*m,method='highs') for sg in (1,-1)]
        out.append((a[0].fun,-a[1].fun) if all(x.status==0 for x in a) else (np.nan,np.nan))
    return v,out
CASES=[((3,0,3,0),'base'),((3,1,3,1),'weak cost 2,2'),((4,2,4,2),'weak cost 2,2'),((3,1,3,2),'weak cost 2,2'),((2,3,4,1),'weak cost 2,2'),((3,1,3,1),'weak P1 only'),((3,1,3,1),'no weak')]
if __name__=='__main__':
    if sys.argv[1:]==['more']:
        CASES=[((3,3,4,1),'weak cost 2,2'),((5,5,3,1),'weak cost 2,2'),((5,1,3,2),'weak P1 only'),((4,2,4,2),'weak P1 only'),((5,2,5,2),'no weak'),((2,1,4,1),'no weak')]
    o=open('mixing_more.jsonl' if sys.argv[1:] else 'mixing.jsonl','w')
    for q,k in CASES:
        v=VAR[k];w=eff(v)
        for s in (60,120,240):
            p1,p2=players(q,v,s);N,MM=np.mgrid[0:s+1,0:s+1];U,L,Z,i=bracket_on(p1,p2,abs(N+MM-s)<=1,wtol=1e-8,chunk=20,maxit=200,smax=s+12);_,X,_=solve(p1,p2,Z,maxit=1,pol=True,smax=s+12)
            # global: top attack vs own win probability on shares with law in (.05,.95); charge anywhere with both energies >= 10
            z=np.arange(s+1)/s;n=np.arange(s+1);m=s-n;pr=(1+Z[n,m])/2;pol=X[n,m];lw=klaw(n*1.,m,*q,*w);mid=(lw>.05)&(lw<.95) if k!='no weak' else (n>9)&(m>9)
            chg=X[...,[0,8]].max(-1);box=(N>=10)&(MM>=10)&(N+MM<=s)
            R=dict(q=q,variant=k,s=s,width=i['width'],top1=float(abs(pol[mid,2]-pr[mid]).max()),top2=float(abs(pol[mid,10]-1+pr[mid]).max()),maxtop1=float(pol[mid,2].max()),mintop1=float(pol[mid,2].min()),weak=[float(pol[mid,1].max()*s),float(pol[mid,9].max()*s)],charge=float(chg[box].max()),charge_line=float(chg[n,m][(n>9)&(m>9)].max()),states=[])
            for x in ((.4,.5,.6) if k!='weak P1 only' else (.3,.35,.4)):
                a=round(x*s);b=s-a;M,A1,A2=matrix(p1,p2,Z,a,b);val,r1=ranges(M);_,r2=ranges(-M.T);h=1e-3*s;f=lambda n,m:float(klaw(np.array(n*1.),np.array(m*1.),*q,*w))
                e1=(q[2]-min(q[3],q[2]))*(f(a,b-h)-f(a,b+h))/(2*h);e2=(q[0]-min(q[1],q[0]))*(f(a+h,b)-f(a-h,b))/(2*h)
                lab=lambda A:[('charge','A','D')[t]+(str(kk) if t else '') for t,kk in A]
                R['states'].append(dict(n=a,m=b,P=(1+val)/2,law=f(a,b),valerr=abs(val-Z[a,b]),weak_pred=[e1,e2],p1={l:r for l,r in zip(lab(A1),r1)},p2={l:r for l,r in zip(lab(A2),r2)}))
            o.write(json.dumps(R)+'\n');o.flush()
            print(f"\n{q} {k} s={s} width {i['width']:.1e} | max|top1-P| {R['top1']:.4f} max|top2-(1-P)| {R['top2']:.4f} top1 in [{R['mintop1']:.3f},{R['maxtop1']:.3f}] | s*weak {np.round(R['weak'],2)} | max charge, both>=10: {R['charge']:.4f}")
            for S in R['states']:print('  ',(S['n'],S['m']),'P %.4f law %.4f'%(S['P'],S['law']),'weak pred',np.round(S['weak_pred'],5),*[' | P%d '%j+' '.join('%s[%.4f,%.4f]'%(l,*r) for l,r in S['p%d'%j].items()) for j in (1,2)],flush=True)
