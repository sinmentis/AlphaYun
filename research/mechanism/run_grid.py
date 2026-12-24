"""Solve every grid cell. usage: run_grid.py part nparts -> grid_<part>.jsonl; cells already in grid_done_*.jsonl are skipped"""
import sys,json,time; sys.dont_write_bytecode=True
from mech import *; from cells import *
def players(q,v,s):
    c1,d1,c2,d2=q;w=[ABSENT if x is None else x for x in v['w']];M=[round(x*s) for x in v['cap']]
    return P(M[0],[w[0],c1],d1,v['g'][0],v['cov'][0]),P(M[1],[w[1],c2],d2,v['g'][1],v['cov'][1])
if __name__=='__main__':
    a,b=map(int,sys.argv[1:3]);o=open(f'grid_{a}.jsonl','w');import glob;done={(tuple(r['q']),r['variant']) for f in glob.glob('grid_done_*.jsonl') for r in map(json.loads,open(f))};todo=[(q,k) for q in SET for k in VAR if (q,k) not in done][a::b]
    for q,k in todo:
        v=VAR[k];w=eff(v);J=jumps(lambda n,m:klaw(n,m,*q,*w));R=dict(q=q,variant=k,E=[],Emean=[],EK=[],EKall=[],width=[],P=[],info=[],t=[])
        for s in (60,120,240):
            t=time.time();p1,p2=players(q,v,s);n,m=np.mgrid[0:p1.M+1,0:p2.M+1]*1.;k_=abs(n+m-s)<=1
            U,L,Z,inf=bracket_on(p1,p2,k_,wtol=2e-4,chunk=10,maxit=600,smax=s+20);n,m=n[k_],m[k_];pr=(1+Z[k_])/2;e=abs(pr-c2law(n,m,*q));f=abs(pr-klaw(n,m,*q,*w));z=n/(n+m)
            keep=np.all([abs(z-j)>.1 for j in J],axis=0) if J else z>-1
            R['E'].append(e.max());R['Emean'].append(e.mean());R['EKall'].append(f.max());R['EK'].append(f[keep].max());R['width'].append(((U-L)[k_]/2).max())
            R['P'].append([float((1+Z[int(round(x*s)),s-int(round(x*s))])/2) if round(x*s)<=p1.M and s-round(x*s)<=p2.M else None for x in (.3,.4,.5,.6,.7)])
            R['info'].append(inf);R['t'].append(time.time()-t)
        o.write(json.dumps(R)+'\n');o.flush();print(q,k,'E',np.round(R['E'],4),'EK',np.round(R['EK'],4),'width',np.round(R['width'],5),'gap',max(x['gap'] for x in R['info']),'sweeps',[x['sweeps'] for x in R['info']],'%.1fs'%sum(R['t']),flush=True)
