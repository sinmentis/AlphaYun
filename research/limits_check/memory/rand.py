"""Random memory rules: the clash of the hand game, but costs, next memory and the availability of counters are random functions of
(joint memory, own action, other action). usage: rand.py predict | rand.py solve part nparts"""
import json,sys,hashlib,time;from core import *
def make(g):
    nk=int(g.integers(2,6));p=Player(1,lambda j,x:x!=WAIT,base(1,0),lambda j,x,y:0);t0=table(p,p);sh=(nk,5,5);t=dict(nk=nk,A=5)
    for q in 'ab': t[q]=np.repeat(t0[q],nk,0)
    for q in ('D1','D2'):
        D=g.integers(0,5,sh).astype(np.int32)
        if q=='D1': D[:,C,:]=-1
        else: D[:,:,C]=-1
        t[q]=np.ascontiguousarray(D)
    t['Q']=g.integers(0,nk,sh).astype(np.int32)
    t['r1']=np.maximum(0,t['D1'].max(2)).astype(np.int32);t['r2']=np.ascontiguousarray(np.maximum(0,t['D2'].max(1)).astype(np.int32))
    for r in('r1','r2'):
        for k in range(nk):
            if g.random()<.3: t[r][k,3:]=-1   # no counters in this memory state
    return t
def tabs(seed=5201,N=16):
    g=np.random.default_rng(seed);return [make(g) for _ in range(N)]
Z=np.arange(12,109)
if __name__=='__main__':
    if sys.argv[1]=='predict':
        o=[]
        for i,t in enumerate(tabs()):
            bad=max(drift(t,p,.5,sign=True)[2] for p in(.1,.3,.5,.7,.9));q=np.array([curve(t,z/120) for z in Z]);o.append(dict(i=i,bad=bad,lo=q[:,0].tolist(),hi=q[:,1].tolist()))
            print(i,'nk',t['nk'],'bad',bad,q[[12,24,36,48,60,72,84],0].round(3),'max gap %.1e'%(q[:,1]-q[:,0]).max(),'nondecreasing',bool((np.diff(q[:,0])>-1e-5).all()))
        s=json.dumps(o);open('pred_rand.json','w').write(s);print(time.strftime('%F %T'),hashlib.sha256(s.encode()).hexdigest())
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3]);P=json.load(open('pred_rand.json'))
        for i,t in list(enumerate(tabs()))[a::b]:
            r=P[i];law=(np.array(r['lo'])+np.array(r['hi']))/2;j=[(Z[x]+.5)/120 for x in np.where(np.diff(law)>.3)[0]];E=[];W=[];q=time.time()
            Lo,i0,_=solve(t,130,0,1e-7,600);Hi,i1,_=solve(t,130,1,1e-7,600)
            for s in(30,60,120):
                k=[x for x in Z if x*s%120==0 and all(abs(x/120-y)>.1 for y in j)];E.append(max(abs((Lo+Hi)[x*s//120,s-x*s//120]/2-law[x-12]).max() for x in k));W.append(max((Hi-Lo)[x*s//120,s-x*s//120].max() for x in k))
            print('table',i,'nk',t['nk'],'E',np.round(E,4),'W',np.round(W,4),'jumps',j,i0,i1,'%.0fs'%(time.time()-q),flush=True)
