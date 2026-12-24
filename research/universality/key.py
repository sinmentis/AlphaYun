"""Check the theorem's key inequality for every in-class table: with W=max(g-0,0), g smooth, strictly increasing, below R_minus,
the stage value of W exceeds W by at least c/s at every sampled state with W>0. Done for both players (upper bound = flipped game)."""
import json,ctypes,sys;from uni import *;from scipy.stats import norm
S=ctypes.CDLL(HERE+'/libstage.so');rng=np.random.default_rng(11);Z=np.arange(1,60)/60
def stage(G,n,m,W):
    A1,A2=G.a.shape;N=len(n);B=np.zeros((N,A1,A2));w=W(n,m)
    for i in range(A1):
        for j in range(A2): B[:,i,j]=G.a[i,j]-w*(G.a[i,j]+G.b[i,j])+(1-G.a[i,j]-G.b[i,j])*(W(n-G.D1[i,j],m-G.D2[i,j])-w)   # payoff minus w
    o1=(n[:,None]>=G.rq1).astype(np.uint8);o2=(m[:,None]>=G.rq2).astype(np.uint8);v,g=np.zeros(N),np.zeros(N);d=lambda q:q.ctypes.data_as(ctypes.c_void_p)
    B=np.ascontiguousarray(B);S.stages(N,A1,A2,d(B),d(o1),d(o2),d(v),d(g));return v,w,g
def side(G,R,eps=.03,w=.006):
    R=np.maximum.accumulate(np.minimum.accumulate(R[::-1])[::-1]);lev=np.r_[-.05,R];step=np.diff(lev);zz=np.r_[Z+2.5/60]
    g=lambda z:lev[0]-.02+sum(d*norm.cdf((z-c)/w) for d,c in zip(step,zz) if d>1e-6)+eps*(z-1)
    W=lambda n,m:np.maximum(g(n/np.maximum(n+m,1)),0)
    N=6000;s=np.floor(10**rng.uniform(6.5,7.5,N));z=rng.random(N);n=np.floor(z*s);m=s-n;m[:600]=rng.integers(0,13,600);n[:600]=s[:600]-m[:600]
    k=W(n,m)>1e-3
    if not k.any(): return None
    v,p,gap=stage(G,n[k],m[k],W);return (v*(n+m)[k]).min(),int(k.sum()),(gap*(n+m)[k]).max()
if __name__=='__main__':
    bad=0
    for f in ('pred_det.json','pred_rand.json'):
        for k,g in json.load(open(f)).items():
            if g['out']: continue
            G=Game(g['a'],g['b'],g['D1'],g['D2']);lo=side(G,np.array(g['Rm']));up=side(G.flip(),1-np.array(g['Rp'])[::-1])
            ok=all(q is None or q[0]>0 for q in(lo,up));bad+=not ok
            print('%-14s'%k,'lower',None if lo is None else '%.4f n=%d gap*s %.0e'%lo,'| upper',None if up is None else '%.4f n=%d gap*s %.0e'%up,'' if ok else '  <-- VIOLATION',flush=True)
    print('tables with a violation:',bad)
