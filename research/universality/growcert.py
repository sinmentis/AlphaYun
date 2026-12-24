"""Second part of the study of tables with a decreasing curve: for tables without the exact two-sided hold, bracket the capped value.
P1's stationary strategy X is taken from the stopped game at lam; its guarantee is then recomputed exactly at lam2=1-1e-11 (stopping scored 0), which is a
valid lower bound on the value with endless play scored 0. Numerical error is bounded by (equation residual) x (longest expected duration over replies)."""
import sys,json,time;from growfix import *
def longest(g,X,lam):
    r=np.arange(g.N);j=g.o2.argmax(1);H=X@g.c
    for _ in range(300):
        p=lam*X*g.c[:,j].T;P=sp.csc_matrix((p.ravel(),(np.repeat(r,g.A1),g.nx[r,:,j].ravel())),shape=(g.N,g.N));D=splu(sp.identity(g.N,format='csc')-P).solve(np.ones(g.N))
        Q=1+lam*np.einsum('ni,ij,nij->nj',X,g.c,D[g.nx]);Q[g.o2==0]=-1;k=Q.argmax(1);imp=Q[r,k]>Q[r,j]*(1+1e-9)
        if not imp.any(): return D.max()
        j=np.where(imp,k,j)
    return np.inf
def low(G,M):
    g=Low(G,M);V=np.zeros(g.N);j=g.o2.argmax(1);best=np.zeros(g.N);info=None;l2=1-1e-11
    for e in (2,3,4,5,6,7,8,9):
        lam=1-10.**-e
        for it in range(80):
            v,X,gp=g.stage(g.B(V,lam));W,j,res=g.reply(X,lam,j);d=np.abs(W-V).max();V=np.clip(W,0,1)
            if d<1e-11: break
        W,j2,_=g.reply(X,l2,j);Q=np.einsum('ni,nij->nj',X,g.B(W,l2));Q[g.o2==0]=9;res=max(0,(W-Q.min(1)).max());D=longest(g,X,l2)
        c=np.clip(W-res*D,0,1)
        if c.sum()>best.sum(): best,info=c,(e,it,float(res*D),float(D))
    return best,info
if __name__=='__main__':
    part,np_=int(sys.argv[1]),int(sys.argv[2]);caps=list(map(int,sys.argv[3].split(',')));out={}
    ks=[k for k in list(L)[::-1] if not all(pure_hold(Game(*[L[k][q] for q in('a','b','D1','D2')])))][part::np_]
    for k in ks:
        t=time.time();g=L[k];G=Game(g['a'],g['b'],g['D1'],g['D2']);r,c=pure_hold(G);o={}
        for M in caps:
            lo,i=low(G,M) if not c else (np.zeros((M+1)**2),'exact 0');hi,j=low(G.flip(),M) if not r else (np.zeros((M+1)**2),'exact 1')
            lo=lo.reshape(M+1,M+1);hi=1-hi.reshape(M+1,M+1).T;o[M]=dict(gap=float((hi-lo).max()),lo_info=i,hi_info=j,mid=[float(lo[M//2,M//2]),float(hi[M//2,M//2])])
        out[k]=dict(rows=r,cols=c,caps=o);json.dump(out,open('growcert_%d_%s.json'%(part,sys.argv[3]),'w'))
        print(k,'rows',r,'cols',c,{M:('%.2g'%x['gap'],x['mid'],x['lo_info'],x['hi_info']) for M,x in o.items()},'%.1fs'%(time.time()-t),flush=True)
