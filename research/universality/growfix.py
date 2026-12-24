"""Capped tables whose predicted curve is not increasing in z: does the value depend on how endless play is scored?
No undiscounted value iteration. low(lam): endless play scored 0 and the game stopped (scored 0) with chance 1-lam per surviving round; solved by policy
iteration with exact linear solves; P1's strategy guarantees at least low(lam) however endless play is scored. upp(lam)=1-low(lam) of the flipped table.
low<=value scored 0<=value scored 1<=upp. So upp-low small => scoring is irrelevant (numerical certificate).
Dependence is shown exactly by an always-legal row that never lets P2 win together with an always-legal column that never lets P1 win: each player can then
hold the other's winning chance at 0 from every state, so the value is 0 if endless play is scored 0 and 1 if it is scored 1, at every cap and without a cap."""
import sys,json,ctypes,time;from uni import *;import scipy.sparse as sp;from scipy.sparse.linalg import splu
S=ctypes.CDLL(HERE+'/libstagexy.so');dp=lambda q:q.ctypes.data_as(ctypes.c_void_p)
class Low:
    def __init__(s,G,M):
        s.G=G;s.M=M;s.A1,s.A2=G.a.shape;n,m=[q.ravel() for q in np.mgrid[0:M+1,0:M+1]];s.N=len(n)
        s.nx=np.empty((s.N,s.A1,s.A2),int);s.c=1-G.a-G.b
        for i in range(s.A1):
            for j in range(s.A2): s.nx[:,i,j]=np.clip(n-G.D1[i,j],0,M)*(M+1)+np.clip(m-G.D2[i,j],0,M)
        s.o1=(n[:,None]>=G.rq1).astype(np.uint8);s.o2=(m[:,None]>=G.rq2).astype(np.uint8);assert s.o1.any(1).all() and s.o2.any(1).all()
    def B(s,V,lam): return np.ascontiguousarray(s.G.a+lam*s.c*V[s.nx])
    def stage(s,B):
        v,g=np.zeros(s.N),np.zeros(s.N);X,Y=np.zeros((s.N,s.A1)),np.zeros((s.N,s.A2));S.stagesxy(s.N,s.A1,s.A2,dp(B),dp(s.o1),dp(s.o2),dp(v),dp(g),dp(X),dp(Y));return v,X,g.max()
    def reply(s,X,lam,j):  # exact best reply of P2 to the stationary X, by policy iteration started at the pure reply j
        r=np.arange(s.N)
        for _ in range(200):
            p=lam*X*s.c[:,j].T;P=sp.csc_matrix((p.ravel(),(np.repeat(r,s.A1),s.nx[r,:,j].ravel())),shape=(s.N,s.N))
            V=splu(sp.identity(s.N,format='csc')-P).solve((X*s.G.a[:,j].T).sum(1))
            Q=np.einsum('ni,nij->nj',X,s.B(V,lam));Q[s.o2==0]=9;k=Q.argmin(1);imp=Q[r,k]<Q[r,j]-1e-14
            if not imp.any(): return V,j,(Q[r,j]-Q[r,k]).max()
            j=np.where(imp,k,j)
        return V,j,(Q[r,j]-Q[r,k]).max()
    def run(s,lams,mx=60):
        V=np.zeros(s.N);j=s.o2.argmax(1);best=V
        for lam in lams:
            for it in range(mx):
                v,X,g=s.stage(s.B(V,lam));W,j,res=s.reply(X,lam,j);W=W-res/(1-lam)   # subtract the solver error, inflated by the horizon
                d=np.abs(W-V).max();V=np.clip(W,0,1);best=np.maximum(best,V)
                if d<1e-9: break
        return best
def pure_hold(G):
    r=[i for i in range(len(G.rq1)) if G.rq1[i]==0 and not G.b[i].any()];c=[j for j in range(len(G.rq2)) if G.rq2[j]==0 and not G.a[:,j].any()];return r,c
L=json.load(open('pred_rand.json'));L={k:g for k,g in L.items() if g['out']};L['growing']=json.load(open('pred_det.json'))['growing']
if __name__=='__main__':
    part,np_=int(sys.argv[1]),int(sys.argv[2]);caps=list(map(int,sys.argv[3].split(',')));lams=[1-1e-2,1-1e-4,1-1e-6,1-1e-8];out={}
    ks=list(L)[::-1][part::np_]
    for k in ks:
        t=time.time();g=L[k];G=Game(g['a'],g['b'],g['D1'],g['D2']);r,c=pure_hold(G);o=dict(rows=r,cols=c,gap={})
        if not (r and c):
            for M in caps:
                lo=Low(G,M).run(lams).reshape(M+1,M+1);hi=1-Low(G.flip(),M).run(lams).reshape(M+1,M+1).T;o['gap'][M]=float((hi-lo).max());h=M//2;o.setdefault('mid',{})[M]=[float(lo[h,h]),float(hi[h,h])]
        out[k]=o;json.dump(out,open('grow_%d_%s.json'%(part,sys.argv[3]),'w'))
        print(k,'hold rows',r,'cols',c,{a:'%.2g'%b for a,b in o['gap'].items()},o.get('mid'),'%.1fs'%(time.time()-t),flush=True)
