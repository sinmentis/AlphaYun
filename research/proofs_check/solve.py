# independent solver (linprog) for small caps; checks C3, exact-win lemma, C5 strict monotonicity/uniqueness/termination
import numpy as np, sys
from scipy.optimize import linprog
def val(A):
    r,c=A.shape
    lo=A.min(1).max();hi=A.max(0).min()
    if hi-lo<1e-15: 
        x=np.zeros(r);x[A.min(1).argmax()]=1;return lo,x
    R=linprog(np.r_[np.zeros(r),-1],A_ub=np.c_[-A.T,np.ones(c)],b_ub=np.zeros(c),A_eq=[np.r_[np.ones(r),0]],b_eq=[1],bounds=[(0,None)]*r+[(None,None)],method='highs-ds')
    return -R.fun,R.x[:r]
def game(M,ca1,cd1,ca2,cd2):
    # ca: list of attack costs per level; cd: list of counter costs per level
    L=len(ca1)
    def acts(own,opp,ca,cd,co): return [('C',0)]+[('A',k) for k in range(L) if ca[k]<=own]+[('D',k) for k in range(L) if cd[k]<=own and co[k]<=opp]
    def res(n,m,i,j):
        a=i[1] if i[0]=='A' else -1;b=j[1] if j[0]=='A' else -1
        if a>b and j!=('D',a): return 'W'
        if b>a and i!=('D',b): return 'L'
        k=lambda t,ca,cd: -1 if t[0]=='C' else ca[t[1]] if t[0]=='A' else cd[t[1]]
        return (min(M,n-k(i,ca1,cd1)),min(M,m-k(j,ca2,cd2)))
    G={}
    for n in range(M+1):
        for m in range(M+1):
            I=acts(n,m,ca1,cd1,ca2);J=acts(m,n,ca2,cd2,ca1); G[n,m]=(I,J,[[res(n,m,i,j) for j in J] for i in I])
    return G
def mat(R,V): return np.array([[1. if r=='W' else 0. if r=='L' else V[r] for r in row] for row in R])
def solve(G,M,start=.5,tol=1e-9,maxit=400):
    V=np.full((M+1,M+1),start)
    for it in range(maxit):
        d=0
        for k,(I,J,R) in G.items():
            v=val(mat(R,V))[0];d=max(d,abs(v-V[k]));V[k]=v
        if d<tol:break
    return V,it,d
if __name__=='__main__':
    if sys.argv[1]=='win':
        rng=np.random.default_rng(int(sys.argv[2])); M=9
        for t in range(int(sys.argv[3])):
            c1,c2=rng.integers(1,5,2);d1,d2=rng.integers(0,6,2)
            if t%2: d1,d2=c1+rng.integers(0,2),c2+rng.integers(0,2)
            w1,w2=rng.integers(1,c1+1),rng.integers(1,c2+1)
            V,it,d=solve(game(M,[w1,c1],[d1,d1],[w2,c2],[d2,d2]),M)
            e1,e2=min(d1,c1),min(d2,c2);x=y=0.;k=0;eq=[]
            for n in range(M+1):
                for m in range(M+1):
                    if e2 and n//c1>m//e2: x=max(x,1-V[n,m]);k+=1
                    if e1 and m//c2>n//e1: y=max(y,V[n,m]);k+=1
                    if d1>=c1 and d2>=c2 and n//c1==m//c2: eq.append(V[n,m])
            print((c1,d1,c2,d2),'weak',(w1,w2),'sweeps',it,'res %.0e'%d,'certain states',k,'max deviation from 1/0: %.1e %.1e'%(x,y),'equal-floor range',(round(min(eq),4),round(max(eq),4)) if eq else '',flush=True)
    elif sys.argv[1]=='equal':
        for ca,d,M in (([1,2],2,8),([1,3],3,9),([2,3],4,9),([1,2,4],4,9),([2,2],3,8),([3,3],3,9)):
            V,it,r=solve(game(M,ca,[d]*len(ca),ca,[d]*len(ca)),M);n,m=np.mgrid[0:M+1,0:M+1]
            print('costs',ca,'counter',d,'min P over n>m',V[n>m].min(),'diagonal',V[n==m].min(),V[n==m].max(),flush=True)
    else:
        for L,S in ((2,2),(2,3),(3,3),(2,5),(3,5)):
            G=game(S,list(range(1,L+1)),[0]*L,list(range(1,L+1)),[0]*L)
            Vs=[solve(G,S,s0,1e-11,600)[0] for s0 in (0.,1.,.3)]
            V=Vs[0]; X={k:val(mat(R,V))[1] for k,(I,J,R) in G.items()}
            # both stage-optimal: y = mirror of x.  survival probability after many rounds
            idx=list(G);T=np.zeros((len(idx),)*2)
            for k in idx:
                I,J,R=G[k];x=X[k];y=X[k[::-1]]
                for i in range(len(I)):
                    for j in range(len(J)):
                        if R[i][j] not in('W','L'): T[idx.index(k),idx.index(R[i][j])]+=x[i]*y[j]
            print('L',L,'S',S,'spread of 3 starts %.1e'%max(abs(Vs[0]-Vs[1]).max(),abs(Vs[0]-Vs[2]).max()),'min own-energy step %.3e'%np.diff(V,axis=0).min(),'min opp step %.3e'%(-np.diff(V,axis=1)).min(),'spectral radius of non-terminating chain %.4f'%abs(np.linalg.eigvals(T)).max(),'2V(1,0)-1=%.12f'%(2*V[1,0]-1),flush=True)
