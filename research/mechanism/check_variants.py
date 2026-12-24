"""Second implementation of every rule switch: rebuild each stage matrix in Python (run_mixing.matrix), solve it with HiGHS, and
compare with the C fixed point at every state of small games (cap 9), including covering counters, gains and counter limits."""
import sys,json; sys.dont_write_bytecode=True
from run_mixing import *
def lpv(M):
    m,n=M.shape;return -linprog(np.r_[np.zeros(m),-1],A_ub=np.c_[-M.T,np.ones(n)],b_ub=np.zeros(n),A_eq=np.r_[np.ones(m),0][None],b_eq=[1],bounds=[(0,None)]*m+[(None,None)],method='highs').fun
w=0
for q,k in (((3,1,3,2),'gain 4,1'),((2,3,4,1),'cover P1 only'),((4,2,4,2),'cover both weak 2,2'),((2,1,4,1),'weak P2 only'),((5,0,2,1),'weak cost 1,3'),((4,3,3,1),'cap .6,1')):
    p1,p2=players(q,VAR[k],9);Z,_,i=solve(p1,p2,0.,tol=1e-13,maxit=3000);e=max(abs(lpv(matrix(p1,p2,Z,s,o)[0])-Z[s,o]) for s in range(p1.M+1) for o in range(p2.M+1));print(q,k,'max stage residual %.1e'%e,'C residual %.1e'%i['res']);w=max(w,e)
for c,d,K in(([1,2],0,1),([1,2,3],0,4),([1,3],1,2)):
    p=P(7,c,d,K=K);Z,_,i=solve(p,p,0.,tol=1e-13,maxit=3000);e=max(abs(lpv(matrix(p,p,Z,s,o,u,v)[0])-Z[s,o,u,v]) for s in range(8) for o in range(8) for u in range(K+1) for v in range(K+1));print('limit',c,d,K,'max stage residual %.1e'%e);w=max(w,e)
print('worst',w,'| worst stage-value difference in mixing.jsonl',max(S['valerr'] for l in open('mixing.jsonl') for S in json.loads(l)['states']))
