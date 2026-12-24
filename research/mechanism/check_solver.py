"""Validation on known cases (not grid cells): project 5-energy game, HiGHS stage solutions, Rule.step transitions."""
import sys,time,numpy as np; sys.dont_write_bytecode=True
from mech import *; from scipy.optimize import linprog
sys.path.insert(0,'/Volumes/WorkSSD/workspace/AlphaYun')
from src.model.env import Rule
def lpv(M):
    m,n=M.shape;r=linprog(np.r_[np.zeros(m),-1],A_ub=np.c_[-M.T,np.ones(n)],b_ub=np.zeros(n),A_eq=np.r_[np.ones(m),0][None],b_eq=[1],bounds=[(0,None)]*m+[(None,None)],method='highs');return -r.fun
p=P(5,[1,2,3]);t=time.time();U,L,X,a,b=bracket(p,p);print('cap5 L3 V(1,0)',U[1,0],L[1,0],'known 0.623727856439; bracket',abs(U-L).max(),a,b,time.time()-t)
r=Rule(5,3,1);A=6;V=np.zeros((6,6));bad=0
from itertools import product
for s,o in product(range(6),range(6)):
    a1=np.flatnonzero(r.available_actions(s,o));a2=np.flatnonzero(r.available_actions(o,s))
    M=np.zeros((len(a1),len(a2)))
    for i,x in enumerate(a1):
        for j,y in enumerate(a2):
            ns,no,g=r.step(s,o,x,y);M[i,j]=1 if g==2 else -1 if g==1 else U[ns,no]
    V[s,o]=lpv(M)
print('residual of our V under the project Rule + HiGHS',abs(V-U).max())
for c,d,KK in(([1,2],0,2),([1,3],1,-1),([2,4],1,-1),([2],1,-1)):
    p=P(60 if KK<0 else 25,c,d,K=KK);t=time.time();U,L,X,a,b=bracket(p,p);print(c,d,KK,'bracket width',abs(U-L).max(),'antisym',abs(U+(L.T if KK<0 else L.transpose(1,0,3,2))).max(),a,b,'%.1fs'%(time.time()-t))
