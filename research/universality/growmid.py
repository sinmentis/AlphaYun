"""Fourth part of the study of tables with a decreasing curve: the deliberate table (attack 1, counter pays 2). (a) capped value by iteration from 0 and 1 to convergence, then the strategy from
that value re-evaluated exactly as in growcert.py; (b) uncapped value bracketed by scoring exits from the box 0 or 1 (every iterate is a bound)."""
import sys;from growcert import *;from enc_cert import enc
g=L['growing'];G=Game(g['a'],g['b'],g['D1'],g['D2'])
for M,mx in ((8,20000),(16,60000),(24,60000)):
    A,i=solve(G,M,0,1e-13,mx);B,j=solve(G,M,1,1e-13,mx);r=Low(G,M);v,X,_=r.stage(r.B(A.ravel(),1.));l2=1-1e-11;W,k,_=r.reply(X,l2,r.o2.argmax(1))
    Q=np.einsum('ni,nij->nj',X,r.B(W,l2));Q[r.o2==0]=9;res=max(0,(W-Q.min(1)).max());D=longest(r,X,l2);lo=np.clip(W-res*D,0,1).reshape(M+1,M+1);hi=1-lo.T  # table is symmetric
    print('cap',M,'sweeps',i[0],j[0],'gap of iterates %.1e'%(B-A).max(),'certified width %.1e'%(hi-lo).max(),'longest play %.0f'%D,'V on n+m=M',((A+B)/2)[np.arange(0,M+1,M//8),M-np.arange(0,M+1,M//8)].round(4),flush=True)
for M in (16,32,64,128,256):
    A,i=enc(G,M,0,1e-9,3000 if M<200 else 1200);B,j=enc(G,M,1,1e-9,3000 if M<200 else 1200);print('uncapped, box',M,'sweeps',i[0],j[0],'width at (2,2),(4,4),(8,8),(4,8):',[round(float((B-A)[q]),4) for q in ((2,2),(4,4),(8,8),(4,8))],flush=True)
