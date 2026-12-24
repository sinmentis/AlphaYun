"""Charging in contested states (.01<P<.99), both energies >=10, and the smallest charge probability any optimal strategy allows there."""
import sys; sys.dont_write_bytecode=True
from run_mixing import *
for q,k in [((3,0,3,0),'base'),((3,1,3,1),'weak cost 2,2'),((3,1,3,1),'gain 3,3'),((4,2,4,2),'weak cost 2,2'),((3,1,3,2),'weak cost 1,3'),((2,1,4,1),'weak cost 2,2'),((4,3,3,1),'gain 4,1'),((2,3,4,1),'weak cost 2,2'),((5,0,2,1),'gain 3,3')]:
    s=160;p1,p2=players(q,VAR[k],s);N,M=np.mgrid[0:s+1,0:s+1];U,L,Z,i=bracket_on(p1,p2,N+M==s,wtol=1e-7,chunk=20,maxit=120,smax=s+12);_,X,_=solve(p1,p2,Z,maxit=1,pol=True,smax=s+12)
    P=(1+Z)/2;ok=(P>.01)&(P<.99)&(N>=10)&(M>=10)&(N+M<=s);c=np.maximum(X[...,0],X[...,8])*ok;J=np.argwhere(c>1e-6);T=N+M
    big=ok&(T>=80);forced=[]
    for a,b in J[np.argsort(-c[tuple(J.T)])][:15]:
        A,_,_=matrix(p1,p2,Z,a,b);forced.append((int(a),int(b),round(float(P[a,b]),3),[round(ranges(A)[1][0][0],4),round(ranges(-A.T)[1][0][0],4)]))
    print(q,k,'contested states',int(ok.sum()),'with charging',len(J),'| of those with n+m>=80:',int((c[big]>1e-6).sum()),'| max charge',round(float(c.max()),4),'max charge n+m>=80',round(float((c*big).max()),4),'| largest cases (n,m,P,[min charge P1,P2]):',forced[:4],flush=True)
