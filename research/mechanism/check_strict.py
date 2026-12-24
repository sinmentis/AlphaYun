"""Added after refereeing: second and third setting with d1>c1 strictly. Player 1's top attack, all optimal strategies, contested states of one line."""
import sys; sys.dont_write_bytecode=True
from run_mixing import *
for q in ((2,4,5,2),(3,5,4,1)):
    for s in (60,120,240):
        p1,p2=players(q,VAR['weak cost 2,2'],s);N,M=np.mgrid[0:s+1,0:s+1];U,L,Z,i=bracket_on(p1,p2,N+M==s,wtol=1e-6,chunk=20,maxit=200,smax=s+12);r=[]
        for n in range(4,s-3):
            P_=(1+Z[n,s-n])/2
            if .1<P_<.9:
                A,X,Y=matrix(p1,p2,Z,n,s-n);v,R=ranges(A);d=dict(zip(X,R));t=ranges(-A.T)[1];e=dict(zip(Y,t));r.append((d[1,2][0],d[1,2][1],d[2,2][1] if (2,2) in d else 0,d[0,0][1],abs(e[1,2][0]-1+P_),abs(e[1,2][1]-1+P_)))
        r=np.array(r);print(q,s,len(r),'states: top attack of P1 in [%.4f,%.4f], his counter at most %.1e, charge at most %.1e, |P2 top-(1-P)| at most %.1e'%(r[:,0].min(),r[:,1].max(),r[:,2].max(),r[:,3].max(),r[:,4:].max()),'P width %.0e'%i['width'],flush=True)
