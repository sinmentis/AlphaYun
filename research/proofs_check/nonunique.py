"""Costly counters: the one-round equation has many solutions (Proposition 8 of PROOFS.md).
Four starts per setting: 0, 1, and 0 / 1 with the states (0,0) and (1,1) set to 1/2.
Usage: nonunique.py caps settings [max sweeps], e.g. nonunique.py "[60,120]" "[(3,1,3,1)]". Needs cc."""
import sys,os,ctypes,subprocess,tempfile,numpy as np
here=os.path.dirname(os.path.abspath(__file__)); tmp=tempfile.mkdtemp(); so=os.path.join(tmp,'nu.so')
subprocess.check_call(['cc','-O2','-shared','-fPIC','-o',so,os.path.join(here,'nonunique.c'),'-lm'])
lib=ctypes.CDLL(so); D=np.ctypeslib.ndpointer(np.float64,flags='C'); I=ctypes.c_int
lib.run.argtypes=[I]*5+[D,ctypes.c_double,I]; lib.run.restype=ctypes.c_double
for q in eval(sys.argv[2]):
    c1,d1,c2,d2=q; e1,e2=min(c1,d1),min(c2,d2)
    for M in eval(sys.argv[1]):
        n,m=np.mgrid[0:M+1,0:M+1]; s=n+m; A=c2*n-e1*m; B=c1*m-e2*n
        law=np.where(A<=0,0,np.where(B<=0,1,A/np.maximum(A+B,1)))
        out=[];res=[]
        for start,pin in ((0.,0),(1.,0),(0.,1),(1.,1)):
            V=np.full((M+1)**2,start)
            if pin: V[0]=V[M+2]=.5
            res.append(lib.run(M,*q,V,1e-13,int(sys.argv[3]) if len(sys.argv)>3 else 20000)); out.append(V.reshape(M+1,M+1))
        g=out[1]-out[0]; h=abs(out[3]-out[2]); k=(s>=M-1)&(s<=M+1)
        print(q,'cap',M,'last change %.0e'%max(res),'| values at (0,0) and (1,1):',[(round(float(V[0,0]),6),round(float(V[1,1]),6)) for V in out],
              '| start 1 minus start 0: min %.0e, max for n+m within 1 of cap %.5f'%(g.min(),g[k].max()),
              '| same with the two states set to 1/2: max over all states %.0e'%h.max(),
              '| max distance to law, n+m within 1 of cap: %s'%[round(float(abs(V-law)[k].max()),4) for V in out],flush=True)
