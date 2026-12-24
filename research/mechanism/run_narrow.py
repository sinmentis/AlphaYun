"""Cell with the second narrowest fan at larger stock, value from the +1/-1 bracket."""
import sys; sys.dont_write_bytecode=True
from run_grid import *
q,k=(3,1,3,2),'weak P1 only'
for s in (120,240,480,960,1920):
    v=VAR[k];p1,p2=players(q,v,s);n=np.arange(s+1);m=s-n;N,M=np.mgrid[0:s+1,0:s+1];U,L,_,i=bracket_on(p1,p2,N+M==s,wtol=2e-3,chunk=10,maxit=80,smax=s+10);P=(2+U[n,m]+L[n,m])/4;e=abs(P-klaw(n*1.,m,*q,*eff(v)));print(q,k,s,'max err %.4f at %.3f mean %.4f'%(e.max(),e.argmax()/s,e.mean()),'width %.1e'%i['width'],i['sweeps'],flush=True)
