"""Python wrapper for mech.c. P(...) builds a player; bracket(...) solves from +1 and from -1."""
import ctypes,os,numpy as np
class Pl(ctypes.Structure): _fields_=[(k,ctypes.c_int) for k in('M','L','d','g','cover','K')]+[('c',ctypes.c_int*4)]
_l=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libmech.dylib'))
ABSENT=10**6
_d=lambda a:a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if a is not None else None
def P(M,c,d=0,g=1,cover=0,K=-1):
    p=Pl(M,len(c),d,g,cover,K)
    for k,v in enumerate(c,1):p.c[k]=v
    return p
def shape(p,q): return (p.M+1,q.M+1)+((p.K+1,q.K+1) if p.K>=0 or q.K>=0 else ())
def solve(p,q,start=0.,tol=1e-11,maxit=400,pol=False,smax=10**9):
    if (p.K>=0)!=(q.K>=0): sh=(p.M+1,q.M+1,max(p.K,0)+1,max(q.K,0)+1)
    else: sh=shape(p,q)
    V=np.array(np.broadcast_to(np.asarray(start,float),sh),order='C'); X=np.zeros(sh+(16,)) if pol else None; r=ctypes.c_double();g=ctypes.c_double()
    it=_l.solve(ctypes.byref(p),ctypes.byref(q),ctypes.c_double(tol),maxit,smax,_d(V),_d(X),ctypes.byref(r),ctypes.byref(g))
    return V,X,dict(it=it,res=r.value,gap=g.value)
def bracket(p,q,**k):
    U,X,a=solve(p,q,1.,**k);L,_,b=solve(p,q,-1.,**{**k,'pol':False}); return U,L,X,a,b

def bracket_on(p,q,mask,wtol=1e-6,chunk=20,maxit=1500,**k):
    """Sweep from +1 and -1 until the bracket on mask is below wtol or stops shrinking. The iterates bound the value at
    every sweep, so the reported width is honest whatever the stopping point. Returns U,L,Z (Z from start 0), info."""
    U,L,Z=1.,-1.,0.;w0=9.;N=0;gap=0;same=0
    while N<maxit:
        U,_,a=solve(p,q,U,tol=1e-11,maxit=chunk);L,_,b=solve(p,q,L,tol=1e-11,maxit=chunk);Z,_,c=solve(p,q,Z,tol=1e-11,maxit=chunk)
        N+=chunk;gap=max(a['gap'],b['gap'],c['gap']);w=(U-L)[mask].max();same=same+1 if w>.98*w0 else 0
        if w<wtol or same>=2:break
        w0=w
    return U,L,Z,dict(sweeps=N,gap=gap,width=float(w)/2,res=max(a['res'],b['res'],c['res']))
