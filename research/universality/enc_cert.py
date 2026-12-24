"""Enclosure of the UNCAPPED value: iterate upward from 0 with 0 outside the box, downward from 1 with 1 outside. Monotone, so every iterate is a bound."""
import sys,json,time,ctypes;from uni import *
_e=ctypes.CDLL(HERE+'/libenc_cert.so')
def enc(G,M,vo,tol,maxit,V=None):
    A1,A2=G.a.shape;V=np.full((M+1,M+1),float(vo)) if V is None else V;d=lambda q:q.ctypes.data_as(ctypes.POINTER(ctypes.c_double));ip=lambda q:q.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    ii=[np.ascontiguousarray(q,dtype=np.int32) for q in (G.D1,G.D2,G.rq1,G.nd1,G.rq2,G.nd2)];a=np.ascontiguousarray(G.a);b=np.ascontiguousarray(G.b);r,g=ctypes.c_double(),ctypes.c_double()
    it=_e.solve(M,A1,A2,d(a),d(b),*[ip(q) for q in ii],ctypes.c_double(vo),ctypes.c_double(tol),maxit,d(V),None,None,ctypes.byref(r),ctypes.byref(g));return V,(it,r.value,g.value)
if __name__=='__main__':
    f,part,np_,M,mx=sys.argv[1],*map(int,sys.argv[2:6]);L=json.load(open(f));Z=np.arange(1,60)/60;out={};tag=sys.argv[6];only=sys.argv[7:]
    SS=[s for s in (60,120,240,480,960,1920) if s<=M*.9]
    for k,g in [x for x in L.items() if (x[0] in only if only else not x[1]['out'])][part::np_]:
        t=time.time();G=Game(g['a'],g['b'],g['D1'],g['D2']);Rm,Rp=np.array(g['Rm']),np.array(g['Rp'])
        lo,i0=enc(G,M,0,1e-6,mx);hi,i1=enc(G,M,1,1e-6,mx)
        use=(Z>.0999)&(Z<.9001)
        for i in np.where(np.abs(np.diff(Rm))>.15)[0]: use&=~(np.abs(Z-(Z[i]+Z[i+1])/2)<=.05)
        o=[]
        for s in SS:
            n=np.round(Z*s).astype(int);l,h=lo[n,s-n],hi[n,s-n];d=np.maximum(np.maximum(Rm-h,l-Rp),0)[use];mid=(l+h)/2;dm=np.maximum(np.maximum(Rm-mid,mid-Rp),0)[use]
            o.append([s,float((h-l)[use].max()),float(d.max()),float(dm.max()),float(dm.mean())])
        out[k]=dict(rows=o,info=[i0,i1]);json.dump(out,open(f'enc_{tag}_{part}.json','w'))
        print('%-22s'%k,' '.join('%d:w%.3f sep%.3f mid%.3f avg%.4f |'%tuple(x) for x in o),i0[0],i1[0],'gap %.0e'%max(i0[2],i1[2]),'%.0fs'%(time.time()-t),flush=True)
