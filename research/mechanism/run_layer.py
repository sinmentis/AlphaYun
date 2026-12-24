"""Larger stocks: one-sided weak attack (slow cells) and the boundary layer with no effective weak attack.
usage: run_layer.py onesided|onesided2|layer"""
import sys,json,time; sys.dont_write_bytecode=True
from run_grid import *
if __name__=='__main__':
    mode=sys.argv[1];o=open(f'{mode}.jsonl','w')
    if mode=='onesided':todo=[((3,1,3,1),'weak P1 only'),((4,1,4,1),'weak P1 only'),((4,2,4,2),'weak P1 only'),((2,1,4,1),'weak P2 only')]
    elif mode=='onesided2':todo=[((4,3,3,1),'weak P2 only'),((3,1,3,2),'weak P1 only'),((4,3,3,1),'weak P1 only')]
    else:todo=[((3,1,3,1),'no weak'),((4,1,4,1),'no weak'),((4,2,4,2),'no weak'),((3,1,3,1),'no weak gain 3,3'),((3,1,3,1),'cover both weak 2,2'),((4,1,4,1),'cover both weak 2,2')]
    for q,k in todo:
        v=VAR[k];w=eff(v);R=dict(q=q,variant=k,s=[],E=[],Emean=[],width=[],P=[],where=[],half=[])
        if mode=='layer':
            X,Y=layer(q[0],q[1],v['g'][0],v['w'][0])
        for s in (60,120,240,480)+((960,) if v['w'][1] is None or v['w'][0] is None else ())+((1920,3840) if mode=='onesided2' else ()):
            t=time.time();p1,p2=players(q,v,s);n,m=np.mgrid[0:s+1,0:s+1]*1.;k_=n+m==s
            U,L,Z,i=bracket_on(p1,p2,k_,wtol=2e-3 if s>480 else 5e-4,chunk=20,maxit=160,smax=s+12);n,m=n[k_],m[k_];pr=(1+Z[k_])/2
            if mode=='layer':
                x=(n-m)/np.sqrt(s);law=np.interp(abs(x),X,Y,right=1.);law=np.where(x>=0,law,1-law)
            else:law=klaw(n,m,*q,*w)
            e=abs(pr-law);R['s'].append(s);R['E'].append(e.max());R['Emean'].append(e.mean());R['width'].append(i['width']);R['where'].append(n[e.argmax()]/s);R['P'].append([float(np.interp(z,n/s,pr)) for z in (.2,.3,.4,.5,.6,.7)])
            h=np.interp(.9,pr,n-m) if mode=='layer' else 0;R['half'].append(float(h))
            print(q,k,'s',s,'max err %.4f at share %.3f mean %.4f'%(e.max(),R['where'][-1],e.mean()),'width %.1e'%i['width'],'lead for P=.9: %.1f, /sqrt(s) %.3f'%(h,h/np.sqrt(s)) if mode=='layer' else ('law',law[(s*np.array([.3,.4])).astype(int)].round(3),'P',pr[(s*np.array([.3,.4])).astype(int)].round(3)),'sweeps',i['sweeps'],'%.0fs'%(time.time()-t),flush=True)
        o.write(json.dumps(R)+'\n');o.flush()
