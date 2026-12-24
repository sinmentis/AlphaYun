"""Part (c): at most K counters in a row, counters in the state. usage: run_limit.py part nparts"""
import sys,json,time; sys.dont_write_bytecode=True
from mech import *; from laws import *
CASES=[([1,2],0,1),([1,2],0,2),([1,2],0,4),([1,2,3],0,1),([1,2,3],0,4),([1,2,3],0,2),([1,3],1,2),([1],0,2),([3],0,2),([1,2],0,0),([1,2,3],0,8)]
STOCK={0:(30,60,120,240),1:(30,60,120,240),2:(30,60,120,240),4:(30,60,120,180),8:(30,60,100)}
if __name__=='__main__':
    a,b=map(int,sys.argv[1:3]);o=open(f'limit_{a}.jsonl','w')
    for c,d,K in CASES[a::b]:
        R=dict(c=c,d=d,K=K,s=[],E=[],Eall=[],Eshare=[],width=[],P=[],info=[]);
        for s in STOCK[K]:
            t=time.time();p=P(s,c,d,K=K);n,m=np.mgrid[0:s+1,0:s+1];k=abs(n+m-s)<=1
            U,L,Z,i=bracket_on(p,p,k,wtol=2e-4,chunk=15,maxit=600);pr=(1+Z[k])/2;z=n[k]/(n+m)[k]
            law=np.array([limlaw(x,K,(c[-1],)*2,(d,d)) if K and len(c)>1 else (x>.5)+.5*(x==.5) for x in z]);w=abs(z-.5)>.1 if K==0 or len(c)==1 else z>-1
            sh=c2law(n[k]*1.,m[k],c[-1],d,c[-1],d);e=abs(pr-law[:,None,None])[w];R['s'].append(s);R['E'].append(e[:,0,0].max());R['Eall'].append(e.max());R['Eshare'].append(abs(pr[:,0,0]-sh).max());R['width'].append(i['width']);i['t']=time.time()-t;R['info'].append(i)
            R['P'].append([float((1+Z[round(x*s),s-round(x*s),0,0])/2) for x in (.2,.3,.4,.5,.6,.7,.8)])
            print('costs',c,'d',d,'K',K,'s',s,'err new law %.4f (all counters %.4f) err C1/C2 law %.4f'%(R['E'][-1],R['Eall'][-1],R['Eshare'][-1]),'P(.2,.3,.4)',np.round(R['P'][-1][:3],3),{k:(float('%.2g'%v)) for k,v in i.items()},flush=True)
        o.write(json.dumps(R)+'\n');o.flush()
