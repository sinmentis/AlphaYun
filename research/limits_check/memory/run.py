import json,sys,time;from rules import *
a,b=int(sys.argv[1]),int(sys.argv[2]);P={r['name']:r for r in json.load(open('pred.json'))};o=open(f'res{a}.jsonl','w');Z=np.arange(12,109)
for name,f,a1,a2,t in draw(4101,3)[a::b]:
    q=time.time();r=P[name];Lo,i0,r0=solve(t,130,0,1e-7,600);Hi,i1,r1=solve(t,130,1,1e-7,600);nk=t['nk']
    pr=np.repeat(((np.array(r['lo'])+np.array(r['hi']))/2)[:,None],nk,1) if r['kind']=='share' else np.repeat(((np.array(r['u0'])+np.array(r['u1']))/2)[None],97,0)
    law2=np.repeat(c2(Z/120,a1[0],a1[1],a2[0],a2[1])[:,None],nk,1);R=dict(name=name,E=[],W=[],E2=[],sweeps=[i0,i1],res=[r0,r1])
    def jumps(c): d=np.abs(np.diff(c[:,0]));j=np.where(d>.3)[0];return [(Z[x]+.5)/120 for x in j]
    for s in (30,60,120):
        g=[x for x in Z if x*s%120==0]
        def err(law):
            J=jumps(law);k=[x for x in g if all(abs(x/120-y)>.1 for y in J)]
            return max(abs((Lo+Hi)[x*s//120,s-x*s//120]/2-law[x-12]).max() for x in k)
        R['E'].append(err(pr));R['E2'].append(err(law2));R['W'].append(max((Hi-Lo)[x*s//120,s-x*s//120].max() for x in g))
    R['P']=[[float((Lo+Hi)[round(x*120),120-round(x*120),k]/2) for x in(.2,.3,.4,.5,.6,.7,.8)] for k in range(nk)]
    o.write(json.dumps(R)+'\n');o.flush();print(name,a1,a2,'E',np.round(R['E'],4),'W',np.round(R['W'],4),'rival',np.round(R['E2'],4),'sw',i0,i1,'%.0fs'%(time.time()-q),flush=True)
