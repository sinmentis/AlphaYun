import json,sys,time,hashlib;from rules import *
if __name__=='__main__':
    out=[];z=np.arange(12,109)/120
    for name,f,a1,a2,t in draw(int(sys.argv[1]),int(sys.argv[2])):
        u0,u1=fast(t);R=dict(name=name,fam=f,p1=a1,p2=a2,nk=t['nk'],u0=u0.round(8).tolist(),u1=u1.round(8).tolist())
        bad=[drift(t,p,.5,sign=True)[2] for p in (.1,.3,.5,.7,.9)]
        if max(bad)==0:
            q=np.array([curve(t,x) for x in z]);R.update(kind='share',lo=q[:,0].round(6).tolist(),hi=q[:,1].round(6).tolist());gap=np.nanmax(q[:,1]-q[:,0])
            print(name,a1,a2,'nk',t['nk'],'SHARE law; rho at .2 .3 .4 .5 .6 .7 .8',q[[12,24,36,48,60,72,84],0].round(3),'max(rho+ - rho-) %.1e'%gap,'C2',c2(z[[12,24,36,48,60,72,84]],a1[0],a1[1],a2[0],a2[1]).round(3))
        else:
            R.update(kind='decisive' if max(u1-u0)<1e-6 else 'mixed');print(name,a1,a2,'nk',t['nk'],R['kind'],'bad',bad,'u0',u0.round(4),'u1',u1.round(4))
        out.append(R)
    s=json.dumps(out);open(sys.argv[3],'w').write(s);print(time.strftime('%F %T'),hashlib.sha256(s.encode()).hexdigest())
