import sys,json,time; from uni import *
f,part,np_=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); M=250; L=json.load(open(f)); Z=np.arange(1,60)/60; out={}
for k,g in list(L.items())[part::np_]:
    t=time.time();G=Game(g['a'],g['b'],g['D1'],g['D2']);Rm,Rp=np.array(g['Rm']),np.array(g['Rp'])
    lo,i0=solve(G,M,0,1e-7,150);hi,i1=solve(G,M,1,1e-7,150);P=(lo+hi)/2
    use=(Z>.0999)&(Z<.9001)
    for i in np.where(np.abs(np.diff(Rm))>.15)[0]: use&=~(np.abs(Z-(Z[i]+Z[i+1])/2)<=.05)
    e=[];br=0
    for s in (60,120,240):
        n=np.round(Z*s).astype(int);p=P[n,s-n];br=max(br,(hi-lo)[n,s-n][use].max());d=np.maximum(np.maximum(Rm-p,p-Rp),0)[use];e.append((d.max(),d.mean()))
    E=[x[0] for x in e];r=E[2]/max(E[1],1e-15)
    v='supported' if E[2]<.01 or (E[0]>E[1]>E[2] and r<.8 and E[2]<.08) else 'FAILED' if E[2]>.02 and r>.9 else 'open'
    out[k]=dict(E=E,mean=[x[1] for x in e],bracket=br,verdict=v,out=g['out'],P240=p.tolist(),info=[i0,i1])
    print('%-24s %-10s out=%d E %s mean %s bracket %.1e sweeps %d/%d gap %.0e P240(.1,.3,.5,.7,.9) %s %.0fs'%(k,v,g['out'],np.round(E,4),np.round([x[1] for x in e],4),br,i0[0],i1[0],max(i0[2],i1[2]),p[[5,17,29,41,53]].round(3),time.time()-t),flush=True)
    json.dump(out,open(f.replace('pred','res').replace('.json','_%d.json'%part),'w'))
