# writes predictions.json BEFORE any solve; uses the LP predictor only
import sys,json,time; from cases import *
Z=np.arange(1,60)/60
def curve(G): return np.array([R(G,z,n=16) for z in Z])
def dump(L,f):
    json.dump(L,open(f,'w'))
rec=lambda G,c,**k:dict(a=G.a.tolist(),b=G.b.tolist(),D1=G.D1.tolist(),D2=G.D2.tolist(),Rm=c[:,0].round(5).tolist(),Rp=c[:,1].round(5).tolist(),**k)
if sys.argv[1]=='det':
    o={}
    for k,G in deliberate().items():
        c=curve(G);o[k]=rec(G,c,note=G.note,out=G.out);print(k,'|',G.note,'|',[tuple(x) for x in c[[5,17,29,41,53]].round(3)],'gap',(c[:,1]-c[:,0]).max().round(3),flush=True)
    dump(o,'pred_det.json')
else:
    rng=np.random.default_rng(777);o={};nv=nc=0;tried=und=nonm=0;t=time.time()
    while (nv<24 or nc<8) and time.time()-t<400:
        G=random_table(rng);tried+=1
        q=[R(G,z,n=10) for z in (.2,.5,.8)]
        if max(x[1]-x[0] for x in q)>.05 and sum(x[1]-x[0]>.05 for x in q)>1: und+=1;continue
        sp=q[2][0]-q[0][0]
        if sp<-.02: nonm+=1;kind='nonmono'
        elif sp>.05: kind='var'
        else: kind='const'
        if kind=='const' and (nc>=8 or not .05<q[1][0]<.95): continue
        if kind=='var' and nv>=24: continue
        c=curve(G);inc=np.diff(c[:,0]).min()>-1e-3
        if kind=='nonmono' or not inc: kind='nonmono'
        nv+=kind=='var';nc+=kind=='const'
        o['r%d_%s'%(tried,kind)]=rec(G,c,note=kind,out=int(kind=='nonmono'));print(tried,kind,c[[5,17,29,41,53],0].round(3),flush=True)
    print('tried',tried,'undetermined',und,'nonmono',nonm,'var',nv,'const',nc);dump(o,'pred_rand.json')
