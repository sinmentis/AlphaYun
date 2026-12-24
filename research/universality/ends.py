import json;from uni import *
P=[.02,.1,.2,.3,.4,.5,.6,.7,.8,.9,.98]
bad=[]
for f in ('pred_det.json','pred_rand.json'):
    for k,g in json.load(open(f)).items():
        if g['out']: continue
        G=Game(g['a'],g['b'],g['D1'],g['D2']);Rm,Rp=g['Rm'],g['Rp']
        # endpoint condition: H(p;1)>0 for p<R-(59/60), H(p;0)<0 for p>R+(1/60)
        h1=[H(G,p,1.) for p in P if p<Rm[-1]-.01];h0=[H(G,p,0.) for p in P if p>Rp[0]+.01]
        m1=min(h1,default=9);m0=max(h0,default=-9)
        if m1<1e-6 or m0>-1e-6: bad.append(k);print(k,'min H at z=1:',round(m1,4),' max H at z=0:',round(m0,4))
print('endpoint condition fails in',len(bad),bad)
for k in ('r309_const','r329_const','r5_const'):
    g=json.load(open('pred_rand.json'))[k];G=Game(g['a'],g['b'],g['D1'],g['D2'])
    print(k,[(z,[round(float(H(G,p,z)),3) for p in P]) for z in (0.,.1,.9,1.)]); 
    t=H(G,.4,.9,True); print('  x at p=.4,z=.9',t[1].round(3) if t not in (np.inf,-np.inf) else t, 'charge weight in x',)
