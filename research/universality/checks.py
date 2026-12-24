import json;from uni import *;from enc_cert import enc
# (a) every table predicted with the theorem gives both players an action that costs nothing whatever happens
bad=[];rise=[]
for f in ('pred_det.json','pred_rand.json'):
    for k,g in json.load(open(f)).items():
        G=Game(g['a'],g['b'],g['D1'],g['D2'])
        if not ((G.rq1==0).any() and (G.rq2==0).any()): bad.append(k)
print('tables without an always-legal action:',bad)
# (b) income tables: value at exactly zero stock against the limit as z->0
for inc in (1,2):
    G=bozan([1,3],-inc,[1,3],-inc);A,_=enc(G,500,0,1e-7,300);B,_=enc(G,500,1,1e-7,300)
    print('income',inc,'limit formula at z->0: %.4f'%(inc/(3+inc)),'bounds on P(0,s), s=60..480:',[(s,round(float(A[0,s]),4),round(float(B[0,s]),4)) for s in (60,120,240,480)])
# (c) widths of uncapped tables: shrink factors of successive widths at (8,8)
o={};[o.update(json.load(open('growopen_%d.json'%i))) for i in (0,1)]
w=np.array([[r[1] for r in v] for v in o.values()]);d=-np.diff(w,axis=1);q=d[:,2]/d[:,1];ex=w[:,3]-d[:,2]*q/(1-q)
print(len(o),'tables; width at (8,8), box 128: min %.4f max %.4f'%(w[:,3].min(),w[:,3].max()),'| last/previous decrease: min %.2f max %.2f'%(q.min(),q.max()),'| geometric extrapolation of the width: min %.4f max %.4f'%(ex.min(),ex.max()))
