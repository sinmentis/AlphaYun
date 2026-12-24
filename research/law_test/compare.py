import sys,csv,glob; sys.path.insert(0,'/Volumes/WorkSSD/workspace/AlphaYun/research/law_test'); sys.dont_write_bytecode=True
from lib import *
from settings import settings, hat_tuples
D={}
for f in ('results.csv','supplement_480.csv'):
    for r in csv.DictReader(open(HERE+'/'+f)): D[int(r['idx']),int(r['M'])]=r
E=lambda k,M:float(D[k,M]['E_max'])
r=np.array([E(k,480)/E(k,240) for k in range(40)]); print('E480/E240 median %.4f min %.3f max %.3f; decreasing %d'%(np.median(r),r.min(),r.max(),(r<1).sum()))
for M in (60,120,240,480): e=np.array([E(k,M)*M for k in range(40)]); print(M,'M*E median %.2f max %.2f setting'%(np.median(e),e.max()),settings()[e.argmax()], 'E max %.4f'%(e.max()/M))
print('settings with 0<min(d) both:',sum(q[1]>0 and q[3]>0 for q in settings()),' one free:',sum(q[1]*q[3]==0 for q in settings()),' with e!=d:',sum(q[1]>q[0] or q[3]>q[2] for q in settings()))
print('E240/E120 median by group: costly %.3f, one free %.3f'%tuple(np.median([E(k,240)/E(k,120) for k,q in enumerate(settings()) if (q[1]*q[3]==0)==b]) for b in (False,True)))
# cap independence
w=0
for k,q in enumerate(settings()):
    A=np.load(glob.glob(f'{HERE}/states/M60_{k:02d}_*')[0])['P'].reshape(61,61); B=np.load(glob.glob(f'{HERE}/states/M240_{k:02d}_*')[0])['P'].reshape(241,241)[:61,:61]
    n,m=np.mgrid[0:61,0:61]; w=max(w,abs(A-B).max())
print('max |P cap60 - P cap240| over all states of cap 60, all settings: %.1e'%w)
# earlier published numbers, excluded settings
print('comparison with earlier solver output (hat.out)')
for q in hat_tuples():
    if q[1]>=q[0] and q[3]>=q[2]: continue
    o=[]
    for M in (60,120):
        hi,lo=start(M,q); hi,lo,_,b=bracket(M,q,tol=1e-11,maxit=3000,hi=hi,lo=lo); n,m=grid(M); e=abs((1+(hi+lo)/2)/2-law(q,n,m))[shell(M)]; o.append((round(float(e.max()),4),round(float(e.mean()),4)))
    print(q,o,'%.0e'%b)
