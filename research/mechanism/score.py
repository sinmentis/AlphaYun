"""Score every grid cell against the frozen predictions with the frozen rule. 'open' = bracket at s=240 wider than 0.05.
UNITS: 'width' is max (U-L)/2 with V=2P-1, i.e. the FULL width of the bracket in win probability P, the same unit as the errors.
Added after refereeing: the split of the LK count into cells where LK equals C2 and cells that can tell them apart; the verdicts when the full
bracket width is counted against the claim; and what proof_lk.py now proves about the limit in each cell. The frozen rule is unchanged."""
import sys,json,glob,collections; sys.dont_write_bytecode=True
from cells import *
rows={}
for f in ['grid_done_a.jsonl','grid_0.jsonl','grid_1.jsonl']:
    for l in open(f):r=json.loads(l);rows[tuple(r['q']),r['variant']]=r
def verdict(E):
    if E[2]<.001 or(E[0]>E[1]>E[2] and E[2]<=.8*E[1]):return 'HOLDS'
    return 'FAILS' if E[2]>=.9*E[1] else 'UNCLEAR'
C=collections.Counter();out=[]
print(len(rows),'cells of',len(SET)*len(VAR),'worst stage gap %.1e'%max(i['gap'] for r in rows.values() for i in r['info']))
for q in SET:
    for k,v in VAR.items():
        r=rows[q,k];p=predict(q,v);op=r['width'][2]>.05;a=verdict(r['E']);b=verdict(r['EK']);C['C2 '+('open' if op else a),'C4 says '+p['C4']]+=1;C['C2 '+('open' if op else a),'mine says '+p['mine']]+=1;C['LK '+('open' if op else b),'']+=1
        odd=op or a!=p['C4'] or a!=p['mine'] or b!='HOLDS'
        out.append(('*' if odd else ' ')+' %-12s %-20s C2 err %.4f %.4f %.4f %-7s C4:%-5s mine:%-5s | LK err %.4f %.4f %.4f %-7s width %.1e%s'%(','.join(map(str,q)),k,*r['E'],a,p['C4'],p['mine'],*r['EK'],b,r['width'][2],'  OPEN' if op else ''))
for k,v in sorted(C.items()):print(*k,v)

S=collections.Counter();N=collections.Counter()
for (q,k),r in rows.items():
    p=predict(q,VAR[k]);op=r['width'][2]>.05;same_=p['mine']=='HOLDS';S['LK equals C2' if same_ else 'LK differs from C2','open' if op else verdict(r['EK'])]+=1
    if same_:N['LK=C2 cells: verdict with the bracket width added to the error',verdict([a+b for a,b in zip(r['E'],r['width'])])]+=1;N['LK=C2 cells: bracket at s=240 at least as wide as the error',r['width'][2]>=r['E'][2]]+=1
    elif not op:E=[max(0,a-b) for a,b in zip(r['E'],r['width'])];N['closed cells with LK not C2: C2 error minus bracket width still grows from s=120 to 240',E[2]>E[1]]+=1
    e1,e2=min(q[:2]),min(q[2:]);w=p['w'];u=(w[1] or q[1]>=q[0]) and (w[0] or q[3]>=q[2])
    N['limit law proved by',('Theorem 2 of ../PROOFS.md' if w==(1,1) else 'Case 0 of proof_lk.py') if u else 'draw, both always counter' if w==(0,0) and e1==e2==0 else 'Theorem A of proof_lk.py' if e1==e2==0 else 'Theorem W with Theorem 3(a)' if w==(0,0) or (w[1]==0 and (e1==0 or q[3]>=q[2])) or (w[0]==0 and (e2==0 or q[1]>=q[0])) else 'Theorem O of proof_lk.py']+=1
print()
for d in (S,N):
    for a,b in sorted(d.items(),key=str):print(*a,':',b)
print()
print('\n'.join(out));h=[r['E'][2]/r['E'][1] for (q,k),r in rows.items() if predict(q,VAR[k])['mine']=='HOLDS'];print('C2 error ratio 240/120 where predicted to hold: median %.3f max %.3f, max E(240) %.4f'%(np.median(h),max(h),max(r['E'][2] for (q,k),r in rows.items() if predict(q,VAR[k])['mine']=='HOLDS')))
