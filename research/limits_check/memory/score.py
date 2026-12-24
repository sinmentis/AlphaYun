import json;P={r['name']:r for r in json.load(open('pred.json'))};c={}
def v(E,W): return 'SUPPORTED' if E[2]<.002 or (E[0]>E[1]>E[2] and E[2]<=.75*E[1]) else 'FAILED' if E[2]>=.9*E[1] and W[2]<=E[2]/2 else 'OPEN'
for f in ('res0.jsonl','res1.jsonl'):
    for l in open(f):
        r=json.loads(l);p=P[r['name']];a,b=v(r['E'],r['W']),v(r['E2'],r['W']);c.setdefault(p['fam'],[]).append((r['name'],a,b,round(r['E'][2],3),round(r['E2'][2],3)))
import collections
for f in c: print(f,sorted(c[f]))
print(collections.Counter(x[1] for f in c for x in c[f]),'rival',collections.Counter(x[2] for f in c for x in c[f]))
