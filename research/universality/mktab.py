"""Prints the two result tables of GENERAL_THEOREM.md from the stored json files."""
import json
P={k:json.load(open(f'pred_{k}.json')) for k in('det','rand')};R={k:json.load(open(f'res_{k}_0.json')) for k in('det','rand')}
E={'det':json.load(open('enc_D_0.json')),'rand':json.load(open('enc_R_0.json'))}
f=lambda x:('%.3f'%x)
for s in('det','rand'):
    print('\n|table|error at 60, 120, 240|verdict at 240|width of bounds at 480|distance to bounds at 480|midpoint error at 480|')
    for k,v in R[s].items():
        if v['out']: continue
        r=E[s][k]['rows'][3];print('| %s | %s | %s | %s | %s | %s |'%(k,', '.join(map(f,v['E'])),v['verdict'].lower(),f(r[1]),f(r[2]),f(r[3])))
    o=[(k,E[s][k]['rows']) for k,v in R[s].items() if not v['out']];q=[R[s][k]['verdict'] for k,_ in o]
    print({x:q.count(x) for x in sorted(set(q))},'| distance falls at every doubling or is 0:',sum(all(r[i+1][2]<r[i][2] or r[i+1][2]==0 for i in range(3)) for _,r in o),'of',len(o),'| at 480 distance <.05:',sum(r[3][2]<.05 for _,r in o),'<.1:',sum(r[3][2]<.1 for _,r in o),
      '| width<.02 at 480:',sum(r[3][1]<.02 for _,r in o),'of these midpoint error falls at every doubling:',sum(r[3][1]<.02 and all(r[i+1][3]<r[i][3] for i in range(3)) for _,r in o),'| midpoint error does not always fall:',[k for k,r in o if not all(r[i+1][3]<r[i][3] for i in range(3))])
