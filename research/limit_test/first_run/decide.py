"""Collects out_M*.jsonl into results.csv and applies the decision rule of PREREGISTRATION_LIMITS.md, to Law KL and to three wrong laws."""
import csv, glob, json, os
import numpy as np
from laws import LAWS
H = os.path.dirname(os.path.abspath(__file__))
R = {(r['i'], r['M']): r for f in glob.glob(os.path.join(H, 'out_M*.jsonl')) for r in map(json.loads, open(f))}
def verdict(E):
    """E: one row (E(40), E(80), E(160)) for each setting"""
    E = np.array(E); fall = (E[:, 0] > E[:, 1]) & (E[:, 1] > E[:, 2]); r = E[:, 2]/E[:, 1]
    v = 'supported' if fall.all() and np.median(r) < .75 else 'falsified as stated' if (r > .9).any() else 'inconclusive'
    return v, int(fall.sum()), float(np.median(r)), float(r.max()), [int(i) for i in np.nonzero(r > .9)[0]]
n = 1+max(i for i, _ in R); assert n == 24 and all((i, M) in R for i in range(n) for M in (40, 80, 160))
with open(os.path.join(H, 'results.csv'), 'w', newline='') as o:
    w = csv.writer(o); w.writerow('setting c1 d1 c2 d2 K1 K2 M states law E E0 mean_error worst_n worst_m worst_run1 worst_run2 bracket_band bracket_all gap_band gap_all residual_all sweeps'.split())
    for (i, M), r in sorted(R.items()):
        for l in LAWS:
            x = r[l]; w.writerow([i, *('none' if k is None else k for k in r['q']), M, r['states'], l, *('%.6f' % x[k] for k in ('E', 'E0', 'mean')), *x['at'],
                                  *('%.1e' % r[k] for k in ('width_band', 'width_all', 'gap_band', 'gap_all', 'res_all')), r['sweeps']])
if __name__ == '__main__':
    big = sorted({M for _, M in R})
    print('setting (c1,d1,c2,d2,K1,K2)      E at M =', big, ' E(160)/E(80)   E0 at 40 80 160')
    for i in range(n):
        r = [R[i, M] for M in big if (i, M) in R]; e = [x['KL']['E'] for x in r]
        print('%2d %-28s' % (i, tuple(r[0]['q'])), ' '.join('%.4f' % x for x in e), '  %.3f  ' % (e[2]/e[1]), ' '.join('%.4f' % x['KL']['E0'] for x in r[:3]), ' worst at', r[2]['KL']['at'])
    print('largest over all solves: bracket %.1e, gap %.1e, residual %.1e (in win probability)' % tuple(max(r[k] for r in R.values()) for k in ('width_all', 'gap_all', 'res_all')))
    out = {}
    for l in LAWS:
        for k in ('E', 'E0'):
            v = verdict([[R[i, M][l][k] for M in (40, 80, 160)] for i in range(n)]); out[l+' '+k] = dict(zip(('verdict', 'settings with E falling', 'median ratio', 'largest ratio', 'ratio above .9'), v))
            print('%-10s rule applied to %-2s: %s' % (l, k, v))
    json.dump(out, open(os.path.join(H, 'decision.json'), 'w'), indent=1)
