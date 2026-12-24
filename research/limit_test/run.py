"""usage: run.py M part nparts. Solves the 24 settings at stock M and writes one JSON line for each."""
import json, os, sys, time
from core import *; from laws import *
S = [tuple(q) for q in json.load(open(os.path.join(HERE, 'settings.json')))]
def record(i, q, M, save=True):
    t0 = time.time(); U, L, t, e = two_sided(q, M); V = (U+L)/2; gap, res = check(q, M, V); k = band(M)
    n, m = np.nonzero(k); P = (1+V[k])/2                     # P[state, a, b]
    if save:
        os.makedirs(os.path.join(HERE, 'states'), exist_ok=True)
        np.savez_compressed(os.path.join(HERE, 'states', 'M%d_%02d.npz' % (M, i)), V=V, gap=gap.astype(np.float32), res=res.astype(np.float32))
    r = dict(i=i, q=q, M=M, states=int(V.size), sweeps=t, width_band=float((U-L)[k].max()/2), width_all=float((U-L).max()/2),
             gap_band=float(gap[k].max()/2), gap_all=float(gap.max()/2), res_all=float(abs(res).max()/2), sec=round(time.time()-t0, 1))
    for name, g in LAWS.items():
        w = np.array([law(int(a), int(b), g(q)) for a, b in zip(n, m)]); d = abs(P-w[:, None, None])
        j = np.unravel_index(d.argmax(), d.shape)
        r[name] = dict(E=float(d.max()), E0=float(d[:, 0, 0].max()), mean=float(d.mean()), at=[int(n[j[0]]), int(m[j[0]]), int(j[1]), int(j[2])])
    r['P0'] = [[int(a), int(b), float(x)] for a, b, x in zip(n, m, P[:, 0, 0]) if a+b == M]
    return r
if __name__ == '__main__':
    M, a, b = map(int, sys.argv[1:4])
    with open(os.path.join(HERE, 'out_M%d_%d.jsonl' % (M, a)), 'w') as o:
        for i in range(a, len(S), b):
            r = record(i, S[i], M, save=M <= 160); o.write(json.dumps(r)+'\n'); o.flush()
            print(M, i, S[i], 'sweeps %d width %.0e gap %.0e res %.0e' % (r['sweeps'], r['width_all'], r['gap_all'], r['res_all']), '%.0fs' % r['sec'], flush=True)
