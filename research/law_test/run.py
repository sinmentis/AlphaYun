"""Frozen test: 40 settings x M in {60,120,240}. Writes results.csv (one row per setting and stock) and states/*.npz
(bracket and stage gap at every state). Usage: run.py [M ...]; M other than 60/120/240 are supplementary."""
import csv, os, sys, time
sys.dont_write_bytecode = True
from multiprocessing import Pool
from lib import *
from settings import settings

def job(a):
    k, q, M = a; t = time.time(); hi, lo = start(M, q)
    hi, lo, it, w = bracket(M, q, tol=1e-11, maxit=3000, hi=hi, lo=lo)      # V units
    V = (hi+lo)/2; g, r, X, Y = stage(M, q, V); P = (1+V)/2; n, m = grid(M); s = shell(M); L_ = law(q, n, m); e = np.abs(P-L_)
    i = np.nonzero(s)[0][e[s].argmax()]
    os.makedirs(f"{HERE}/states", exist_ok=True)
    np.savez_compressed(f"{HERE}/states/M{M}_{k:02d}_{'-'.join(map(str,q))}.npz", P=P.astype(np.float32), bracket=((hi-lo)/2).astype(np.float32), stage_gap=(g/2).astype(np.float32), residual=(r/2).astype(np.float32))
    w = (hi-lo)/2                                                          # all gaps below in win-probability units
    return dict(idx=k, c1=q[0], d1=q[1], c2=q[2], d2=q[3], M=M, E_max=e[s].max(), E_mean=e[s].mean(), worst_n=int(n[i]), worst_m=int(m[i]),
                P_worst=P[i], law_worst=float(L_[i]), bracket_all=w.max(), bracket_shell=w[s].max(), states_bracket_gt_1e6=int((w > 1e-6).sum()),
                stage_gap_all=g.max()/2, residual_all=r.max()/2, sweeps=it, seconds=round(time.time()-t, 2))

if __name__ == "__main__":
    Ms = [int(a) for a in sys.argv[1:]] or [60,120,240]; Q = settings()
    jobs = sorted([(k,q,M) for k,q in enumerate(Q) for M in Ms], key=lambda a: -a[2])
    with Pool(3) as p: R = p.map(job, jobs, chunksize=1)
    R.sort(key=lambda r: (r["idx"], r["M"]))
    out = f"{HERE}/results.csv" if Ms == [60,120,240] else f"{HERE}/supplement_{'_'.join(map(str,Ms))}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
    print(out, "worst bracket %.1e, stage gap %.1e, residual %.1e, states with bracket>1e-6: %d" % tuple([max(r[c] for r in R) for c in ("bracket_all","stage_gap_all","residual_all")]+[sum(r["states_bracket_gt_1e6"] for r in R)]))
