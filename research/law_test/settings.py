"""The 40 settings of the frozen test. Exclusions were read from the literals (and the seeded draw) in the earlier
scripts hat.py, asym.py, cert3.py, abl.py; the equal-cost pairs are those listed in PREREGISTRATION.md."""
import numpy as np

def hat_tuples():
    rng = np.random.default_rng(3)
    qs = [(2,3,4,1),(1,2,4,1),(2,1,2,4),(4,4,5,2),(3,1,4,6)]
    while len(qs) < 17:
        q = tuple(int(v) for v in (rng.integers(1,6),rng.integers(1,7),rng.integers(1,6),rng.integers(1,7)))
        if q not in qs: qs.append(q)
    return qs

def excluded():
    ex = {}
    def add(ts, src):
        for t in ts: ex.setdefault(tuple(t), []).append(src)
    add(hat_tuples(), "hat.py")
    add([(3,0,3,1),(3,1,3,2),(2,1,4,1),(4,3,3,1),(2,3,4,1),(5,0,2,1),(3,2,2,2)], "asym.py")  # also (2,3,4,2.5): cannot be drawn
    add([(3,1,3,2),(2,1,4,1),(4,1,3,1),(5,2,3,1)], "cert3.py")
    add([(3,1,3,1),(3,0,3,0)], "abl.py")
    add([(c,d,c,d) for c,d in ((3,1),(3,2),(4,1),(4,2),(4,3),(2,1),(3,3),(3,4))], "equal-cost pair")
    return ex

def settings(k=40, log=None):
    rng = np.random.default_rng(20261224); ex = excluded(); out = []
    while len(out) < k:
        t = tuple(int(v) for v in rng.integers([1,0,1,0],[7,7,7,7])); c1,d1,c2,d2 = t
        why = "duplicate" if t in out else "excluded:"+"/".join(ex[t]) if t in ex else "d1>=c1 and d2>=c2" if d1>=c1 and d2>=c2 else ""
        if log is not None: log.append((t, why))
        if not why: out.append(t)
    return out

if __name__ == "__main__":
    log = []; s = settings(log=log)
    for t,w in log: print(t, w or "KEEP")
    print(len(excluded()), "excluded tuples;", len(s), "kept of", len(log), "draws")
