"""Grid for the C4 test: settings, rule variants, and the frozen predictions."""
from laws import *
SET=[(3,1,3,1),(4,1,4,1),(4,2,4,2),(3,0,3,0),(3,1,3,2),(2,1,4,1),(4,3,3,1),(2,3,4,1),(5,0,2,1)]
# w=(cost of weak attack 1, 2) or None if absent; g gains; cap as a multiple of the stock s; cov: player's counters also stop weaker attacks
B=dict(w=(1,1),g=(1,1),cap=(1,1),cov=(0,0))
VAR={'base':{}, 'gain 2,2':dict(g=(2,2)),'gain 3,3':dict(g=(3,3)),'gain 4,1':dict(g=(4,1)),
 'weak cost 2,2':dict(w=(2,2)),'weak cost 5,5':dict(w=(5,5)),'weak cost 1,3':dict(w=(1,3)),
 'cap .6,.6':dict(cap=(.6,.6)),'cap 1.5,1.5':dict(cap=(1.5,1.5)),'cap .6,1':dict(cap=(.6,1)),
 'no weak':dict(w=(None,None)),'weak P1 only':dict(w=(1,None)),'weak P2 only':dict(w=(None,1)),
 'cover both':dict(cov=(1,1)),'cover P1 only':dict(cov=(1,0)),'cover P2 only':dict(cov=(0,1)),
 'no weak gain 3,3':dict(w=(None,None),g=(3,3)),'cover both weak 2,2':dict(cov=(1,1),w=(2,2))}
VAR={k:{**B,**v} for k,v in VAR.items()}
def eff(v): return (int(v['w'][0] is not None and not v['cov'][1]),int(v['w'][1] is not None and not v['cov'][0]))
def same(q,w):
    z=np.linspace(.002,.998,997);return bool(abs(klaw(z,1-z,*q,*w)-c2law(z,1-z,*q)).max()<1e-9)
def predict(q,v):
    w=eff(v);return dict(C4='HOLDS' if w==(1,1) else 'FAILS',mine='HOLDS' if same(q,w) else 'FAILS',w=w)
