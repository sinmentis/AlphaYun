"""Discount check at stock 40: discounted values from a start at 0, for every setting. Endless play is worth 0 in V (one half in P)."""
import run; from core import *
for i,q in enumerate(run.S):
    M=40;U,L,_,_=two_sided(q,M);X=(U+L)/2;o=[]
    for eps in (1e-2,1e-3,1e-4,1e-5):
        V=np.zeros(X.shape)
        for t in range(400):
            e=sweep(q,M,V,50,mode=1,lam=1-eps)[0]
            if e<1e-11:break
        o.append('%.1e'%(abs(V-X).max()/2)+('' if e<1e-11 else '(last change %.0e)'%e))
    print(i,q,'distance of the discounted value from the solved value, all states, 1-lam = 1e-2 1e-3 1e-4 1e-5:',*o,flush=True)
