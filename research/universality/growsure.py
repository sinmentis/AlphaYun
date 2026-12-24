"""Third part of the study of tables with a decreasing curve: exact, support-only certificates at a given cap (no iteration of values).
SURE(G): states from which P1 can force a win with chance above 1-eps for every eps, even if endless play counts as a loss for P1 (nested fixed point,
sufficiency proved in GENERAL_THEOREM.md section 9). HOLD(G): states from which P1 can keep P2's winning chance at exactly 0 with a pure rule.
P1 value is 1 under both scorings on SURE(G), 0 under both on SURE(flip). It is 1 if endless play scores 1 and 0 if it scores 0 on HOLD(G) & HOLD(flip)."""
import sys,json;from growfix import *
def sure(G,M):
    g=Low(G,M);c=g.c>1e-15;win=G.a>0;lose=G.b>0;o1,o2=g.o1.astype(bool),g.o2.astype(bool);Y=np.ones(g.N,bool)
    while True:
        X=np.zeros(g.N,bool)
        while True:
            hit=(win|(c&X[g.nx]))&o1[:,:,None]&o2[:,None,:];bad=(lose|(c&~Y[g.nx]))
            B=~o2.copy()                                   # columns already punished (or illegal)
            while True:
                A=o1&~(bad&~B[:,None,:]).any(2);B2=B|(hit&A[:,:,None]).any(1)
                if (B2==B).all(): break
                B=B2
            X2=X|(B.all(1)&Y)
            if (X2==X).all(): break
            X=X2
        if (X==Y).all(): return Y.reshape(M+1,M+1)
        Y=X
def hold(G,M):
    g=Low(G,M);c=g.c>1e-15;Y=np.ones(g.N,bool);o1,o2=g.o1.astype(bool),g.o2.astype(bool)
    while True:
        Z=Y&(o1&~(((G.b>0)|(c&~Y[g.nx]))&o2[:,None,:]).any(2)).any(1)
        if (Z==Y).all(): return Y.reshape(M+1,M+1)
        Y=Z
if __name__=='__main__':
    caps=list(map(int,sys.argv[1].split(',')));out={};tot=dict(two_sided_hold=0,one_value_everywhere=0,other=0)
    for k in L:
        g=L[k];G=Game(g['a'],g['b'],g['D1'],g['D2']);r,c=pure_hold(G)
        if r and c: tot['two_sided_hold']+=1;out[k]=dict(kind='two_sided_hold');continue
        o={}
        for M in caps:
            s1,s0=sure(G,M),sure(G.flip(),M).T;h=hold(G,M)&hold(G.flip(),M).T;assert not (s1&s0).any() and not ((s1|s0)&h).any();o[M]=[int(s1.sum()),int(s0.sum()),int(h.sum()),(M+1)**2]
        full=all(x[0]+x[1]==x[3] for x in o.values());tot['one_value_everywhere' if full else 'other']+=1;out[k]=dict(kind='one_value' if full else 'other',caps=o)
        print(k,'full' if full else 'PARTIAL','[sure P1, sure P2, both can hold, states]',o,flush=True)
    print(len(L),tot);json.dump(out,open('growsure.json','w'))
