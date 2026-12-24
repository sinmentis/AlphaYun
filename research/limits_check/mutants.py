"""Does the test of check_stated.py detect wrong strategies? Each mutant must produce violations."""
import sys,random;sys.dont_write_bytecode=True
import kl; from kl import *
R=random.Random(5)
def trial(name,patch,N=300):
    bad=tot=0
    while tot<N:
        c1,c2=R.randint(1,5),R.randint(1,5); g=Game((c1,R.randint(0,c1-1),R.choice([1,2,4,7])),(c2,R.randint(0,c2-1),R.choice([1,2,4,7])))
        undo=patch(g); p=D(repr(R.uniform(.05,.95))); m=10**R.randint(13,16); n=m
        for _ in range(6): n=int((m*g.p1.S(p)+g.psi(D(n+m)))/g.p2.S(1-p))
        z=(n,m,R.randint(0,g.p1.K),R.randint(0,g.p2.K))
        if not g.win(z):
            f=g.val(z)
            if f>0 and g.Q(z,f)>0:
                tot+=1
                try: bad+=any(e<f for e in g.columns(z,f).values())
                except AssertionError: bad+=1
        undo()
    print(f'{name}: {bad} of {tot} states violate')
no=lambda:None
def p_theta(g): g.p2.theta=lambda j,a,s=g.p2:Z if j==s.K else D(s.del_); return no
def p_theta0(g): o=g.p2.theta; g.p2.theta=lambda j,a:o(0,a); return no
def p_u1(g): g.p1.u=lambda j,a:Z; g.p1.du=lambda j,a:Z; return no
def p_u2(g): g.p2.u=lambda j,a:Z; g.p2.du=lambda j,a:Z; return no
def p_pen(g): g.k=Z; return no
def p_pen0(g): g.k=-g.k/1000; return no
def p_noeps(g): g.p2.theta=lambda j,a:Z; return no
for a in (('correct strategy',lambda g:no),('weak attack rate delta_2 below the limit',p_theta),('weak attack rate ignores the run',p_theta0),('no corrector for player 1',p_u1),('no corrector for player 2',p_u2),('no weak attack',p_noeps),('constant penalty (k=0)',p_pen),('penalty of the wrong sign',p_pen0)): trial(*a)
