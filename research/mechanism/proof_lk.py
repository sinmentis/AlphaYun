r"""PROOF OF THE REPLACEMENT LAW LK, AND NUMERICAL CHECKS OF ITS INEQUALITIES
Written after refereeing. Status: hand proof by the author of this folder, inequalities checked by the code below, no second reader yet.

SETTING. Top attack T of player i costs c_i>=1, its counter D_T costs d_i>=0, all integers; e_i=min(d_i,c_i); charge gives g_i>=1.
T beats every other attack. Player i has an EFFECTIVE weak attack (w_i=1) if some weaker attack of his is not stopped by the
opponent's D_T. If w_2=0, player 1's D_T stops everything player 2 can do, i.e. player 2 has no weaker attack or D_T covers it;
if player 2 cannot afford T, "D_T" means the counter to the best attack he can afford. Endless play pays 1/2 (any value works
except where said). C bounds all costs and gains. alpha=c2-e2, beta=c1-e1.
LAW LK. k1=c1 if w_2=1 else e1; k2=c2 if w_1=1 else e2; A=k2 n-e1 m, B=k1 m-e2 n, P=clip(A/(A+B),0,1).
Note: if d1>=c1 then k1=c1=e1 whatever w_2 is, and the same for player 2.

CASE 0, k1=c1 and k2=c2. LK is C2 = Theorem 2 of ../PROOFS.md. Its proof uses player i's weak attack only with weight proportional
to c_j-e_j (j the opponent), so that attack is not needed when d_j>=c_j (Section 5.8 there: gains, caps and weak costs do not matter
either). The step for small stock (5.6 there) uses the weak attack only if e_j=0, impossible when d_j>=c_j>=1. So C2 also holds in the
cells where a player lacks an effective weak attack but the opponent's counter costs at least his top attack.

THEOREM W (one player's counter stops everything). Let w_2=0, d1<c1, e2>=1. For eps in (0,1/2] let N be a number of rounds with
N(e1+2 eps beta)<=n and x=(e2 N-m)/(e2+g2). Then player 1 wins with probability at least 1-(1-eps)^x-exp(-eps N/3) (if x>0).
Proof. For N rounds player 1 plays T with probability eps, independently each round, else D_T (if player 2 can afford no attack, any
legal action, say charge). He cannot lose: T is met by nothing stronger, D_T stops everything. If T is used at most 2 eps N times
(Chernoff: fails with probability <=exp(-eps N/3)) his energy suffices. Call a round SAFE for player 2 if he plays T or D_T, else
EXPOSED. A safe round costs him at least e2, an exposed one brings at most g2, so if he survives N rounds then
#exposed>=x. His choice is made without seeing player 1's coin, and T wins in every exposed round. So surviving has probability
<=(1-eps)^x. []
Consequences. (i) If n/e1>=(1+eta) m/e2 (e1>=1) take eps small and fixed: 1-P<=exp(-const s). (ii) With lead D=e2 n-e1 m>0 take
eps=min(1/2, D/(4 beta s)): 1-P<=C1 exp(-c1 D^2/s). (iii) If e1=0, N is free: eps=n/(2 c1 N), N->infinity gives
1-P<=exp(-(n/2c1) e2/(e2+g2))+Pr(Poisson(n/2c1)>n/c1 rounded down) -> 0 as n->infinity, uniformly in m and in the cap.
If d1>=c1, always playing T wins for certain when e2 floor(n/c1)>m (Theorem 3(a)), whatever w_2 is.

THEOREM A (free counters on both sides, weak attack for player 1 only). Let d1=0, w_2=0, w_1=1, and let player 2 have a finite cap.
With J=floor(n/max(c1,a1)), a1 the weak attack's cost, P>=1-2^-(J+1), whatever m and the cap are. (d2>=0 is arbitrary; attacks of player 2
that beat player 1's weak attack are assumed to cost at least 1.)
Proof. Fix 0<r<=1/2. While attacks remain (at most J are made) and player 2 holds m, player 1 attacks with probability
eps_m=r^(m+1), T or the weak attack with probability 1/2 each, else plays D_T (free). He can lose only when his weak attack meets a
stronger attack, so only when player 2 pays y>=1 for it. Put h(m)=2K-K r^(m+1), K=r/(1-r)<=2r. Then h is nondecreasing, h>=K, and
 attack costing y>=1: h(m)-h(m-y)=K r^(m+1)(r^-y-1)>=r^(m+1)=eps_m>=chance of losing now;
 charge: h(m+g)-h(m)<=K r^(m+1)<=eps_m h(m), and charging loses for player 2 whenever player 1 attacks, so E h<=(1-eps_m)(1+eps_m)h(m)<=h(m);
 counters never raise m.
So h(m_t) (1 after a loss of player 1) is a supermartingale and player 1 ever loses with probability <=h<=2K<=4r. In every round in which
player 1 attacks, the game ends with probability >=1/2, since no action of player 2 survives both T and the weak attack. By the cap
eps_m is bounded below, so the J attacks are made or the game ends, and it is undecided after them with probability <=2^-J; then player 1 only
counters and gets at least 1/2. So the payoff is >=1-4r-2^-(J+1), and r is arbitrary. []
Uncapped energy is not covered by this argument (player 2 could charge for ever).

THEOREM O (one-sided law, fan included). Let w_1=1, w_2=0, 1<=d1<c1, d2<c2 (so alpha>=1). LK reads A=c2 n-e1 m, B=e1 m-e2 n, q=A+B=alpha n.
 (1) Player 2 wins with probability at least 1-LK-O(1/s).   (2) Player 1 wins with probability at least LK-O(sqrt(log s/s)).
Proof of (1). Let b=4C^3 and W2={e1 floor(m/c2)>n}, where player 2 wins for certain by T (Theorem 3(a)). Outside W2 put p=(B-b)/q where
B>b. Player 2 plays T with probability p, else D_T (cost e2=d2). Outside W2 A>=-e1c2, so p<1; m>b/e1>=4C^2 and n>e1(m/c2-1)>=C+1, so all
is affordable. Player 1's replies: anything but T, D_T loses to T: player 2 gets >=p. Against T or D_T player 1 pays x in {c1,e1}, player 2
pays c2 or e2 with mean e2+alpha p, and q'=alpha(n-x) does not depend on which, so EXACTLY
 E p'=p+(x-e1)(e2+alpha p)/q' >= p.
At the new state A'+b>=0, so p'<=1, and p' is at most the true sub-solution value (1 in W2, max(p',0) elsewhere). He never charges and
plays T with probability >=p, so Lemma 1 of ../PROOFS.md applies: he wins with probability >=p=1-(A+b)/(alpha n), and n>=const s there. []
Proof of (2). K is a large constant, psi(s)=K sqrt(s log s), g=(A-psi)/q, u=1-g=(B+psi)/q. Region G: A>psi, B>=-psi/2, and not
W1={e2 floor(n/c1)>m}. There n>=s/(2C), s is large (A<=Cs forces s/log s>=(K/C)^2), u>=psi/(2q). If x and y are paid and play goes on,
 g'-g=(e1 y-x lam+dpsi)/q',  lam=c2-alpha g=e2+alpha u,  dpsi=psi(s)-psi(s'),  so |g'-g|<=C4/n.
 If m>=c2: weak attack with probability eps=e1/n, T with probability del=C3/(n u) (small, as n u>=psi/(2 alpha)), else D_T (cost e1).
 - Player 2 plays T: the weak attack loses eps g, D_T gains (e1 alpha g+dpsi)/q'>=eps g+dpsi/q'. Sum>=dpsi/(2q)-C5(1/n^2+del/n).
 - Player 2 plays D_T: the weak attack wins eps u, D_T changes g by (-e1 alpha u+dpsi)/q'. Sum>=dpsi/(2q)-C5(1/n^2+del/n).
   In both dpsi>=psi'(s)>=(K/2)sqrt(log s/s), while del<=C6 sqrt(s/log s)/(K n). So for K large both sums are >=0.
 - Anything else: T wins del u=C3/n, the weak attack loses at most eps, D_T loses at most C4/n. >=0 for C3=C4+C.
 If m<c2: e2>=1 would put the state in W1, so e2=d2=0. T with probability g, weak attack with probability u. Player 2 cannot play T;
 against D_T the sum is >=u^2-g u c1 c2/q'>=0 since u>=psi/(2q); against anything else T wins, >=g.
 New states: in G value g'; A'<=psi': g'<=0; W1: value 1>=g' as B'+psi'>0; B'<-psi'/2 (needs e2>=1): Theorem W(ii) guarantees 1-C1 s^(-c1K^2/4),
 and g'<=1-psi'/(4q') there because one round changes B by O(1), so the guarantee is >=g' for K large. Player 1 follows this strategy until he
 leaves G and then the certain or the Theorem W strategy. g is a bounded submartingale; in G he never charges and pays >=1 with
 probability >=min(g,1/2), so staying in G for ever forces g->0. Hence he wins with probability >=g=A/q-psi/q>=LK-O(sqrt(log s/s)). []

SUMMARY (LK, n,m->infinity with a fixed share that is not a jump of LK).
 k1=c1 and k2=c2: Case 0. Otherwise at least one weak attack is not effective.
 w=(0,0): both e_i=0 is a draw (both always counter); else Theorem W(i,iii), Theorem 3(a) and their mirror images give 0 or 1.
 w=(1,0), where d1<c1 (else Case 0): d1=0: P->1 by W(iii) if e2>=1, by Theorem A if e2=0 (finite cap of player 2).
   d1>=1, d2>=c2: jump at n/e1=m/c2, by W(i) and Theorem 3(a).  d1>=1, d2<c2: Theorem O.   w=(0,1): exchange the players.
 Both d_i>=c_i is excluded (C3).
CONSEQUENCE FOR C4. C2 holds iff for each player i: d_i>=c_i, or the opponent has an effective weak attack. (If this fails for player 1, k1=e1<c1 and LK differs
from C2 on an interval of shares, because C2 has a non-empty fan unless both d_i>=c_i.)

WHAT THE CHECKS SHOW (proof_lk.log). Part (1) is checked at every state up to stock 2500. Part (2) is checked on random states only; the proof
claims it for K large. With K=5 max(q) all margins are positive; with K=1.5 max(q) some are slightly negative, and in an earlier run with another
random sample two states at the edge of G failed badly at stock 30000. So the constants of part (2) are not explicit. Theorem A is checked in
rational arithmetic: a first version in floating point gave a false violation, because eps was near 1e-16.
"""
import sys; sys.dont_write_bytecode=True
from run_grid import *; from fractions import Fraction as Fr
ONE=[(3,1,3,1),(4,1,4,1),(4,2,4,2),(3,1,3,2),(4,3,3,1),(3,1,3,0),(5,2,4,1),(5,1,2,1)]
def side2(q,b,S):
    """(1): smallest value of E p'-p over all states with s<=S outside W2, and the exact identity"""
    c1,d1,c2,d2=q;e1,e2=d1,d2;al=c2-e2;n,m=np.mgrid[0:S+1,0:S+1]*1.
    F=lambda n,m:np.where(e1*np.floor(m/c2)>n,1.,np.clip((e1*m-e2*n-b)/np.where(n>0,al*n,1),0,None)*(n>0))
    p=F(n,m);k=(n+m<=S)&(p>0)&~(e1*np.floor(m/c2)>n);n,m,p=n[k],m[k],p[k];w=[]
    for x,ok in ((c1,n>=c1),(d1,n>=d1)):w.append((p*F(n-x,m-c2)+(1-p)*F(n-x,m-e2)-p)[ok].min())
    return len(p),p.max(),min(w),bool((n>=c1).all() and (m>=max(c2,d2)).all())
def etaW(n,m,q,g2=1):
    """best Theorem W failure bound over a grid of eps; valid when d1<c1, e2>=1"""
    c1,d1,c2,d2=q;e2=min(c2,d2);best=np.ones(np.shape(n))
    for ep in np.geomspace(1e-4,.5,60):
        N=np.floor(n/(d1+2*ep*(c1-d1)));x=(e2*N-m)/(e2+g2);best=np.minimum(best,np.where(x>0,(1-ep)**np.maximum(x,0)+np.exp(-ep*N/3),1))
    return best
def side1(q,K,C3,S,rng,N=20000,g2=1):
    """(2): smallest margin of the three columns on random states of G with s~S, new states valued as in the proof"""
    c1,d1,c2,d2=q;e1,e2=d1,d2;al=c2-e2;psi=lambda s:K*np.sqrt(s*np.log(s));s=rng.integers(S//2,S,N)*1.;n=np.floor(s*rng.random(N));m=s-n
    G=lambda n,m:(c2*n-e1*m-psi(n+m))/(al*n)
    def F(n,m):
        r=np.maximum(G(n,m),0);B=e1*m-e2*n;R=B<-psi(n+m)/2;r=np.where(R,np.maximum(0,1-etaW(n,m,q,g2)),r) if e2 else r
        return np.where(e2*np.floor(n/c1)>m,1.,r)
    k=(n>2*c1)&(m>=2*c2);n,m=n[k],m[k];k=(c2*n-e1*m>psi(n+m))&(e1*m-e2*n>=-psi(n+m)/2)&~(e2*np.floor(n/c1)>m);n,m=n[k],m[k]
    g=G(n,m);u=1-g;ep=e1/n;de=C3/(n*u);h=1-ep-de;a1=1
    T=de*F(n-c1,m-c2)+h*F(n-e1,m-c2)-g;D=de*F(n-c1,m-d2)+ep+h*F(n-e1,m-d2)-g;Ch=de+ep+h*F(n-e1,m+g2)-g
    We=de+ep*0+h*F(n-e1,m-0)-g # a free blocked weak attack that even beats player 1's weak attack
    return len(n),h.min(),[float((x*n).min()) for x in (T,D,Ch,We)]
def lin(M,b):
    """exact linear solve over the rationals"""
    n=len(b);M=[r[:]+[x] for r,x in zip(M,b)]
    for i in range(n):
        p=next(r for r in range(i,n) if M[r][i]!=0);M[i],M[p]=M[p],M[i];d=M[i][i];M[i]=[x/d for x in M[i]]
        for r in range(n):
            if r!=i and M[r][i]!=0:f=M[r][i];M[r]=[x-f*y for x,y in zip(M[r],M[i])]
    return [r[-1] for r in M]
def thmA(cap,c2,r,J,g2=1,a2=None):
    """exact best response of player 2 (policy iteration in rational arithmetic, since eps gets as small as r^(cap+1)) to the
    Theorem A strategy; J attacks left, payoff 1/2 afterwards. Every round has a positive chance of an attack, so each policy's system is regular."""
    h=Fr(1,2);W=[h]*(cap+1);out=[]
    for _ in range(J):
        O=[]
        for m in range(cap+1):
            e=r**(m+1);o=[(m,e*h*(1+W[m])),(min(m+g2,cap),e)]   # counter (weak or top); charge
            if m>=c2:o.append((m-c2,e*h*W[m-c2]))               # top: beats weak, cancels T
            if a2 is not None and m>=a2:o.append((m-a2,e*h*(1+W[m-a2])))
            O.append((e,o))
        pol=[0]*(cap+1)
        while 1:
            M=[[Fr(int(i==m)) for i in range(cap+1)] for m in range(cap+1)]
            for m,(e,o) in enumerate(O):M[m][o[pol[m]][0]]-=1-e
            X=lin(M,[o[pol[m]][1] for m,(e,o) in enumerate(O)]);new=[]
            for m,(e,o) in enumerate(O):
                Q=[x+(1-e)*X[t] for t,x in o];new.append(pol[m] if min(Q)>=X[m] else Q.index(min(Q)))
            if new==pol:break
            pol=new
        W=X;out.append(min(W))
    return out
if __name__=='__main__':
    print('(1) player 2 side of Theorem O: all states with s<=2500; margin must be >=0');
    for q in ONE:
        C=max(q);print(q,*['b=%d: states %d, largest p %.3f, smallest margin %.1e, all affordable %s;'%(b,*side2(q,b,2500)) for b in (4*C**3,q[1]*q[2]+q[0]*q[2])],flush=True)
    print('\n(2) player 1 side, random states of G, n*(margin) for player 2 = T, D_T, charge, free blocked weak attack. The proof needs K large: >=0 is claimed only then');rng=np.random.default_rng(0)
    for q in ONE:
        for K,S in ((1.5*max(q),30000),(1.5*max(q),10**6),(5*max(q),10**6),(5*max(q),10**8)):
            C3=3*max(q)**2;r=side1(q,K,C3,S,rng);print(q,'K %.1f s~%d states %d, least hold prob %.3f'%(K,S,r[0],r[1]),np.round(r[2],3),flush=True)
    print('\nTheorem A: exact worst case over m against the bound 1-4r-2^-(J+1), J=1..5')
    for cap,c2,r,a2 in ((6,3,Fr(1,20),None),(8,2,Fr(1,50),None),(6,3,Fr(1,20),1),(5,1,Fr(1,10),None),(10,2,Fr(1,1000),1),(12,3,Fr(1,1000),None)):
        o=thmA(cap,c2,r,5,a2=a2);print('cap',cap,'c2',c2,'r',r,'P2 weak',a2,np.round([float(x) for x in o],5),'bound',np.round([float(1-4*r)-2.**-(j+1) for j in range(1,6)],5),'ok',all(x>=1-4*r-Fr(1,2**(j+2)) for j,x in enumerate(o)),flush=True)
    print('\nProved bounds against solved brackets (P from +1 and -1 starts, limits included), violation must be <=0')
    for q,k in (((3,1,3,1),'weak P1 only'),((4,2,4,2),'weak P1 only'),((3,1,3,2),'weak P1 only'),((4,1,4,1),'cover P1 only'),((3,1,3,1),'no weak'),((3,1,3,2),'no weak'),((4,3,3,1),'weak P1 only')):
        s=240;v=VAR[k];p1,p2=players(q,v,s);n,m=np.mgrid[0:s+1,0:s+1]*1.;K_=n+m<=s;U,L,_,i=bracket_on(p1,p2,abs(n+m-s)<=1,wtol=1e-5,chunk=20,maxit=100,smax=s+10);U,L,n,m=(1+U[K_])/2,(1+L[K_])/2,n[K_],m[K_]
        lo=1-etaW(n,m,q);c1,d1,c2,d2=q;hi=np.ones(len(n));b=d1*c2+c1*c2
        if eff(v)==(1,0):x=n>=1;hi[x]=1-np.clip((d1*m[x]-d2*n[x]-b)/((c2-d2)*n[x]),0,1)
        else:hi=etaW(m,n,(c2,d2,c1,d1))
        print(q,k,'Theorem W bound informative (>.5) at',int((lo>.5).sum()),'states, violation %.1e | upper bound informative (<.5) at %d, violation %.1e'%((lo-U).max(),(hi<.5).sum(),(L-hi).max()),flush=True)
