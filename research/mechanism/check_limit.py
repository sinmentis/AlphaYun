"""Counter limit K. (1) Proposition: if floor(m/c2)>=R+1, R=max{a+D : c1 a+d1 D<=n, D<=K(a+1)}, player 2 wins for certain. Here K is player 1's
limit, c1 and d1 the costs of his top attack and of the counter to player 2's top attack. Costs, gains, levels and limits may differ between the players.
Proof. Player 2 plays his top attack in each of the first floor(m/c2) rounds; he can pay for all of them. Player 1 survives such a round only by his top
attack (cost c1) or by the exact counter (cost d1). So while he survives he never charges and only pays. After a top attacks and D counters,
c1 a+d1 D<=n, and the a attacks leave at most a+1 runs of counters of length at most K, so D<=K(a+1); counters already used at the start only
lower this. So he survives at most R rounds, fewer than player 2 can play. []
Large stock, e1=min(c1,d1): R ~ (K+1) n/(c1+K e1), so P=0 for every share n/(n+m) below (c1+K e1)/(c1+K e1+(K+1)c2). This is the share where the
law B1(P)/B2(1-P) of laws.py reaches P=0. ONLY for free counters and equal top attack costs is it 1/(K+2).
Playable rule: a player with 0 energy facing m>=K+1 loses for certain. (Not covered by R, which uses the top attack.) Proof: player 2 plays the
attack of cost 1 K+1 times; with 0 energy only the free counter survives, charging loses, and at most K counters in a row are allowed. []
(2) Mixing by counter state at the last-but-large stock. (3) The playable rule: K=4, levels 1..3."""
import sys; sys.dont_write_bytecode=True
from run_mixing import *; from laws import f
def R(n,c1,d1,K):
    return max((a+min(K*(a+1),(n-c1*a)//d1 if d1 else 10**9) for a in range(n//c1+1)))
for c,d,K,s in (([1,2],0,1,120),([1,2],0,2,120),([1,2,3],0,2,90),([1,2,3],0,4,90),([1,2],0,4,120),([2,3],1,2,90)):
    p=P(s,c,d,K=K);N,M=np.mgrid[0:s+1,0:s+1];k=N+M<=s;U,L,Z,i=bracket_on(p,p,N+M==s,wtol=1e-6,chunk=15,maxit=90,smax=s+12);_,X,_=solve(p,p,Z,maxit=1,pol=True,smax=s+12)
    r=np.array([R(n,c[-1],d,K) for n in range(s+1)]);lost=(M//c[-1]>=r[:,None]+1)&k;V=U[:,:,0,0]
    zero=k&(V<=-1+1e-9);print('\ncosts',c,'d',d,'K',K,'s',s,'proved-lost states',int(lost.sum()),'max upper bound on P there %.1e'%((1+V[lost].max())/2),'| solved-lost states',int(zero.sum()),'not covered by the proposition',int((zero&~lost).sum()))
    for z in (.4,.5):
        n=round(z*s);m=s-n;top=X[n,m,:,:,len(c)];ch=X[n,m,:,:,0].max();print('  share',z,'P(0,0)=%.4f'%((1+Z[n,m,0,0])/2),'law %.4f'%limlaw(z,K,(c[-1],)*2,(d,d)),'top attack of P1 by own counter i (min..max over opponent counter):',' '.join('%d:%.3f..%.3f'%(a,top[a].min(),top[a].max()) for a in range(K+1)),'max charge %.4f'%ch,'spread of P over counters %.4f'%(np.ptp(Z[n,m])/2),flush=True)
p=P(60,[1,2,3],0,K=4);N,M=np.mgrid[0:61,0:61];U,L,Z,i=bracket_on(p,p,N+M<=60,wtol=1e-6,chunk=15,maxit=300);print('\nplayable limit K=4, L=3, cap 60: P(0 energy vs m) m=1..8',((1+Z[0,1:9,0,0])/2).round(4),'P(2,1)=%.4f P(5,3)=%.4f'%((1+Z[2,1,0,0])/2,(1+Z[5,3,0,0])/2),i)
# added after refereeing: the README game itself (cap 8), and one attack level with other limits and costs
p=P(8,[1,2,3],0,K=4);U,L,Z,i=bracket_on(p,p,np.ones((9,9),bool),wtol=1e-7,chunk=30,maxit=900);print('\nplayable limit K=4, L=3, cap 8: P(0 energy vs m) m=1..8',((1+Z[0,1:9,0,0])/2).round(4),'P(2,1)=%.4f P(5,3)=%.4f'%((1+Z[2,1,0,0])/2,(1+Z[5,3,0,0])/2),'P bracket width %.0e'%i['width'],flush=True)
for c,K,S in ((1,1,(60,120,240)),(1,4,(60,120)),(2,3,(60,120)),(2,1,(60,120,240))):
    o=[]
    for s in S:
        p=P(s,[c],0,K=K);N,M=np.mgrid[0:s+1,0:s+1];U,L,Z,i=bracket_on(p,p,N+M==s,wtol=1e-3,chunk=10,maxit=100,smax=s+4);a=round(.4*s);o.append((s,round(float((1+Z[a,s-a,0,0])/2),4),float('%.0e'%i['width'])))
    print('one level, cost',c,'K',K,'(s, P at share .4, P width)',o,flush=True)
