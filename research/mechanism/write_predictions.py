import sys,os,time; sys.dont_write_bytecode=True
from cells import *
assert not os.path.exists('PREDICTIONS.txt'),'already frozen'
o=open('PREDICTIONS.txt','w');p=lambda *a:print(*a,file=o)
p('Written',time.strftime('%Y-%m-%d %H:%M:%S'),'before any grid cell was solved. Do not edit.')
p('''
Known before writing: all nine base cells were already solved by others with the older solver, and setting (3,1,3,1) was
solved there with most variants. Every other variant cell is new.

(A) GRID. Stocks s=60,120,240. E(s)=max |solved P - law| over states with s-1<=n+m<=s+1 inside the cap box.
Verdict on a law: HOLDS if E falls at both doublings and E(240)<=0.8 E(120), or E(240)<0.001; FAILS if E(240)>=0.9 E(120); else UNCLEAR.
Column C4 = the claim as stated: C2 holds iff each player has a weaker attack that the opponent's top counter does not stop.
Column mine = my sharper prediction for C2: it uses the replacement law LK below.
LK: player 1's top attack counts as costing k1=c1 if player 2 has an effective weaker attack, else k1=e1; same for player 2.
P = clip(A/(A+B)), A=k2 n-e1 m, B=k1 m-e2 n (1/2 if both d are 0 and neither weak attack is effective).
So: neither effective -> winner takes all at n/e1 = m/e2. Every cell is predicted to satisfy LK, scored with the same rule after
dropping shares within 0.1 of a jump of LK. Removing an attack that only punishes a counter nobody wants (d>=c) changes nothing.
''')
p('%-14s %-22s %-6s %-6s %s'%('c1,d1,c2,d2','variant','C4','mine','LK at share .3 .4 .5 .6 .7'))
for q in SET:
    for k,v in VAR.items():
        r=predict(q,v);z=np.array([.3,.4,.5,.6,.7]);p('%-14s %-22s %-6s %-6s %s'%(str(q)[1:-1].replace(' ',''),k,r['C4'],r['mine'],klaw(z,1-z,*q,*r['w']).round(3)))
p('''
(A2) BOUNDARY LAYER, no effective weak attack, equal costs c>d>0, gain g: the jump is smoothed over |n-m| of order sqrt(s):
no weak attack: V = sign(n-m) sqrt(1-exp(-d (n-m)^2/(2 (c-d)(g+d) s))). So here, unlike in C2, the charge gain matters.
fully blocked weak attack of cost w: same form with the local LP in laws.H (function layer). Test: max |P-formula| falls as s grows (60..960).

(B) MIXING at large stock, both weak attacks effective, d_i<c_i, 0<P<1: top attack P (own win probability), top counter 1-P,
weak attack (c_opp-d_opp)*|dP/d(opponent energy)| ~ 1/s, charge 0 once both energies are away from the axes.
If d1>=c1: player 1 plays the top attack with probability 1-O(1/s) and NOT P; player 2 still attacks with probability 1-P.
Weak attack only for P1 (d1<c1): player 1 top attack O(1/s), counter 1-O(1/s); player 2 attacks with probability 1-P.
Neither: both counter almost always; top attack and charge have probability of order 1/s to s^-1/2.

(C) LIMIT of K counters in a row (then the player must charge or attack), free counters, levels 1..L, L>=2. The share law FAILS for
every finite K. Replacement: with f(p)=p/(1-(1-p)^(K+1)), n/m = f(P)/f(1-P); P=0 for share<=1/(K+2), P=1 for share>=(K+1)/(K+2).
Independent of L and of the starting counters. K=1: P=clip(3z-1). K=0: winner takes all. K->infinity: share law.
Mixing: top attack P while a counter is still allowed, 1 when the own limit is reached (up to O(1/s)); opponent's counter does not matter.
With counter cost d<c: n/m=B(P)/B(1-P), B=c f+d(1-f). One attack level with free counters and a limit: winner takes all at n=m, not a draw.
''')
p('K   P(z) for z=.2 .3 .4 .45 .5 .6 .7 .8')
for K in (0,1,2,3,4,6,10): p(K,[round(limlaw(z,K),4) for z in (.2,.3,.4,.45,.5,.6,.7,.8)])
p('c=3,d=1,K=2:',[round(limlaw(z,2,(3,3),(1,1)),4) for z in (.2,.3,.4,.45,.5,.6,.7,.8)])
o.close()
