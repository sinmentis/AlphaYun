"""Memory rules. Every number (length of a cooldown, size of a clip, ...) is drawn at random; none is special."""
from core import *
isD=lambda x:x in(DW,DT); now=lambda x:x!=WAIT
def clip(c,d_,B,r):   # counters come from a clip of B; each top attack puts r back
    return Player(B+1,lambda j,x:now(x) and not(isD(x) and j==0),base(c,d_),lambda j,x,y:j-1 if isD(x) else min(B,j+r) if x==T else j,start=B)
def clock(c,d_,r):    # no counters in every r-th round
    return Player(r,lambda j,x:now(x) and not(isD(x) and j==r-1),base(c,d_),lambda j,x,y:(j+1)%r)
def heat(c,d_,X,Y):   # a repeated top attack costs X more, a repeated counter Y more. memory: 0 other, 1 top, 2 counter
    b=base(c,d_);return Player(3,lambda j,x:now(x),lambda j,x:b(j,x)+(X if j==1 and x==T else Y if j==2 and isD(x) else 0),lambda j,x,y:1 if x==T else 2 if isD(x) else 0)
def stagger(c,d_,X,Y):# after his top attack was countered, his next top attack costs X more and his next counter Y more (coupled)
    b=base(c,d_);return Player(2,lambda j,x:now(x),lambda j,x:b(j,x)+(X if j==1 and x==T else Y if j==1 and isD(x) else 0),lambda j,x,y:int(x==T and y==DT))
def disarm(c,d_,r):   # after his top attack was countered he may not counter for r rounds (coupled)
    return Player(r+1,lambda j,x:now(x) and not(isD(x) and j>0),base(c,d_),lambda j,x,y:r if x==T and y==DT else max(0,j-1))
def cool(c,d_,r,who): # after an attack in `who` no attack in `who` for r rounds
    return Player(r+1,lambda j,x:now(x) and not(x in who and j>0),base(c,d_),lambda j,x,y:r if x in who else max(0,j-1))
def charges(c,d_,K):  # at most K charges in a row; a free action "wait" exists
    return Player(K+1,lambda j,x:not(x==C and j==K),base(c,d_),lambda j,x,y:j+1 if x==C else 0)
def budget(c,d_,B):   # at most B counters in the whole game
    return Player(B+1,lambda j,x:now(x) and not(isD(x) and j==0),base(c,d_),lambda j,x,y:j-1 if isD(x) else j,start=B)
def cover(c,d_,K):    # counter to the top attack stops everything; at most K counters in a row
    return Player(K+1,lambda j,x:now(x) and not(isD(x) and j==K),base(c,d_),lambda j,x,y:min(j+1,K) if isD(x) else 0,cover=True)
def exposed(c,d_):    # no counter in the round after a charge
    return Player(2,lambda j,x:now(x) and not(isD(x) and j==1),base(c,d_),lambda j,x,y:int(x==C))
def draw(seed,per):
    g=np.random.default_rng(seed);I=lambda a,b:int(g.integers(a,b+1));out=[]
    def cd():
        c=I(2,5);return c,I(0,c-1)
    fam=dict(clip=lambda:(lambda B:(B,I(1,B)))(I(2,3)),clock=lambda:None,heat=lambda:(I(0,3),I(0,2)),stagger=lambda:(I(0,3),I(0,2)),disarm=lambda:(I(1,2),),
      cool_weak=lambda:(I(1,3),(W,)),charges=lambda:(I(1,3),),exposed=lambda:(),budget=lambda:(I(1,3),),cover=lambda:(I(1,3),),cool_top=lambda:(I(1,2),(T,)),cool_all=lambda:(I(1,2),(W,T)),cool_one=lambda:(I(1,2),(T,)))
    for f,h in fam.items():
        for q in range(per):
            a1,a2=cd(),cd()
            if f=='clock': r1,r2=(I(2,4),),(I(2,4),)
            else: r1,r2=h(),h()
            if f=='cool_one': r2=(0,(T,))  # only player 1 has the cooldown
            fn=globals()['cool' if f.startswith('cool') else f];out.append((f'{f}{q}',f,a1+r1,a2+r2,table(fn(*a1,*r1),fn(*a2,*r2),6 if f=='charges' else 5)))
    return out
