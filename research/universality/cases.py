from uni import *
def add_gamble(G,r1,q1,r2,q2):
    A1,A2=G.a.shape; a=np.zeros((A1+1,A2+1));b=a*0;D1=np.zeros(a.shape,int);D2=D1*0
    a[:A1,:A2],b[:A1,:A2],D1[:A1,:A2],D2[:A1,:A2]=G.a,G.b,G.D1,G.D2
    a[A1,:]=r1*q1;b[A1,:]=r1*(1-q1);a[:A1,A2]=r2*q2;b[:A1,A2]=r2*(1-q2);a[A1,A2]=.5;b[A1,A2]=.5
    return Game(a,b,D1,D2)
def deliberate():
    L={}
    def add(k,G,note,out=0): G.name=k;G.note=note;G.out=out;L[k]=G
    add('three_levels',bozan([1,2,7],[0,1,3],[2,1,5],[4,0,2]),'only the top attack and its counter count: C2 with (7,3,5,2)')
    add('top_cheapest',bozan([6,4,2],[3,3,1],[5,5,3],[2,2,0]),'lower attacks dearer than the top one: C2 with (2,1,3,0)')
    add('weak_half',bozan([1,3],1,[1,3],1,h1=[.5,1],h2=[.5,1]),'weak attack hits half the time: attack weight h p/(h p+1-p)')
    add('hits_asym',bozan([1,4],1,[1,3],2,h1=[.3,.8],h2=[.9,.6]),'asymmetric hit chances')
    add('two_weak',bozan([1,1,3],1,[1,1,3],1,h1=[.9,.2,1],h2=[.2,.4,1]),'most accurate weak attack sets the bluff bound')
    add('leak_both_.3',bozan([1,3],1,[1,2],1,leak1=.3,leak2=.3),'leaky counters: winner takes all at n/c1=m/c2, z=0.6')
    add('leak_both_.05',bozan([1,3],1,[1,2],1,leak1=.05,leak2=.05),'same limit, but s*leak small: expected NOT resolved at 240')
    add('leak_one',bozan([1,3],1,[1,2],1,leak1=.3,leak2=0),'only P1 attacks leak: P=clip((c2 z/(1-z)-e1)/(c1-e1))')
    add('cover',bozan([1,3],1,[1,3],2,cover=True),'counter blocks weaker attacks too: winner takes all at n/d1=m/d2, z=1/3')
    add('single_attack',bozan([3],1,[3],2),'one attack: winner takes all at n/d1=m/d2, z=1/3')
    add('single_free',bozan([3],0,[3],1),'one attack, P1 counter free, P2 not: P=1 everywhere')
    add('income_sym',bozan([1,3],-1,[1,3],-1),'counter pays +1: P=(1+2z)/4, broke player keeps 1/4')
    add('income_asym',bozan([1,3],-1,[1,3],1),'only P1 counter pays')
    add('clash_.7',bozan([1,3],1,[1,3],1,clash=(.5,.7)),'top clash decisive half the time, P1 share .7: constant')
    add('gamble_clip',add_gamble(bozan([1,3],0,[1,3],1),.4,.25,.4,.75),'free coin-flip exits at .25/.75: law clipped to [.25,.75]')
    G=bozan([1,3],1,[1,3],1);i,j=2,4  # rows C,A1,A2,D1,D2
    for (x,y),(u,v) in {(2,2):(5,1),(2,4):(2,4),(4,2):(1,3),(4,4):(0,2)}.items(): G.D1[x,y]=u;G.D2[x,y]=v
    add('outcome_costs',Game(G.a,G.b,G.D1,G.D2),'costs depend on the outcome, both players')
    G=bozan([1,3],1,[1,3],1)
    for (x,y),(u,v) in {(2,2):(1,6),(2,4):(6,0),(4,2):(3,1),(4,4):(1,5)}.items(): G.D1[x,y]=u;G.D2[x,y]=v
    add('outcome_costs2',Game(G.a,G.b,G.D1,G.D2),'as above, chosen so the naive ratio E1/E2 is not monotone')
    add('charge_5v1',bozan([1,3],1,[1,3],1,g=(5,1)),'charge size irrelevant: C2 with (3,1,3,1)')
    # cyclic attacks with named counters; and two incomparable top attacks
    def named(beats,c1,c2,d1,d2):
        n=len(c1);N=2*n+1;a=np.zeros((N,N));b=a*0;D1=np.zeros((N,N),int);D2=D1*0;k1=[-1]+list(c1)+[d1]*n;k2=[-1]+list(c2)+[d2]*n
        for i in range(N):
            for j in range(N):
                D1[i,j],D2[i,j]=k1[i],k2[j];ai=i-1 if 1<=i<=n else None;aj=j-1 if 1<=j<=n else None
                if ai is not None and (aj is None and j!=ai+1+n or aj is not None and beats[ai][aj]): a[i,j]=1
                if aj is not None and (ai is None and i!=aj+1+n or ai is not None and beats[aj][ai]): b[i,j]=1
        return Game(a,b,D1,D2)
    add('cyclic',named([[0,1,0],[0,0,1],[1,0,0]],[1,2,3],[2,2,2],1,1),'attacks beat each other in a cycle, named counters')
    add('two_tops',named([[0,0],[0,0]],[2,5],[3,4],1,1),'two attacks that cancel each other: winner takes all on the cheaper, z=0.4')
    add('growing',bozan([1,1],-2,[1,1],-2),'counters pay more than attacks cost: outside the class (R not increasing)',1)
    return L
def random_table(rng):
    A1,A2=rng.integers(3,6,2);pc=rng.uniform(.45,.75);a=np.zeros((A1,A2));b=a*0
    ty=rng.choice(3,(A1,A2),p=[pc,(1-pc)/2,(1-pc)/2]);w=rng.choice([.3,.6,1.],(A1,A2));a[ty==1]=w[ty==1];b[ty==2]=w[ty==2]
    D1=rng.integers(0,5,(A1,A2));D2=rng.integers(0,5,(A1,A2));D1[0,:]=-1;D2[:,0]=-1  # action 0 = charge
    return Game(a,b,D1,D2)
