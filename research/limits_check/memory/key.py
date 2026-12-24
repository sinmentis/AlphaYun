"""Check of the one-round inequality in the proof of Theorem M, both sides, on all share-type tables of the test: test function
f = g(z) + sigma*h(k)/s near a point z_l, with slope sigma=1, h an approximate corrector at (p_l,z_l). Reports the least value of s*(gain)."""
from rules import *;import rand,ctypes
L.val.argtypes=[c_i,c_i,d,d,d];g=np.random.default_rng(1)
def sval(A):
    A=np.ascontiguousarray(A,float);l=np.zeros(1);h=np.zeros(1);L.val(*A.shape,A,l,h);return l[0],h[0]
def check(t,side,N=40):
    worst=9e9;cnt=0
    for _ in range(N):
        z=g.uniform(.05,.95);r=curve(t,z)[side];p=r-.05 if side==0 else r+.05
        if not .02<p<.98: continue
        lo,hi,bad,it,h=drift(t,p,z,sign=True);mar=lo if side==0 else -hi
        if mar<1e-3: continue            # H itself too close to 0 (at a jump)
        s=int(10**g.uniform(6,7));n=int(z*s)+int(g.uniform(-1,1)*s*min(1e-3,mar/64));m=s-n;zl=z
        f=lambda n_,m_,k:p-.002+(n_/(n_+m_)-zl)+h[k]/(n_+m_)
        for k in range(t['nk']):
            I=[i for i in range(t['A']) if t['r1'][k,i]>=0];J=[j for j in range(t['A']) if t['r2'][k,j]>=0]
            A=np.array([[t['a'][k,i,j]+(1-t['a'][k,i,j]-t['b'][k,i,j])*f(n-t['D1'][k,i,j],m-t['D2'][k,i,j],t['Q'][k,i,j]) for j in J] for i in I]);l,u=sval(A);v=f(n,m,k)
            if side: 
                v+=.004*0;gain=(v-u)
                # upper side: test function must lie above p: shift
                A=np.array([[t['a'][k,i,j]+(1-t['a'][k,i,j]-t['b'][k,i,j])*(f(n-t['D1'][k,i,j],m-t['D2'][k,i,j],t['Q'][k,i,j])+.004) for j in J] for i in I]);gain=v+.004-sval(A)[1]
            else: gain=l-v
            worst=min(worst,gain*s/mar);cnt+=1
    return worst,cnt
tot=0;bad=0;W=9
for name,f,a1,a2,t in [x for x in draw(4101,3) if not x[1].startswith('cool_') or x[1]=='cool_weak']+[(f'rand{i}','r',(),(),t) for i,t in enumerate(rand.tabs())]:
    for side in(0,1):
        w,c=check(t,side)
        if c: W=min(W,w);tot+=c;bad+=w<=0;print(name,side,'least s*gain/|H| %.3f'%w,c,'' if w>0 else '<<<<')
print('states',tot,'table-sides violated',bad,'least ratio',W)
