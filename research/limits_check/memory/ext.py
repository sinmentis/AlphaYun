import sys;from rules import *
from core import curve
name,S=sys.argv[1],int(sys.argv[2]);D={x[0]:x for x in draw(4101,3)};_,f,a1,a2,t=D[name]
Lo,i0,r0=solve(t,S+8,0,1e-7,300);Hi,i1,r1=solve(t,S+8,1,1e-7,300);s=60;u=fast(t)[0]
while s<=S:
    g=range(s//10,s-s//10+1);b=(0,0)
    dec=drift(t,.4,.5,sign=True)[2]
    if not dec:
        cv={n:np.mean(curve(t,n/s)) for n in g if n%max(1,s//60)==0}
    else: cv={n:u for n in g if n%max(1,s//60)==0}
    ks=sorted(cv);j=[ks[q] for q in range(len(ks)-1) if not dec and cv[ks[q+1]]-cv[ks[q]]>.3];ks=[n for n in ks if all(abs(n-q)>.1*s for q in j)]
    e=max((max(abs(Lo[n,s-n]-cv[n]).max(),abs(Hi[n,s-n]-cv[n]).max()),n/s) for n in ks);m=max((abs((Lo+Hi)[n,s-n]/2-cv[n]).max(),n/s) for n in ks)
    print(name,'s',s,'mid err %.4f at %.2f, worst-bound err %.4f'%(m[0],m[1],e[0]),'width %.4f'%(Hi-Lo)[ks,[s-n for n in ks]].max(),flush=True);s*=2
