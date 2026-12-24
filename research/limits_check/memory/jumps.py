"""Follow-up on random tables 6, 12, 14: predicted curve near the slow shares, and distance of the solved bounds from [rho_-, rho_+]."""
import rand
from core import *
T=rand.tabs()
for i,zs in ((12,(.48,.49,.499,.5,.501,.51,.52)),(14,(.48,.495,.5,.505,.55,.59,.599,.6,.601,.61,.65)),(6,(.8,.85,.87,.89,.9,.91,.95))):
    print(i,[(z,tuple(float(x) for x in np.round(curve(T[i],z),4))) for z in zs],flush=True)
for i in (12,14,6):
    t=T[i];S=240;Lo,a,_=solve(t,S+8,0,1e-8,150);Hi,b,_=solve(t,S+8,1,1e-8,150)
    c={float(z):curve(t,z) for z in np.round(np.arange(.1,.901,.025),4)}
    for s in (40,80,120,240):
        o=sorted([(max(0,c[z][0]-Lo[round(z*s),s-round(z*s)].min(),Hi[round(z*s),s-round(z*s)].max()-c[z][1]),z) for z in c if abs(round(z*s)-z*s)<1e-6],reverse=True)[:4]
        print(i,s,'bounds outside [rho-,rho+] by at most:',[(round(float(x),4),z) for x,z in o],flush=True)
    print('  bounds at shares',[(z,Lo[round(z*240),240-round(z*240)].round(3).tolist(),Hi[round(z*240),240-round(z*240)].round(3).tolist()) for z in (.5,.6,.9)],flush=True)
