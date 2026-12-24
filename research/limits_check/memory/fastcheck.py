from core import *;from rules import *
for r in (1,2,3):
    for who in((T,),(W,T)):
        t=table(cool(3,1,r,who),cool(4,0,r,who));u=fast(t);print('cooldown',r,'on',who,'P1 value, P1 free / P2 cooling just begun: %.6f'%u[0][r],'max(u1-u0) %.1e'%max(u[1]-u[0]))
