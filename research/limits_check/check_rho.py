"""Survival count rho against dynamic programming, and the bound rho*S(0) <= m-u(j;0)+delta."""
import sys;sys.dont_write_bytecode=True
from kl import *
bad=n=0
for c in range(1,6):
  for d in range(0,7):
    for K in (0,1,2,3,5):
      s=Side(c,d,K); M=45; T={}
      for m in range(M):
        for j in range(K,-1,-1):
          r=0
          if m>=c: r=max(r,1+T[m-c,0])
          if j<K and m>=d: r=max(r,1+T[m-d,j+1])
          T[m,j]=r; n+=1
          if r!=s.rho(m,j): bad+=1; print(c,d,K,m,j,r,s.rho(m,j))
          if r*s.S(Z)>m-s.u(j,Z)+s.del_+D(10)**-60: bad+=1; print('bound',c,d,K,m,j)
print('rho states',n,'bad',bad)
