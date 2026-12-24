// Solver for charge / ranked attack / counter games with rule switches. Every stage solution is certified:
// gap = max_i (M y)_i - min_j (x M)_j is computed from the returned strategies on the original matrix.
// State (n,m,i,j): energies and consecutive counters used (i,j only when a limit K is set).
// States with total energy above smax stay frozen at the start value, so starts +1/-1 still bound the value.
// Values are V in [-1,1] for player 1. Start from +1 or -1 to obtain an upper or lower bound on the value.
#include <math.h>
#include <string.h>
#define A 8
typedef struct{int M,L,d,g,cover,K;int c[4];}Pl; // cap, levels, counter cost, charge gain, counter also stops lower ranks, limit (-1 none), attack costs c[1..L] (c>M: absent)
static double lp(int m,int n,double M[A][A],double lo,double sc,int bland,double ptol,double*x,double*y){
  double T[A+1][2*A+1];int bas[A],N=m+n;
  for(int i=0;i<m;i++){for(int j=0;j<n;j++)T[i][j]=(M[i][j]-lo)/sc+1;for(int j=0;j<m;j++)T[i][n+j]=i==j;T[i][N]=1;bas[i]=n+i;}
  for(int j=0;j<=N;j++)T[m][j]=j<n?-1:0;
  for(int it=0;it<500;it++){int c=-1;double b=-1e-14;
    for(int j=0;j<N;j++)if(T[m][j]<b){c=j;if(bland||it>100)break;b=T[m][j];}
    if(c<0)break;int r=-1;double br=0;
    for(int i=0;i<m;i++)if(T[i][c]>ptol){double q=T[i][N]/T[i][c];if(r<0||q<br||(q==br&&bas[i]<bas[r])){r=i;br=q;}}
    if(r<0)break;double p=T[r][c];for(int j=0;j<=N;j++)T[r][j]/=p;
    for(int i=0;i<=m;i++)if(i!=r){double f=T[i][c];if(f!=0)for(int j=0;j<=N;j++)T[i][j]-=f*T[r][j];}
    bas[r]=c;}
  for(int j=0;j<n;j++)y[j]=0;for(int i=0;i<m;i++)if(bas[i]<n)y[bas[i]]=T[i][N];
  double sx=0,sy=0;for(int i=0;i<m;i++){x[i]=T[m][n+i]>0?T[m][n+i]:0;sx+=x[i];}for(int j=0;j<n;j++){if(!(y[j]>0))y[j]=0;sy+=y[j];}
  if(!(sx>0&&sy>0))return 9;
  for(int i=0;i<m;i++)x[i]/=sx;for(int j=0;j<n;j++)y[j]/=sy;
  return 0;}
static double cert(int m,int n,double M[A][A],double*x,double*y,double*v){double u=-9,l=9;
  for(int i=0;i<m;i++){double s=0;for(int j=0;j<n;j++)s+=M[i][j]*y[j];if(s>u)u=s;}
  for(int j=0;j<n;j++){double s=0;for(int i=0;i<m;i++)s+=M[i][j]*x[i];if(s<l)l=s;}
  *v=(u+l)/2;return u-l;}
double GAM=1; // discount applied to continuation values (1 except in the check of endless cycles)
double game(int m,int n,double M[A][A],double*x,double*y,double*gap){
  double lo=9,hi=-9;for(int i=0;i<m;i++)for(int j=0;j<n;j++){if(M[i][j]<lo)lo=M[i][j];if(M[i][j]>hi)hi=M[i][j];}
  if(hi-lo<=0){for(int i=0;i<m;i++)x[i]=!i;for(int j=0;j<n;j++)y[j]=!j;*gap=0;return lo;}
  double best=9,bv=0,xx[A],yy[A],v;
  for(int t=0;t<6&&best>1e-13;t++){double pt[3]={1e-11,1e-9,1e-7};
    if(t<6&&lp(m,n,M,lo,hi-lo,t%2,pt[t/2],xx,yy)<1){double g=cert(m,n,M,xx,yy,&v);if(g<best){best=g;bv=v;memcpy(x,xx,sizeof xx);memcpy(y,yy,sizeof yy);}}}
  *gap=best;return bv;}
static int mn(int a,int b){return a<b?a:b;}
static int acts(const Pl*a,const Pl*b,int s,int o,int u,int*t,int*k){int n=0;t[n]=0;k[n++]=0;
  for(int i=1;i<=a->L;i++)if(a->c[i]<=s){t[n]=1;k[n++]=i;}
  if(a->d<=s&&(a->K<0||u<a->K))for(int i=1;i<=b->L;i++)if(b->c[i]<=o){t[n]=2;k[n++]=i;}return n;}
#define IX(n,m,i,j) ((((long)(n)*R+(m))*Ku+(i))*Kv+(j))
int stage(const Pl*p,const Pl*q,const double*V,int s,int o,int u,int w,double B[A][A],int*t1,int*k1,int*t2,int*k2,int*pn){
  int R=q->M+1,Ku=p->K<0?1:p->K+1,Kv=q->K<0?1:q->K+1;
  int m=acts(p,q,s,o,u,t1,k1),n=acts(q,p,o,s,w,t2,k2);*pn=n;
  for(int i=0;i<m;i++)for(int j=0;j<n;j++){int a1=t1[i]==1?k1[i]:0,a2=t2[j]==1?k2[j]:0;
    int b2=t2[j]==2&&(q->cover?k2[j]>=a1:k2[j]==a1),b1=t1[i]==2&&(p->cover?k1[i]>=a2:k1[i]==a2);
    if(a1>a2&&!b2)B[i][j]=1;else if(a2>a1&&!b1)B[i][j]=-1;else{
      int ns=mn(s+(t1[i]==0?p->g:t1[i]==1?-p->c[a1]:-p->d),p->M),no=mn(o+(t2[j]==0?q->g:t2[j]==1?-q->c[a2]:-q->d),q->M);
      B[i][j]=GAM*V[IX(ns,no,p->K>=0&&t1[i]==2?u+1:0,q->K>=0&&t2[j]==2?w+1:0)];}}
  return m;}
// pol: per state 16 doubles: player1 [charge, attack1..3, counter1..3], then player2 the same from offset 8
int solve(const Pl*p,const Pl*q,double tol,int maxit,int smax,double*V,double*pol,double*res,double*maxgap){
  int R=q->M+1,Ku=p->K<0?1:p->K+1,Kv=q->K<0?1:q->K+1,it;double B[A][A],x[A],y[A];int t1[A],k1[A],t2[A],k2[A],n;
  for(it=0;it<maxit;it++){double dd=0,mg=0;
    for(int e=0;e<=p->M+q->M&&e<=smax;e++)for(int uv=Ku+Kv-2;uv>=0;uv--)for(int u=0;u<Ku;u++){int w=uv-u;if(w<0||w>=Kv)continue;
      for(int s=0;s<=e&&s<=p->M;s++){int o=e-s;if(o>q->M)continue;long ix=IX(s,o,u,w);double v0=V[ix],v=0,g=0;int m=0;
        for(int in=0;in<8;in++){m=stage(p,q,V,s,o,u,w,B,t1,k1,t2,k2,&n);double old=V[ix];v=game(m,n,B,x,y,&g);V[ix]=v;if(fabs(v-old)<1e-15)break;}
        double z=fabs(v-v0);if(z>dd)dd=z;if(g>mg)mg=g;
        if(pol){double*z=pol+16*ix;memset(z,0,128);for(int i=0;i<m;i++)z[t1[i]==0?0:t1[i]==1?k1[i]:3+k1[i]]=x[i];for(int j=0;j<n;j++)z[8+(t2[j]==0?0:t2[j]==1?k2[j]:3+k2[j])]=y[j];}
      }}
    *res=dd;*maxgap=mg;if(dd<tol){it++;break;}}
  return it;}
