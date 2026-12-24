/* Solver for the game of PREREGISTRATION_LIMITS.md, written from the rules in that file.
   Values are V = 2P-1 for player 1: win 1, loss -1, endless play 0.
   State (n,m,a,b): energies 0..M, counters in a row a<=K1, b<=K2. K<0 means no limit (then the run is always 0).
   Moves: 0 charge, 1 weak attack (cost 1), 2 top attack (cost c), 3 counter to weak, 4 counter to top (cost d each).
   Sweeps run in place, in order of rising total energy: apart from Charge, every move leaves the total the same or lowers it. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct {int M,c1,d1,c2,d2,K1,K2,R1,R2;} G;
#define IX(g,n,m,a,b) ((((long)(n)*((g)->M+1)+(m))*(g)->R1+(a))*(g)->R2+(b))
static void setg(G*g,const int*q){g->M=q[0];g->c1=q[1];g->d1=q[2];g->c2=q[3];g->d2=q[4];g->K1=q[5];g->K2=q[6];
  g->R1=g->K1<0?1:g->K1+1;g->R2=g->K2<0?1:g->K2+1;}
/* legal moves of a player with energy x, run r, against an opponent with energy y */
static int legal(int x,int y,int r,int c,int d,int K,int cy,int*L){int k=0,can=(K<0||r<K)&&x>=d;
  L[k++]=0;if(x>=1)L[k++]=1;if(x>=c)L[k++]=2;if(can&&y>=1)L[k++]=3;if(can&&y>=cy)L[k++]=4;return k;}
static int after(int x,int t,int c,int d,int M){return t==0?(x<M?x+1:M):t==1?x-1:t==2?x-c:x-d;}
static int run(int r,int t,int K){return t>=3&&K>=0?r+1:0;}
/* 1 player 1 wins, -1 player 2 wins, 0 the game goes on */
static int outcome(int i,int j){
  int hit1=0,hit2=0;
  if(i==1)hit1=(j==0||j==4);            /* weak attack: cancelled by weak, beaten by top, stopped by 3 */
  if(i==2)hit1=(j==0||j==1||j==3);
  if(j==1)hit2=(i==0||i==4);
  if(j==2)hit2=(i==0||i==1||i==3);
  return hit1-hit2;}
static int stage(const G*g,const double*V,int n,int m,int a,int b,double A[5][5],int*L1,int*L2,int*pk){
  int k=legal(n,m,a,g->c1,g->d1,g->K1,g->c2,L1),l=legal(m,n,b,g->c2,g->d2,g->K2,g->c1,L2);*pk=k;
  for(int i=0;i<k;i++){int nn=after(n,L1[i],g->c1,g->d1,g->M),na=run(a,L1[i],g->K1);
    for(int j=0;j<l;j++){int o=outcome(L1[i],L2[j]);
      A[i][j]=o?o:V[IX(g,nn,after(m,L2[j],g->c2,g->d2,g->M),na,run(b,L2[j],g->K2))];}}
  return l;}
/* what the mixes x and y guarantee: value is between lo (from x) and hi (from y) */
static void span(double A[5][5],int k,int l,const double*x,const double*y,double*lo,double*hi){*lo=9;*hi=-9;
  for(int j=0;j<l;j++){double w=0;for(int i=0;i<k;i++)w+=x[i]*A[i][j];if(w<*lo)*lo=w;}
  for(int i=0;i<k;i++){double w=0;for(int j=0;j<l;j++)w+=y[j]*A[i][j];if(w>*hi)*hi=w;}}
/* z>=0, sum 1, making all chosen rows of C z equal (r x r, partial pivoting). 0 if there is none */
static int even(double C[5][5],int r,double*z){double S[6][7];int N=r+1;
  for(int i=0;i<r;i++){for(int j=0;j<r;j++)S[i][j]=C[i][j];S[i][r]=-1;S[i][N]=0;}
  for(int j=0;j<r;j++)S[r][j]=1;S[r][r]=0;S[r][N]=1;
  for(int c=0;c<N;c++){int b=c;for(int i=c+1;i<N;i++)if(fabs(S[i][c])>fabs(S[b][c]))b=i;if(fabs(S[b][c])<1e-300)return 0;
    for(int j=c;j<=N;j++){double t=S[c][j];S[c][j]=S[b][j];S[b][j]=t;}
    for(int i=c+1;i<N;i++){double f=S[i][c]/S[c][c];for(int j=c;j<=N;j++)S[i][j]-=f*S[c][j];}}
  for(int i=N-1;i>=0;i--){double t=S[i][N];for(int j=i+1;j<N;j++)t-=S[i][j]*S[j][N];S[i][N]=t/S[i][i];}
  double u=0;for(int j=0;j<r;j++){if(!(S[j][N]>-1e-9))return 0;z[j]=S[j][N]>0?S[j][N]:0;u+=z[j];}
  for(int j=0;j<r;j++)z[j]/=u;return 1;}
/* second way to solve a stage game, for nearly singular ones: try all square supports, keep the pair of mixes with the smallest gap */
static void supports(double A[5][5],int k,int l,double*x,double*y,double*lo,double*hi){double g=*hi-*lo;if(!(g>=0))g=9;
  for(int a=1;a<1<<k;a++)for(int b=1;b<1<<l;b++){if(__builtin_popcount(a)!=__builtin_popcount(b))continue;
    int I[5],J[5],r=0,t=0;for(int i=0;i<k;i++)if(a>>i&1)I[r++]=i;for(int j=0;j<l;j++)if(b>>j&1)J[t++]=j;
    double C[5][5],D[5][5],p[5],q[5];for(int i=0;i<r;i++)for(int j=0;j<r;j++)C[i][j]=A[I[i]][J[j]],D[j][i]=C[i][j];
    if(!even(C,r,q)||!even(D,r,p))continue;
    double X[5]={0},Y[5]={0},u,v;for(int i=0;i<r;i++)X[I[i]]=p[i],Y[J[i]]=q[i];
    span(A,k,l,X,Y,&u,&v);if(v-u<g){g=v-u;*lo=u;*hi=v;memcpy(x,X,40);memcpy(y,Y,40);}}}
/* value of a k x l matrix game; x and y (optimal mixes) are filled if wanted */
static double game(double A[5][5],int k,int l,double*x,double*y){
  double lo=-9,hi=9;int si=0,sj=0;
  for(int i=0;i<k;i++){double w=9;for(int j=0;j<l;j++)if(A[i][j]<w)w=A[i][j];if(w>lo){lo=w;si=i;}}
  for(int j=0;j<l;j++){double w=-9;for(int i=0;i<k;i++)if(A[i][j]>w)w=A[i][j];if(w<hi){hi=w;sj=j;}}
  if(x){for(int i=0;i<5;i++)x[i]=y[i]=0;}
  if(lo>=hi){if(x)x[si]=y[sj]=1;return lo;}
  /* simplex on: max sum y, (A+2) y <= 1, y>=0. A+2 >= 1, so 0 is feasible and the problem is bounded */
  double T[6][11];int B[5],w=k+l;
  for(int i=0;i<k;i++){for(int j=0;j<l;j++)T[i][j]=A[i][j]+2;for(int j=0;j<k;j++)T[i][l+j]=i==j;T[i][w]=1;B[i]=l+i;}
  for(int j=0;j<=w;j++)T[k][j]=j<l?-1:0;
  for(int it=0;it<400;it++){
    int e=-1;double best=-1e-14;
    for(int j=0;j<w;j++)if(T[k][j]<best){e=j;if(it>60)break;best=T[k][j];}
    if(e<0)break;
    int r=-1;double q=1e300;
    for(int i=0;i<k;i++)if(T[i][e]>1e-13){double z=T[i][w]/T[i][e];if(z<q-1e-15||(z<=q+1e-15&&r>=0&&B[i]<B[r])){if(z<q)q=z;r=i;}}
    if(r<0)break;
    double p=1/T[r][e];for(int j=0;j<=w;j++)T[r][j]*=p;
    for(int i=0;i<=k;i++)if(i!=r){double z=T[i][e];if(z!=0)for(int j=0;j<=w;j++)T[i][j]-=z*T[r][j];}
    B[r]=e;}
  double X[5]={0},Y[5]={0},sx=0,sy=0;
  for(int i=0;i<k;i++){X[i]=T[k][l+i]>0?T[k][l+i]:0;sx+=X[i];}
  for(int i=0;i<k;i++)if(B[i]<l)Y[B[i]]=T[i][w]>0?T[i][w]:0;
  for(int j=0;j<l;j++)sy+=Y[j];
  for(int i=0;i<k;i++)X[i]/=sx;for(int j=0;j<l;j++)Y[j]/=sy;
  span(A,k,l,X,Y,&lo,&hi);
  if(!(hi-lo<1e-13))supports(A,k,l,X,Y,&lo,&hi);
  if(x){memcpy(x,X,40);memcpy(y,Y,40);}
  return (lo+hi)/2;}
/* One or more sweeps. V in place. mode 0: V=val. mode 1: V=lam*val (discount). mode 2: lam*val where val>0, val where val<0
   (used for lower bounds); mode 3: the mirror image (upper bounds). pin: states with pin!=0 are left alone.
   smin..smax: range of n+m. Returns the largest change in the last sweep; band[0] is the largest change with |n+m-M|<=1. */
double sweep(const int*q,double*V,const unsigned char*pin,int nsweep,int mode,double lam,int smin,int smax,int down,double*band){
  G g;setg(&g,q);double A[5][5],big=0;int L1[5],L2[5],k,M=g.M;
  for(int t=0;t<nsweep;t++){big=0;*band=0;
    for(int u=smin;u<=smax;u++){int s=down?smax+smin-u:u;
      for(int n=s>M?s-M:0;n<=(s<M?s:M);n++){int m=s-n;
        for(int a=g.R1-1;a>=0;a--)for(int b=g.R2-1;b>=0;b--){long z=IX(&g,n,m,a,b);if(pin&&pin[z])continue;
          int l=stage(&g,V,n,m,a,b,A,L1,L2,&k);double v=game(A,k,l,0,0);
          if(mode==1||(mode==2&&v>0)||(mode==3&&v<0))v*=lam;
          double e=fabs(v-V[z]);if(e>big)big=e;if(abs(s-M)<=1&&e>*band)*band=e;V[z]=v;}}}}
  return big;}
/* At every state: gap = (best reply to x) - (best reply to y) >= 0 with x,y optimal mixes for V; res = val(V)-V.
   pol, if given, gets x then y (10 numbers for each state). */
void check(const int*q,const double*V,double*gap,double*res,double*pol){
  G g;setg(&g,q);double A[5][5],x[5],y[5];int L1[5],L2[5],k,M=g.M;
  for(int n=0;n<=M;n++)for(int m=0;m<=M;m++)for(int a=0;a<g.R1;a++)for(int b=0;b<g.R2;b++){long z=IX(&g,n,m,a,b);
    int l=stage(&g,V,n,m,a,b,A,L1,L2,&k);double v=game(A,k,l,x,y),lo=9,hi=-9;
    for(int j=0;j<l;j++){double w=0;for(int i=0;i<k;i++)w+=x[i]*A[i][j];if(w<lo)lo=w;}
    for(int i=0;i<k;i++){double w=0;for(int j=0;j<l;j++)w+=y[j]*A[i][j];if(w>hi)hi=w;}
    gap[z]=hi-lo;res[z]=v-V[z];
    if(pol){double*p=pol+10*z;memset(p,0,80);for(int i=0;i<k;i++)p[L1[i]]=x[i];for(int j=0;j<l;j++)p[5+L2[j]]=y[j];}}}
