/* Table-driven solver. State (n,m) in [0,M]^2. Stage outcome (i,j): P1 wins w.p. a, P2 wins w.p. b, else stocks move by -D1,-D2 (capped at M).
   Action i of player k legal iff own stock >= rq_k[i] and opponent stock >= nd_k[i]. Value = P1 win probability. */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define K 16
static double lp(int m,int n,double A[K][K],double*x,double*y,int bland){ /* row maximises; returns value; gap in x,y checked by caller */
  double lo=1e300,hi=-1e300;for(int i=0;i<m;i++)for(int j=0;j<n;j++){if(A[i][j]<lo)lo=A[i][j];if(A[i][j]>hi)hi=A[i][j];}
  double sc=hi-lo;memset(x,0,K*8);memset(y,0,K*8);if(sc<1e-13){x[0]=y[0]=1;return lo;}
  double T[K+1][2*K+1];int bas[K],N=m+n;
  for(int i=0;i<m;i++){for(int j=0;j<n;j++)T[i][j]=(A[i][j]-lo)/sc+1;for(int j=0;j<m;j++)T[i][n+j]=i==j;T[i][N]=1;bas[i]=n+i;}
  for(int j=0;j<=N;j++)T[m][j]=j<n?-1:0;
  for(int it=0;it<3000;it++){int c=-1;double b=-1e-13;
    if(!bland&&it<100){for(int j=0;j<N;j++)if(T[m][j]<b){b=T[m][j];c=j;}}else for(int j=0;j<N;j++)if(T[m][j]<-1e-13){c=j;break;}
    if(c<0)break;int r=-1;double br=0;
    for(int i=0;i<m;i++)if(T[i][c]>1e-11){double q=T[i][N]/T[i][c];if(r<0||q<br-1e-14||(q<=br+1e-14&&(bland?bas[i]<bas[r]:T[i][c]>T[r][c]))){r=i;br=q;}}
    if(r<0)break;double p=T[r][c];for(int j=0;j<=N;j++)T[r][j]/=p;
    for(int i=0;i<=m;i++)if(i!=r){double f=T[i][c];if(f!=0)for(int j=0;j<=N;j++)T[i][j]-=f*T[r][j];}
    bas[r]=c;}
  double sy=0,sx=0;for(int i=0;i<m;i++)if(bas[i]<n){y[bas[i]]=fmax(0,T[i][N]);sy+=y[bas[i]];}for(int i=0;i<m;i++){x[i]=fmax(0,T[m][n+i]);sx+=x[i];}
  for(int j=0;j<n;j++)y[j]/=sy;for(int i=0;i<m;i++)x[i]/=sx;return 0;}
static double st(int m,int n,double A[K][K],double*x,double*y,double*gap){
  double best=1e300,v=0,x1[K],y1[K];
  for(int t=0;t<2;t++){lp(m,n,A,x1,y1,t);double lo=1e300,hi=-1e300;
    for(int j=0;j<n;j++){double z=0;for(int i=0;i<m;i++)z+=x1[i]*A[i][j];if(z<lo)lo=z;}
    for(int i=0;i<m;i++){double z=0;for(int j=0;j<n;j++)z+=y1[j]*A[i][j];if(z>hi)hi=z;}
    if(hi-lo>=-1e-9&&hi-lo<best){best=hi-lo;v=(hi+lo)/2;memcpy(x,x1,K*8);memcpy(y,y1,K*8);}if(best<1e-12)break;}
  if(best>1e200){v=0;for(int i=0;i<m;i++){double l=1e300;for(int j=0;j<n;j++)if(A[i][j]<l)l=A[i][j];if(i==0||l>v)v=l;}best=9;}*gap=best;return v;}
#include <stdio.h>
int main(int c,char**v){int N=atoi(v[1]),R=N+1,mx=atoi(v[2]);double st0=atof(v[3]);long T=(long)R*R*R*R;double*V=malloc(T*8);for(long i=0;i<T;i++)V[i]=st0;
#define ID(a,b,c,d) ((((long)(a)*R+(b))*R+(c))*R+(d))
 /* actions 0 charge ammo,1 charge shield,2 weak,3 top,4 counter weak,5 counter top */
 int da[6]={1,0,-1,-1,0,0},db[6]={0,1,0,0,-1,-1};double B[K][K],x[K],y[K];
 for(int it=0;it<mx;it++){double dd=0,gm=0;for(int s=0;s<=4*N;s++)for(int a=0;a<=N&&a<=s;a++)for(int b=0;b<=N&&a+b<=s;b++)for(int e=s-a-b>N?s-a-b-N:0;e<=N&&a+b+e<=s;e++){int f=s-a-b-e;
   int I[6],J[6],p=0,q=0;for(int i=0;i<6;i++){if(a+da[i]>=0&&b+db[i]>=0)I[p++]=i;if(e+da[i]>=0&&f+db[i]>=0)J[q++]=i;}
   for(int i=0;i<p;i++)for(int j=0;j<q;j++){int u=I[i],w=J[j];int k1=u==2?1:u==3?2:0,k2=w==2?1:w==3?2:0;double r;
     if(k1>k2&&w!=k1+3)r=1;else if(k2>k1&&u!=k2+3)r=0;else{int A=a+da[u],Bb=b+db[u],E=e+da[w],F=f+db[w];if(A>N)A=N;if(Bb>N)Bb=N;if(E>N)E=N;if(F>N)F=N;r=V[ID(A,Bb,E,F)];}B[i][j]=r;}
   double g,z=st(p,q,B,x,y,&g);if(g>gm)gm=g;long k=ID(a,b,e,f);double h=fabs(z-V[k]);if(h>dd)dd=h;V[k]=z;}
  if(it%10==0||dd<1e-7||it==mx-1)fprintf(stderr,"N %d start %s sweep %d change %.2e gap %.1e\n",N,v[3],it,dd,gm);if(dd<1e-7)break;}
 char n[64];sprintf(n,"two_%d_%s.bin",N,v[3]);FILE*F=fopen(n,"wb");fwrite(V,8,T,F);fclose(F);return 0;}
