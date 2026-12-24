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
/* returns sweeps; V in/out; X,Y optional policies */
int solve(int M,int A1,int A2,const double*a,const double*b,const int*D1,const int*D2,const int*rq1,const int*nd1,const int*rq2,const int*nd2,
          double vo,double tol,int maxit,double*V,double*X,double*Y,double*res,double*gapmax){
  int R=M+1,it;double GW=0;double B[K][K],x[K],y[K];
  for(it=1;it<=maxit;it++){double dd=0,gm=0;
    for(int s=0;s<=2*M;s++)for(int n=s>M?s-M:0;n<=s&&n<=M;n++){int m=s-n;int I[K],J[K],p=0,q=0;
      for(int i=0;i<A1;i++)if(rq1[i]<=n&&nd1[i]<=m)I[p++]=i;for(int j=0;j<A2;j++)if(rq2[j]<=m&&nd2[j]<=n)J[q++]=j;
      for(int i=0;i<p;i++)for(int j=0;j<q;j++){int k=I[i]*A2+J[j];double c=1-a[k]-b[k];double w=a[k];
        if(c>1e-15){int u=n-D1[k],v=m-D2[k];if(u<0)u=0;if(v<0)v=0;w+=c*((u>M||v>M)?vo:V[u*R+v]);}B[i][j]=w;}
      double g,v=st(p,q,B,x,y,&g);if(g>gm)gm=g;double o=V[n*R+m];
      /* a bound whatever the quality of the LP: vo=0 keeps max(old, worst column against x), vo=1 keeps min(old, best row against y); empty mixtures change nothing */
      if(vo==0){double sx=0,l=1e300;for(int i=0;i<p;i++)sx+=x[i];for(int j=0;j<q;j++){double z=0;for(int i=0;i<p;i++)z+=x[i]*B[i][j];if(z<l)l=z;}v=(fabs(sx-1)<1e-9&&l>o)?l:o;}
      else{double sy=0,h=-1e300;for(int j=0;j<q;j++)sy+=y[j];for(int i=0;i<p;i++){double z=0;for(int j=0;j<q;j++)z+=y[j]*B[i][j];if(z>h)h=z;}v=(fabs(sy-1)<1e-9&&h<o)?h:o;}
      double e=fabs(v-o);if(e>dd)dd=e;V[n*R+m]=v;
      if(X){for(int i=0;i<A1;i++)X[(n*R+m)*A1+i]=0;for(int j=0;j<A2;j++)Y[(n*R+m)*A2+j]=0;for(int i=0;i<p;i++)X[(n*R+m)*A1+I[i]]=x[i];for(int j=0;j<q;j++)Y[(n*R+m)*A2+J[j]]=y[j];}}
    if(gm>GW)GW=gm;*res=dd;*gapmax=GW;if(dd<tol)break;}
  return it;}
