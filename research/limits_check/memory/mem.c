/* Rule tables with memory. State (n,m,k). For (k,i,j): P1 wins w.p. a, P2 wins w.p. b, else stocks fall by D1,D2 and memory becomes Q.
   rq<0: illegal; else action needs own stock >= rq. No energy cap: states with n+m>S are frozen at the start value (0 or 1),
   so side=0 (start 0) gives a lower bound for endless play worth 0, side=1 (start 1) an upper bound for endless play worth 1. */
#include <math.h>
#include <string.h>
#define K 8
static void lp(int m,int n,double A[K][K],double*x,double*y,int bland){
  double lo=1e300,hi=-1e300;for(int i=0;i<m;i++)for(int j=0;j<n;j++){if(A[i][j]<lo)lo=A[i][j];if(A[i][j]>hi)hi=A[i][j];}
  double sc=hi-lo;for(int i=0;i<K;i++)x[i]=y[i]=0;if(sc<1e-15){x[0]=y[0]=1;return;}
  double T[K+1][2*K+1];int bas[K],N=m+n;
  for(int i=0;i<m;i++){for(int j=0;j<n;j++)T[i][j]=(A[i][j]-lo)/sc+1;for(int j=0;j<m;j++)T[i][n+j]=i==j;T[i][N]=1;bas[i]=n+i;}
  for(int j=0;j<=N;j++)T[m][j]=j<n?-1:0;
  for(int it=0;it<2000;it++){int c=-1;double b=-1e-14;
    if(!bland&&it<60){for(int j=0;j<N;j++)if(T[m][j]<b){b=T[m][j];c=j;}}else for(int j=0;j<N;j++)if(T[m][j]<-1e-14){c=j;break;}
    if(c<0)break;int r=-1;double br=0;
    for(int i=0;i<m;i++)if(T[i][c]>1e-12){double q=T[i][N]/T[i][c];if(r<0||q<br-1e-15||(q<=br+1e-15&&(bland?bas[i]<bas[r]:T[i][c]>T[r][c]))){r=i;br=q;}}
    if(r<0)break;double p=T[r][c];for(int j=0;j<=N;j++)T[r][j]/=p;
    for(int i=0;i<=m;i++)if(i!=r){double f=T[i][c];if(f!=0)for(int j=0;j<=N;j++)T[i][j]-=f*T[r][j];}
    bas[r]=c;}
  double sy=0,sx=0;for(int i=0;i<m;i++)if(bas[i]<n){y[bas[i]]=fmax(0,T[i][N]);sy+=y[bas[i]];}for(int i=0;i<m;i++){x[i]=fmax(0,T[m][n+i]);sx+=x[i];}
  if(!(sx>0&&sy>0)){for(int i=0;i<K;i++)x[i]=y[i]=0;x[0]=y[0]=1;return;}
  for(int j=0;j<n;j++)y[j]/=sy;for(int i=0;i<m;i++)x[i]/=sx;}
/* certified bounds: lo = min_j x'A, hi = max_i A y */
static void st(int m,int n,double A[K][K],double*L,double*H){double x[K],y[K];*L=-1e300;*H=1e300;
  for(int t=0;t<2;t++){lp(m,n,A,x,y,t);double lo=1e300,hi=-1e300;
    for(int j=0;j<n;j++){double z=0;for(int i=0;i<m;i++)z+=x[i]*A[i][j];if(z<lo)lo=z;}
    for(int i=0;i<m;i++){double z=0;for(int j=0;j<n;j++)z+=y[j]*A[i][j];if(z>hi)hi=z;}
    if(lo>*L)*L=lo;if(hi<*H)*H=hi;if(*H-*L<1e-13)break;}}
void val(int m,int n,const double*M,double*L,double*H){double A[K][K];for(int i=0;i<m;i++)for(int j=0;j<n;j++)A[i][j]=M[i*n+j];st(m,n,A,L,H);}
int solve(int S,int nk,int A1,int A2,const double*a,const double*b,const int*D1,const int*D2,const int*Q,const int*rq1,const int*rq2,
          int side,double tol,int maxit,double*V,double*res){
  long R=S+1;double B[K][K];int it;
  for(it=1;it<=maxit;it++){double dd=0;
    for(int s=0;s<=S;s++)for(int k=0;k<nk;k++)for(int n=0;n<=s;n++){int m=s-n,I[K],J[K],p=0,q=0;
      for(int i=0;i<A1;i++){int r=rq1[k*A1+i];if(r>=0&&r<=n)I[p++]=i;}for(int j=0;j<A2;j++){int r=rq2[k*A2+j];if(r>=0&&r<=m)J[q++]=j;}
      for(int i=0;i<p;i++)for(int j=0;j<q;j++){long c=((long)k*A1+I[i])*A2+J[j];double w=a[c],e=1-a[c]-b[c];
        if(e>1e-15){int u=n-D1[c],v=m-D2[c];w+=e*(u+v>S?(double)side:V[(u*R+v)*nk+Q[c]]);}B[i][j]=w;}
      double L,H;st(p,q,B,&L,&H);double*z=V+(n*R+m)*nk+k,o=*z,v=side?fmin(o,H):fmax(o,L);*z=v;if(fabs(v-o)>dd)dd=fabs(v-o);}
    *res=dd;if(dd<tol)break;}
  return it;}
/* one-round value of the first-order game: G[k] = lim (1/eps) val( T_k(p) + eps*( N_k(z) + S*(h(k')-h(k)) ) ), evaluated at a small eps.
   Large stocks: every action with rq>=0 is legal. mode 0: iterate h += tau*G until all G have one sign or max-min<tol. returns iterations; lo/hi = min/max of G.
   bad = 1 if some val T_k(p) > 0 , 2 if some < 0, 3 both */
int drift(int nk,int A1,int A2,const double*a,const double*b,const int*D1,const int*D2,const int*Q,const int*rq1,const int*rq2,
          double p,double z,double eps,double tau,double tol,int maxit,int signonly,double*h,double*lo,double*hi,int*bad){
  double B[K][K],G[256];*bad=0;int it;
  for(int k=0;k<nk;k++){int I[K],J[K],u=0,v=0;for(int i=0;i<A1;i++)if(rq1[k*A1+i]>=0)I[u++]=i;for(int j=0;j<A2;j++)if(rq2[k*A2+j]>=0)J[v++]=j;
    for(int i=0;i<u;i++)for(int j=0;j<v;j++){long c=((long)k*A1+I[i])*A2+J[j];B[i][j]=a[c]*(1-p)-b[c]*p;}
    double L,H;st(u,v,B,&L,&H);if(L>1e-9)*bad|=1;if(H<-1e-9)*bad|=2;}
  if(*bad)return 0;
  for(it=1;it<=maxit;it++){*lo=1e300;*hi=-1e300;
    for(int k=0;k<nk;k++){int I[K],J[K],u=0,v=0;for(int i=0;i<A1;i++)if(rq1[k*A1+i]>=0)I[u++]=i;for(int j=0;j<A2;j++)if(rq2[k*A2+j]>=0)J[v++]=j;
      for(int i=0;i<u;i++)for(int j=0;j<v;j++){long c=((long)k*A1+I[i])*A2+J[j];
        B[i][j]=a[c]*(1-p)-b[c]*p+eps*(1-a[c]-b[c])*(-(1-z)*D1[c]+z*D2[c]+h[Q[c]]-h[k]);}
      double L,H;st(u,v,B,&L,&H);G[k]=(L+H)/2/eps;if(G[k]<*lo)*lo=G[k];if(G[k]>*hi)*hi=G[k];}
    if(*hi-*lo<tol||(signonly&&(*lo>1e-4||*hi<-1e-4)))break;
    for(int k=0;k<nk;k++)h[k]+=tau*G[k];}
  return it;}
/* fast game: V <- val(a + S V(k')) from side; returns iterations */
int fast(int nk,int A1,int A2,const double*a,const double*b,const int*Q,const int*rq1,const int*rq2,double side,int maxit,double*V){
  double B[K][K],W[256];for(int k=0;k<nk;k++)V[k]=side;int it;
  for(it=1;it<=maxit;it++){double dd=0;for(int k=0;k<nk;k++){int I[K],J[K],u=0,v=0;for(int i=0;i<A1;i++)if(rq1[k*A1+i]>=0)I[u++]=i;for(int j=0;j<A2;j++)if(rq2[k*A2+j]>=0)J[v++]=j;
      for(int i=0;i<u;i++)for(int j=0;j<v;j++){long c=((long)k*A1+I[i])*A2+J[j];B[i][j]=a[c]+(1-a[c]-b[c])*V[Q[c]];}
      double L,H;st(u,v,B,&L,&H);W[k]=(L+H)/2;}
    for(int k=0;k<nk;k++){if(fabs(W[k]-V[k])>dd)dd=fabs(W[k]-V[k]);V[k]=W[k];}if(dd<1e-14)break;}
  return it;}
