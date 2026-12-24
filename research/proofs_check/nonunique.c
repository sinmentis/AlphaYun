/* Value iteration for the two-attack game (weak cost 1, top cost c_i, flat counter cost d_i), P units, cap M.
 * run(M,c1,d1,c2,d2,V,tol,maxit): Gauss-Seidel sweeps on V in place, from whatever start V holds. Returns last change. */
#include <math.h>
#include <string.h>
static double val(double A[5][5],int r,int c){
  double lo=-1,hi=2;
  for(int i=0;i<r;i++){double t=2;for(int j=0;j<c;j++)t=fmin(t,A[i][j]);lo=fmax(lo,t);}
  for(int j=0;j<c;j++){double t=-1;for(int i=0;i<r;i++)t=fmax(t,A[i][j]);hi=fmin(hi,t);}
  if(hi-lo<=0)return lo;                                   /* saddle point */
  double T[6][11];int w=c+r,B[5];memset(T,0,sizeof T);      /* max sum q, (A+1)q<=1 */
  for(int i=0;i<r;i++){for(int j=0;j<c;j++)T[i][j]=A[i][j]+1;T[i][c+i]=1;T[i][w]=1;B[i]=c+i;}
  for(int j=0;j<c;j++)T[r][j]=-1;
  for(int it=0;it<400;it++){int e=-1,l=-1;double q=0;
    for(int j=0;j<w;j++)if(T[r][j]<-1e-13){e=j;break;}       /* Bland */
    if(e<0)break;
    for(int i=0;i<r;i++)if(T[i][e]>1e-11){double z=T[i][w]/T[i][e];if(l<0||z<q-1e-15||(z<=q+1e-15&&B[i]<B[l])){l=i;q=z;}}
    if(l<0)break;
    double p=T[l][e];for(int j=0;j<=w;j++)T[l][j]/=p;
    for(int i=0;i<=r;i++)if(i!=l){double f=T[i][e];if(f!=0)for(int j=0;j<=w;j++)T[i][j]-=f*T[l][j];}
    B[l]=e;}
  return 1/T[r][w]-1;}
double run(int M,int c1,int d1,int c2,int d2,double*V,double tol,int maxit){
  int N=M+1,k1[5]={-1,1,c1,d1,d1},k2[5]={-1,1,c2,d2,d2};double ch=1;   /* 0 Charge 1 weak 2 top 3 counter weak 4 counter top */
  for(int it=0;it<maxit&&ch>tol;it++){ch=0;
    for(int u=0;u<N*N;u++){int x=it&1?N*N-1-u:u,n=x/N,m=x%N,I[5],J[5],r=0,c=0;double A[5][5];
      I[r++]=0;J[c++]=0;
      if(n>=1)I[r++]=1; if(n>=c1)I[r++]=2; if(n>=d1&&m>=1)I[r++]=3; if(n>=d1&&m>=c2)I[r++]=4;
      if(m>=1)J[c++]=1; if(m>=c2)J[c++]=2; if(m>=d2&&n>=1)J[c++]=3; if(m>=d2&&n>=c1)J[c++]=4;
      for(int i=0;i<r;i++)for(int j=0;j<c;j++){int a=I[i],b=J[j],p=a==1||a==2?a:0,q=b==1||b==2?b:0;
        if(p>q&&b!=a+2){A[i][j]=1;continue;} if(q>p&&a!=b+2){A[i][j]=0;continue;}
        int s=n-k1[a],t=m-k2[b];if(s>M)s=M;if(t>M)t=M;A[i][j]=V[s*N+t];}
      double v=val(A,r,c);ch=fmax(ch,fabs(v-V[x]));V[x]=v;}}
  return ch;}
