#include "stage.c"
/* as stages(), also returning both optimal mixtures */
void stagesxy(int N,int m,int n,const double*B,const unsigned char*ok1,const unsigned char*ok2,double*v,double*gm,double*X,double*Y){double A[K][K],x[K],y[K];
 for(int t=0;t<N;t++){int I[K],J[K],p=0,q=0;for(int i=0;i<m;i++)if(ok1[t*m+i])I[p++]=i;for(int j=0;j<n;j++)if(ok2[t*n+j])J[q++]=j;
  for(int i=0;i<p;i++)for(int j=0;j<q;j++)A[i][j]=B[(t*m+I[i])*n+J[j]];v[t]=st(p,q,A,x,y,gm+t);
  for(int i=0;i<p;i++)X[t*m+I[i]]=x[i];for(int j=0;j<q;j++)Y[t*n+J[j]]=y[j];}}
