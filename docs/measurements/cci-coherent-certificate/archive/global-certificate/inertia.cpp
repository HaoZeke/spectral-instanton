#include <cmath>
#include <algorithm>
extern "C" int inertia(int n,int w, double *a,double* mind,double* growth) {
 // Symmetric scalar-pivot LDL on packed lower band: row i, column i-k.
 // No pivoting, numerical diagnostic only; fail for nonfinite or vanishing pivot.
 int neg=0; *mind=1e300;*growth=0;
 for(int j=0;j<n;j++) {
   double p=a[j*(w+1)]; if(!std::isfinite(p)||p==0) return -1;
   *mind=std::min(*mind,std::abs(p)); if(p<0)neg++;
   int m=std::min(w,n-1-j);
   for(int k=1;k<=m;k++) {double &v=a[(j+k)*(w+1)+k];v/=p;*growth=std::max(*growth,std::abs(v));}
   for(int k=1;k<=m;k++) {double t=p*a[(j+k)*(w+1)+k]; for(int l=k;l<=m;l++)a[(j+l)*(w+1)+l-k]-=t*a[(j+l)*(w+1)+l];}
 }
 return neg;
}
