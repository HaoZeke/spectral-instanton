#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <limits>
#include "inertia.cpp"
// Factorization of the shifted represented matrix; then independent
// [wide floating arithmetic + conservative dot/sum error] residual bound.
extern "C" int bound_inertia(int n,int w,double *a,double shift,double *res,double *mind,double *growth) {
 if(LDBL_MANT_DIG<64) return -3;
 std::vector<double> orig(a,a+(size_t)n*(w+1));
 for(int i=0;i<n;i++)a[(size_t)i*(w+1)]+=shift;
 int neg=inertia(n,w,a,mind,growth);if(neg<0)return neg;
 std::vector<long double> row(n,0);
 const long double u=std::numeric_limits<long double>::epsilon()/2;
 const long double gamma=(4.L*w+16)*u/(1-(4.L*w+16)*u);
 const long double gamrow=(2.L*w+2)*u/(1-(2.L*w+2)*u);
 auto L=[&](int i,int k)->long double{return i==k?1.L:static_cast<long double>(a[(size_t)i*(w+1)+i-k]);};
 for(int i=0;i<n;i++)for(int j=std::max(0,i-w);j<=i;j++) {
  long double s=0,absum=0;
  for(int k=std::max(0,i-w);k<=j;k++){
    long double z=L(i,k)*static_cast<long double>(a[(size_t)k*(w+1)])*L(j,k);
    s+=z;absum+=std::abs(z);
  }
  long double v=static_cast<long double>(orig[(size_t)i*(w+1)+i-j]);if(i==j)v+=static_cast<long double>(shift);
  long double r=std::abs(v-s)+gamma*(std::abs(v)+absum+std::abs(static_cast<long double>(shift))*(i==j));
  row[i]+=r;if(i!=j)row[j]+=r;
 }
 long double r=*std::max_element(row.begin(),row.end());r*=1+2*gamrow;
 *res=std::nextafter(static_cast<double>(r),std::numeric_limits<double>::infinity());return neg;
}
