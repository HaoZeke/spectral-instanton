"""Total-degree Taylor algebra (no derivative steps/radii)."""
import numpy as np
from math import factorial
from potential import co,beta,trip,sing,sqrt2,sqrt6,pes,jet
class Jet:
    order=4
    def __init__(self,x):
        if isinstance(x,dict):self.c=x
        else:self.c={(0,0):np.asarray(x,np.longdouble)}
    def __add__(self,y):
        y=y if isinstance(y,Jet) else Jet(y)
        out=dict(self.c)
        for ij,c in y.c.items():out[ij]=out.get(ij,0)+c
        return Jet(out)
    __radd__=__add__
    def __neg__(self):return Jet({k:-v for k,v in self.c.items()})
    def __sub__(self,y):return self+-y
    def __rsub__(self,y):return -self+y
    def __mul__(self,y):
        if not isinstance(y,Jet):return Jet({k:v*y for k,v in self.c.items()})
        out={}
        for (i,j),x in self.c.items():
            for (k,l),v in y.c.items():
                if i+j+k+l<=self.order:out[i+k,j+l]=out.get((i+k,j+l),0)+x*v
        return Jet(out)
    __rmul__=__mul__
    def __pow__(self,p):
        if p==0:return Jet(1)
        if int(p)==p and p>0:
            u=self**(p//2);return u*u*(self if p%2 else 1)
        if int(p)==p and p<-1:return (self**(-1))**(-p)
        a=self.c[0,0];u=Jet({k:v/a for k,v in self.c.items() if k!=(0,0)});p=np.longdouble(p)
        out=Jet(1);term=Jet(1);c=np.longdouble(1)
        for i in range(1,self.order+1):
            term=term*u;c=c*(p-i+1)/i;out=out+term*c
        return out*(a**p)
    def __truediv__(self,y):return self*(y**(-1) if isinstance(y,Jet) else 1/np.longdouble(y))
    def __rtruediv__(self,y):return (self**(-1))*y
    def exp(self):
        a=self.c[0,0];u=Jet({k:v for k,v in self.c.items() if k!=(0,0)})
        out=Jet(1);term=Jet(1)
        for i in range(1,self.order+1):
            term=term*u/i;out=out+term
        return out*np.exp(a)
def poly(z,c):
    ans=Jet(c[-1])
    for ci in c[-2::-1]:ans=ans*z+ci
    return ans
def jets(q,order=4):
    Jet.order=order
    x,y=np.moveaxis(np.asarray(q,dtype=np.longdouble),-1,0)
    a=Jet({(0,0):(sqrt2*y+sqrt6*x)/2,(1,0):sqrt6/2,(0,1):sqrt2/2})
    b=Jet({(0,0):(sqrt2*y-sqrt6*x)/2,(1,0):-sqrt6/2,(0,1):sqrt2/2})
    r=[a,b,a+b];Q=[];X=[]
    for R in r:
        z=R-np.longdouble('1.401')
        d=(1-(-np.longdouble('.2')*R*R).exp())/R
        vd=-np.longdouble('6.499027')*d**6-np.longdouble('124.3991')*d**8-np.longdouble('3285.828')*d**10
        es=vd+poly(z,sing)*(-np.longdouble('3.980917850296971')*z).exp()
        et=vd+poly(z,trip)*(-np.longdouble('4.342902497495857')*z).exp()
        Q.append((es+et)/2);X.append((es-et)/2)
    base=np.longdouble('.1744759989649372')+sum(Q)-(np.longdouble('1e-12')+((X[2]-X[0])**2+(X[1]-X[0])**2+(X[2]-X[1])**2)/2)**.5
    damp=sum(np.longdouble('.02')/(np.longdouble('.72')-R) for R in r).exp()
    assert np.all(b.c[0,0]>.72) and np.all(a.c[0,0]>.72)
    bb=(np.longdouble('1e-12')+a*a+b*b+(a-b)**2)**.5
    warp=1/sum(1/R for R in r)
    # analytic repeated exponent derivatives, collapsed collinear polynomial
    ra=np.exp(-beta*(a.c[0,0]-2));rb=np.exp(-beta*(b.c[0,0]-2))
    i,j=np.mgrid[:13,:13];fx=-beta*sqrt6/2*(i-j);fy=-beta*sqrt2/2*(i+j)
    ss=[{} for _ in range(4)]
    for k in range(order+1):
      for l in range(order+1-k):
        tmp=co*fx**k*fy**l/(factorial(k)*factorial(l))
        v=np.polynomial.polynomial.polyval2d(ra,rb,np.moveaxis(tmp,0,-1))
        for z in range(4):ss[z][k,l]=v[z]
    s=list(map(Jet,ss))
    result=base+damp*(s[0]+s[1]*bb+s[2]*warp+s[3]*bb*warp)
    return {(i,j):np.asarray(v*factorial(i)*factorial(j),float) for (i,j),v in result.c.items()}
if __name__=='__main__':
    import time
    q=np.c_[np.linspace(-.5,.5,257),2.7+np.linspace(-.1,.2,257)**2]
    t=time.perf_counter();a=jets(q);dt=time.perf_counter()-t
    t=time.perf_counter();b=jet(q,4,16,.08);dt2=time.perf_counter()-t
    print('time analytic/Cauchy',dt,dt2,dt2/dt)
    for k in sorted(a):print(k,np.max(abs(a[k]-b[k])),max(abs(a[k])))
