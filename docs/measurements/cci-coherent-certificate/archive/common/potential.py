import numpy as np, re, itertools, ctypes as ct
from pathlib import Path
from scipy.special import factorial
src=Path(__file__).with_name('cci.f').read_text()
def arr(name, n, text=src):
    m=re.search(r'\b'+name+r'\s*=\s*\(/(.*?)/\)',text,re.I|re.S)
    vals=re.findall(r'[+-]?\d+(?:\.\d*)?(?:[dD][+-]?\d+)',m[1])
    assert len(vals)==n,(name,len(vals),n)
    return np.array([v.lower().replace('d','e') for v in vals],dtype=np.longdouble)
beta=np.longdouble('.9246250191375499')
co=np.zeros((4,13,13),dtype=np.longdouble)
for k,(maxord,n) in enumerate([(12,89),(11,71)]):
    c=np.array([arr('xlin'+str(2*k+i+1),n) for i in range(2)])
    idx=0
    for i in range(maxord+1):
        for j in range(i,maxord+1):
            for l in range(j,maxord+1):
                if i+j+l>maxord or i+j==0:continue
                for u,v,w in set(itertools.permutations([i,j,l])):
                    co[2*k:2*k+2,w+u,v+u]+=c[:,idx]*np.exp(-2*beta*u)
                idx+=1
    assert idx==n
trip=arr('xlp',17,src.split('      subroutine trip(r,v)')[1])
sing=arr('xlp',17,src.split('      subroutine singlet(r,v)')[1])
def pes_bond(a,b):
    r=np.stack([a,b,a+b],axis=-1)
    z=r-np.longdouble('1.401')
    d=-np.expm1(-np.longdouble('.2')*r*r)/r
    vd=-np.longdouble('6.499027')*d**6-np.longdouble('124.3991')*d**8-np.longdouble('3285.828')*d**10
    es=vd+np.polynomial.polynomial.polyval(z,sing)*np.exp(-np.longdouble('3.980917850296971')*z)
    et=vd+np.polynomial.polynomial.polyval(z,trip)*np.exp(-np.longdouble('4.342902497495857')*z)
    xj=(es-et)/2
    base=np.longdouble('.1744759989649372')+np.sum((es+et)/2,axis=-1)-np.sqrt(np.longdouble('1e-12')+((xj[...,2]-xj[...,0])**2+(xj[...,1]-xj[...,0])**2+(xj[...,2]-xj[...,1])**2)/2)
    good=np.all(r.real>np.longdouble('.72'),axis=-1)
    damp=np.where(good,np.exp(np.sum(np.longdouble('.02')/(np.longdouble('.72')-r),axis=-1)),0)
    bb=np.sqrt(np.longdouble('1e-12')+a*a+b*b+(a-b)**2)
    warp=1/np.sum(1/r,axis=-1)
    rhoa=np.exp(-beta*(a-2));rhob=np.exp(-beta*(b-2))
    sums=np.polynomial.polynomial.polyval2d(rhoa,rhob,np.moveaxis(co,0,-1))
    return base+damp*(sums[0]+bb*sums[1]+warp*sums[2]+bb*warp*sums[3])
sqrt2=np.sqrt(np.longdouble(2));sqrt6=np.sqrt(np.longdouble(6))
def pes(q):
    x,y=np.moveaxis(np.asarray(q),-1,0)
    return pes_bond((sqrt2*y+sqrt6*x)/2,(sqrt2*y-sqrt6*x)/2)
lib=ct.CDLL(str(Path(__file__).with_name('libcci.so')))
lib.prepot_()
def fortran(q):
    x,y=np.moveaxis(np.asarray(q),-1,0)
    a=(sqrt2*y+sqrt6*x)/2;b=(sqrt2*y-sqrt6*x)/2
    r=np.asfortranarray(np.stack([a,b,a+b],axis=-1).reshape(-1,3),dtype=np.float64)
    out=np.empty(len(r))
    lib.pot_(r.ctypes.data_as(ct.c_void_p),out.ctypes.data_as(ct.c_void_p),ct.byref(ct.c_int(len(r))))
    return out.reshape(x.shape)
def jet(q,order=2,n=8,radius=.08):
    # Multivariate Cauchy integral, tensor product trapezoidal rule.
    q=np.asarray(q); rr=np.longdouble(radius)
    theta=2*np.arccos(np.longdouble(-1))*np.arange(n,dtype=np.longdouble)/n
    z=rr*np.exp(1j*theta)
    x=q[...,0,None,None]+z[None,:,None];y=q[...,1,None,None]+z[None,None,:]
    x,y=np.broadcast_arrays(x,y)
    v=pes(np.stack([x,y],axis=-1))
    cf=np.fft.fft2(v,axes=(-2,-1))/n**2
    out={}
    for i in range(order+1):
        for j in range(order+1-i):
            out[i,j]=np.asarray(cf[...,i,j].real*factorial(i)*factorial(j)/rr**(i+j),float)
    return out
def valgh(q,n=8,r=.08):
    z=jet(q,2,n,r)
    return z[0,0],np.stack([z[1,0],z[0,1]],axis=-1),np.stack([z[2,0],z[1,1],z[1,1],z[0,2]],axis=-1).reshape(-1,2,2)
if __name__=='__main__':
    from scipy.optimize import root
    q=np.array([[0,2.5],[.3,2.6],[1,3],[2,4],[4,6.5]]) 
    print(pes(q));print(fortran(q));print(np.max(np.abs(pes(q)-fortran(q))))
    res=root(lambda a:valgh(a[None,:])[1][0],[0,2.5],jac=lambda a:valgh(a[None,:])[2][0])
    q=res.x[None,:];v,g,H=valgh(q,n=16,r=.08);print(res.success,q,v,g,H)
    mass=1836.15267343;kb=3.166811563e-6
    print('Tc',np.sqrt(-np.linalg.eigvalsh(H[0])[0]/mass)/(2*np.pi*kb))
