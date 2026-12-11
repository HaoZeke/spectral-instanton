"""Symmetric split-domain Caroli trace; independent 2D finite-difference reference.
Finite CAP is monitored for discretization/leakage, not asserted to be exact.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,time,json,sys
from scipy.linalg import solve, eigh_tridiagonal, eigvalsh
from scipy.integrate import simpson
from potential import fortran,sing
from orbit import mass,kb
def diatom(mass,dx=.004,rmax=10):
 r=np.arange(dx,rmax,dx)
 z=r-1.401;d=-np.expm1(-.2*r*r)/r
 v=np.asarray(-6.499027*d**6-124.3991*d**8-3285.828*d**10+np.polynomial.polynomial.polyval(z,sing)*np.exp(-3.980917850296971*z)+.1744759989649372,float)
 t=1/(mass*dx*dx)
 return eigh_tridiagonal(2*t+v,np.full(len(r)-1,-t),select='i',select_range=(0,7),eigvals_only=True)
class Domain:
 def __init__(self,dx,L,capstart,Vcut,capstrength):
  self.dx=dx;self.t=1/(2*mass*dx**2);self.rows=[]
  ys=np.arange(dx,(np.sqrt(3)*L+6),dx)
  for x in np.arange(0,L+dx/2,dx):
    good=ys>np.sqrt(3)*x+.3
    yy=ys[good];vv=fortran(np.c_[np.full(len(yy),x),yy]);idx=np.where(good)[0][vv<Vcut]; vv=vv[vv<Vcut];assert len(idx)>0
    mat=np.diag(vv+4*self.t).astype(complex)
    # y finite differences within the selected contiguous low-energy cross section
    ix=np.flatnonzero(np.diff(idx)==1);mat[ix,ix+1]=-self.t;mat[ix+1,ix]=-self.t
    cap=capstrength*max(0,(x-capstart)/(L-capstart))**2
    mat-=1j*cap*np.eye(len(idx))
    self.rows.append((idx,mat))
  self.rows.reverse()
  self.couplings=[]
  for (i,m),(j,n) in zip(self.rows,self.rows[1:]):
    _,u,v=np.intersect1d(i,j,return_indices=True)
    self.couplings.append((u,v))
  print('domain',dx,L,capstart,Vcut,capstrength,len(self.rows),sum(len(i) for i,_ in self.rows),max(len(i) for i,_ in self.rows),flush=True)
 def eval(self,E):
    t=self.t;prev=None
    for k,(_,mat) in enumerate(self.rows[:-1]):
      A=mat.copy();A.flat[::len(A)+1]-=E
      if prev is not None:
        u,v=self.couplings[k-1];A[np.ix_(v,v)]-=t*t*prev[np.ix_(u,u)]
      # complex symmetric solve, explicitly enforce reciprocity to roundoff
      prev=solve(A,np.eye(len(A)),assume_a='sym',check_finite=False)
    mat=self.rows[-1][1];Sig=np.zeros_like(mat);u,v=self.couplings[-1];Sig[np.ix_(v,v)]=t*t*prev[np.ix_(u,u)]
    F=2*Sig.imag
    Z=mat-2*Sig;Z.flat[::len(Z)+1]-=E
    G=solve(Z,F,assume_a='sym',check_finite=False)
    # trace (G*Gamma)^? G above = G^r Gamma. trace G^r Gamma G^a Gamma = trace G @ G.conj()
    p=np.einsum('ij,ji->',G,G.conj()).real
    return p
def run(dx,L,cs,Vcut,w,n):
 d=Domain(dx,L,cs,Vcut,w)
 en=diatom(mass);E0=en[0];e=np.linspace(E0,.045,n)
 start=time.perf_counter()
 p=np.array([d.eval(E) for E in e]);print('points',e[::max(1,n//12)].tolist(),p[::max(1,n//12)].tolist(),'time',time.perf_counter()-start,flush=True)
 out=[]
 for T in (172,180,200,250,300,340):
   beta=1/(kb*T);Z=np.sqrt((2*mass/3)/(2*np.pi*beta))*sum(np.exp(-beta*en))
   k=simpson(p*np.exp(-beta*(e-E0)),x=e)*np.exp(-beta*E0)/(2*np.pi*Z)*5.29177210903e-9/2.4188843265864e-17
   out.append(float(k))
 print('rates',out,flush=True)
 return dict(dx=dx,L=L,cs=cs,Vcut=Vcut,w=w,n=n,levels=en.tolist(),energies=e.tolist(),p=p.tolist(),rates=out)
if __name__=='__main__':
 a=list(map(float,sys.argv[1:]));r=run(*a[:-1],int(a[-1]));json.dump(r,open('cap-'+ '-'.join(sys.argv[1:])+'.json','w'),indent=2)
