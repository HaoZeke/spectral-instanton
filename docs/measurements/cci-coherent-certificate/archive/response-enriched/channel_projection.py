"""Passive energy-independent local channel Galerkin reduction on original CCI FD4 domain."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,time,json
from scipy.linalg import eigh,block_diag,solve
from scipy.integrate import simpson
from cap4 import Domain4
from cap_scattering import diatom,mass,kb
class Reduced:
 def __init__(self,d,k):
  self.k=k
  nx=max(d.slices);groups=[list(range(i,min(i+2,nx+1))) for i in range(2,nx+1,2)][::-1];center=[-1,0,1]
  # eigenbasis local transverse Hamiltonian (adding longitudinal diag leaves eigenvectors unchanged)
  bases={}
  for i in range(nx+1):
   ix,V=d.slices[i];a=np.diag(V.real+2.5*d.t)
   for gap,val in [(1,-4*d.t/3),(2,d.t/12)]:
    _,u,v=np.intersect1d(ix+gap,ix,return_indices=True);a[u,v]=a[v,u]=val
   w,U=eigh(a,check_finite=False);bases[i]=(w,U[:,:min(k,len(w))]);bases[-i]=bases[i]
  ps=[block_diag(*(bases[i][1] for i in g)) for g in groups];p=block_diag(*(bases[i][1] for i in center))
  self.rows=[u.T@a@u for u,a in zip(ps,d.rows)];self.couplings=[u.T@c@v for u,c,v in zip(ps,d.couplings,ps[1:])]
  self.H=p.T@d.H@p;self.C=ps[-1].T@d.C@p
  n=bases[1][1].shape[1];m=bases[0][1].shape[1];self.perm=np.r_[np.arange(n+m,2*n+m),np.arange(n,n+m),np.arange(n)]
  # exact spectral lower bound on omitted transverse kinetic+potential, independent of x kinetic
  self.gap_floor=min((w[k] for w,_ in bases.values() if len(w)>k),default=float('inf'))
  self.n=sum(len(x) for x in self.rows);self.nc=len(self.H);self.full=sum(len(x) for x in d.rows)
 eval=Domain4.eval
if __name__=='__main__':
 d=Domain4(.08,8,4.5,.16,.03); ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));e=np.array(ref['energies']);p0=np.array(ref['p']);en=np.array(ref['levels']);T=np.array([172,180,200,250,300,340.]);b=1/(kb*T);wt=np.exp(-b[:,None]*(e-e[0]));z=np.sqrt((2*mass/3)/(2*np.pi*b))*np.exp(-b[:,None]*en).sum(1);fac=np.exp(-b*e[0])/(2*np.pi*z)*5.29177210903e-9/2.4188843265864e-17
 def rate(p):return simpson(p[None,:]*wt,x=e,axis=1)*fac
 r0=rate(p0);out=[]
 # control full timing on same process & hardware, compare archive for repeatability
 start=time.perf_counter();p=np.array([d.eval(x) for x in e]);dt=time.perf_counter()-start;print('full repeat',dt,np.max(abs(rate(p)/r0-1)),flush=True)
 for k in (1,2,3,4,6,8,12,16,24):
  s=time.perf_counter();rd=Reduced(d,k);setup=time.perf_counter()-s;s=time.perf_counter();p=np.array([rd.eval(x) for x in e]);sec=time.perf_counter()-s;r=rate(p);err=max(abs(r/r0-1));werr=np.sum(abs(p-p0)*wt,axis=1)/np.sum(p0*wt,axis=1)
  row=dict(k=k,dim=rd.n,center=rd.nc,transverse_floor=rd.gap_floor,setup=setup,seconds=sec,total=setup+sec,speedup=dt/(setup+sec),rate=r.tolist(),max_relative=float(err),max_weighted_spectrum_error=float(max(werr)),minP=float(min(p)),maxP=float(max(p)));out.append(row);print(row,flush=True)
  json.dump(dict(full_seconds=dt,full_rates=r0.tolist(),rows=out),open('channel_projection.json','w'),indent=2)
