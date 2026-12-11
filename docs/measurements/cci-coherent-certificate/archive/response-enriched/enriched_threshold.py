"""Physics-preconditioned response enrichment of local transverse basis.
All final operators are Galerkin projections of original passive Hamiltonian."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,time,json
from scipy.linalg import eigh,block_diag,svd
from scipy.integrate import simpson
from cap4 import Domain4
from cap_scattering import mass,kb
class Enriched:
 def __init__(self,d,m,k,Eref):
  nx=max(d.slices);groups=[list(range(i,min(i+2,nx+1))) for i in range(2,nx+1,2)][::-1];center=[-1,0,1];base={}
  for i in range(nx+1):
   ix,V=d.slices[i];a=np.diag(V.real+5*d.t)
   for gap,val in [(1,-4*d.t/3),(2,d.t/12)]:
    _,u,v=np.intersect1d(ix+gap,ix,return_indices=True);a[u,v]=a[v,u]=val
   w,U=eigh(a,check_finite=False);base[i]=(ix,w,U);base[-i]=base[i]
  # For each x, use high local inverse response to low neighboring modes.
  # Individual neighbor probe blocks are kept together; no fitted weights.
  P={};S={}
  for i in range(nx+1):
   ix,w,U=base[i];n=len(w);m0=min(m,n);k0=min(k,n);low=U[:,:m0];high=U[:,m0:];cols=[]
   for di in (-2,-1,1,2):
    j=i+di
    if j not in base:continue
    jx,_,V=base[j];_,a,b=np.intersect1d(ix,jx,return_indices=True);C=(-4*d.t/3 if abs(di)==1 else d.t/12)*(high[a].T@V[b,:min(m,len(V))]);cols.append(C/(w[m0:]-Eref)[:,None])
   R=np.concatenate(cols,axis=1) if cols else np.zeros((n-m0,0));
   W,s,_=svd(R,full_matrices=True,check_finite=False);Q=high@W[:,:k0-m0];P[i]=np.column_stack([low,Q]);P[-i]=P[i];S[i]=s
  ps=[block_diag(*(P[i] for i in g)) for g in groups];p=block_diag(*(P[i] for i in center));self.rows=[u.T@a@u for u,a in zip(ps,d.rows)];self.couplings=[u.T@c@v for u,c,v in zip(ps,d.couplings,ps[1:])];self.H=p.T@d.H@p;self.C=ps[-1].T@d.C@p
  n=P[1].shape[1];l=P[0].shape[1];self.perm=np.r_[np.arange(n+l,2*n+l),np.arange(n,n+l),np.arange(n)];self.n=sum(len(x) for x in self.rows);self.nc=len(self.H)
 eval=Domain4.eval
if __name__=='__main__':
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));e=np.array(ref['energies']);p0=np.array(ref['p']);en=np.array(ref['levels']);T=np.array([172,180,200,250,300,340.]);b=1/(kb*T);wt=np.exp(-b[:,None]*(e-e[0]));z=np.sqrt((2*mass/3)/(2*np.pi*b))*np.exp(-b[:,None]*en).sum(1);fac=np.exp(-b*e[0])/(2*np.pi*z)*5.29177210903e-9/2.4188843265864e-17
 def rate(p):return simpson(p[None,:]*wt,x=e,axis=1)*fac
 r0=rate(p0);out=[];dt=json.load(open('channel_projection.json'))['full_seconds']
 # Select the seed rank from the highest energy considered, accounting for
 # longitudinal diagonal shift 2.5t (the full x kinetic is PSD, not diag).
 m=1
 for i in range(max(d.slices)+1):
  ix,V=d.slices[i];a=np.diag(V.real+2.5*d.t)
  for gap,val in [(1,-4*d.t/3),(2,d.t/12)]:
   _,u,v=np.intersect1d(ix+gap,ix,return_indices=True);a[u,v]=a[v,u]=val
  m=max(m,int(np.count_nonzero(eigh(a,eigvals_only=True)<e[-1])))
 print('threshold base',m,'Emax',e[-1],flush=True)
 for m,k in ((m,m+2),(m,m+4),(m,m+6),(m,m+8)):
  s=time.perf_counter();rd=Enriched(d,m,k,e[0]);setup=time.perf_counter()-s;s=time.perf_counter();p=np.array([rd.eval(x) for x in e]);sec=time.perf_counter()-s;r=rate(p);err=max(abs(r/r0-1));werr=np.sum(abs(p-p0)*wt,axis=1)/np.sum(p0*wt,axis=1)
  row=dict(m=m,k=k,dim=rd.n,center=rd.nc,setup=setup,seconds=sec,total=setup+sec,speedup=dt/(setup+sec),rate=r.tolist(),max_relative=float(err),max_weighted_spectrum_error=float(max(werr)),minP=float(min(p)),maxP=float(max(p)));out.append(row);print(row,flush=True);json.dump(out,open('enriched_threshold.json','w'),indent=2)
