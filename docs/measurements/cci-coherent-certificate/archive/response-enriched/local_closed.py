"""Local exact high-channel elimination after dropping high-high interslice links.
Passive approximate Hamiltonian, no fitted coefficients. This is a controlled
comparison, not a certificate for the dropped links."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,time,json
from scipy.linalg import eigh,solve
from scipy.integrate import simpson
from cap4 import Domain4
from cap_scattering import mass,kb
class LocalClosed:
 def __init__(self,d,k):
  nx=max(d.slices);self.k=k
  groups=[list(range(i,min(i+4,nx+1))) for i in range(3,nx+1,4)][::-1]+[list(range(-2,3))];self.groups=groups
  data={}
  for i in range(nx+1):
   ix,V=d.slices[i];a=np.diag(V.real+5*d.t)
   for gap,val in [(1,-4*d.t/3),(2,d.t/12)]:
    _,u,v=np.intersect1d(ix+gap,ix,return_indices=True);a[u,v]=a[v,u]=val
   w,U=eigh(a,check_finite=False);data[i]=(ix,w+1j*V.imag[0],U);data[-i]=data[i]
  cuts={};sizes=[]
  for gid,g in enumerate(groups):
   off=0
   for i in g:
    n=min(k,len(data[i][1]));cuts[i]=(gid,slice(off,off+n));off+=n
   sizes.append(off)
  self.base=[np.zeros((n,n),complex) for n in sizes];self.off=[np.zeros((a,b),complex) for a,b in zip(sizes,sizes[1:])]
  def coupling(i,j):
   ix,_,U=data[i];jx,_,V=data[j];_,a,b=np.intersect1d(ix,jx,return_indices=True)
   return (-4*d.t/3 if abs(i-j)==1 else d.t/12)*(U[a].T@V[b])
  for i,(gi,si) in cuts.items():
   n=si.stop-si.start;self.base[gi][si,si]=np.diag(data[i][1][:n])
   for j in (i+1,i+2):
    if j not in cuts:continue
    gj,sj=cuts[j];C=coupling(i,j)[:n,:sj.stop-sj.start]
    if gi==gj:self.base[gi][si,sj]=C;self.base[gi][sj,si]=C.T
    elif gj==gi-1:self.off[gj][sj,si]=C.T
    else:raise Exception((i,j,gi,gj))
  # All high local modes at x, coupled to retained neighbors. Group by low blocks.
  self.closures=[]
  for i in range(-min(nx,4),nx+1):
   w=data[i][1][k:];
   if len(w)==0:continue
   blocks={}
   for j in (i-2,i-1,i+1,i+2):
    if j not in cuts:continue
    gj,sj=cuts[j];C=coupling(i,j)[k:,:sj.stop-sj.start]
    if gj not in blocks:blocks[gj]=np.zeros((len(w),sizes[gj]))
    blocks[gj][:,sj]=C
   if blocks:self.closures.append((w,blocks))
  self.perm=np.concatenate([np.arange(cuts[-i][1].start,cuts[-i][1].stop) for i in groups[-1]])
  self.n=sum(sizes[:-1]);self.nc=sizes[-1]
 def eval(self,E):
  b=[a.copy() for a in self.base];off=[c.copy() for c in self.off]
  for a in b:a.flat[::len(a)+1]-=E
  for w,blocks in self.closures:
   inv=1/(w-E);keys=sorted(blocks)
   for j in keys:
    C=blocks[j];b[j]-=C.T@(inv[:,None]*C)
   if len(keys)==2:
    j,l=keys;assert l==j+1;off[j]-=blocks[j].T@(inv[:,None]*blocks[l])
   else:assert len(keys)==1
  prev=None
  for i,mat in enumerate(b[:-1]):
   if prev is not None:mat-=off[i-1].T@prev
   prev=solve(mat,off[i],assume_a='sym',check_finite=False)
  R=off[-1].T@prev;L=R[np.ix_(self.perm,self.perm)];FL=2*L.imag;FR=2*R.imag;Z=b[-1]-R-L
  G=solve(Z,np.concatenate([FL,FR],axis=1),assume_a='sym',check_finite=False);gl,gr=np.split(G,2,axis=1)
  return np.einsum('ij,ji->',gl,gr.conj()).real
if __name__=='__main__':
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));e=np.array(ref['energies']);p0=np.array(ref['p']);en=np.array(ref['levels']);T=np.array([172,180,200,250,300,340.]);b=1/(kb*T);wt=np.exp(-b[:,None]*(e-e[0]));z=np.sqrt((2*mass/3)/(2*np.pi*b))*np.exp(-b[:,None]*en).sum(1);fac=np.exp(-b*e[0])/(2*np.pi*z)*5.29177210903e-9/2.4188843265864e-17
 def rate(p):return simpson(p[None,:]*wt,x=e,axis=1)*fac
 r0=rate(p0);out=[];dt=json.load(open('channel_projection.json'))['full_seconds']
 for k in (2,4,6,8,12,16):
  s=time.perf_counter();rd=LocalClosed(d,k);setup=time.perf_counter()-s;s=time.perf_counter();p=np.array([rd.eval(x) for x in e]);sec=time.perf_counter()-s;r=rate(p);err=max(abs(r/r0-1));werr=np.sum(abs(p-p0)*wt,axis=1)/np.sum(p0*wt,axis=1)
  row=dict(k=k,dim=rd.n,center=rd.nc,setup=setup,seconds=sec,total=setup+sec,speedup=dt/(setup+sec),rate=r.tolist(),max_relative=float(err),max_weighted_spectrum_error=float(max(werr)),minP=float(min(p)),maxP=float(max(p)));out.append(row);print(row,flush=True);json.dump(out,open('local_closed.json','w'),indent=2)
