"""Sparse molecular coherent Galerkin residual / signed inertia test."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import time,json,numpy as np,ctypes as ct
from scipy.linalg import eigh,svd
from scipy.sparse import coo_matrix,csr_matrix,diags,block_diag,bmat,tril
from scipy.sparse.linalg import splu, LinearOperator, cg, gmres
from cap4 import Domain4
from cap_scattering import mass,kb
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).with_name('inertia.so')));f=lib.inertia;f.argtypes=[ct.c_int,ct.c_int,np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'),ct.POINTER(ct.c_double),ct.POINTER(ct.c_double)];f.restype=ct.c_int

def inertia(A,shift=0):
 a=tril(A).tocoo();n=A.shape[0];w=int(max(a.row-a.col));band=np.zeros((n,w+1));band[a.row,a.row-a.col]=a.data;band[:,0]+=shift;mi=ct.c_double();gr=ct.c_double();s=time.perf_counter();neg=f(n,w,band,ct.byref(mi),ct.byref(gr));return neg,mi.value,gr.value,time.perf_counter()-s,w

class Model:
 def __init__(self,d,m,k,Eref,ends=None):
  nx=max(d.slices);self.nx=nx;self.d=d;base={};P={};O={};gap=[]
  for i in range(nx+1):
   ix,V=d.slices[i];a=np.diag(V.real+5*d.t)
   for q,val in [(1,-4*d.t/3),(2,d.t/12)]:
    _,u,v=np.intersect1d(ix+q,ix,return_indices=True);a[u,v]=a[v,u]=val
   w,U=eigh(a,check_finite=False);base[i]=(ix,w,U,a);base[-i]=base[i]
  for i in range(nx+1):
   ix,w,U,_=base[i];n=len(w);m0=min(m,n);k0=min(k,n);low=U[:,:m0];high=U[:,m0:];cols=[]
   for di in (-2,-1,1,2):
    j=i+di
    if j not in base:continue
    jx,_,V,_=base[j];_,a,b=np.intersect1d(ix,jx,return_indices=True);C=(-4*d.t/3 if abs(di)==1 else d.t/12)*(high[a].T@V[b,:min(m,len(V))]);cols.append(C/(w[m0:]-Eref)[:,None])
   R=np.concatenate(cols,axis=1);W,s,_=svd(R,full_matrices=True,check_finite=False);Q=high@W[:,:k0-m0];P[i]=np.column_stack([low,Q]);P[-i]=P[i];O[i]=high@W[:,k0-m0:];O[-i]=O[i];
   if m0<n:gap.append(w[m0]-2.5*d.t)
  self.floor=min(gap);self.Ps=P;self.base=base;self.O=O
  self.indices=list(range(-nx,nx+1));self.offset={};off=0
  for i in self.indices:self.offset[i]=np.arange(off,off+len(base[i][0]));off+=len(base[i][0])
  self.n=off
  rows=[];cols=[];vals=[];wcap=np.zeros(off)
  def insert(ii,jj,A):
   a,b=np.nonzero(A);rows.extend(ii[a]);cols.extend(jj[b]);vals.extend(A[a,b])
  for i in self.indices:
   ix,w,U,h=base[i];ii=self.offset[i];insert(ii,ii,h);wcap[ii]=-d.slices[i][1].imag
   for q,v in [(1,-4*d.t/3),(2,d.t/12)]:
    j=i+q
    if j not in base:continue
    jx=base[j][0];jj=self.offset[j];_,a,b=np.intersect1d(ix,jx,return_indices=True)
    rows.extend(ii[a]);cols.extend(jj[b]);vals.extend(np.full(len(a),v));rows.extend(jj[b]);cols.extend(ii[a]);vals.extend(np.full(len(a),v))
  self.H=coo_matrix((vals,(rows,cols)),shape=(off,off)).tocsr();self.wcap=wcap
  self.P=block_diag([P[i] for i in self.indices],format='csr');self.p=self.P.shape[1]
  self.Hs=(self.P.T@self.H@self.P).tocsr();self.ws=np.array(self.P.power(2).T@wcap).ravel();self.B=(self.H@self.P-self.P@self.Hs).tocsr();self.G=(self.B.T@self.B).tocsr();self.soff=np.cumsum([0]+[P[i].shape[1] for i in self.indices]);self.perm=np.concatenate([np.r_[np.arange(self.soff[j],self.soff[j+1]),self.p+np.arange(self.soff[j],self.soff[j+1])] for j in range(len(self.indices))]);self.diag=self.H.diagonal()
  # Diagonalize the compressed transverse complement, then store sparse B rows
  # in its spectral coordinates. Longitudinal kinetic omitted in this lower bound.
  Qs=[];ev=[]
  for i in self.indices:
   r=O[i];h=base[i][3]-np.eye(len(r))*2.5*d.t
   v,V=eigh(r.T@h@r,check_finite=False);Qs.append(r@V);ev.extend(v)
  self.Q=block_diag(Qs,format='csr');self.ev=np.array(ev);self.C=(self.Q.T@self.B).tocsr();self.weighted=False
  print('model',self.n,self.p,'high gap at Emax',self.floor-.045,'orth defect',np.linalg.norm((self.P.T@self.P-diags(np.ones(self.p))).data),flush=True)
 def jmatrix(self,E,gamma):
  h=self.floor-E-gamma;A=self.Hs-diags(np.full(self.p,E));W=diags(-self.ws);Gram=(self.C.T@diags(1/(self.ev-E-gamma))@self.C) if self.weighted else self.G/h;J=bmat([[A-Gram,W],[W,-A]],format='csr');J=J[self.perm,:][:,self.perm];return J
 def test(self,E,delta=0):
  g=self.floor-E-delta;j0=self.jmatrix(E,gamma=delta);s=time.perf_counter();a=inertia(j0,-delta);b=inertia(j0,delta) if delta else a
  if a[0]!=self.p or b[0]!=self.p:return dict(E=E,delta=delta,gap=g,passes=False,neg=[a[0],b[0]],min_pivot=min(a[1],b[1]),growth=max(a[2],b[2]),seconds=time.perf_counter()-s)
  low=0;hi=g
  for _ in range(12):
   gamma=(low+hi)/2;J=self.jmatrix(E,gamma+delta);a=inertia(J,-delta);b=inertia(J,delta) if delta else a
   if a[0]==self.p and b[0]==self.p:low=gamma;best=(a,b)
   else:hi=gamma
  gamma=low;return dict(E=E,delta=delta,gap=g,passes=True,gamma=gamma,neg=[a[0],b[0]],min_pivot=min(best[0][1],best[1][1]),growth=max(best[0][2],best[1][2]),seconds=time.perf_counter()-s)

if __name__=='__main__':
 import sys
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.asarray(ref['energies']);m=int(sys.argv[1]);k=int(sys.argv[2]);model=Model(d,m,k,es[0]);model.weighted=len(sys.argv)>3;rows=[]
 for E in np.linspace(es[0],es[-1],17):
  r=model.test(E,0);rows.append(r);print(r,flush=True)
 json.dump(rows,open(f'inertia-{m}-{k}'+('-weighted' if model.weighted else '')+'.json','w'),indent=2)
