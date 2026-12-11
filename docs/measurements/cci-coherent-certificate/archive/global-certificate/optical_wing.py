"""Exact positive optical factor propagation in the full wing; no SVD cut."""
from global_cci import *
from hybrid_certificate import Hybrid
from scipy.linalg import solve,qr
class Wing:
 def __init__(self,hy):
  m=hy.mod;cut=hy.cut;groups=[list(range(i,min(i+2,m.nx+1))) for i in range(cut+1,m.nx+1,2)][::-1]
  self.grp=groups;self.H=[];self.C=[];self.w=[]
  for i,g in enumerate(groups):
   ix=np.concatenate([m.offset[j] for j in g]);self.H.append(m.H[ix,:][:,ix].toarray());self.w.append(m.wcap[ix]);jx=np.concatenate([m.offset[j] for j in groups[i+1]]) if i+1<len(groups) else hy.ix[hy.ib];self.C.append(m.H[ix,:][:,jx].toarray())
 def eval(self,E):
  Sig=None;Y=None
  for H,C,w in zip(self.H,self.C,self.w):
   A=H.astype(complex);A.flat[::len(A)+1]-=E+1j*w
   if Sig is not None:A-=Sig
   Z=solve(A,C,assume_a='sym',check_finite=False);Sig=C.T@Z
   X=np.sqrt(2*w)[:,None]*Z
   if Y is not None:X=np.concatenate([X,Y@Z],axis=0)
   # eliminate numerical redundancy by exact QR; no rank truncation.
   Y=qr(X,mode='r',check_finite=False)[0][:min(X.shape)]
  F=Y.conj().T@Y;defect=np.max(abs(F.imag));err=np.linalg.norm(F.real-2*Sig.imag)/np.linalg.norm(F.real)
  U,s,_=svd(np.concatenate([Y.real,Y.imag],axis=0).T,full_matrices=False,check_finite=False);return Sig,U*s,s,defect,float(err)
if __name__=='__main__':
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.asarray(ref['energies']);m=Model(d,6,12,es[0]);hy=Hybrid(m,30);w=Wing(hy);out=[]
 for j in [0,15,50,100,150,250,350,480]:
  E=es[j];t=time.perf_counter();a=hy.lead(E);dt1=time.perf_counter()-t;t=time.perf_counter();b=w.eval(E);dt2=time.perf_counter()-t
  row=dict(E=E,sparse_seconds=dt1,qr_seconds=dt2,selfenergy_rel=np.linalg.norm(a[0]-b[0])/np.linalg.norm(a[0]),flux_rel=np.linalg.norm(a[1]@a[1].T-b[1]@b[1].T)/np.linalg.norm(a[1]@a[1].T),optical_defect=b[3],optical_identity=b[4]);print(row,flush=True);out.append(row)
 json.dump(out,open('optical-wing.json','w'),indent=2)
