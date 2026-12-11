"""Full discrete coherent certificate using exact upstream lead elimination and dual residuals.
The full and hybrid share exact optical wing sources; original globally reduced
output is compared against the enclosing interval (not merely a triangle bound)."""
from global_cci import *
from scipy.sparse.linalg import norm as spnorm
from scipy.linalg import norm
class Hybrid:
 def __init__(self,mod,cut):
  self.cut=cut;self.mod=mod;self.phys={};self.xs=list(range(-cut,cut+1));m=mod
  ix=np.concatenate([m.offset[i] for i in self.xs]);self.ix=ix;H=m.H[ix,:][:,ix];self.H=H
  ext=np.concatenate([m.offset[i] for i in range(cut+1,m.nx+1)]);self.He=m.H[ext,:][:,ext];self.we=m.wcap[ext];C=m.H[ext,:][:,ix];self.ib=np.unique(C.nonzero()[1]);self.C=C[:,self.ib].tocsc();self.n=len(ix);self.flip=np.concatenate([np.arange(sum(len(m.offset[j]) for j in self.xs[:self.xs.index(-i)]),sum(len(m.offset[j]) for j in self.xs[:self.xs.index(-i)+1])) for i in self.xs]);
  P=[];Q=[];ev=[];self.poff=[0];self.qoff=[0]
  for i in self.xs:
   n=len(m.offset[i]);p=m.Ps[i];q=m.O[i];h=m.base[i][3]-2.5*m.d.t*np.eye(n)
   if abs(i)>=cut-1:p=np.eye(n);q=np.zeros((n,0))
   v,V=eigh(q.T@h@q,check_finite=False);q=q@V;ev.extend(v);P.append(p);Q.append(q);self.poff.append(self.poff[-1]+p.shape[1]);self.qoff.append(self.qoff[-1]+q.shape[1])
  self.P=block_diag(P,format='csr');self.Q=block_diag(Q,format='csr');self.ev=np.array(ev);self.p=self.P.shape[1];self.q=self.Q.shape[1]
  self.Hs=(self.P.T@H@self.P).tocsr();self.D=(self.Q.T@H@self.Q).tocsc();self.B=(self.Q.T@H@self.P).tocsr();self.Ip=diags(np.ones(self.p));self.Iq=diags(np.ones(self.q));self.Ie=diags(np.ones(len(ext)));self.perm=np.concatenate([np.r_[np.arange(self.poff[j],self.poff[j+1]),self.p+np.arange(self.poff[j],self.poff[j+1])] for j in range(len(self.xs))]);self.rflip=np.concatenate([np.arange(self.poff[len(self.xs)-1-j],self.poff[len(self.xs)-j]) for j in range(len(self.xs))]);self.qflip=np.concatenate([np.arange(self.qoff[len(self.xs)-1-j],self.qoff[len(self.xs)-j]) for j in range(len(self.xs))]);self.bp=np.unique((self.P.T[:,self.ib]).nonzero()[0]);assert len(self.bp)==len(self.ib)
  print('hybrid',self.n,self.p,self.q,'portdim',len(self.ib),'gap',min(self.ev)-.045,'B norm bound',np.sqrt(max(np.array(abs(self.B).sum(0)).ravel())*max(np.array(abs(self.B).sum(1)).ravel())),flush=True)
 def lead(self,E):
  lu=splu((self.He-diags(E+1j*self.we)).tocsc());Z=lu.solve(self.C.toarray().astype(complex));sig=self.C.T@Z
  # Gram from actual optical source, no subtraction/clamping
  X=np.sqrt(2*self.we)[:,None]*Z;F=X.conj().T@X;fdef=np.max(abs(F.imag));F=F.real;U,s,_=svd(np.concatenate([X.real,X.imag],axis=0).T,full_matrices=False,check_finite=False)
  # F=U diag(s²) U.T; choose F^1/2 from real optical factors.
  fr=U*s;return sig,fr,s,fdef,float(np.linalg.norm(F-2*sig.imag)/np.linalg.norm(F))
 def matrices(self,E):
  sig,fr,s,defect,err=self.lead(E);ip=self.bp;il=self.rflip[ip];rr,cc=np.meshgrid(ip,ip,indexing='ij');ll,lc=np.meshgrid(il,il,indexing='ij');R=coo_matrix((np.r_[sig.ravel(),sig.ravel()],(np.r_[rr.ravel(),ll.ravel()],np.r_[cc.ravel(),lc.ravel()])),shape=(self.p,self.p)).tocsc();S=self.Hs-E*self.Ip-R
  return S.tocsc(),fr,s,defect,err
 def jmatrix(self,S,E,gamma):
  G=self.B.T@diags(1/(self.ev-E-gamma))@self.B;A=S.real;W=S.imag;J=bmat([[A-G,W],[W,-A]],format='csr');return J[self.perm,:][:,self.perm]
 def gap(self,S,E):
  # Start from the physical lower bound, halving until inertia certifies it.
  gamma=self.mod.floor-E
  for it in range(50):
   # weighted floor > the global seed floor in all examples; reduce if not
   if gamma>=min(self.ev)-E:gamma/=2;continue
   a=inertia(self.jmatrix(S,E,gamma));
   if a[0]==self.p:return gamma,a,it
   gamma/=2
  return None,a,it
 def solve(self,E,ref,target=1e-7):
  st=time.perf_counter();S,fr,s,optdef,opterr=self.matrices(E);tlead=time.perf_counter()-st;g,stat,gh=self.gap(S,E);print('gap',E,g,stat,flush=True)
  if g is None:return dict(E=E,ref=ref,gap_failed=True)
  tcert=time.perf_counter()-st-tlead
  # All port directions are retained, including tiny singular values. No optical truncation.
  FL=np.zeros((self.p,len(s)));FL[self.bp]=fr;FR=FL[self.rflip];lu=splu(S);xL=lu.solve(FL.astype(complex));xR=xL[self.rflip];T0=FR.T@xL # F factor already sqrt(2 W), no factor 2
  # Full omitted source zero since full port rows retained, r=-B x.
  rfull=-self.B@xL;nr=norm(T0);goal=target*nr/(np.sqrt(1+target)+1)
  # Keep every terminal optical channel in T0. Compress only the residual
  # correction, with an explicit two-sided omitted Frobenius bound.
  u,sv,vh=svd(rfull,full_matrices=False,check_finite=False);tail=np.sqrt(np.r_[np.cumsum(sv[::-1]**2)[::-1],0]);rank=next(j for j in range(1,len(sv)+1) if 2*sv[0]*tail[j]/g<=goal/2);trunc=2*sv[0]*tail[rank]/g
  r=u[:,:rank]*sv[:rank];vh=vh[:rank];rR=r[self.qflip];D=self.D-E*self.Iq;dlu=splu(D.astype(complex).tocsc());
  def K(u):return D@u-self.B@lu.solve(self.B.T@u)
  U=np.zeros_like(r);res=r.copy();refn=max(np.sum(abs(T0)**2),np.finfo(float).tiny);hist=[]
  # Right preconditioned global GMRES in Frobenius metric; retain complete block.
  rhsnorm=norm(r);V=[r/rhsnorm];Z=[];H=np.zeros((25,24),complex);tmp=np.zeros((25,),complex);tmp[0]=rhsnorm
  for j in range(24):
   z=dlu.solve(V[j]);Z.append(z);w=K(z)
   for _ in range(2):
    for i,v in enumerate(V):
     h=np.vdot(v,w);H[i,j]+=h;w-=h*v
   H[j+1,j]=norm(w);V.append(w/H[j+1,j] if H[j+1,j]>0 else w)
   y=np.linalg.lstsq(H[:j+2,:j+1],tmp[:j+2],rcond=None)[0];U=sum(a*z for a,z in zip(y,Z));KU=K(U);res=r-KU
   UR=U[self.qflip];corr=rR.T@U+UR.T@r-UR.T@KU;tc=T0+vh.T@corr@vh;rho=trunc+norm(res)**2/g # factor already sqrt(2W)
   p=float(norm(tc)**2);rad=2*norm(tc)*rho+rho*rho;hist.append(dict(it=j+1,res=norm(res),amplitude_radius=rho,center=p,relative_radius=rad/refn));
   if rad<=target*refn:break
  p0=float(norm(T0)**2);p=float(norm(tc)**2);rad=float(rad);out=dict(E=E,ref=ref,hybrid=p0,corrected=p,trace_radius=rad,relative_radius=rad/max(ref,1e-300),corrected_error=abs(p-ref)/max(ref,1e-300),original_hybrid_error=abs(p0-ref)/max(ref,1e-300),bound_original=(abs(p-p0)+rad)/max(ref,1e-300),gap=g,inertia_negative=stat[0],inertia_min_pivot=stat[1],inertia_growth=stat[2],port_rank=len(s),residual_rank=rank,residual_tail_radius=trunc,port_spectrum=s.tolist(),optical_defect=optdef,optical_identity_error=opterr,lead_seconds=tlead,cert_seconds=tcert,total_seconds=time.perf_counter()-st,hist=hist)
  print({k:v for k,v in out.items() if k not in ('hist','port_spectrum')},flush=True);return out
if __name__=='__main__':
 import sys
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.asarray(ref['energies']);k=int(sys.argv[1]);cut=int(sys.argv[2]);model=Model(d,6,k,es[0]);hy=Hybrid(model,cut);idx=list(range(481)) if sys.argv[3:]==['all'] else (list(map(int,sys.argv[3:])) or [0,15,50,100,150,250,350,480]);out=[]
 for j in idx:
  E=es[j];r=hy.solve(E,ref['p'][j]);out.append(r);json.dump(out,open(f'hybrid-compressed-{k}-{cut}.json','w'),indent=2)
