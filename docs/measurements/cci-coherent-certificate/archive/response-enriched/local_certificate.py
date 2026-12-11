"""Deterministic local high-channel Schur certificate, real gapped case.
The local block omits high-high interslice couplings; not a full thermal certificate."""
from enriched_channels import *
import sys
D=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.array(ref['energies']);m=5;E0=es[0];Emax=es[-1];base={}
for i in range(max(D.slices)+1):
 ix,V=D.slices[i];a=np.diag(V.real+2.5*D.t)
 for gap,val in [(1,-4*D.t/3),(2,D.t/12)]:
  _,u,v=np.intersect1d(ix+gap,ix,return_indices=True);a[u,v]=a[v,u]=val
 w,U=eigh(a,check_finite=False);base[i]=(ix,w,U);base[-i]=base[i]
# Omitted global real-part gap follows since x fourth-order Dirichlet stencil is PSD.
gap=min(w[m]-Emax for _,w,_ in base.values() if len(w)>m);print('global omitted gap',gap,flush=True)
results=[]
for k in (7,9,11,13,16):
 maxrel=0.;maxbound=0.;maxviolation=0.;maxnorm=0.;maxres=0.;maxratio=0.
 for i in range(max(D.slices)+1):
  ix,w,U=base[i];n=len(w);lo=min(m,n);hi=U[:,lo:];eig=w[lo:]+2.5*D.t
  if not len(eig):continue
  C=[]
  for di in (-2,-1,1,2):
   j=i+di
   if j not in base:continue
   jx,_,V=base[j];_,a,b=np.intersect1d(ix,jx,return_indices=True);C.append((-4*D.t/3 if abs(di)==1 else D.t/12)*(hi[a].T@V[b,:min(m,len(V))]))
  C=np.concatenate(C,axis=1);Q,s,_=svd(C/(eig-E0)[:,None],full_matrices=True,check_finite=False);Q=Q[:,:min(k-m,len(eig))]
  for E in np.linspace(E0,Emax,9):
   d=eig-E;X=C/d[:,None];Z=Q@np.linalg.solve(Q.T@(d[:,None]*Q),Q.T@C);R=C-d[:,None]*Z
   # Bilinear identity exact (compute independent direct difference and residual form).
   S=C.T@X;S1=C.T@Z;error=(S-S1+S.T-S1.T)/2;residual=R.T@(R/d[:,None]);bound=R.T@R/d.min();scale=max(np.linalg.norm(S,2),1e-300)
   observed=np.linalg.norm(error,2)/scale;ub=np.linalg.norm(bound,2)/scale;maxrel=max(maxrel,observed);maxbound=max(maxbound,ub);maxviolation=max(maxviolation,np.linalg.eigvalsh(error-bound)[-1]/scale);maxres=max(maxres,np.linalg.norm(error-residual,2)/scale);maxnorm=max(maxnorm,np.linalg.norm(S,2))
   if observed>1e-12:maxratio=max(maxratio,ub/observed)
 row=dict(k=k,global_gap=float(gap),max_local_rel_error=float(maxrel),max_local_rel_bound=float(maxbound),max_signed_bound_violation=float(maxviolation),max_residual_identity_error=float(maxres),max_bound_over_error=float(maxratio),max_S_norm=float(maxnorm));print(row,flush=True);results.append(row)
json.dump(results,open('local_certificate.json','w'),indent=2)
