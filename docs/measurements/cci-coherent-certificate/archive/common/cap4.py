"""Fourth-order centered kinetic stencil; grouped block Schur, split symmetric leads."""
from cap_scattering import *
class Domain4:
 def __init__(self,dx,L,capstart,Vcut,capstrength):
  self.dx=dx;self.t=1/(2*mass*dx**2);t=self.t
  ys=np.arange(dx,(np.sqrt(3)*L+6),dx);self.slices={}
  nx=round(L/dx)
  for k in range(nx+1):
    x=k*dx;good=ys>np.sqrt(3)*x+.3
    yy=ys[good];vv=fortran(np.c_[np.full(len(yy),x),yy]);idx=np.where(good)[0][vv<Vcut]; vv=vv[vv<Vcut]
    cap=capstrength*max(0,(x-capstart)/(L-capstart))**2
    self.slices[k]=(idx,vv-1j*cap);self.slices[-k]=(idx,vv-1j*cap)
  def calc(group1,group2):
    sz1=[len(self.slices[k][0]) for k in group1];sz2=[len(self.slices[k][0]) for k in group2]
    offsets1=np.r_[0,np.cumsum(sz1)];offsets2=np.r_[0,np.cumsum(sz2)]
    C=np.zeros((offsets1[-1],offsets2[-1]),complex)
    for i,k in enumerate(group1):
      idx,V=self.slices[k];u=offsets1[i]
      for j,l in enumerate(group2):
        idy,_=self.slices[l];v=offsets2[j]
        if k==l:
          H=np.diag(V+5*t).astype(complex)
          for gap,val in [(1,-4*t/3),(2,t/12)]:
            _,a,b=np.intersect1d(idx+gap,idx,return_indices=True)
            H[a,b]=H[b,a]=val
          C[u:u+len(idx),v:v+len(idy)]=H
        elif abs(k-l)<=2:
          _,a,b=np.intersect1d(idx,idy,return_indices=True)
          C[u+a,v+b]=-4*t/3 if abs(k-l)==1 else t/12
    return C
  groups=[list(range(k,min(k+2,nx+1))) for k in range(2,nx+1,2)][::-1]
  self.rows=[calc(g,g) for g in groups]
  self.couplings=[calc(g,h) for g,h in zip(groups,groups[1:])]
  center=[-1,0,1]
  self.H=calc(center,center);self.C=calc(groups[-1],center)
  n=len(self.slices[1][0]);m=len(self.slices[0][0]);self.perm=np.r_[np.arange(n+m,2*n+m),np.arange(n,n+m),np.arange(n)]
  print('domain4',dx,L,capstart,Vcut,capstrength,nx,sum(len(m) for m in self.rows),max(len(m) for m in self.rows),len(self.H),flush=True)
 def eval(self,E):
    prev=None
    for k,mat in enumerate(self.rows):
      A=mat.copy();A.flat[::len(A)+1]-=E
      if prev is not None:
        U=self.couplings[k-1];A-=U.T@prev
      C=self.C if k==len(self.rows)-1 else self.couplings[k]
      prev=solve(A,C,assume_a='sym',check_finite=False)
    R=self.C.T@prev;L=R[np.ix_(self.perm,self.perm)]
    FL=2*L.imag;FR=2*R.imag
    Z=self.H-R-L;Z.flat[::len(Z)+1]-=E
    G=solve(Z,np.concatenate([FL,FR],axis=1),assume_a='sym',check_finite=False)
    gl,gr=np.split(G,2,axis=1)
    return np.einsum('ij,ji->',gl,gr.conj()).real
if __name__=='__main__':
 import cap_scattering as cs
 cs.Domain=Domain4
 a=list(map(float,sys.argv[1:]));r=cs.run(*a[:-1],int(a[-1]));json.dump(r,open('fd4-'+ '-'.join(sys.argv[1:])+'.json','w'),indent=2)
