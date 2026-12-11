import numpy as np,time
from scipy.optimize import root
from potential import valgh,jet,fortran,pes
from scipy.linalg import eigvalsh
from analytic_jet import jets
def valgh(q,n=8,r=.08):
    v=jets(q,2);return v[0,0],np.stack([v[1,0],v[0,1]],axis=-1),np.stack([v[2,0],v[1,1],v[1,1],v[0,2]],axis=-1).reshape(-1,2,2)
mass=1.00782503223*1822.888486209
kb=3.166811563e-6
ts=root(lambda q:valgh(q[None,:],n=16,r=.08)[1][0],[0,2.485],jac=lambda q:valgh(q[None,:],n=16,r=.08)[2][0]).x
_,_,h=valgh(ts[None,:],16,.08)
tc=2*np.pi/np.sqrt(-eigvalsh(h[0])[0])
print('mass,Tc,saddle',mass,1/(tc*np.sqrt(mass)*kb),ts,flush=True)
def model(K,N=None):
    if N is None:N=4*K+1
    t=np.arange(N)/N; kx=np.arange(1,K+1,2);ky=np.arange(0,K+1,2)
    bx=np.cos(2*np.pi*t[:,None]*kx);by=np.cos(2*np.pi*t[:,None]*ky)
    nx=len(kx);ny=len(ky)
    B=np.zeros((N,2,nx+ny));B[:,0,:nx]=bx;B[:,1,nx:]=by
    w=(2*np.pi*np.r_[kx,ky])**2
    norm=np.mean(B*B,axis=(0,1))*2
    k=w*norm
    def run(c,v,n=8):
        q=B@c
        e,g,H=valgh(q,n,.065)
        f=v*k*c+np.einsum('kia,ki->a',B,g)/N
        J=np.diag(v*k)+np.einsum('kia,kij,kjb->ab',B,H,B)/N
        return f,J,q,e
    return B,k,run
def solve_fixed_amplitude(K,amplitude,guess=None):
    B,k,run=model(K);n=B.shape[-1]
    if guess is None:
        c=np.zeros(n);c[0]=amplitude;c[(K+1)//2]=ts[1]
        guess=np.r_[c[1:],tc**-2]
    def fun(z):
        c=np.r_[amplitude,z[:-1]];f,J,q,e=run(c,z[-1],12)
        return f,np.column_stack((J[:,1:],k*c))
    z=root(fun,guess,jac=True,tol=2e-10)
    f,J,q,e=run(np.r_[amplitude,z.x[:-1]],z.x[-1],16)
    return z.x,1/np.sqrt(z.x[-1])/tc,np.max(abs(f)),min((q[:,1]*np.sqrt(2)-abs(q[:,0])*np.sqrt(6))/2)
def solve_ratio(K,ratio,c):
    B,k,run=model(K)
    tau=tc*ratio;v=tau**-2
    def fun(z):
        f,J,*_=run(z,v,12)
        return f,J
    z=root(fun,c,jac=True,tol=1e-10)
    f,J,q,e=run(z.x,v,16)
    act=np.sqrt(mass)*tau*(np.mean(e)+v*np.sum(k*z.x**2)/2)
    print('orbit',K,ratio,amplitude if False else z.x[0],act,np.max(abs(f)),flush=True)
    return z.x,act,np.max(abs(f))
if __name__=='__main__':
    K=15;g=None
    for amplitude in np.linspace(.05,1.8,18):
        g,R,err,mr=solve_fixed_amplitude(K,amplitude,g)
        print('continuation',amplitude,R,err,mr,flush=True)
        if R>2:break
    c,A,err=solve_ratio(K,2,np.r_[amplitude,g[:-1]])
    np.savez('orbit15.npz',c=c,A=A,ratio=2,K=K,tc=tc)
    for K2 in (31,63):
        c2=np.zeros(K2+1);n1=(K+1)//2;n2=(K2+1)//2
        c2[:n1]=c[:n1];c2[n2:n2+len(c)-n1]=c[n1:]
        K=K2;c,A,err=solve_ratio(K,2,c2)
        np.savez(f'orbit{K}.npz',c=c,A=A,ratio=2,K=K,tc=tc)
