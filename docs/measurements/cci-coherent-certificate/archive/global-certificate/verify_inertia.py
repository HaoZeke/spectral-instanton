from global_cci import *
from hybrid_certificate import Hybrid
libv=ct.CDLL(str(Path(__file__).with_name('inertia_verify.so')));vfun=libv.bound_inertia;vfun.argtypes=[ct.c_int,ct.c_int,np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'),ct.c_double,ct.POINTER(ct.c_double),ct.POINTER(ct.c_double),ct.POINTER(ct.c_double)];vfun.restype=ct.c_int

def verify(A,shift):
 a=tril(A).tocoo();n=A.shape[0];w=int(max(a.row-a.col));band=np.zeros((n,w+1));band[a.row,a.row-a.col]=a.data;rr=ct.c_double();p=ct.c_double();g=ct.c_double();timer=time.perf_counter();neg=vfun(n,w,band,shift,ct.byref(rr),ct.byref(p),ct.byref(g));return dict(neg=neg,residual_norm_bound=rr.value,minpivot=p.value,growth=g.value,seconds=time.perf_counter()-timer,shift=shift)
if __name__=='__main__':
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.asarray(ref['energies']);m=Model(d,6,12,es[0]);m.weighted=True;h=Hybrid(m,30);rows=[]
 for j in [0,15,50,100,150,250,350,480]:
  E=es[j];S,fr,s,od,oe=h.matrices(E);gamma,a,i=h.gap(S,E);A=h.jmatrix(S,E,gamma)
  first=verify(A,0);shift=2*first['residual_norm_bound'];a=verify(A,-shift);b=verify(A,shift);passed=a['neg']==h.p==b['neg'] and max(a['residual_norm_bound'],b['residual_norm_bound'])<shift
  row=dict(E=E,gamma=gamma,shift=shift,verified_represented_inertia=bool(passed),minus=a,plus=b);rows.append(row);print(row,flush=True)
 json.dump(rows,open('represented-inertia.json','w'),indent=2)
