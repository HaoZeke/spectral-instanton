"""Weighted inertia panel test over entire fixed-basis CCI energy interval.
Panel width is determined by Weyl and sign counts, not fitted channel thresholds.
"""
from global_cci import *
if __name__=='__main__':
 d=Domain4(.08,8,4.5,.16,.03);ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.asarray(ref['energies']);m=Model(d,6,12,es[0]);m.weighted=True
 gamma=(m.floor-es[-1])/2;rows=[];fails=[];checks=0;start=time.perf_counter()
 # Use recursively doubled panel refinement from entire physical interval.
 # No arbitrary energy spacing; stop if interval cannot be split in binary64.
 stack=[(es[0],es[-1])]
 while stack:
  lo,hi=stack.pop();E=(lo+hi)/2;delta=(hi-lo)/2;J=m.jmatrix(E,gamma+delta);a=inertia(J,-delta);b=inertia(J,delta);checks+=2
  if a[0]==m.p==b[0]:rows.append(dict(lo=float(lo),hi=float(hi),gamma=float(gamma),minpivot=min(a[1],b[1]),growth=max(a[2],b[2])));continue
  if E in (lo,hi) or checks>=40000:fails.append((lo,hi,a[0],b[0]));continue
  stack.append((E,hi));stack.append((lo,E))
  if checks%100==0:print('checks',checks,'accepted',len(rows),'pending',len(stack),'seconds',time.perf_counter()-start,flush=True)
 out=dict(gamma=float(gamma),checks=checks,seconds=time.perf_counter()-start,panels=rows,fails=fails,coverage=sum(r['hi']-r['lo'] for r in rows)/(es[-1]-es[0]),min_panel=min(r['hi']-r['lo'] for r in rows),max_panel=max(r['hi']-r['lo'] for r in rows));json.dump(out,open('energy-panels.json','w'),indent=2);print({k:v for k,v in out.items() if k!='panels'},flush=True)
