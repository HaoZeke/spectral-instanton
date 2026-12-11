"""Propagate positive Simpson weights through molecular discrete trace enclosures.
No continuum, energy-quadrature or IEEE-roundoff certificate claimed."""
from enriched_channels import *
if __name__=='__main__':
 import sys
 r=json.load(open('hybrid-compressed-12-30.json'));ref=json.load(open('fd4-.08-8-4.5-.16-.03-481.json'));es=np.asarray(ref['energies']);assert len(r)==len(es)==481 and all(not x.get('gap_failed',False) for x in r)
 assert np.array_equal(np.array([x['E'] for x in r]),es)
 d=Domain4(.08,8,4.5,.16,.03);rd=Enriched(d,6,12,es[0]);ts=time.perf_counter();p0=np.array([rd.eval(E) for E in es]);t0=time.perf_counter()-ts
 p=np.array([x['corrected'] for x in r]);rad=np.array([x['trace_radius'] for x in r]);truth=np.array(ref['p']);
 T=np.array([172,180,200,250,300,340.]);en=np.array(ref['levels']);b=1/(kb*T);weight=np.exp(-b[:,None]*(es-es[0]));z=np.sqrt((2*mass/3)/(2*np.pi*b))*np.exp(-b[:,None]*en).sum(1);fac=np.exp(-b*es[0])/(2*np.pi*z)*5.29177210903e-9/2.4188843265864e-17
 w=np.ones(len(es));w[1:-1:2]=4;w[2:-1:2]=2;w*=(es[-1]-es[0])/(len(es)-1)/3;M=weight*w*fac[:,None]
 c=M@p;h=M@rad;lo=np.maximum(c-h,0);hi=c+h;orig=M@p0;exact=M@truth;bound=np.maximum(abs(orig-lo),abs(orig-hi))/lo
 out=dict(n=len(r),max_relative_radius=float(np.max(rad/truth)),max_corrected_relative_error=float(np.max(abs(p-truth)/truth)),point_enclosed=int(np.count_nonzero(abs(p-truth)<=rad)),rank_hist={str(k):int(sum(x['residual_rank']==k for x in r)) for k in sorted(set(x['residual_rank'] for x in r))},iterations_hist={str(k):int(sum(len(x['hist'])==k for x in r)) for k in sorted(set(len(x['hist']) for x in r))},min_gap=min(x['gap'] for x in r),total_certificate_seconds=sum(x['total_seconds'] for x in r),original_reduced_eval_seconds=t0,rows=[])
 for i,temp in enumerate(T):
  row=dict(T=float(temp),uncertified_original=float(orig[i]),enclosure_center=float(c[i]),radius=float(h[i]),lower=float(lo[i]),upper=float(hi[i]),true_reference=float(exact[i]),ref_in_interval=bool(lo[i]<=exact[i]<=hi[i]),relative_enclosure_radius=float(h[i]/lo[i]),true_relative_error=float(abs(orig[i]-exact[i])/exact[i]),relative_bound_on_original_error=float(bound[i]));out['rows'].append(row)
 json.dump(out,open('thermal-enclosure.json','w'),indent=2);print(json.dumps(out,indent=2))
