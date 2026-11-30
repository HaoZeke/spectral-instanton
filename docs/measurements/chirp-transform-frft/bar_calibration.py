import math,collections,sys
rows=collections.OrderedDict()
for l in open('data/bar_data.txt'):
    if not l.startswith('LAB BAR'): continue
    t=l.split(); name,fam,K=t[2],t[3],int(t[4]); e2=float(t[6])
    if t[7]=='error': continue
    d={'e2':e2}
    for i in range(7,len(t)-1,2): d[t[i]]=float(t[i+1])
    rows.setdefault(name,{}).setdefault(fam,{})[K]=d
FLOOR=3e-8; ECUT=1e-3
def pts(name,fam):
    out=[]
    for K,d in sorted(rows[name][fam].items()):
        if 'dln' not in d or math.isnan(d['dln']): continue
        out.append((K,math.sqrt(d['e2']),abs(d['dln']),abs(d['dS']),abs(d['ddet']),abs(d['dphase']),abs(d['drot'])))
    return out
def lam(P):
    w=[p for p in P if p[1]<=ECUT and p[2]>=FLOOR]
    return max(p[2]/p[1] for p in w) if w else float('nan')
tab=[]
for name in rows:
    pc,pk=pts(name,'cosine'),pts(name,'chirp')
    if not pk or not pc or math.isnan(pk[0][1]): continue
    lc,lk=lam(pc),lam(pk); l=max(lc,lk)
    # held-out check over every resolved point with predicted bar <= 1e-3
    def chk(lm,P):
        r=[p[2]/(p[1]**2+lm*p[1]) for p in P if p[2]>=FLOOR and p[1]**2+lm*p[1]<=2e-4]
        return max(r) if r else float('nan')
    sS=max([p[3]/p[1]**2 for p in pc+pk if p[1]>1e-3 and p[1]<10])
    print(f"{name}: lam(cos)={lc:.4f} lam(chirp)={lk:.4f} joint={l:.4f}; held-out cos->chirp {chk(lc,pk):.3f} chirp->cos {chk(lk,pc):.3f} joint {chk(l,pc+pk):.3f}; sup|dS|/E2={sS:.3f}")
    for fam,P in (('cosine',pc),('chirp',pk)):
        line=[]
        for B in (5e-5,1e-6,1e-8):
            kn=next((p[0] for p in P if p[1]**2+l*p[1]<=B),None)
            line.append(f"{B:g}:K={kn}")
        print("   ",fam,*line)
