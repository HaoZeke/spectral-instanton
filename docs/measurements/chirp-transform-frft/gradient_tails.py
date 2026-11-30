import math,re,sys,collections
for name in ('proton_150','proton_100','proton_50'):
    g=collections.defaultdict(float)
    for l in open('data/gradient_probe.txt'):
        m=re.match(r'LAB GRAD (\S+) k (\d+) a (\d+) g (\S+) even (\S+)',l)
        if m and m[1]==name:
            k=int(m[2]);a=int(m[3]); v=float(m[4])
            g[(k,a)]=v
    if not g: continue
    K=max(k for k,a in g)+1
    full=math.sqrt(sum(v*v for v in g.values()))
    print(name,'modes probed',K,'full dual norm',round(full,4))
    for k0 in (8,12,16,20,24,28,32,40,48,64,80,96):
        if k0>=K: break
        t=math.sqrt(sum(v*v for (k,a),v in g.items() if k>=k0))
        m=max(v for (k,a),v in g.items() if k>=k0)
        print(f'   k>={k0}: tail l2 dual norm {t:.4e}, sup per-mode |g_k| {m:.4e}')
