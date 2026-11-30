import glob, json, math, os, struct, tempfile
import mpmath as mp
mp.mp.dps = 60

AUDIT_DIR = os.environ.get(
    "EIGVALSH_AUDIT_DIR", os.path.join(tempfile.gettempdir(), "eigvalsh_audit")
)

KB_PRE = 3.1668114e-6
KB_2018 = 1.380649e-23 / 4.3597447222071e-18

def load_f64(path):
    with open(path, "rb") as f:
        data = f.read()
    return list(struct.unpack(f"<{len(data)//8}d", data))

def f64_ulp_diff(a, b):
    if math.isnan(a) or math.isnan(b):
        return -1
    ia = struct.unpack("<q", struct.pack("<d", float(a)))[0]
    ib = struct.unpack("<q", struct.pack("<d", float(b)))[0]
    if ia < 0: ia = -0x8000000000000000 - ia
    if ib < 0: ib = -0x8000000000000000 - ib
    return abs(ia - ib)

def f64_hex(x):
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}"

def ts_log_2sinh_f64(evals, beta, rank):
    idx = sorted(range(len(evals)), key=lambda i: abs(evals[i]))
    unstable = 0
    log_2sinh = 0.0
    for i in idx[rank:]:
        lam = evals[i]
        if lam < 0.0:
            unstable += 1
        elif lam > 0.0:
            om = math.sqrt(lam)
            u = 0.5 * beta * om
            if u > 40.0:
                log_2sinh += u - math.log(1.0 - math.exp(-2.0 * u))
            else:
                log_2sinh += math.log(2.0 * math.sinh(u))
    return unstable, log_2sinh

def ts_log_2sinh_mp(evals_str, beta, rank):
    evals = [mp.mpf(s) for s in evals_str]
    idx = sorted(range(len(evals)), key=lambda i: abs(evals[i]))
    unstable = 0
    log_2sinh = mp.mpf(0)
    b = mp.mpf(beta)
    for i in idx[rank:]:
        lam = evals[i]
        if lam < 0:
            unstable += 1
        elif lam > 0:
            om = mp.sqrt(lam)
            u = mp.mpf('0.5') * b * om
            log_2sinh += mp.log(2 * mp.sinh(u))
    return unstable, float(log_2sinh)

SOLVERS = ["dsyevd_V", "dsyevd_N", "dsyevr_N", "dsyevr_V", "dsyev_N", "dsyev_V"]

print("=== 1. ts_terms (log_2sinh & unstable count) vs mpmath ===")
for prefix, beta, rank in [
    ("proton_150K_ts_terms_eigvalsh_0", 1.0 / (KB_PRE * 150.0), 0),
    ("proton_100K_ts_terms_eigvalsh_0", 1.0 / (KB_PRE * 100.0), 0),
    ("cbe_300K_ts_terms_eigvalsh_0", 1.0 / (KB_PRE * 300.0), 6),
    ("cbe_150K_ts_terms_eigvalsh_0", 1.0 / (KB_PRE * 150.0), 6),
    ("cbe_100K_ts_terms_eigvalsh_0", 1.0 / (KB_PRE * 100.0), 6),
    ("malo_100K_ts_terms_eigvalsh_0", 1.0 / (KB_2018 * 100.0), 6),
]:
    mp_file = glob.glob(f"{AUDIT_DIR}/eigs_mpmath/{prefix}__*.txt")[0]
    evals_str = [line.strip() for line in open(mp_file) if line.strip()]
    ref_u, ref_l2s = ts_log_2sinh_mp(evals_str, beta, rank)
    print(f"\n{prefix} (rank={rank}): mpmath unstable={ref_u} log_2sinh={ref_l2s:.16e} ({f64_hex(ref_l2s)})")
    for lib in ["netlib", "openblas"]:
        for s in SOLVERS:
            ev = load_f64(f"{AUDIT_DIR}/eigs_{lib}/{prefix}__{s}.f64")
            u, l2s = ts_log_2sinh_f64(ev, beta, rank)
            ulp_mp = f64_ulp_diff(l2s, ref_l2s)
            ev_V = load_f64(f"{AUDIT_DIR}/eigs_{lib}/{prefix}__dsyevd_V.f64")
            _, l2s_V = ts_log_2sinh_f64(ev_V, beta, rank)
            ulp_V = f64_ulp_diff(l2s, l2s_V)
            print(f"  {lib:8s} {s:8s}: unstable={u} log_2sinh={l2s:.16e} ({f64_hex(l2s)}) ulp_vs_mp={ulp_mp} ulp_vs_V={ulp_V}")

print("\n=== 2. primed_logabs (Hill unbordered logdet & n_neg) vs mpmath ===")
comp = json.load(open(f"{AUDIT_DIR}/mpmath_comparison.json"))
for row in comp:
    if "hill_primed_logabs" in row["name"]:
        name = row["name"]
        ref_ld = row["ref_logabs_f64"]
        ref_neg = row["ref_neg_shift"]
        print(f"\n{name} (n={row['n']}, r={row['n_remove']}): mpmath n_neg={ref_neg} logabs={ref_ld:.16e} ({row['ref_logabs_hex']})")
        for lib in ["netlib", "openblas"]:
            ld_V = row["blas"][lib]["dsyevd_V"]["logabs"]
            for s in SOLVERS:
                c = row["blas"][lib][s]
                ulp_V = f64_ulp_diff(c["logabs"], ld_V)
                print(f"  {lib:8s} {s:8s}: n_neg={c['n_neg_shift']} logabs={c['logabs']:.16e} ({c['logabs_hex']}) err_mp={c['logabs_err_vs_mp']:.3e} ulp_mp={c['logabs_ulp_vs_mp']:5d} ulp_vs_V={ulp_V:5d} max_rel_norm={c['max_rel_norm_err_vs_mp']:.3e}")

def matsubara_raw_f64(evals, beta, n_remove):
    order = sorted(range(len(evals)), key=lambda i: abs(evals[i]))
    log_ratio = 0.0
    slope = 0.0
    kept = 0.0
    for idx in order[n_remove:]:
        omega2 = evals[idx]
        pos = omega2 > 0.0
        w = math.sqrt(abs(omega2))
        a = 0.5 * beta * w
        if pos:
            if a > 20.0:
                phi = a - math.log(2.0) - math.log(a) + math.log1p(-math.exp(-2.0 * a))
            else:
                phi = math.log(math.sinh(a) / a)
            dphi_da = math.cosh(a) / math.sinh(a) - 1.0 / a
        else:
            phi = math.log(abs(math.sin(a) / a))
            dphi_da = math.cos(a) / math.sin(a) - 1.0 / a
        da_domega2 = beta / (4.0 * w)
        dphi = dphi_da * da_domega2
        log_ratio += 2.0 * phi + math.log(abs(omega2))
        deriv = -dphi - 0.5 / omega2
        slope += abs(deriv)
        kept += 1.0
    raw = -0.5 * log_ratio - kept * math.log(beta)
    return raw, slope

def matsubara_raw_mp(evals_str, beta, n_remove):
    evals = [mp.mpf(s) for s in evals_str]
    order = sorted(range(len(evals)), key=lambda i: abs(evals[i]))
    log_ratio = mp.mpf(0)
    slope = mp.mpf(0)
    kept = mp.mpf(0)
    b = mp.mpf(beta)
    for idx in order[n_remove:]:
        omega2 = evals[idx]
        pos = omega2 > 0
        w = mp.sqrt(abs(omega2))
        a = mp.mpf('0.5') * b * w
        if pos:
            phi = mp.log(mp.sinh(a) / a)
            dphi_da = mp.cosh(a) / mp.sinh(a) - 1 / a
        else:
            phi = mp.log(abs(mp.sin(a) / a))
            dphi_da = mp.cos(a) / mp.sin(a) - 1 / a
        da_domega2 = b / (4 * w)
        dphi = dphi_da * da_domega2
        log_ratio += 2 * phi + mp.log(abs(omega2))
        deriv = -dphi - mp.mpf('0.5') / omega2
        slope += abs(deriv)
        kept += 1
    raw = -mp.mpf('0.5') * log_ratio - kept * mp.log(b)
    return float(raw), float(slope)

print("\n=== 3. detprime::mean_spectrum -> matsubara_raw (raw & slope) vs mpmath ===")
for prefix, beta, r_drop in [
    ("proton_150K_detprime_mean_eigvalsh_0", 1.0 / (KB_PRE * 150.0), 1),
    ("proton_100K_detprime_mean_eigvalsh_0", 1.0 / (KB_PRE * 100.0), 1),
    ("cbe_300K_detprime_mean_eigvalsh_0", 1.0 / (KB_PRE * 300.0), 7),
    ("cbe_150K_detprime_mean_eigvalsh_0", 1.0 / (KB_PRE * 150.0), 7),
    ("cbe_100K_detprime_mean_eigvalsh_0", 1.0 / (KB_PRE * 100.0), 7),
]:
    mp_file = glob.glob(f"{AUDIT_DIR}/eigs_mpmath/{prefix}__*.txt")[0]
    evals_str = [line.strip() for line in open(mp_file) if line.strip()]
    ref_raw, ref_slope = matsubara_raw_mp(evals_str, beta, r_drop)
    print(f"\n{prefix} (r={r_drop}): mpmath raw={ref_raw:.16e} ({f64_hex(ref_raw)}) slope={ref_slope:.16e} ({f64_hex(ref_slope)})")
    for lib in ["netlib", "openblas"]:
        ev_V = load_f64(f"{AUDIT_DIR}/eigs_{lib}/{prefix}__dsyevd_V.f64")
        raw_V, slope_V = matsubara_raw_f64(ev_V, beta, r_drop)
        for s in SOLVERS:
            ev = load_f64(f"{AUDIT_DIR}/eigs_{lib}/{prefix}__{s}.f64")
            raw, slope = matsubara_raw_f64(ev, beta, r_drop)
            print(f"  {lib:8s} {s:8s}: raw={raw:.16e} (ulp_mp={f64_ulp_diff(raw, ref_raw)}, ulp_V={f64_ulp_diff(raw, raw_V)}) slope={slope:.16e} (ulp_mp={f64_ulp_diff(slope, ref_slope)}, ulp_V={f64_ulp_diff(slope, slope_V)})")

print("\n=== 4. cold::projected_morse_index (eigvalsh_values) & Malonaldehyde vs mpmath ===")
for row in comp:
    if "cold_eigvalsh_values" in row["name"] or "malo_" in row["name"] or "eigh_malo_" in row["name"]:
        name = row["name"]
        ref_ld = row["ref_logabs_f64"]
        ref_neg = row["ref_neg_shift"]
        print(f"\n{name} (n={row['n']}, r={row['n_remove']}): mpmath n_neg={ref_neg} strict_neg={row['ref_strict_neg']} logabs={ref_ld:.16e}")
        for lib in ["netlib", "openblas"]:
            ld_V = row["blas"][lib]["dsyevd_V"]["logabs"]
            for s in SOLVERS:
                c = row["blas"][lib][s]
                ulp_V = f64_ulp_diff(c["logabs"], ld_V)
                print(f"  {lib:8s} {s:8s}: n_neg={c['n_neg_shift']} strict_neg={c['strict_neg']} logabs_err_mp={c['logabs_err_vs_mp']:.3e} ulp_mp={c['logabs_ulp_vs_mp']:5d} ulp_vs_V={ulp_V:5d} max_rel_norm={c['max_rel_norm_err_vs_mp']:.3e}")
