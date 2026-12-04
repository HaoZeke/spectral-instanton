"""50-digit Kemble thermal integral for a symmetric Eckart barrier.

Opacity 64, barrier height 1, mass 1, and hbar 1. The temperatures are
fractions of the crossover temperature. The printed value is ln kappa.
"""

import mpmath as mp

mp.mp.dps = 50

OPACITY = mp.mpf(64)
BARRIER = mp.mpf(1)
HBAR = mp.mpf(1)
OMEGA = 2 * mp.pi * BARRIER / OPACITY
X_FF = -(OMEGA**2) / (4 * BARRIER)
BETA_C = OPACITY / BARRIER


def theta(energy):
    delta = BARRIER - energy
    weight = (HBAR * OMEGA) ** 2
    radicand = 1 + 4 * X_FF * delta / weight
    reduced = 2 * delta / (1 + mp.sqrt(radicand))
    return mp.pi * reduced / (HBAR * OMEGA)


def integrand(energy, beta):
    delta = BARRIER - energy
    weight = (HBAR * OMEGA) ** 2
    radicand = 1 + 4 * X_FF * delta / weight
    if mp.im(radicand) != 0 or radicand < 0:
        return mp.mpf(0)
    two = 2 * theta(energy)
    if not mp.im(two) == 0:
        raise RuntimeError("theta left the real line")
    two = mp.re(two)
    if two > 0:
        log_p = -two - mp.log1p(mp.exp(-two))
    else:
        log_p = -mp.log1p(mp.exp(two))
    return mp.exp(log_p - beta * (energy - BARRIER))


def ln_kappa(ratio):
    beta = BETA_C / mp.mpf(ratio)
    # The branch point of this Eckart barrier sits at the reactant energy.
    # Start one ulp above it; the omitted sliver is far below 50 digits.
    start = mp.mpf("1e-18")
    end = BARRIER + 80 / beta
    body = mp.quad(lambda energy: integrand(energy, beta), [start, end])
    tail = mp.exp(-beta * (end - BARRIER)) / beta
    total = body + tail
    return mp.log(beta * total), tail


def main():
    for ratio in (mp.mpf("0.9"), mp.mpf(1), mp.mpf("1.25")):
        value, tail = ln_kappa(ratio)
        print(f"ratio {ratio}")
        print(f"ln_kappa {mp.nstr(value, 40, strip_zeros=False)}")
        print(f"tail {mp.nstr(tail, 6)}")


if __name__ == "__main__":
    main()
