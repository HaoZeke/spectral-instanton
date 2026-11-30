"""mpmath reference values for the semiclassical Eckart log-rate.

The closed form is

    ln(2 * sqrt(pi * alpha / beta_red)) + alpha * (beta_red - 1)**2 / beta_red

at 80 decimal places. ``alpha`` and ``beta_red`` are the binary64 values of
``Eckart::opacity`` and ``beta * V0 / alpha`` for each counterexample.
The printed decimals are mpmath reference values of that closed form.
"""

from __future__ import annotations

import math

import numpy as np
from mpmath import mp

mp.dps = 80

# Decimal from the pinned rgpot ``KB_HARTREE`` literal, in binary64.
KB = np.float64("3.1668115634556e-6")
PI = np.float64(math.pi)


def from_opacity(opacity: float, crossover: float) -> tuple[np.float64, np.float64]:
    opacity = np.float64(opacity)
    crossover = np.float64(crossover)
    beta_c = np.float64(1.0) / (KB * crossover)
    barrier = opacity / beta_c
    omega = np.float64(2.0) * PI / beta_c
    width = np.sqrt(np.float64(2.0) * barrier / (omega * omega))
    return barrier, width


def opacity_of(barrier: np.float64, mass: np.float64, width: np.float64) -> np.float64:
    omega = np.sqrt(np.float64(2.0) * barrier / (mass * width * width))
    return np.float64(2.0) * PI * barrier / omega


def reduced_beta(barrier: np.float64, alpha: np.float64, temperature: float) -> np.float64:
    beta = np.float64(1.0) / (KB * np.float64(temperature))
    return beta * barrier / alpha


def mpf_f64(value: np.float64) -> mp.mpf:
    """Exact binary64 value as an mpmath mpf."""
    bits = int(np.float64(value).view(np.uint64))
    sign = -1 if bits >> 63 else 1
    exponent = (bits >> 52) & 0x7FF
    fraction = bits & ((1 << 52) - 1)
    if exponent == 0x7FF:
        raise ValueError(f"non-finite binary64 {value!r}")
    if exponent == 0:
        significand = fraction
        power = 1 - 1023 - 52
    else:
        significand = fraction + (1 << 52)
        power = int(exponent) - 1023 - 52
    return mp.mpf(sign * significand) * mp.power(2, power)


def closed_form(alpha: np.float64, beta_red: np.float64) -> mp.mpf:
    alpha_hp = mpf_f64(alpha)
    beta_hp = mpf_f64(beta_red)
    log_prefactor = mp.log(2) + mp.mpf("0.5") * (
        mp.log(mp.pi) + mp.log(alpha_hp) - mp.log(beta_hp)
    )
    return log_prefactor + alpha_hp * (beta_hp - 1) ** 2 / beta_hp


def f64_product(alpha: np.float64, beta_red: np.float64) -> np.float64:
    """Binary64 ``alpha * (beta - 1) * ((beta - 1) / beta)`` plus the log-prefactor."""
    gap = beta_red - np.float64(1.0)
    log_prefactor = np.log(np.float64(2.0)) + np.float64(0.5) * (
        np.log(PI) + np.log(alpha) - np.log(beta_red)
    )
    return log_prefactor + alpha * (gap * (gap / beta_red))


def emit(name: str, barrier: np.float64, mass: np.float64, width: np.float64, temperature: float) -> mp.mpf:
    alpha = opacity_of(barrier, mass, width)
    beta_red = reduced_beta(barrier, alpha, temperature)
    reference = closed_form(alpha, beta_red)
    product = f64_product(alpha, beta_red)
    relative = abs(mpf_f64(product) - reference) / abs(reference)
    if relative > mp.mpf("1e-12"):
        raise SystemExit(f"{name}: product form is {relative} from the mpmath reference")
    print(name)
    print(f"  alpha {alpha.hex()}")
    print(f"  beta_red {beta_red.hex()}")
    print(f"  beta_red_minus_one {(beta_red - np.float64(1.0)).hex()}")
    print(f"  mpmath_reference {mp.nstr(reference, 25, strip_zeros=False)}")
    return reference


def main() -> None:
    width = np.float64(1e16) / (PI * np.sqrt(np.float64(2.0)))
    alpha = opacity_of(np.float64(1.0), np.float64(1.0), width)
    if alpha != np.float64(1e16):
        raise SystemExit(f"explicit opacity {alpha.hex()} is not 1e16")
    emit(
        "explicit_opacity_1e16",
        np.float64(1.0),
        np.float64(1.0),
        width,
        "3.15775021646317361e-11",
    )

    barrier, width = from_opacity(1e14, 300.0)
    emit(
        "from_opacity_1e14",
        barrier,
        np.float64(1.0),
        width,
        np.float64(300.0) / (np.float64(1.0) + np.float64(1e-8)),
    )

    barrier, width = from_opacity(10.0, 300.0)
    emit("overflow_t_3e-198", barrier, np.float64(1.0), width, 3.0e-198)
    cold = emit("cold_t_3e-4", barrier, np.float64(1.0), width, 3.0e-4)

    alpha = opacity_of(barrier, np.float64(1.0), width)
    beta_red = reduced_beta(barrier, alpha, 3.0e-4)
    alpha_hp = mpf_f64(alpha)
    beta_hp = mpf_f64(beta_red)
    log_prefactor = mp.log(2) + mp.mpf("0.5") * (
        mp.log(mp.pi) + mp.log(alpha_hp) - mp.log(beta_hp)
    )
    dropped_prefactor = alpha_hp * (beta_hp - 1) ** 2 / beta_hp
    dropped_minus_two = log_prefactor + alpha_hp * (beta_hp + 1 / beta_hp)
    for label, altered in (
        ("dropped_log_prefactor", dropped_prefactor),
        ("dropped_minus_two_alpha", dropped_minus_two),
    ):
        relative = abs(altered - cold) / abs(cold)
        print(f"{label}_relative {mp.nstr(relative, 8, strip_zeros=False)}")
        if relative <= mp.mpf("1e-12"):
            raise SystemExit(f"{label} stays inside 1e-12 of the cold mpmath reference")

    overflow_beta = reduced_beta(barrier, alpha, 3.0e-198)
    with np.errstate(over="ignore"):
        square = (overflow_beta - np.float64(1.0)) * (overflow_beta - np.float64(1.0))
    if np.isfinite(square):
        raise SystemExit("(beta_red - 1)^2 is finite at T = 3e-198")
    print("overflow_square_finite false")


if __name__ == "__main__":
    main()
