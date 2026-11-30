#!/usr/bin/env python3
"""High-precision Eckart referee: beta is 1/height units; rho is dimensionless."""

import sys

import mpmath as mp


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit("usage: exact_wkb_referee.py beta rho height asymmetry")

    mp.mp.dps = 80
    beta, rho, height, asymmetry = map(mp.mpf, sys.argv[1:])
    amplitude = 4 * height / (1 + asymmetry) ** 2
    offset = asymmetry * amplitude
    delta = mp.sqrt(rho**2 - mp.mpf(1) / 4)
    floor = max(offset, mp.mpf(0))

    def momenta(energy):
        left = 2 * mp.pi * rho * mp.sqrt(energy / amplitude)
        right = 2 * mp.pi * rho * mp.sqrt((energy - offset) / amplitude)
        return left, right

    def exact_probability(energy):
        if energy <= floor:
            return mp.mpf(0)
        left, right = momenta(energy)
        return (mp.cosh(left + right) - mp.cosh(left - right)) / (
            mp.cosh(left + right) + mp.cosh(2 * mp.pi * delta)
        )

    def kemble_probability(energy):
        if energy <= floor:
            return mp.mpf(0)
        left, right = momenta(energy)
        action = 2 * mp.pi * rho - left - right
        return 1 / (1 + mp.exp(action))

    def log_integral(probability):
        top = beta * (height - floor)
        points = [mp.mpf(0)] if top <= 0 else [mp.mpf(0), top]
        integrand = lambda scaled: mp.exp(-scaled) * probability(
            floor + scaled / beta
        )
        integral = mp.quad(integrand, points + [mp.inf])
        return -beta * floor + mp.log(integral)

    exact = log_integral(exact_probability)
    kemble = log_integral(kemble_probability)
    print(mp.nstr(exact, 80), mp.nstr(kemble, 80), mp.nstr(exact - kemble, 80))


if __name__ == "__main__":
    main()
