"""Closed-form barrier tops for the asymmetric Eckart oracle.

The surface is

    V(x) = V0 sech^2(x/a) + V_inf / (1 + exp(-2x/a)).

With t = tanh(x/a),

    V = V0 (1 - t^2) + V_inf (1 + t) / 2.

An interior stationary point has dV/dt = V_inf/2 - 2 V0 t = 0, so

    t = V_inf / (4 V0),
    x = a artanh(t),
    V = V0 + V_inf/2 + V_inf^2 / (16 V0).

Parameters are the IEEE-754 binary64 values of the Rust literals in
`asymmetric_eckart_top_is_the_stationary_point_its_jet_agrees_it_is`.
mpmath evaluates the expressions at 80 decimal places. The printed
decimals are those results rounded to binary64, which is what the test
embeds. This script does not import the crate.
"""

from mpmath import mp

mp.dps = 80

# Binary64 parameters, in the order (V0, V_inf, a).
CASES = [
    (1.0, 1.5, 1.0),
    (2.5, -3.0, 0.6),
    (0.8, 2.0, 1.4),
    (1.7, 0.0, 0.9),
]


def top(barrier, asymptote, width):
    barrier = mp.mpf(barrier)
    asymptote = mp.mpf(asymptote)
    width = mp.mpf(width)
    t = asymptote / (4 * barrier)
    x = width * mp.atanh(t)
    energy = barrier + asymptote / 2 + asymptote**2 / (16 * barrier)
    # The reduced energy and the closed form at x are the same real.
    t_back = mp.tanh(x / width)
    closed = barrier * (1 - t_back**2) + asymptote * (1 + t_back) / 2
    if abs(energy - closed) > mp.mpf("1e-60"):
        raise SystemExit(f"reduced energy disagrees with the closed form: {energy} {closed}")
    return x, energy


def main():
    for barrier, asymptote, width in CASES:
        x, energy = top(barrier, asymptote, width)
        # Correctly rounded binary64, then enough digits to round-trip.
        x64 = float(x)
        energy64 = float(energy)
        print(
            f"({barrier!r}, {asymptote!r}, {width!r}, "
            f"{x64:.17g}, {energy64:.17g})"
        )


if __name__ == "__main__":
    main()
