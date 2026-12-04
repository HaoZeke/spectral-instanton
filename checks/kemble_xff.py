"""Anharmonic constant against the Morse spectrum and a WKB expansion.

The real-frequency constant, with mass-weighted derivatives, is

    x = hbar**2 f4 / (16 omega**2) - 5 hbar**2 f3**2 / (48 omega**4)

Morse oscillator. V = D (1 - exp(-a x))**2 at unit mass has

    V''(0) = 2 D a**2
    V'''(0) = -6 D a**3
    V''''(0) = 14 D a**4

The exact levels are

    E_n = hbar omega (n + 1/2) - (hbar omega)**2 (n + 1/2)**2 / (4 D)

and (hbar omega)**2 / (4 D) = hbar**2 a**2 / 2, so the exact (n + 1/2)**2
coefficient is -hbar**2 a**2 / 2. The hbar**2 formula above simplifies to
that coefficient. The same cubic term with hbar**3 does not.

Barrier continuation. omega -> I Omega sends omega**2 -> -Omega**2 and
omega**4 -> Omega**4, so

    x_FF = -hbar**2 f4 / (16 Omega**2) - 5 hbar**2 f3**2 / (48 Omega**4)

WKB witness. For V(q) = -Omega**2 q**2 / 2 + f3 q**3 / 6, the action below
the top at E = -delta is

    theta(delta) = hbar**(-1) * integral sqrt(2 (V(q) + delta)) dq

between the two turning points that bracket q = 0. A degree-4 fit of that
integral on delta in {1e-3, 1.4e-3, 2e-3, 2.8e-3} reads off the delta**2
coefficient. With hbar = 2, f3 = 0.3, Omega = 1, and f4 = 0 the corrected
continuation predicts

    pi * 5 * f3**2 / (48 hbar Omega**7) = 0.014726

The hbar**3 continuation predicts twice that value. The fit agrees with
0.014726 and rejects the doubled value.
"""

import mpmath as mp
import sympy as sp

mp.mp.dps = 40


def morse_identity():
    depth, length, hbar = sp.symbols("D a hbar", positive=True)
    omega2 = 2 * depth * length**2
    cubic = -6 * depth * length**3
    quartic = 14 * depth * length**4
    exact = -hbar**2 * length**2 / 2
    correct = hbar**2 * quartic / (16 * omega2) - 5 * hbar**2 * cubic**2 / (48 * omega2**2)
    extra = hbar**2 * quartic / (16 * omega2) - 5 * hbar**3 * cubic**2 / (48 * omega2**2)
    correct_gap = sp.simplify(correct - exact)
    extra_gap = sp.factor(sp.simplify(extra - exact))
    print(f"morse_hbar2_gap {correct_gap}")
    print(f"morse_hbar3_gap {extra_gap}")
    if correct_gap != 0:
        raise SystemExit("the hbar**2 constant differs from the Morse coefficient")
    if extra_gap == 0:
        raise SystemExit("the hbar**3 constant matched the Morse coefficient")


def series_checks():
    hbar, omega_b, f3, f4 = sp.symbols("hbar Omega f3 f4", positive=True)
    delta, x_symbol = sp.symbols("delta x_FF", positive=True)
    weight = (hbar * omega_b) ** 2
    radicand = 1 + 4 * x_symbol * delta / weight
    reduced = 2 * delta / (1 + sp.sqrt(radicand))
    theta = sp.pi * reduced / (hbar * omega_b)
    parabolic = sp.series(theta.subs(x_symbol, 0), delta, 0, 2).removeO()
    expected_parabolic = sp.pi * delta / (hbar * omega_b)
    parabolic_gap = sp.simplify(parabolic - expected_parabolic)
    print(f"parabolic_difference {parabolic_gap}")
    if parabolic_gap != 0:
        raise SystemExit("parabolic action differs from the x_FF = 0 limit")

    series = theta.series(delta, 0, 3).removeO()
    second = sp.simplify(series.coeff(delta, 2))
    expected_second = sp.simplify(-sp.pi * x_symbol / (hbar**3 * omega_b**3))
    second_gap = sp.simplify(second - expected_second)
    print(f"second_order_difference {second_gap}")
    if second_gap != 0:
        raise SystemExit("the delta**2 coefficient of theta differs from -pi x_FF/(hbar**3 Omega**3)")

    quartic = sp.simplify(expected_second.subs(x_symbol, -f4 * hbar**2 / (16 * omega_b**2)))
    wkb_second = sp.pi * f4 / (16 * hbar * omega_b**5)
    quartic_gap = sp.simplify(quartic - wkb_second)
    print(f"eckart_wkb_difference {quartic_gap}")
    if quartic_gap != 0:
        raise SystemExit("the symmetric quartic second order differs from the WKB coefficient")

    cubic_x = -5 * hbar**2 * f3**2 / (48 * omega_b**4)
    cubic_second = sp.simplify(expected_second.subs(x_symbol, cubic_x))
    cubic_closed = sp.simplify(sp.pi * 5 * f3**2 / (48 * hbar * omega_b**7))
    cubic_gap = sp.simplify(cubic_second - cubic_closed)
    print(f"cubic_closed_difference {cubic_gap}")
    if cubic_gap != 0:
        raise SystemExit("the cubic continuation differs from pi*5*f3**2/(48 hbar Omega**7)")


def wkb_witness():
    f3 = mp.mpf("0.3")
    hbar = mp.mpf(2)
    omega = mp.mpf(1)

    def potential(q):
        return -(omega**2) * q**2 / 2 + f3 * q**3 / 6

    def turning_points(delta):
        def gap(q):
            return potential(q) + delta

        left = mp.findroot(gap, -mp.sqrt(2 * delta))
        right = mp.findroot(gap, mp.sqrt(2 * delta))
        return left, right

    def theta(delta):
        left, right = turning_points(delta)
        def integrand(q):
            height = 2 * (potential(q) + delta)
            if height <= 0:
                return mp.mpf(0)
            return mp.sqrt(height)

        integral = mp.quad(integrand, [left, right])
        return integral / hbar

    deltas = [mp.mpf(text) for text in ("0.001", "0.0014", "0.002", "0.0028")]
    values = [theta(delta) for delta in deltas]
    matrix = mp.matrix([[delta**power for power in range(1, 5)] for delta in deltas])
    coeff = mp.lu_solve(matrix, mp.matrix(values))
    fitted = coeff[1]
    closed = mp.pi * 5 * f3**2 / (48 * hbar * omega**7)
    doubled = 2 * closed
    print(f"wkb_cubic_coefficient {mp.nstr(fitted, 12)}")
    print(f"closed_cubic_coefficient {mp.nstr(closed, 12)}")
    print(f"hbar3_cubic_coefficient {mp.nstr(doubled, 12)}")
    if abs(fitted - closed) > mp.mpf("5e-7"):
        raise SystemExit("the WKB fit differs from the hbar**2 coefficient 0.014726")
    if abs(fitted - doubled) <= mp.mpf("5e-7"):
        raise SystemExit("the WKB fit matched the hbar**3 coefficient")
    printed = mp.nstr(fitted, 6, strip_zeros=False)
    if not printed.startswith("0.014726"):
        raise SystemExit(f"the WKB magnitude {printed} is not 0.014726")


def main():
    morse_identity()
    series_checks()
    wkb_witness()
    print("kemble_xff_ok")


if __name__ == "__main__":
    main()
