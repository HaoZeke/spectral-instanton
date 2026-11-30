//! Forward-mode dual numbers for one directional derivative.
//!
//! A force written on [`Dual`] yields `H v` with no difference step. The
//! roundoff of that jet is the operation count times machine epsilon times
//! the scale of the values.

use std::cell::Cell;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::error::SiError;
use crate::pes::DirectionalProduct;

thread_local! {
    static OPS: Cell<u64> = const { Cell::new(0) };
    static OVERFLOW: Cell<bool> = const { Cell::new(false) };
}

fn tally() {
    OPS.with(|ops| match ops.get().checked_add(1) {
        Some(next) => ops.set(next),
        None => OVERFLOW.with(|flag| flag.set(true)),
    });
}

/// One real value and its derivative along a chosen direction.
#[derive(Clone, Copy, Debug)]
pub struct Dual {
    pub re: f64,
    pub du: f64,
}

impl Dual {
    pub fn real(re: f64) -> Self {
        Dual { re, du: 0.0 }
    }

    pub fn jet(re: f64, du: f64) -> Self {
        Dual { re, du }
    }

    pub fn sqrt(self) -> Self {
        tally();
        let re = self.re.sqrt();
        Dual {
            re,
            du: self.du / (re + re),
        }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        tally();
        Dual {
            re: self.re + other.re,
            du: self.du + other.du,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        tally();
        Dual {
            re: self.re - other.re,
            du: self.du - other.du,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        tally();
        Dual {
            re: -self.re,
            du: -self.du,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        tally();
        Dual {
            re: self.re * other.re,
            du: self.re * other.du + self.du * other.re,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        tally();
        Dual {
            re: self.re / other.re,
            du: (self.du * other.re - self.re * other.du) / (other.re * other.re),
        }
    }
}

/// `H v` for a force expressed on dual numbers.
///
/// `force` is the Cartesian gradient. Seeding each coordinate with the
/// corresponding component of `v` makes the dual part of the force `H v`.
pub fn directional_force<F>(x: &[f64], v: &[f64], force: F) -> Result<DirectionalProduct, SiError>
where
    F: FnOnce(&[Dual]) -> Vec<Dual>,
{
    if x.len() != v.len() || x.is_empty() {
        return Err(SiError::value("directional force length"));
    }
    OPS.with(|ops| ops.set(0));
    OVERFLOW.with(|flag| flag.set(false));
    let seeded: Vec<Dual> = x
        .iter()
        .zip(v)
        .map(|(value, slope)| Dual::jet(*value, *slope))
        .collect();
    let reacted = force(&seeded);
    if reacted.len() != x.len() {
        return Err(SiError::value("directional force length"));
    }
    if OVERFLOW.with(|flag| flag.get()) {
        return Err(SiError::runtime("the dual operation count overflowed"));
    }
    let ops = OPS.with(|ops| ops.get());
    let mut scale = 0.0_f64;
    let mut value = Vec::with_capacity(reacted.len());
    for component in &reacted {
        scale = scale.max(component.re.abs()).max(component.du.abs());
        value.push(component.du);
    }
    Ok(DirectionalProduct {
        value,
        cubic: Vec::new(),
        quartic: Vec::new(),
        ops,
        scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three atoms, two unit-rest-length bonds. The oracle is the analytic
    /// 9 by 9 Hessian of that potential, contracted with one direction.
    fn pair(x: &[Dual], i: usize, j: usize, gradient: &mut [Dual]) {
        let mut bond = [Dual::real(0.0); 3];
        for axis in 0..3 {
            bond[axis] = x[j * 3 + axis] - x[i * 3 + axis];
        }
        let mut length2 = Dual::real(0.0);
        for axis in 0..3 {
            length2 = length2 + bond[axis] * bond[axis];
        }
        let length = length2.sqrt();
        let stretch = length - Dual::real(1.0);
        for axis in 0..3 {
            let unit = bond[axis] / length;
            let piece = stretch * unit;
            gradient[j * 3 + axis] = gradient[j * 3 + axis] + piece;
            gradient[i * 3 + axis] = gradient[i * 3 + axis] - piece;
        }
    }

    fn toy_force(x: &[Dual]) -> Vec<Dual> {
        let mut gradient = vec![Dual::real(0.0); x.len()];
        pair(x, 0, 1, &mut gradient);
        pair(x, 1, 2, &mut gradient);
        gradient
    }

    fn bond_block(left: &[f64], right: &[f64]) -> [[f64; 3]; 3] {
        let mut bond = [0.0; 3];
        for axis in 0..3 {
            bond[axis] = right[axis] - left[axis];
        }
        let length = bond.iter().map(|c| c * c).sum::<f64>().sqrt();
        let stretch = length - 1.0;
        let mut block = [[0.0; 3]; 3];
        for row in 0..3 {
            for column in 0..3 {
                let outer = bond[row] * bond[column] / (length * length);
                let identity = if row == column { 1.0 } else { 0.0 };
                block[row][column] = outer + stretch / length * (identity - outer);
            }
        }
        block
    }

    fn oracle(x: &[f64], v: &[f64]) -> Vec<f64> {
        let mut hessian = vec![0.0; 81];
        for (i, j) in [(0usize, 1usize), (1, 2)] {
            let block = bond_block(&x[i * 3..i * 3 + 3], &x[j * 3..j * 3 + 3]);
            for row in 0..3 {
                for column in 0..3 {
                    let value = block[row][column];
                    hessian[(j * 3 + row) * 9 + j * 3 + column] += value;
                    hessian[(i * 3 + row) * 9 + i * 3 + column] += value;
                    hessian[(j * 3 + row) * 9 + i * 3 + column] -= value;
                    hessian[(i * 3 + row) * 9 + j * 3 + column] -= value;
                }
            }
        }
        let mut product = vec![0.0; 9];
        for row in 0..9 {
            for column in 0..9 {
                product[row] += hessian[row * 9 + column] * v[column];
            }
        }
        product
    }

    #[test]
    fn a_three_atom_jet_matches_the_dense_oracle() {
        let x = [0.0, 0.0, 0.0, 1.2, 0.1, -0.2, 2.1, 0.4, 0.3];
        let v = [0.2, -0.1, 0.3, 0.4, 0.5, -0.2, -0.3, 0.1, 0.2];
        let got = directional_force(&x, &v, toy_force).expect("jet");
        let reference = oracle(&x, &v);
        let bar = got.roundoff();
        eprintln!(
            "toy hvp roundoff {} * eps * {:.6e} = {bar:.6e}",
            got.ops, got.scale
        );
        for (component, truth) in got.value.iter().zip(&reference) {
            assert!(
                (component - truth).abs() <= bar,
                "{component} {truth} bar {bar}"
            );
        }
    }
}
