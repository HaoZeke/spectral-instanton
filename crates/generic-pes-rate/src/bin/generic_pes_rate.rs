//! Accepts a caller-supplied ring. Prints the calling sequence and exits
//! when no input path is given. It does not invent a 254-atom rate.

use generic_pes_rate::{beta_from_kelvin, crossover_temperature, Jacobian, AU_TIME_S, KB_HARTREE};
use std::env;

fn main() {
    let mut args = env::args().skip(1);
    let Some(path) = args.next() else {
        println!("generic-pes-rate");
        println!("no input path was given");
        println!("this runner does not fabricate a 254-atom rate");
        println!("call rate_from_well or barrier_factor with a Pes, masses, and a stationary ring");
        println!("barrier_factor returns log_kappa, a dimensionless ratio");
        println!("rate_from_well returns log_k_au, then k_per_s = k_au / {AU_TIME_S}");
        let _ = Jacobian::SqrtS0OverTwoPi;
        println!("beta = 1 / ({KB_HARTREE} * T)");
        println!("a 5 K beta is {}", beta_from_kelvin(5.0));
        println!("Tc = |omega| / (2 pi kB) when the caller supplies omega and kB");
        let _ = crossover_temperature(1.0);
        std::process::exit(2);
    };
    println!("input path {path} is not read as a 254-atom job");
    println!("the controller supplies the potential, the saddle, and the atom indices");
    std::process::exit(2);
}
