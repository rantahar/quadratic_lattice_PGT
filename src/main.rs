//! Simulation driver: builds the fields and prints the action.
//!
//! For now this only generates random L, R and E configurations and prints
//! each action term, as a smoke test of the pieces.

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;

use quadratic_lattice_pgt::action::{cosmological, curvature_squared, einstein_hilbert, torsion};
use quadratic_lattice_pgt::chiral::{LField, RField};
use quadratic_lattice_pgt::lattice::Lattice;
use quadratic_lattice_pgt::{rotation, vielbein};

const SIZE: usize = 4;
const SEED: u64 = 1;
const EPS: f64 = 0.5;
const BETA: f64 = 1.0;
const KAPPA: f64 = 1.0;
const GAMMA: f64 = 1.0;
const LAMBDA: f64 = 1.0;

fn main() {
    let lat = Arc::new(Lattice::cubic(SIZE));
    let mut rng = StdRng::seed_from_u64(SEED);
    let l: LField = rotation::random(&lat, &mut rng, EPS);
    let r: RField = rotation::random(&lat, &mut rng, EPS);
    let e = vielbein::random(&lat, &mut rng, EPS);

    let s_beta = curvature_squared::curvature_squared(&l, &e, BETA)
        + curvature_squared::curvature_squared(&r, &e, BETA);
    let s_kappa = einstein_hilbert::gravity(&l, &e, KAPPA) + einstein_hilbert::gravity(&r, &e, KAPPA);
    let s_gamma = torsion::torsion(&l, &r, &e, GAMMA);
    let s_lambda = cosmological::cosmological(&e, LAMBDA);
    let total = s_beta + s_kappa + s_gamma + s_lambda;

    println!("S_beta   = {s_beta}");
    println!("S_kappa  = {s_kappa}");
    println!("S_gamma  = {s_gamma}");
    println!("S_lambda = {s_lambda}");
    println!("S per site = {}", total / lat.volume() as f64);
}
