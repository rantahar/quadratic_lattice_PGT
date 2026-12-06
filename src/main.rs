//! Simulation driver: builds the fields, runs Metropolis updates and prints
//! the action.
//!
//! Each step updates one randomly chosen link of each field, L, R and E, with
//! the full-action Metropolis update. Every `PRINT_EVERY` steps it prints the
//! action terms and the acceptance rates of the last block.

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

use quadratic_lattice_pgt::action::Action;
use quadratic_lattice_pgt::chiral::{LField, RField};
use quadratic_lattice_pgt::lattice::{DIM, Dir, Lattice, Site};
use quadratic_lattice_pgt::metropolis::{update_e, update_l, update_r};
use quadratic_lattice_pgt::vielbein::EField;
use quadratic_lattice_pgt::{rotation, vielbein};

const SIZE: usize = 4;
const SEED: u64 = 1;
const EPS: f64 = 0.5;
const STEP: f64 = 0.2;
const UPDATES: usize = 10_000;
const PRINT_EVERY: usize = 1_000;
const ACTION: Action = Action { beta: 1.0, kappa: 1.0, gamma: 1.0, lambda: 1.0 };

/// Prints the action terms and the acceptance rates of the last block.
fn report(step: usize, lat: &Lattice, l: &LField, r: &RField, e: &EField, accepted: [usize; 3], block: usize) {
    let s_beta = ACTION.curvature_squared(l, r, e);
    let s_kappa = ACTION.einstein_hilbert(l, r, e);
    let s_gamma = ACTION.torsion(l, r, e);
    let s_lambda = ACTION.cosmological(e);
    let per_site = ACTION.total(l, r, e) / lat.volume() as f64;
    let rate = |a: usize| a as f64 / block.max(1) as f64;
    println!(
        "{step:6}  S_beta {s_beta:12.4}  S_kappa {s_kappa:10.4}  S_gamma {s_gamma:12.4}  \
         S_lambda {s_lambda:9.4}  S/site {per_site:10.4}  acc L {:.2} R {:.2} E {:.2}",
        rate(accepted[0]),
        rate(accepted[1]),
        rate(accepted[2]),
    );
}

fn main() {
    let lat = Arc::new(Lattice::cubic(SIZE));
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut l: LField = rotation::random(&lat, &mut rng, EPS);
    let mut r: RField = rotation::random(&lat, &mut rng, EPS);
    let mut e = vielbein::random(&lat, &mut rng, EPS);

    let site = Uniform::new(0, lat.volume()).expect("non-empty lattice");
    let dir = Uniform::new(0, DIM).expect("non-zero dimension");
    let mut accepted = [0; 3];

    report(0, &lat, &l, &r, &e, accepted, 0);
    for step in 1..=UPDATES {
        let mut pick = || (Site(site.sample(&mut rng)), Dir(dir.sample(&mut rng)));
        let (xl, ml) = pick();
        let (xr, mr) = pick();
        let (xe, me) = pick();
        accepted[0] += update_l(&ACTION, &mut l, &r, &e, xl, ml, STEP, &mut rng) as usize;
        accepted[1] += update_r(&ACTION, &l, &mut r, &e, xr, mr, STEP, &mut rng) as usize;
        accepted[2] += update_e(&ACTION, &l, &r, &mut e, xe, me, STEP, &mut rng) as usize;
        if step % PRINT_EVERY == 0 {
            report(step, &lat, &l, &r, &e, accepted, PRINT_EVERY);
            accepted = [0; 3];
        }
    }
}
