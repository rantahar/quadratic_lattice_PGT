//! Test helpers: random fields and local rotations of all three fields.

use std::sync::Arc;

use rand::rngs::StdRng;

use crate::chiral::{LField, RField};
use crate::lattice::Lattice;
use crate::link_variable::{Su2, Su2Field, update};
use crate::vielbein::{self, EField};
use crate::rotation;

/// Random L, R and E with steps of size 1.
pub fn random_fields(lat: &Arc<Lattice>, rng: &mut StdRng) -> (LField, RField, EField) {
    let l = rotation::random(lat, rng, 1.0);
    let r = rotation::random(lat, rng, 1.0);
    let e = vielbein::random(lat, rng, 1.0);
    (l, r, e)
}

/// Applies a random local rotation (Lambda_L, Lambda_R) to L, R and E:
/// L -> Lambda_L,x L Lambda_L,x+mu†, R likewise, E -> Lambda_L E Lambda_R†.
pub fn rotate(l: &LField, r: &RField, e: &EField, rng: &mut StdRng) -> (LField, RField, EField) {
    let lat = l.lattice();
    let h_l: Vec<Su2> = lat.sites().map(|_| update(Su2::identity(), rng, 1.0)).collect();
    let h_r: Vec<Su2> = lat.sites().map(|_| update(Su2::identity(), rng, 1.0)).collect();
    let l2 = LField::new(Su2Field::from_fn(lat, |x, m| h_l[x.0] * l[(x, m)] * h_l[lat.up(x, m).0].inverse()));
    let r2 = RField::new(Su2Field::from_fn(lat, |x, m| h_r[x.0] * r[(x, m)] * h_r[lat.up(x, m).0].inverse()));
    let e2 = EField::from_fn(lat, |x, m| *h_l[x.0].quaternion() * e[(x, m)] * h_r[x.0].quaternion().conjugate());
    (l2, r2, e2)
}

/// The basis frame E_0 = 1, E_1 = i, E_2 = j, E_3 = k on every site.
pub fn basis_frame(lat: &Arc<Lattice>) -> EField {
    use crate::link_variable::Quat;
    let basis = [
        Quat::new(1.0, 0.0, 0.0, 0.0),
        Quat::new(0.0, 1.0, 0.0, 0.0),
        Quat::new(0.0, 0.0, 1.0, 0.0),
        Quat::new(0.0, 0.0, 0.0, 1.0),
    ];
    EField::from_fn(lat, |_, m| basis[m.0])
}

/// Step of the finite differences.
pub const H: f64 = 1e-6;

/// Central difference of `s` along generator k of the SU(2) link (x, m) of
/// `u`, with the Metropolis step U -> exp(a) U.
pub fn fd_rotation<C: Clone>(
    u: &crate::chiral::ChiralField<C>, x: crate::lattice::Site, m: crate::lattice::Dir, k: usize,
    s: impl Fn(&crate::chiral::ChiralField<C>) -> f64,
) -> f64 {
    use crate::link_variable::LinkVariable;
    let mut a = nalgebra::Vector3::zeros();
    a[k] = H;
    let (mut up, mut dn) = (u.clone(), u.clone());
    up[(x, m)] = u[(x, m)].step(&a);
    dn[(x, m)] = u[(x, m)].step(&-a);
    (s(&up) - s(&dn)) / (2.0 * H)
}

/// Central difference of `s` along sigma_a of the E link (x, m).
pub fn fd_e(
    e: &EField, x: crate::lattice::Site, m: crate::lattice::Dir, a: usize, s: impl Fn(&EField) -> f64,
) -> f64 {
    let d = vielbein::basis(a) * H;
    let (mut up, mut dn) = (e.clone(), e.clone());
    up[(x, m)] = e[(x, m)] + d;
    dn[(x, m)] = e[(x, m)] - d;
    (s(&up) - s(&dn)) / (2.0 * H)
}
