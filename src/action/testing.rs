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
