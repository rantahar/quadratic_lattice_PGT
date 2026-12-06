//! Torsion term S_gamma = gamma sum_x |det E_x| sum_{a,b} 1/2 Tr(T_{x,ab} T_{x,ab}†).
//!
//! The torsion is the plaquette of translations, the E links transported
//! around the (mu, nu) square,
//!
//!   T_{x,mu nu} = E_{x,mu} + L_{x mu} E_{x+mu,nu} R_{x mu}†
//!               - E_{x,nu} - L_{x nu} E_{x+nu,mu} R_{x nu}†,
//!
//! and T_{x,ab} = F^mu_{x,a} F^nu_{x,b} T_{x,mu nu}. The sum runs over all a, b.

use nalgebra::Vector4;
use rayon::prelude::*;

use crate::chiral::{LField, RField};
use crate::lattice::{DIM, Dir, Site};
use crate::link_variable::Quat;
use crate::vielbein::{EField, det, inverse, raised_norm_squared};

/// Torsion T_{x,mu nu} of the (m, n) square at x.
pub fn torsion_plaquette(l: &LField, r: &RField, e: &EField, x: Site, m: Dir, n: Dir) -> Quat {
    let lat = e.lattice();
    let transported = |a: Dir, b: Dir| -> Quat {
        *l[(x, a)].quaternion() * e[(lat.up(x, a), b)] * r[(x, a)].quaternion().conjugate()
    };
    e[(x, m)] + transported(m, n) - e[(x, n)] - transported(n, m)
}

/// Torsion term at site x.
pub fn torsion_at(l: &LField, r: &RField, e: &EField, x: Site, gamma: f64) -> f64 {
    let mut t = [[Vector4::zeros(); DIM]; DIM];
    for m in 0..DIM {
        for n in m + 1..DIM {
            t[m][n] = torsion_plaquette(l, r, e, x, Dir(m), Dir(n)).coords;
            t[n][m] = -t[m][n];
        }
    }
    gamma * det(e, x).abs() * raised_norm_squared(&inverse(e, x), &t)
}

/// Torsion term summed over all sites.
pub fn torsion(l: &LField, r: &RField, e: &EField, gamma: f64) -> f64 {
    e.lattice().par_sites().map(|x| torsion_at(l, r, e, x, gamma)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::testing::{basis_frame, random_fields, rotate};
    use crate::lattice::Lattice;
    use crate::link_variable::{Su2, Su2Field};
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    #[test]
    fn identity_links_and_constant_frame_give_zero() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        let r = RField::new(Su2Field::filled(&lat, Su2::identity()));
        assert_eq!(torsion(&l, &r, &basis_frame(&lat), 1.0), 0.0);
    }

    #[test]
    fn torsion_plaquette_is_antisymmetric() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(9);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let t01 = torsion_plaquette(&l, &r, &e, Site(2), Dir(0), Dir(1));
        let t10 = torsion_plaquette(&l, &r, &e, Site(2), Dir(1), Dir(0));
        assert_relative_eq!(t01, -t10, epsilon = 1e-12);
    }

    #[test]
    fn torsion_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(10);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (l2, r2, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(torsion(&l2, &r2, &e2, 1.0), torsion(&l, &r, &e, 1.0), max_relative = 1e-9);
    }
}
