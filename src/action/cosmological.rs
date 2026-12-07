//! Cosmological constant term S_lambda = lambda sum_x |det E_x|.
//!
//! The volume of the lattice. Invariant under rotations exactly and under
//! translations to order a.
//!
//! Force on E: d|det E_x|/dE_{x,m,a} = |det E_x| F^m_{x,a}.

use rayon::prelude::*;

use crate::lattice::{Dir, Site};
use crate::link_variable::Quat;
use crate::vielbein::{EField, det, inverse};

/// Cosmological term at site x, lambda |det E_x|.
pub fn cosmological_at(e: &EField, x: Site, lambda: f64) -> f64 {
    lambda * det(e, x).abs()
}

/// Cosmological term summed over all sites.
pub fn cosmological(e: &EField, lambda: f64) -> f64 {
    e.lattice().par_sites().map(|x| cosmological_at(e, x, lambda)).sum::<f64>()
}

/// Force of the cosmological term on the E link (x, m): the derivatives
/// dS/dE_{x,m,a}, as a quaternion with components a = (real, i, j, k).
pub fn cosmological_force_e(e: &EField, x: Site, m: Dir, lambda: f64) -> Quat {
    let f = inverse(e, x);
    let s = lambda * det(e, x).abs();
    Quat::new(s * f[(m.0, 0)], s * f[(m.0, 1)], s * f[(m.0, 2)], s * f[(m.0, 3)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::testing::{basis_frame, fd_e, random_fields, rotate};
    use crate::lattice::Dir;
    use crate::lattice::Lattice;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    #[test]
    fn basis_frame_gives_lattice_volume() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let e = basis_frame(&lat);
        assert_relative_eq!(cosmological(&e, 0.5), 0.5 * 36.0);
    }

    #[test]
    fn cosmological_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(6);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (_, _, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(cosmological(&e2, 1.0), cosmological(&e, 1.0), epsilon = 1e-10);
    }

    #[test]
    fn force_e_matches_finite_difference() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(15);
        let (_, _, e) = random_fields(&lat, &mut rng);
        for i in 0..8 {
            let (x, m) = (Site(5 * i), Dir(i % 4));
            let force = cosmological_force_e(&e, x, m, 0.7);
            for a in 0..4 {
                let fd = fd_e(&e, x, m, a, |e| cosmological(e, 0.7));
                assert_relative_eq!(force.coords[(a + 3) % 4], fd, epsilon = 1e-6, max_relative = 1e-6);
            }
        }
    }
}
