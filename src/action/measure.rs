//! Measure term S_measure = 8 sum_x ln |det E_x|.
//!
//! The flat measure in F is invariant under translations to order a; the
//! flat measure in E = F^{-1} is not, since dF_x = |det E_x|^{-8} dE_x.
//! Integrating over E, the factor |det E_x|^{-8} is written as this action
//! term. It has no coupling.
//!
//! Force on E: d ln|det E_x| / dE_{x,m,a} = F^m_{x,a}.

use rayon::prelude::*;

use crate::lattice::{Dir, Site};
use crate::link_variable::Quat;
use crate::vielbein::{EField, det, inverse};

/// Power of |det E_x| in the invariant measure for E.
pub const POWER: f64 = 8.0;

/// Measure term at site x, 8 ln |det E_x|.
pub fn measure_at(e: &EField, x: Site) -> f64 {
    POWER * det(e, x).abs().ln()
}

/// Measure term summed over all sites.
pub fn measure(e: &EField) -> f64 {
    e.lattice().par_sites().map(|x| measure_at(e, x)).sum::<f64>()
}

/// Force of the measure term on the E link (x, m): dS/dE_{x,m,a} as a
/// quaternion with components a = (real, i, j, k).
pub fn measure_force_e(e: &EField, x: Site, m: Dir) -> Quat {
    let f = inverse(e, x);
    Quat::new(f[(m.0, 0)], f[(m.0, 1)], f[(m.0, 2)], f[(m.0, 3)]) * POWER
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::testing::{basis_frame, fd_e, random_fields, rotate};
    use crate::lattice::Lattice;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    #[test]
    fn unit_frame_gives_zero() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        assert_relative_eq!(measure(&basis_frame(&lat)), 0.0);
    }

    #[test]
    fn scaled_frame_gives_log_of_volume() {
        // E = 2 * basis: det = 16 on each of 36 sites.
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let e = EField::from_fn(&lat, |x, m| basis_frame(&lat)[(x, m)] * 2.0);
        assert_relative_eq!(measure(&e), 36.0 * POWER * 16.0_f64.ln(), max_relative = 1e-12);
    }

    #[test]
    fn measure_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(26);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (_, _, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(measure(&e2), measure(&e), epsilon = 1e-9);
    }

    #[test]
    fn force_e_matches_finite_difference() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(27);
        let (_, _, e) = random_fields(&lat, &mut rng);
        for i in 0..8 {
            let (x, m) = (Site(5 * i), Dir(i % 4));
            let force = measure_force_e(&e, x, m);
            for a in 0..4 {
                let fd = fd_e(&e, x, m, a, |e| measure_at(e, x));
                assert_relative_eq!(force.coords[(a + 3) % 4], fd, epsilon = 1e-6, max_relative = 1e-6);
            }
        }
    }
}
