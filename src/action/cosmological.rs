//! Cosmological constant term S_lambda = lambda sum_x |det E_x|.
//!
//! The volume of the lattice. Invariant under rotations exactly and under
//! translations to order a.

use rayon::prelude::*;

use crate::lattice::Site;
use crate::vielbein::{EField, det};

/// Cosmological term at site x, lambda |det E_x|.
pub fn cosmological_at(e: &EField, x: Site, lambda: f64) -> f64 {
    lambda * det(e, x).abs()
}

/// Cosmological term summed over all sites.
pub fn cosmological(e: &EField, lambda: f64) -> f64 {
    e.lattice().par_sites().map(|x| cosmological_at(e, x, lambda)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::testing::{basis_frame, random_fields, rotate};
    use crate::lattice::Lattice;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    #[test]
    fn basis_frame_gives_lattice_volume() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let e = basis_frame(&lat);
        assert_relative_eq!(cosmological(&e, 0.5), 0.5 * 36.0);
    }

    #[test]
    fn cosmological_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(6);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (_, _, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(cosmological(&e2, 1.0), cosmological(&e, 1.0), epsilon = 1e-10);
    }
}
