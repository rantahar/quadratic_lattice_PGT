//! Curvature squared term S_beta for one chirality,
//!
//!   beta sum_x |det E_x| sum_{a,b} 1/2 Tr(Im P_{x,ab} Im P_{x,ab}†),
//!   Im P_{x,ab} = F^mu_{x,a} F^nu_{x,b} Im P_{x,mu nu},
//!
//! the plaquette with its lattice indexes converted to frame indexes. The sum
//! runs over all a, b. The full S_beta is the L part plus the R part.

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::chiral::{ChiralField, Chirality};
use crate::lattice::{DIM, Dir, Site};
use crate::rotation::plaquette;
use crate::vielbein::{EField, det, inverse, raised_norm_squared};

/// One chirality's curvature squared term at site x.
pub fn curvature_squared_at<C: Chirality>(u: &ChiralField<C>, e: &EField, x: Site, beta: f64) -> f64 {
    let mut im_p = [[Vector3::zeros(); DIM]; DIM];
    for m in 0..DIM {
        for n in m + 1..DIM {
            im_p[m][n] = plaquette(u, x, Dir(m), Dir(n)).imag();
            im_p[n][m] = -im_p[m][n];
        }
    }
    beta * det(e, x).abs() * raised_norm_squared(&inverse(e, x), &im_p)
}

/// One chirality's curvature squared term summed over all sites.
pub fn curvature_squared<C: Chirality>(u: &ChiralField<C>, e: &EField, beta: f64) -> f64 {
    u.lattice().par_sites().map(|x| curvature_squared_at(u, e, x, beta)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::testing::{basis_frame, random_fields, rotate};
    use crate::chiral::LField;
    use crate::lattice::Lattice;
    use crate::link_variable::{Su2, Su2Field};
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    #[test]
    fn identity_links_give_zero() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        assert_eq!(curvature_squared(&l, &basis_frame(&lat), 1.0), 0.0);
    }

    #[test]
    fn basis_frame_gives_plain_plaquette_sum() {
        // F = 1, det E = 1: the term is sum over ordered pairs of |Im P|^2.
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(7);
        let (l, _, _) = random_fields(&lat, &mut rng);
        let e = basis_frame(&lat);
        let x = Site(4);
        let mut expected = 0.0;
        for m in Dir::ALL {
            for n in Dir::ALL {
                expected += plaquette(&l, x, m, n).imag().norm_squared();
            }
        }
        assert_relative_eq!(curvature_squared_at(&l, &e, x, 1.0), expected, epsilon = 1e-12);
    }

    #[test]
    fn curvature_squared_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(8);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (l2, r2, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(curvature_squared(&l2, &e2, 1.0), curvature_squared(&l, &e, 1.0), max_relative = 1e-9);
        assert_relative_eq!(curvature_squared(&r2, &e2, 1.0), curvature_squared(&r, &e, 1.0), max_relative = 1e-9);
    }
}
