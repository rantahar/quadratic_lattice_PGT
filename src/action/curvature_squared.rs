//! Curvature squared term S_beta for one chirality,
//!
//!   beta sum_x |det E_x| sum_{a,b} 1/2 Tr(Im P_{x,ab} Im P_{x,ab}†),
//!   Im P_{x,ab} = F^mu_{x,a} F^nu_{x,b} Im P_{x,mu nu},
//!
//! the plaquette with its lattice indexes converted to frame indexes. The sum
//! runs over all a, b. The full S_beta is the L part plus the R part.
//!
//! Forces: with G the gradient of the raised square ([`raised_gradient`]),
//! dS_x = 2 beta |det E_x| sum_{mu nu} G^{mu nu} . d Im P_{mu nu}, and the
//! plaquette derivative is the SU(2) one. E enters only |det E_x| and F_x.

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::chiral::{ChiralField, Chirality};
use crate::lattice::{DIM, Dir, Site};
use crate::action::sites_touching;
use crate::link_variable::Quat;
use crate::rotation::{im_plaquette, plaquette_derivative};
use crate::vielbein::{EField, Tensor, det, inverse, raised_gradient, raised_norm_squared, weighted_norm_e_derivative};

/// The tensor Im P_{x,mu nu} of all plaquettes at x (zero for plaquettes
/// that vanish at the open boundary).
pub fn im_plaquettes(u: &crate::link_variable::Su2Field, x: Site) -> Tensor<3> {
    let mut im_p = [[Vector3::zeros(); DIM]; DIM];
    for m in 0..DIM {
        for n in m + 1..DIM {
            im_p[m][n] = im_plaquette(u, x, Dir(m), Dir(n));
            im_p[n][m] = -im_p[m][n];
        }
    }
    im_p
}

/// One chirality's curvature squared term at site x.
pub fn curvature_squared_at<C: Chirality>(u: &ChiralField<C>, e: &EField, x: Site, beta: f64) -> f64 {
    beta * det(e, x).abs() * raised_norm_squared(&inverse(e, x), &im_plaquettes(u, x))
}

/// One chirality's curvature squared term summed over all sites.
pub fn curvature_squared<C: Chirality>(u: &ChiralField<C>, e: &EField, beta: f64) -> f64 {
    u.lattice().par_sites().map(|x| curvature_squared_at(u, e, x, beta)).sum::<f64>()
}

/// Force of one chirality's curvature squared term on its own SU(2) link
/// (x, m): derivatives along the step generators e_k.
pub fn curvature_squared_force_rotation<C: Chirality>(
    u: &ChiralField<C>, e: &EField, x: Site, m: Dir, beta: f64,
) -> Vector3<f64> {
    let mut force = Vector3::zeros();
    for y in sites_touching(e, x, m) {
        let g = raised_gradient(&inverse(e, y), &im_plaquettes(u, y));
        // G and Im P are antisymmetric: the pair (q, p) doubles (p, q).
        let weight = 4.0 * beta * det(e, y).abs();
        for p in 0..DIM {
            for q in p + 1..DIM {
                let deriv = plaquette_derivative(u, y, Dir(p), Dir(q), x, m);
                for k in 0..3 {
                    force[k] += weight * g[p][q].dot(&deriv[k].imag());
                }
            }
        }
    }
    force
}

/// Force of one chirality's curvature squared term on the E link (x, m):
/// dS/dE_{x,m,a} as a quaternion with components a = (real, i, j, k).
pub fn curvature_squared_force_e<C: Chirality>(u: &ChiralField<C>, e: &EField, x: Site, m: Dir, beta: f64) -> Quat {
    let d = weighted_norm_e_derivative(e, x, &im_plaquettes(u, x), m);
    Quat::new(d[0], d[1], d[2], d[3]) * beta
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
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        assert_eq!(curvature_squared(&l, &basis_frame(&lat), 1.0), 0.0);
    }

    #[test]
    fn basis_frame_gives_plain_plaquette_sum() {
        // F = 1, det E = 1: the term is sum over ordered pairs of |Im P|^2.
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(7);
        let (l, _, _) = random_fields(&lat, &mut rng);
        let e = basis_frame(&lat);
        let x = Site(4);
        let mut expected = 0.0;
        for m in Dir::ALL {
            for n in Dir::ALL {
                expected += crate::rotation::plaquette(&l, x, m, n).imag().norm_squared();
            }
        }
        assert_relative_eq!(curvature_squared_at(&l, &e, x, 1.0), expected, epsilon = 1e-12);
    }

    #[test]
    fn curvature_squared_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(8);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (l2, r2, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(curvature_squared(&l2, &e2, 1.0), curvature_squared(&l, &e, 1.0), max_relative = 1e-9);
        assert_relative_eq!(curvature_squared(&r2, &e2, 1.0), curvature_squared(&r, &e, 1.0), max_relative = 1e-9);
    }

    #[test]
    fn forces_match_finite_difference() {
        use crate::action::testing::{fd_e, fd_rotation};
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(17);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let beta = 0.7;
        for i in 0..8 {
            let (x, m) = (Site(5 * i), Dir(i % 4));
            let (fl, fr) = (
                curvature_squared_force_rotation(&l, &e, x, m, beta),
                curvature_squared_force_rotation(&r, &e, x, m, beta),
            );
            for k in 0..3 {
                let fd_l = fd_rotation(&l, x, m, k, |l| curvature_squared(l, &e, beta));
                let fd_r = fd_rotation(&r, x, m, k, |r| curvature_squared(r, &e, beta));
                assert_relative_eq!(fl[k], fd_l, epsilon = 1e-5, max_relative = 1e-6);
                assert_relative_eq!(fr[k], fd_r, epsilon = 1e-5, max_relative = 1e-6);
            }
            let (gl, gr) = (curvature_squared_force_e(&l, &e, x, m, beta), curvature_squared_force_e(&r, &e, x, m, beta));
            for a in 0..4 {
                let fd_l = fd_e(&e, x, m, a, |e| curvature_squared(&l, e, beta));
                let fd_r = fd_e(&e, x, m, a, |e| curvature_squared(&r, e, beta));
                assert_relative_eq!(gl.coords[(a + 3) % 4], fd_l, epsilon = 1e-5, max_relative = 1e-6);
                assert_relative_eq!(gr.coords[(a + 3) % 4], fd_r, epsilon = 1e-5, max_relative = 1e-6);
            }
        }
    }
}
