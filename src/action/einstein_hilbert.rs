//! Einstein-Hilbert (Palatini) term S_kappa: the epsilon-contracted gravity term.
//!
//! The gravity term pairs each plane (m, n) with its complementary plane
//! (p, q). Since both the area a_mn and vec(P_pq) are antisymmetric,
//!
//!   (s kappa/2) eps_mnpq a_mn . vec(P_pq)
//!     = 2 s kappa sum_{m<n} eps_{mnpq} a_mn . vec(P_pq),  (p, q) = complement, p < q,
//!
//! where the chirality of the SU(2) field selects the area a
//! ([`Area`], from the E field), the plaquette field (L or R) and the sign s
//! ([`GravitySign`], -1 for L, +1 for R). Sums over sites run in parallel
//! (rayon). Plaquettes that vanish at the open boundary count as zero.

use rayon::prelude::*;

use nalgebra::Vector3;

use crate::action::sites_touching;
use crate::chiral::{ChiralField, Left, Right};
use crate::lattice::{DIM, Dir, Site};
use crate::link_variable::Quat;
use crate::rotation::{im_plaquette, plaquette_derivative};
use crate::vielbein::{Area, EField, basis};

const _: () = assert!(DIM == 4, "the gravity action is 4-dimensional");

/// The six planes (m, n), m < n, with their complementary plane (p, q),
/// p < q, and the sign eps_mnpq.
pub const PLANES: [([Dir; 2], [Dir; 2], f64); 6] = [
    ([Dir(0), Dir(1)], [Dir(2), Dir(3)], 1.0),
    ([Dir(0), Dir(2)], [Dir(1), Dir(3)], -1.0),
    ([Dir(0), Dir(3)], [Dir(1), Dir(2)], 1.0),
    ([Dir(1), Dir(2)], [Dir(0), Dir(3)], 1.0),
    ([Dir(1), Dir(3)], [Dir(0), Dir(2)], -1.0),
    ([Dir(2), Dir(3)], [Dir(0), Dir(1)], 1.0),
];

/// The gravity term's chirality-dependent sign.
pub trait GravitySign: Area {
    /// Sign of this factor's part of S_grav: -1 for L, +1 for R.
    const GRAVITY_SIGN: f64;
}

impl GravitySign for Left {
    const GRAVITY_SIGN: f64 = -1.0;
}

impl GravitySign for Right {
    const GRAVITY_SIGN: f64 = 1.0;
}

/// One chirality's gravity term at site x,
/// 2 s kappa sum_{m<n} eps_{mnpq} a_mn(x) . vec(P_pq(x)).
pub fn gravity_at<C: GravitySign>(u: &ChiralField<C>, e: &EField, x: Site, kappa: f64) -> f64 {
    let mut sum = 0.0;
    for (mn, pq, sign) in PLANES {
        let area = C::area(e, x, mn[0], mn[1]);
        let plaq = im_plaquette(u, x, pq[0], pq[1]);
        sum += sign * area.dot(&plaq);
    }
    2.0 * C::GRAVITY_SIGN * kappa * sum
}

/// One chirality's part of the gravity action, summed over all sites:
/// the L part for an [`LField`](crate::chiral::LField), the R part for an
/// [`RField`](crate::chiral::RField).
pub fn gravity<C: GravitySign>(u: &ChiralField<C>, e: &EField, kappa: f64) -> f64 {
    u.lattice().par_sites().map(|x| gravity_at(u, e, x, kappa)).sum::<f64>()
}

/// Force of one chirality's gravity term on the E link (x, m): dS/dE_{x,m,a}
/// as a quaternion with components a = (real, i, j, k). E_{x,m} enters only
/// the areas at x, and the area is bilinear.
pub fn gravity_force_e<C: GravitySign>(u: &ChiralField<C>, e: &EField, x: Site, m: Dir, kappa: f64) -> Quat {
    let mut grad = [0.0; 4];
    for (mn, pq, sign) in PLANES {
        let plaq = im_plaquette(u, x, pq[0], pq[1]);
        for (a, g) in grad.iter_mut().enumerate() {
            let mut d_area = Vector3::zeros();
            if mn[0] == m {
                d_area += C::area_of(basis(a), e[(x, mn[1])]);
            }
            if mn[1] == m {
                d_area += C::area_of(e[(x, mn[0])], basis(a));
            }
            *g += sign * d_area.dot(&plaq);
        }
    }
    Quat::new(grad[0], grad[1], grad[2], grad[3]) * (2.0 * C::GRAVITY_SIGN * kappa)
}

/// Force of one chirality's gravity term on its own SU(2) link (x, m): the
/// derivatives along the step generators e_k, k = 0, 1, 2. The link enters
/// the plaquettes at the sites in [`sites_touching`].
pub fn gravity_force_rotation<C: GravitySign>(
    u: &ChiralField<C>, e: &EField, x: Site, m: Dir, kappa: f64,
) -> Vector3<f64> {
    let mut force = Vector3::zeros();
    for y in sites_touching(e, x, m) {
        for (mn, pq, sign) in PLANES {
            let area = C::area(e, y, mn[0], mn[1]);
            let deriv = plaquette_derivative(u, y, pq[0], pq[1], x, m);
            for k in 0..3 {
                force[k] += sign * area.dot(&deriv[k].imag());
            }
        }
    }
    force * (2.0 * C::GRAVITY_SIGN * kappa)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chiral::{LField, RField};
    use crate::lattice::Lattice;
    use crate::link_variable::{LinkVariable, Quat, Su2, Su2Field, update};
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    /// Totally antisymmetric symbol, eps_0123 = 1.
    fn levi_civita(i: [Dir; 4]) -> f64 {
        let mut s = 1.0;
        for a in 0..4 {
            for b in a + 1..4 {
                if i[a] == i[b] {
                    return 0.0;
                }
                if i[a] > i[b] {
                    s = -s;
                }
            }
        }
        s
    }

    /// Random SU(2) field: identity moved by one step of size 1 per link.
    fn random_su2(lat: &Arc<Lattice>, rng: &mut StdRng) -> Su2Field {
        Su2Field::from_fn(lat, |_, _| update(Su2::identity(), rng, 1.0))
    }

    /// Random E field with Gaussian components.
    fn random_e(lat: &Arc<Lattice>, rng: &mut StdRng) -> EField {
        EField::from_fn(lat, |_, _| Quat::random_algebra(rng, 1.0))
    }

    /// Random SU(2) gauge transformation, one element per site.
    fn random_gauge(lat: &Lattice, rng: &mut StdRng) -> Vec<Su2> {
        lat.sites().map(|_| update(Su2::identity(), rng, 1.0)).collect()
    }

    /// Gravity term at site x from the unreduced sum over all four indices.
    fn full_epsilon_at<C: GravitySign>(u: &ChiralField<C>, e: &EField, x: Site) -> f64 {
        let mut sum = 0.0;
        for m in Dir::ALL {
            for n in Dir::ALL {
                for p in Dir::ALL {
                    for q in Dir::ALL {
                        let eps = levi_civita([m, n, p, q]);
                        if eps != 0.0 {
                            let plaq = crate::rotation::plaquette(u, x, p, q).imag();
                            sum += eps * C::area(e, x, m, n).dot(&plaq);
                        }
                    }
                }
            }
        }
        sum
    }

    /// Gravity term from the unreduced sum over all four indices.
    fn full_epsilon_sum<C: GravitySign>(u: &ChiralField<C>, e: &EField, kappa: f64) -> f64 {
        let full: f64 = u.lattice().sites().map(|x| full_epsilon_at(u, e, x)).sum();
        C::GRAVITY_SIGN * kappa / 2.0 * full
    }

    #[test]
    fn planes_signs_match_levi_civita() {
        for (mn, pq, sign) in PLANES {
            assert_eq!(sign, levi_civita([mn[0], mn[1], pq[0], pq[1]]));
        }
    }

    #[test]
    fn gravity_vanishes_for_identity_links() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(3);
        let e = random_e(&lat, &mut rng);
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        let r = RField::new(Su2Field::filled(&lat, Su2::identity()));
        assert_relative_eq!(gravity(&l, &e, 1.0), 0.0);
        assert_relative_eq!(gravity(&r, &e, 1.0), 0.0);
    }

    #[test]
    fn gravity_matches_full_epsilon_sum() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(4);
        let l = LField::new(random_su2(&lat, &mut rng));
        let r = RField::new(random_su2(&lat, &mut rng));
        let e = random_e(&lat, &mut rng);
        let kappa = 0.7;
        assert_relative_eq!(gravity(&l, &e, kappa), full_epsilon_sum(&l, &e, kappa), epsilon = 1e-10);
        assert_relative_eq!(gravity(&r, &e, kappa), full_epsilon_sum(&r, &e, kappa), epsilon = 1e-10);
    }

    #[test]
    fn gravity_is_gauge_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(5);
        let l = LField::new(random_su2(&lat, &mut rng));
        let r = RField::new(random_su2(&lat, &mut rng));
        let e = random_e(&lat, &mut rng);
        let h_l = random_gauge(&lat, &mut rng);
        let h_r = random_gauge(&lat, &mut rng);
        let l2 = LField::new(Su2Field::from_fn(&lat, |x, m| {
            h_l[x.0] * l[(x, m)] * h_l[lat.up(x, m).0].inverse()
        }));
        let r2 = RField::new(Su2Field::from_fn(&lat, |x, m| {
            h_r[x.0] * r[(x, m)] * h_r[lat.up(x, m).0].inverse()
        }));
        let e2 = EField::from_fn(&lat, |x, m| {
            *h_l[x.0].quaternion() * e[(x, m)] * h_r[x.0].quaternion().conjugate()
        });
        assert_relative_eq!(gravity(&l2, &e2, 1.0), gravity(&l, &e, 1.0), epsilon = 1e-10);
        assert_relative_eq!(gravity(&r2, &e2, 1.0), gravity(&r, &e, 1.0), epsilon = 1e-10);
    }

    #[test]
    fn forces_match_finite_difference() {
        use crate::action::testing::{fd_e, fd_rotation};
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(16);
        let l = LField::new(random_su2(&lat, &mut rng));
        let r = RField::new(random_su2(&lat, &mut rng));
        let e = random_e(&lat, &mut rng);
        let kappa = 0.7;
        for i in 0..8 {
            let (x, m) = (Site(5 * i), Dir(i % 4));
            let (fl, fr) = (gravity_force_rotation(&l, &e, x, m, kappa), gravity_force_rotation(&r, &e, x, m, kappa));
            for k in 0..3 {
                let fd_l = fd_rotation(&l, x, m, k, |l| gravity(l, &e, kappa));
                let fd_r = fd_rotation(&r, x, m, k, |r| gravity(r, &e, kappa));
                assert_relative_eq!(fl[k], fd_l, epsilon = 1e-6, max_relative = 1e-6);
                assert_relative_eq!(fr[k], fd_r, epsilon = 1e-6, max_relative = 1e-6);
            }
            let (gl, gr) = (gravity_force_e(&l, &e, x, m, kappa), gravity_force_e(&r, &e, x, m, kappa));
            for a in 0..4 {
                let fd_l = fd_e(&e, x, m, a, |e| gravity(&l, e, kappa));
                let fd_r = fd_e(&e, x, m, a, |e| gravity(&r, e, kappa));
                assert_relative_eq!(gl.coords[(a + 3) % 4], fd_l, epsilon = 1e-6, max_relative = 1e-6);
                assert_relative_eq!(gr.coords[(a + 3) % 4], fd_r, epsilon = 1e-6, max_relative = 1e-6);
            }
        }
    }
}
