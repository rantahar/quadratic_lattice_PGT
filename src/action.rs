//! Action terms: plaquettes and the epsilon-contracted gravity term.
//!
//! The gravity term pairs each plane (m, n) with its complementary plane
//! (p, q). Since both the area a_mn and vec(P_pq) are antisymmetric,
//!
//!   (s kappa/2) eps_mnpq a_mn . vec(P_pq)
//!     = 2 s kappa sum_{m<n} eps_{mnpq} a_mn . vec(P_pq),  (p, q) = complement, p < q,
//!
//! where the area a, the plaquette field and the sign s (-1 for L, +1 for R)
//! come from the chirality of the SU(2) field. Sums over sites run in
//! parallel (rayon).

use rayon::prelude::*;

use crate::chiral::{ChiralField, Chirality};
use crate::lattice::{DIM, Dir, Site};
use crate::link_variable::{QuatField, Su2, Su2Field};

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

/// Plaquette U_pq(x) = U_p(x) U_q(x+p) U_p(x+q)† U_q(x)† of an SU(2) field.
pub fn plaquette(u: &Su2Field, x: Site, p: Dir, q: Dir) -> Su2 {
    let lat = u.lattice();
    u[(x, p)] * u[(lat.up(x, p), q)] * u[(lat.up(x, q), p)].inverse() * u[(x, q)].inverse()
}

/// One chirality's gravity term at site x,
/// 2 s kappa sum_{m<n} eps_{mnpq} a_mn(x) . vec(P_pq(x)).
pub fn gravity_at<C: Chirality>(u: &ChiralField<C>, e: &QuatField, x: Site, kappa: f64) -> f64 {
    let mut sum = 0.0;
    for (mn, pq, sign) in PLANES {
        let area = C::area(e, x, mn[0], mn[1]);
        let plaq = plaquette(u, x, pq[0], pq[1]).imag();
        sum += sign * area.dot(&plaq);
    }
    2.0 * C::GRAVITY_SIGN * kappa * sum
}

/// One chirality's part of the gravity action, summed over all sites:
/// the L part for an [`LField`](crate::chiral::LField), the R part for an
/// [`RField`](crate::chiral::RField).
pub fn gravity<C: Chirality>(u: &ChiralField<C>, e: &QuatField, kappa: f64) -> f64 {
    u.lattice().par_sites().map(|x| gravity_at(u, e, x, kappa)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chiral::{LField, RField};
    use crate::lattice::Lattice;
    use crate::link_variable::{LinkVariable, Quat, update};
    use approx::assert_relative_eq;
    use nalgebra::Vector3;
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
    fn random_e(lat: &Arc<Lattice>, rng: &mut StdRng) -> QuatField {
        QuatField::from_fn(lat, |_, _| Quat::random_algebra(rng, 1.0))
    }

    /// Random SU(2) gauge transformation, one element per site.
    fn random_gauge(lat: &Lattice, rng: &mut StdRng) -> Vec<Su2> {
        lat.sites().map(|_| update(Su2::identity(), rng, 1.0)).collect()
    }

    /// Gravity term at site x from the unreduced sum over all four indices.
    fn full_epsilon_at<C: Chirality>(u: &ChiralField<C>, e: &QuatField, x: Site) -> f64 {
        let mut sum = 0.0;
        for m in Dir::ALL {
            for n in Dir::ALL {
                for p in Dir::ALL {
                    for q in Dir::ALL {
                        let eps = levi_civita([m, n, p, q]);
                        if eps != 0.0 {
                            let plaq = plaquette(u, x, p, q).imag();
                            sum += eps * C::area(e, x, m, n).dot(&plaq);
                        }
                    }
                }
            }
        }
        sum
    }

    /// Gravity term from the unreduced sum over all four indices.
    fn full_epsilon_sum<C: Chirality>(u: &ChiralField<C>, e: &QuatField, kappa: f64) -> f64 {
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
    fn plaquette_of_single_link_excitation() {
        let lat = Arc::new(Lattice::cubic(3));
        let x0 = lat.index([1, 1, 1, 1]);
        let q = Su2::from_scaled_axis(Vector3::new(0.2, -0.4, 0.3));
        let mut l = Su2Field::filled(&lat, Su2::identity());
        l[(x0, Dir(2))] = q;
        assert_relative_eq!(plaquette(&l, x0, Dir(2), Dir(3)), q, epsilon = 1e-15);
        assert_relative_eq!(plaquette(&l, x0, Dir(0), Dir(2)), q.inverse(), epsilon = 1e-15);
        assert_relative_eq!(plaquette(&l, lat.down(x0, Dir(0)), Dir(0), Dir(2)), q, epsilon = 1e-15);
        assert_relative_eq!(plaquette(&l, x0, Dir(0), Dir(1)), Su2::identity());
    }

    #[test]
    fn gravity_vanishes_for_identity_links() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(3);
        let e = random_e(&lat, &mut rng);
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        let r = RField::new(Su2Field::filled(&lat, Su2::identity()));
        assert_relative_eq!(gravity(&l, &e, 1.0), 0.0);
        assert_relative_eq!(gravity(&r, &e, 1.0), 0.0);
    }

    #[test]
    fn gravity_matches_full_epsilon_sum() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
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
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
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
        let e2 = QuatField::from_fn(&lat, |x, m| {
            *h_l[x.0].quaternion() * e[(x, m)] * h_r[x.0].quaternion().conjugate()
        });
        assert_relative_eq!(gravity(&l2, &e2, 1.0), gravity(&l, &e, 1.0), epsilon = 1e-10);
        assert_relative_eq!(gravity(&r2, &e2, 1.0), gravity(&r, &e, 1.0), epsilon = 1e-10);
    }
}
