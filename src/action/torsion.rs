//! Torsion term S_gamma = gamma sum_x |det E_x| sum_{a,b} 1/2 Tr(T_{x,ab} T_{x,ab}†).
//!
//! The torsion is the plaquette of translations, the E links transported
//! around the (mu, nu) square,
//!
//!   T_{x,mu nu} = E_{x,mu} + L_{x mu} E_{x+mu,nu} R_{x mu}†
//!               - E_{x,nu} - L_{x nu} E_{x+nu,mu} R_{x nu}†,
//!
//! and T_{x,ab} = F^mu_{x,a} F^nu_{x,b} T_{x,mu nu}. The sum runs over all a, b.
//!
//! Forces: with G the gradient of the raised square ([`raised_gradient`]),
//! dS_x = 2 gamma |det E_x| sum_{mu nu} G^{mu nu} . dT_{mu nu}. An L or R
//! link (x, m) enters only T_{x,m nu}, through Q = L_{xm} E_{x+m,nu} R_{xm}†,
//! with dQ = (e_k/2) Q for L and -Q (e_k/2) for R. The E link (x, m) enters
//! T_x directly and through |det E_x| and F_x, and T_{x-nu, nu m} as the
//! transported E.

use nalgebra::{Vector3, Vector4};
use rayon::prelude::*;

use crate::chiral::{LField, RField};
use crate::lattice::{DIM, Dir, Site};
use crate::link_variable::Quat;
use crate::vielbein::{EField, Tensor, basis, det, inverse, raised_gradient, raised_norm_squared, weighted_norm_e_derivative};

/// Torsion T_{x,mu nu} of the (m, n) square at x.
pub fn torsion_plaquette(l: &LField, r: &RField, e: &EField, x: Site, m: Dir, n: Dir) -> Quat {
    let lat = e.lattice();
    let transported = |a: Dir, b: Dir| -> Quat {
        *l[(x, a)].quaternion() * e[(lat.up(x, a), b)] * r[(x, a)].quaternion().conjugate()
    };
    e[(x, m)] + transported(m, n) - e[(x, n)] - transported(n, m)
}

/// The tensor T_{x,mu nu} at x, as quaternion coordinates.
pub fn torsion_tensor(l: &LField, r: &RField, e: &EField, x: Site) -> Tensor<4> {
    let mut t = [[Vector4::zeros(); DIM]; DIM];
    for m in 0..DIM {
        for n in m + 1..DIM {
            t[m][n] = torsion_plaquette(l, r, e, x, Dir(m), Dir(n)).coords;
            t[n][m] = -t[m][n];
        }
    }
    t
}

/// Torsion term at site x.
pub fn torsion_at(l: &LField, r: &RField, e: &EField, x: Site, gamma: f64) -> f64 {
    gamma * det(e, x).abs() * raised_norm_squared(&inverse(e, x), &torsion_tensor(l, r, e, x))
}

/// Torsion term summed over all sites.
pub fn torsion(l: &LField, r: &RField, e: &EField, gamma: f64) -> f64 {
    e.lattice().par_sites().map(|x| torsion_at(l, r, e, x, gamma)).sum::<f64>()
}

/// Which rotation field a torsion force is for.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    L,
    R,
}

/// Force of the torsion term on the L or R link (x, m).
fn rotation_force(side: Side, l: &LField, r: &RField, e: &EField, x: Site, m: Dir, gamma: f64) -> Vector3<f64> {
    let lat = e.lattice();
    let g = raised_gradient(&inverse(e, x), &torsion_tensor(l, r, e, x));
    // T and G are antisymmetric: (n, m) doubles (m, n).
    let weight = 4.0 * gamma * det(e, x).abs();
    let (lq, rq) = (*l[(x, m)].quaternion(), *r[(x, m)].quaternion());
    let mut force = Vector3::zeros();
    for n in Dir::ALL.into_iter().filter(|&n| n != m) {
        let q = lq * e[(lat.up(x, m), n)] * rq.conjugate();
        for k in 0..3 {
            let mut v = Vector3::zeros();
            v[k] = 0.5;
            let generator = Quat::from_imag(v);
            let dq = if side == Side::L { generator * q } else { -(q * generator) };
            force[k] += weight * g[m.0][n.0].dot(&dq.coords);
        }
    }
    force
}

/// Force of the torsion term on the L link (x, m): derivatives along the
/// step generators e_k.
pub fn torsion_force_l(l: &LField, r: &RField, e: &EField, x: Site, m: Dir, gamma: f64) -> Vector3<f64> {
    rotation_force(Side::L, l, r, e, x, m, gamma)
}

/// Force of the torsion term on the R link (x, m): derivatives along the
/// step generators e_k.
pub fn torsion_force_r(l: &LField, r: &RField, e: &EField, x: Site, m: Dir, gamma: f64) -> Vector3<f64> {
    rotation_force(Side::R, l, r, e, x, m, gamma)
}

/// Force of the torsion term on the E link (x, m): dS/dE_{x,m,a} as a
/// quaternion with components a = (real, i, j, k).
pub fn torsion_force_e(l: &LField, r: &RField, e: &EField, x: Site, m: Dir, gamma: f64) -> Quat {
    let lat = e.lattice();
    // Site x: |det E_x| and F_x at fixed T, then T_{x,m n} = E_{x,m} + ...
    let t = torsion_tensor(l, r, e, x);
    let mut grad = weighted_norm_e_derivative(e, x, &t, m);
    let g = raised_gradient(&inverse(e, x), &t);
    let weight = 4.0 * det(e, x).abs();
    for n in Dir::ALL.into_iter().filter(|&n| n != m) {
        for (a, gr) in grad.iter_mut().enumerate() {
            *gr += weight * g[m.0][n.0].dot(&basis(a).coords);
        }
    }
    // Sites y = x - n: T_{y, n m} contains L_{y n} E_{x,m} R_{y n}†. The
    // ghost sites of the open boundary are not in the action.
    for n in Dir::ALL.into_iter().filter(|&n| n != m) {
        let y = lat.down(x, n);
        if !lat.in_action(y) {
            continue;
        }
        let g = raised_gradient(&inverse(e, y), &torsion_tensor(l, r, e, y));
        let weight = 4.0 * det(e, y).abs();
        let (lq, rq) = (*l[(y, n)].quaternion(), *r[(y, n)].quaternion());
        for (a, gr) in grad.iter_mut().enumerate() {
            *gr += weight * g[n.0][m.0].dot(&(lq * basis(a) * rq.conjugate()).coords);
        }
    }
    Quat::new(grad[0], grad[1], grad[2], grad[3]) * gamma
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
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        let r = RField::new(Su2Field::filled(&lat, Su2::identity()));
        assert_eq!(torsion(&l, &r, &basis_frame(&lat), 1.0), 0.0);
    }

    #[test]
    fn torsion_plaquette_is_antisymmetric() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(9);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let t01 = torsion_plaquette(&l, &r, &e, Site(2), Dir(0), Dir(1));
        let t10 = torsion_plaquette(&l, &r, &e, Site(2), Dir(1), Dir(0));
        assert_relative_eq!(t01, -t10, epsilon = 1e-12);
    }

    #[test]
    fn torsion_is_rotation_invariant() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(10);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let (l2, r2, e2) = rotate(&l, &r, &e, &mut rng);
        assert_relative_eq!(torsion(&l2, &r2, &e2, 1.0), torsion(&l, &r, &e, 1.0), max_relative = 1e-9);
    }

    #[test]
    fn forces_match_finite_difference() {
        use crate::action::testing::{fd_e, fd_rotation};
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(18);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let gamma = 0.7;
        // Only the sites containing the link: the full sum is large and its
        // rounding error swamps the finite difference.
        let local = |l: &LField, r: &RField, e: &EField, x: Site, m: Dir| -> f64 {
            crate::action::sites_touching(e, x, m).into_iter().map(|y| torsion_at(l, r, e, y, gamma)).sum()
        };
        for i in 0..8 {
            let (x, m) = (Site(5 * i), Dir(i % 4));
            let (fl, fr) = (torsion_force_l(&l, &r, &e, x, m, gamma), torsion_force_r(&l, &r, &e, x, m, gamma));
            for k in 0..3 {
                let fd_l = fd_rotation(&l, x, m, k, |l| local(l, &r, &e, x, m));
                let fd_r = fd_rotation(&r, x, m, k, |r| local(&l, r, &e, x, m));
                assert_relative_eq!(fl[k], fd_l, epsilon = 1e-5, max_relative = 1e-6);
                assert_relative_eq!(fr[k], fd_r, epsilon = 1e-5, max_relative = 1e-6);
            }
            let fe = torsion_force_e(&l, &r, &e, x, m, gamma);
            for a in 0..4 {
                let fd = fd_e(&e, x, m, a, |e| local(&l, &r, e, x, m));
                assert_relative_eq!(fe.coords[(a + 3) % 4], fd, epsilon = 1e-5, max_relative = 1e-6);
            }
        }
    }
}
