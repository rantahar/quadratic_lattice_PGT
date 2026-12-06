//! The E field (vielbein) and quantities derived from it.
//!
//! E is a general quaternion on each link, E_{x,mu} = E_{x,mu,a} sigma_a,
//! rotating as E -> Lambda_L E Lambda_R†. Quantities that differ between the
//! left and right factors are traits implemented for the chirality tags.

use std::sync::Arc;

use nalgebra::{Matrix4, SVector, Vector3};
use rand::Rng;

use crate::chiral::{Chirality, Left, Right};
use crate::lattice::{DIM, Dir, Lattice, Site};
use crate::link_variable::{LinkVariable, Quat, QuatField};

/// The E field: one general quaternion per link.
pub type EField = QuatField;

/// Random E configuration: each link has Gaussian components of width `eps`.
pub fn random<R: Rng + ?Sized>(lattice: &Arc<Lattice>, rng: &mut R, eps: f64) -> EField {
    EField::from_fn(lattice, |_, _| Quat::random_algebra(rng, eps))
}

/// Frame matrix at x: entry (mu, a) is E_{x,mu,a}, the component of E_{x,mu}
/// along sigma_a (a = 0 the real part, a = 1, 2, 3 the i, j, k parts).
fn frame(e: &EField, x: Site) -> Matrix4<f64> {
    Matrix4::from_fn(|m, a| {
        let q = e[(x, Dir(m))];
        [q.w, q.i, q.j, q.k][a]
    })
}

/// Determinant det E_x of the frame at x, the volume of the cell at x.
pub fn det(e: &EField, x: Site) -> f64 {
    frame(e, x).determinant()
}

/// Volume of the lattice, sum_x |det E_x|.
pub fn volume(e: &EField) -> f64 {
    e.lattice().sites().map(|x| det(e, x).abs()).sum()
}

/// Inverse frame F^mu_{x,a} at x as a matrix with entry (mu, a), so that
/// sum_mu E_{x,mu,a} F^mu_{x,b} = delta_ab.
///
/// Panics if E_x is singular.
pub fn inverse(e: &EField, x: Site) -> Matrix4<f64> {
    frame(e, x).transpose().try_inverse().expect("singular frame E_x")
}

/// Sum over a, b of |t_ab|^2, where t_ab = F^mu_a F^nu_b t_{mu nu} is the
/// tensor t with both lattice indexes converted to frame indexes by the
/// inverse frame `f` (from [`inverse`]). The components of t are real
/// vectors, so |.|^2 is the sum of squared components; for a quaternion q
/// this is 1/2 Tr(q q†).
pub fn raised_norm_squared<const N: usize>(
    f: &Matrix4<f64>,
    t: &[[SVector<f64, N>; DIM]; DIM],
) -> f64 {
    let mut sum = 0.0;
    for a in 0..DIM {
        for b in 0..DIM {
            let mut t_ab = SVector::<f64, N>::zeros();
            for m in 0..DIM {
                for n in 0..DIM {
                    t_ab += t[m][n] * (f[(m, a)] * f[(n, b)]);
                }
            }
            sum += t_ab.norm_squared();
        }
    }
    sum
}

/// Area of a plane spanned by two E links, in the chirality's frame.
pub trait Area: Chirality {
    /// Area of the plane (m, n) at x: vec(E_m E_n†) for L, vec(E_m† E_n) for R.
    fn area(e: &EField, x: Site, m: Dir, n: Dir) -> Vector3<f64>;
}

impl Area for Left {
    fn area(e: &EField, x: Site, m: Dir, n: Dir) -> Vector3<f64> {
        (e[(x, m)] * e[(x, n)].conjugate()).imag()
    }
}

impl Area for Right {
    fn area(e: &EField, x: Site, m: Dir, n: Dir) -> Vector3<f64> {
        (e[(x, m)].conjugate() * e[(x, n)]).imag()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// E field with the basis frame E_0 = 1, E_1 = i, E_2 = j, E_3 = k.
    fn basis_frame(lat: &Arc<Lattice>) -> EField {
        let basis = [
            Quat::new(1.0, 0.0, 0.0, 0.0),
            Quat::new(0.0, 1.0, 0.0, 0.0),
            Quat::new(0.0, 0.0, 1.0, 0.0),
            Quat::new(0.0, 0.0, 0.0, 1.0),
        ];
        EField::from_fn(lat, |_, m| basis[m.0])
    }

    #[test]
    fn basis_frame_has_unit_det_and_inverse() {
        let lat = Arc::new(Lattice::cubic(1));
        let e = basis_frame(&lat);
        assert_eq!(det(&e, Site(0)), 1.0);
        assert_eq!(inverse(&e, Site(0)), Matrix4::identity());
    }

    #[test]
    fn inverse_inverts_random_frame() {
        let lat = Arc::new(Lattice::cubic(2));
        let mut rng = StdRng::seed_from_u64(1);
        let e = random(&lat, &mut rng, 1.0);
        let x = Site(5);
        let f = inverse(&e, x);
        // sum_mu E_{mu a} F^mu_b = delta_ab
        let ef = frame(&e, x).transpose() * f;
        assert_relative_eq!(ef, Matrix4::identity(), epsilon = 1e-10);
    }

    #[test]
    fn scaled_frame_scales_det_and_raised_norm() {
        // E = 2 * basis: det = 16, F = 1/2, so |t_ab|^2 picks up (1/2)^4.
        let lat = Arc::new(Lattice::cubic(1));
        let e = EField::from_fn(&lat, |x, m| basis_frame(&lat)[(x, m)] * 2.0);
        assert_relative_eq!(det(&e, Site(0)), 16.0);
        let f = inverse(&e, Site(0));
        let mut t = [[Vector3::zeros(); DIM]; DIM];
        t[0][1] = Vector3::new(1.0, 2.0, 0.0);
        t[1][0] = -t[0][1];
        assert_relative_eq!(raised_norm_squared(&f, &t), 2.0 * 5.0 / 16.0, epsilon = 1e-12);
    }

    #[test]
    fn left_area_of_basis_frame() {
        let lat = Arc::new(Lattice::cubic(1));
        let e = basis_frame(&lat);
        // 1 (-i) = -i, i (-j) = -k
        assert_eq!(Left::area(&e, Site(0), Dir(0), Dir(1)), Vector3::new(-1.0, 0.0, 0.0));
        assert_eq!(Left::area(&e, Site(0), Dir(1), Dir(2)), Vector3::new(0.0, 0.0, -1.0));
    }

    #[test]
    fn right_area_of_basis_frame() {
        let lat = Arc::new(Lattice::cubic(1));
        let e = basis_frame(&lat);
        // 1 i = i, (-i) j = -k
        assert_eq!(Right::area(&e, Site(0), Dir(0), Dir(1)), Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(Right::area(&e, Site(0), Dir(1), Dir(2)), Vector3::new(0.0, 0.0, -1.0));
    }
}
