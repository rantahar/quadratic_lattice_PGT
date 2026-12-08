//! The E field (vielbein) and quantities derived from it.
//!
//! E is a general quaternion on each link, E_{x,mu} = E_{x,mu,a} sigma_a,
//! rotating as E -> Lambda_L E Lambda_R†. Quantities that differ between the
//! left and right factors are traits implemented for the chirality tags.

use std::sync::Arc;

use nalgebra::{Matrix4, SVector, Vector3};
use rand::Rng;

use crate::chiral::{Chirality, Left, Right};
use crate::lattice::{Boundary, DIM, Dir, Lattice, Site};
use crate::link_variable::{LinkVariable, Quat, QuatField};

/// The E field: one general quaternion per link.
pub type EField = QuatField;

/// Random E configuration: each link has Gaussian components of width `eps`.
/// Frozen boundary links hold their boundary value.
pub fn random<R: Rng + ?Sized>(lattice: &Arc<Lattice>, rng: &mut R, eps: f64) -> EField {
    EField::from_fn(lattice, |x, m| {
        let q = Quat::random_algebra(rng, eps);
        if lattice.is_frozen(x, m) { boundary_value(lattice, m) } else { q }
    })
}

/// The flat unit frame E_{x,mu} = sigma_mu on every site, with frozen
/// boundary links holding their boundary value.
pub fn flat(lattice: &Arc<Lattice>) -> EField {
    EField::from_fn(lattice, |x, m| if lattice.is_frozen(x, m) { boundary_value(lattice, m) } else { basis(m.0) })
}

/// Value of a frozen E link in direction m: sigma_m for the unit boundary,
/// 0 for the open one.
fn boundary_value(lattice: &Lattice, m: Dir) -> Quat {
    match lattice.boundary() {
        Boundary::Open => Quat::new(0.0, 0.0, 0.0, 0.0),
        Boundary::Unit | Boundary::Periodic => basis(m.0),
    }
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

/// Shape of the frame at x: |det Q_x| = |det E_x| / prod_mu |E_{x,mu}|, the
/// determinant of the frame with every link scaled to unit length. It is 1
/// for orthogonal links and 0 for linearly dependent ones.
pub fn shape(e: &EField, x: Site) -> f64 {
    let lengths: f64 = Dir::ALL.iter().map(|&m| e[(x, m)].norm()).product();
    det(e, x).abs() / lengths
}

/// Mean of sigma = ln|E| over the links that are not frozen.
pub fn mean_log_length(e: &EField) -> f64 {
    let lat = e.lattice();
    let (mut sum, mut n) = (0.0, 0usize);
    for x in lat.sites() {
        for m in Dir::ALL.into_iter().filter(|&m| !lat.is_frozen(x, m)) {
            sum += e[(x, m)].norm().ln();
            n += 1;
        }
    }
    sum / n as f64
}

/// Inverse frame F^mu_{x,a} at x as a matrix with entry (mu, a), so that
/// sum_mu E_{x,mu,a} F^mu_{x,b} = delta_ab.
///
/// Panics if E_x is singular.
pub fn inverse(e: &EField, x: Site) -> Matrix4<f64> {
    frame(e, x).transpose().try_inverse().expect("singular frame E_x")
}

/// A two-index tensor t_{mu nu} whose components are real vectors (Im P as
/// `Vector3`, T as the quaternion coordinates in a `Vector4`).
pub type Tensor<const N: usize> = [[SVector<f64, N>; DIM]; DIM];

/// Contraction w_ab = sum_{mu nu} f1[(mu, a)] f2[(nu, b)] t_{mu nu}, done one
/// index at a time.
fn contract<const N: usize>(f1: &Matrix4<f64>, f2: &Matrix4<f64>, t: &Tensor<N>) -> Tensor<N> {
    let mut half = [[SVector::<f64, N>::zeros(); DIM]; DIM];
    for m in 0..DIM {
        for b in 0..DIM {
            for n in 0..DIM {
                half[m][b] += t[m][n] * f2[(n, b)];
            }
        }
    }
    let mut w = [[SVector::<f64, N>::zeros(); DIM]; DIM];
    for a in 0..DIM {
        for b in 0..DIM {
            for m in 0..DIM {
                w[a][b] += half[m][b] * f1[(m, a)];
            }
        }
    }
    w
}

/// Sum of |.|^2 over all components of a tensor.
fn norm_squared<const N: usize>(t: &Tensor<N>) -> f64 {
    t.iter().flatten().map(|v| v.norm_squared()).sum()
}

/// Sum over a, b of |t_ab|^2, where t_ab = F^mu_a F^nu_b t_{mu nu} is the
/// tensor t with both lattice indexes converted to frame indexes by the
/// inverse frame `f` (from [`inverse`]). The components of t are real
/// vectors, so |.|^2 is the sum of squared components; for a quaternion q
/// this is 1/2 Tr(q q†).
pub fn raised_norm_squared<const N: usize>(f: &Matrix4<f64>, t: &Tensor<N>) -> f64 {
    norm_squared(&contract(f, f, t))
}

/// Gradient of [`raised_norm_squared`] in t at fixed F:
/// G^{mu nu} = sum_ab F^mu_a F^nu_b t_ab, so that
/// d sum_ab |t_ab|^2 = 2 sum_{mu nu} G^{mu nu} . dt_{mu nu}.
pub fn raised_gradient<const N: usize>(f: &Matrix4<f64>, t: &Tensor<N>) -> Tensor<N> {
    let ft = f.transpose();
    contract(&ft, &ft, &contract(f, f, t))
}

/// Derivatives of |det E_x| sum_ab |t_ab|^2 with respect to E_{x,m,a},
/// a = 0..4, at fixed t. E_x enters through |det E_x|, with
/// d|det E| = |det E| F^m_a, and through F, with dF^rho_b = -F^rho_a F^m_b.
pub fn weighted_norm_e_derivative<const N: usize>(e: &EField, x: Site, t: &Tensor<N>, m: Dir) -> [f64; DIM] {
    let f = inverse(e, x);
    let d = det(e, x).abs();
    let w = contract(&f, &f, t);
    let s = norm_squared(&w);
    let mut out = [0.0; DIM];
    for (a, o) in out.iter_mut().enumerate() {
        let df = Matrix4::from_fn(|rho, b| -f[(rho, a)] * f[(m.0, b)]);
        let (w1, w2) = (contract(&df, &f, t), contract(&f, &df, t));
        let mut ds = 0.0;
        for i in 0..DIM {
            for j in 0..DIM {
                ds += 2.0 * w[i][j].dot(&(w1[i][j] + w2[i][j]));
            }
        }
        *o = d * f[(m.0, a)] * s + d * ds;
    }
    out
}

/// Basis quaternion sigma_a: 1, i, j, k for a = 0, 1, 2, 3. The E step adds
/// a quaternion, so the derivative along sigma_a is the a-th component of an
/// E force.
pub fn basis(a: usize) -> Quat {
    let mut c = [0.0; 4];
    c[a] = 1.0;
    Quat::new(c[0], c[1], c[2], c[3])
}

/// Area of a plane spanned by two E links, in the chirality's frame.
pub trait Area: Chirality {
    /// Area spanned by the quaternions a and b: vec(a b†) for L, vec(a† b)
    /// for R. It is bilinear, so its derivative in a or b is the area with
    /// that argument replaced by the direction of change.
    fn area_of(a: Quat, b: Quat) -> Vector3<f64>;

    /// Area of the plane (m, n) at x: vec(E_m E_n†) for L, vec(E_m† E_n) for R.
    fn area(e: &EField, x: Site, m: Dir, n: Dir) -> Vector3<f64> {
        Self::area_of(e[(x, m)], e[(x, n)])
    }
}

impl Area for Left {
    fn area_of(a: Quat, b: Quat) -> Vector3<f64> {
        (a * b.conjugate()).imag()
    }
}

impl Area for Right {
    fn area_of(a: Quat, b: Quat) -> Vector3<f64> {
        (a.conjugate() * b).imag()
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
    fn flat_frame_is_basis_frame() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let (a, b) = (flat(&lat), basis_frame(&lat));
        for x in lat.sites() {
            for m in Dir::ALL {
                assert_eq!(a[(x, m)], b[(x, m)]);
            }
        }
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
