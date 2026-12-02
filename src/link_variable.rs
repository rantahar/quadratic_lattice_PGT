//! Link variables: group elements with random algebra steps for Metropolis.
//!
//! The trait [`LinkVariable`] is the common interface of the three link
//! fields. L and R are SU(2) elements (`UnitQuaternion<f64>`, algebra
//! `Vector3<f64>`, steps compose by left multiplication with exp(a)). E is an
//! element of the translation group R^4 (`Quaternion<f64>`, algebra R^4 as a
//! `Quaternion<f64>`, steps compose by addition).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::lattice::{DIM, Lattice, LinkField};

/// A link variable that Metropolis can update: a group element with a
/// random step generated from its algebra.
pub trait LinkVariable: Copy {
    /// Algebra element: `Vector3` for SU(2), `Quaternion` (R^4) for E.
    type Algebra;

    /// Random algebra element with independent standard Gaussian components
    /// scaled by `eps`. The distribution is symmetric under a -> -a.
    fn random_algebra<R: Rng + ?Sized>(rng: &mut R, eps: f64) -> Self::Algebra;

    /// Apply the step: exp(a) * self for SU(2), self + a for E.
    fn step(self, a: &Self::Algebra) -> Self;

    /// Project back onto the group: renormalize for SU(2), identity for E.
    fn project(self) -> Self;
}

/// Standard Gaussian sample.
fn gaussian<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    StandardNormal.sample(rng)
}

impl LinkVariable for UnitQuaternion<f64> {
    type Algebra = Vector3<f64>;

    fn random_algebra<R: Rng + ?Sized>(rng: &mut R, eps: f64) -> Vector3<f64> {
        Vector3::new(gaussian(rng), gaussian(rng), gaussian(rng)) * eps
    }

    /// exp(a) = (cos(|a|/2), sin(|a|/2) a/|a|), multiplied from the left.
    fn step(self, a: &Vector3<f64>) -> Self {
        UnitQuaternion::from_scaled_axis(*a) * self
    }

    fn project(mut self) -> Self {
        self.renormalize();
        self
    }
}

impl LinkVariable for Quaternion<f64> {
    type Algebra = Quaternion<f64>;

    fn random_algebra<R: Rng + ?Sized>(rng: &mut R, eps: f64) -> Quaternion<f64> {
        Quaternion::new(gaussian(rng), gaussian(rng), gaussian(rng), gaussian(rng)) * eps
    }

    fn step(self, a: &Quaternion<f64>) -> Self {
        self + a
    }

    fn project(self) -> Self {
        self
    }
}

/// Random update of one link variable: draw a step of size `eps` and apply it.
pub fn update<T: LinkVariable, R: Rng + ?Sized>(u: T, rng: &mut R, eps: f64) -> T {
    u.step(&T::random_algebra(rng, eps))
}

/// Project every link of `field` back onto its group, removing accumulated
/// rounding errors.
pub fn project_field<T: LinkVariable>(lattice: &Lattice, field: &mut LinkField<T>) {
    for x in lattice.sites() {
        for m in 0..DIM {
            field[(x, m)] = field[(x, m)].project();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn su2_step_with_zero_is_identity() {
        let u = UnitQuaternion::from_scaled_axis(Vector3::new(0.3, -0.2, 0.7));
        assert_relative_eq!(u.step(&Vector3::zeros()), u, epsilon = 1e-15);
    }

    #[test]
    fn su2_step_uses_half_angle() {
        let theta = 0.8;
        let q = UnitQuaternion::identity().step(&Vector3::new(0.0, 0.0, theta));
        assert_relative_eq!(q.w, (theta / 2.0).cos(), epsilon = 1e-15);
        assert_relative_eq!(q.k, (theta / 2.0).sin(), epsilon = 1e-15);
        assert_relative_eq!(q.i, 0.0);
        assert_relative_eq!(q.j, 0.0);
    }

    #[test]
    fn su2_step_multiplies_from_left() {
        let u = UnitQuaternion::from_scaled_axis(Vector3::new(0.1, 0.4, -0.3));
        let a = Vector3::new(-0.5, 0.2, 0.6);
        let expected = UnitQuaternion::from_scaled_axis(a) * u;
        assert_relative_eq!(u.step(&a), expected, epsilon = 1e-15);
    }

    #[test]
    fn su2_update_keeps_unit_norm() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut u = UnitQuaternion::identity();
        for _ in 0..1000 {
            u = update(u, &mut rng, 0.5);
        }
        assert_relative_eq!(u.quaternion().norm(), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn su2_project_restores_unit_norm() {
        let q = Quaternion::new(0.5, -0.1, 0.3, 0.8);
        let u = UnitQuaternion::new_unchecked(q).project();
        assert_relative_eq!(u.quaternion().norm(), 1.0, epsilon = 1e-15);
        assert_relative_eq!(*u.quaternion(), q / q.norm(), epsilon = 1e-15);
    }

    #[test]
    fn random_algebra_with_zero_eps_is_zero() {
        let mut rng = StdRng::seed_from_u64(2);
        let a = UnitQuaternion::<f64>::random_algebra(&mut rng, 0.0);
        assert_eq!(a, Vector3::zeros());
        let b = Quaternion::<f64>::random_algebra(&mut rng, 0.0);
        assert_eq!(b, Quaternion::new(0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn translation_step_adds_componentwise() {
        let e = Quaternion::new(1.0, 2.0, 3.0, 4.0);
        let a = Quaternion::new(0.5, -1.0, 0.25, 2.0);
        assert_eq!(e.step(&a), Quaternion::new(1.5, 1.0, 3.25, 6.0));
    }

    #[test]
    fn translation_project_is_identity() {
        let e = Quaternion::new(1.0, -2.0, 3.0, 0.5);
        assert_eq!(e.project(), e);
    }

    #[test]
    fn project_field_normalizes_every_link() {
        let lattice = Lattice::cubic(2);
        let q = Quaternion::new(1.0, 2.0, -1.0, 0.5);
        let mut field = LinkField::filled(&lattice, UnitQuaternion::new_unchecked(q));
        project_field(&lattice, &mut field);
        for x in lattice.sites() {
            for m in 0..DIM {
                assert_relative_eq!(field[(x, m)].quaternion().norm(), 1.0, epsilon = 1e-15);
            }
        }
    }
}
