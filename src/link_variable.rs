//! Link variables: group elements with random algebra steps for Metropolis.
//!
//! The trait [`LinkVariable`] is the common interface of the three link
//! fields. L and R are SU(2) elements (`UnitQuaternion<f64>`, algebra
//! `Vector3<f64>`, steps compose by left multiplication with exp(a)). E is an
//! element of the translation group R^4 (`Quat`, algebra R^4 as a
//! `Quat`, steps compose by addition).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::lattice::{Dir, LinkField};

/// An SU(2) element: a unit quaternion.
pub type Su2 = UnitQuaternion<f64>;

/// An SU(2) value on every link of a lattice.
pub type Su2Field = LinkField<Su2>;

/// A general quaternion (the E field's element type).
pub type Quat = Quaternion<f64>;

/// A general quaternion on every link of a lattice.
pub type QuatField = LinkField<Quat>;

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

impl LinkVariable for Su2 {
    type Algebra = Vector3<f64>;

    fn random_algebra<R: Rng + ?Sized>(rng: &mut R, eps: f64) -> Vector3<f64> {
        Vector3::new(gaussian(rng), gaussian(rng), gaussian(rng)) * eps
    }

    /// exp(a) = (cos(|a|/2), sin(|a|/2) a/|a|), multiplied from the left.
    fn step(self, a: &Vector3<f64>) -> Self {
        Su2::from_scaled_axis(*a) * self
    }

    fn project(mut self) -> Self {
        self.renormalize();
        self
    }
}

impl LinkVariable for Quat {
    type Algebra = Quat;

    fn random_algebra<R: Rng + ?Sized>(rng: &mut R, eps: f64) -> Quat {
        Quat::new(gaussian(rng), gaussian(rng), gaussian(rng), gaussian(rng)) * eps
    }

    fn step(self, a: &Quat) -> Self {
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
pub fn project_field<T: LinkVariable>(field: &mut LinkField<T>) {
    for x in field.lattice().sites() {
        for m in Dir::ALL {
            field[(x, m)] = field[(x, m)].project();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use std::sync::Arc;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn su2_step_with_zero_is_identity() {
        let u = Su2::from_scaled_axis(Vector3::new(0.3, -0.2, 0.7));
        assert_relative_eq!(u.step(&Vector3::zeros()), u, epsilon = 1e-15);
    }

    #[test]
    fn su2_step_uses_half_angle() {
        let theta = 0.8;
        let q = Su2::identity().step(&Vector3::new(0.0, 0.0, theta));
        assert_relative_eq!(q.w, (theta / 2.0).cos(), epsilon = 1e-15);
        assert_relative_eq!(q.k, (theta / 2.0).sin(), epsilon = 1e-15);
        assert_relative_eq!(q.i, 0.0);
        assert_relative_eq!(q.j, 0.0);
    }

    #[test]
    fn su2_step_multiplies_from_left() {
        let u = Su2::from_scaled_axis(Vector3::new(0.1, 0.4, -0.3));
        let a = Vector3::new(-0.5, 0.2, 0.6);
        let expected = Su2::from_scaled_axis(a) * u;
        assert_relative_eq!(u.step(&a), expected, epsilon = 1e-15);
    }

    #[test]
    fn su2_update_keeps_unit_norm() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut u = Su2::identity();
        for _ in 0..1000 {
            u = update(u, &mut rng, 0.5);
        }
        assert_relative_eq!(u.quaternion().norm(), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn su2_project_restores_unit_norm() {
        let q = Quat::new(0.5, -0.1, 0.3, 0.8);
        let u = Su2::new_unchecked(q).project();
        assert_relative_eq!(u.quaternion().norm(), 1.0, epsilon = 1e-15);
        assert_relative_eq!(*u.quaternion(), q / q.norm(), epsilon = 1e-15);
    }

    #[test]
    fn random_algebra_with_zero_eps_is_zero() {
        let mut rng = StdRng::seed_from_u64(2);
        let a = Su2::random_algebra(&mut rng, 0.0);
        assert_eq!(a, Vector3::zeros());
        let b = Quat::random_algebra(&mut rng, 0.0);
        assert_eq!(b, Quat::new(0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn translation_step_adds_componentwise() {
        let e = Quat::new(1.0, 2.0, 3.0, 4.0);
        let a = Quat::new(0.5, -1.0, 0.25, 2.0);
        assert_eq!(e.step(&a), Quat::new(1.5, 1.0, 3.25, 6.0));
    }

    #[test]
    fn translation_project_is_identity() {
        let e = Quat::new(1.0, -2.0, 3.0, 0.5);
        assert_eq!(e.project(), e);
    }

    #[test]
    fn project_field_normalizes_every_link() {
        let lattice = Arc::new(Lattice::cubic(2));
        let q = Quat::new(1.0, 2.0, -1.0, 0.5);
        let mut field = Su2Field::filled(&lattice, Su2::new_unchecked(q));
        project_field(&mut field);
        for x in lattice.sites() {
            for m in Dir::ALL {
                assert_relative_eq!(field[(x, m)].quaternion().norm(), 1.0, epsilon = 1e-15);
            }
        }
    }
}
