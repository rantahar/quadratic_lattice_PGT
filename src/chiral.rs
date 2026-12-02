//! Chiral SU(2) fields: the left (L) and right (R) factors of Spin(4).
//!
//! L and R are both SU(2) link fields, but they enter the action differently.
//! The chirality is a zero-size type tag on the field, [`ChiralField<C>`],
//! so functions select the left or right formula from the field's type, and
//! passing an L field where an R field is expected does not compile. A chiral
//! field dereferences to its [`Su2Field`], so indexing, plaquettes and
//! projection work on it unchanged.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

use nalgebra::Vector3;

use crate::lattice::{Dir, Site};
use crate::link_variable::{QuatField, Su2Field};

/// Tag for the left SU(2) factor.
#[derive(Clone, Copy, Debug)]
pub struct Left;

/// Tag for the right SU(2) factor.
#[derive(Clone, Copy, Debug)]
pub struct Right;

/// The formulas that differ between the left and right factors. `Sync` lets
/// fields tagged with it be read from several threads.
pub trait Chirality: Sync {
    /// Sign of this factor's part of S_grav: -1 for L, +1 for R.
    const GRAVITY_SIGN: f64;

    /// Area of the plane (m, n) at x: vec(E_m E_n†) for L, vec(E_m† E_n) for R.
    fn area(e: &QuatField, x: Site, m: Dir, n: Dir) -> Vector3<f64>;
}

impl Chirality for Left {
    const GRAVITY_SIGN: f64 = -1.0;

    fn area(e: &QuatField, x: Site, m: Dir, n: Dir) -> Vector3<f64> {
        (e[(x, m)] * e[(x, n)].conjugate()).imag()
    }
}

impl Chirality for Right {
    const GRAVITY_SIGN: f64 = 1.0;

    fn area(e: &QuatField, x: Site, m: Dir, n: Dir) -> Vector3<f64> {
        (e[(x, m)].conjugate() * e[(x, n)]).imag()
    }
}

/// An SU(2) link field tagged with its chirality `C` ([`Left`] or [`Right`]).
#[derive(Clone, Debug)]
pub struct ChiralField<C> {
    links: Su2Field,
    _chirality: PhantomData<C>,
}

/// The left SU(2) field L.
pub type LField = ChiralField<Left>;

/// The right SU(2) field R.
pub type RField = ChiralField<Right>;

impl<C> ChiralField<C> {
    /// Tags an SU(2) field with chirality `C`.
    pub fn new(links: Su2Field) -> Self {
        Self { links, _chirality: PhantomData }
    }
}

impl<C> Deref for ChiralField<C> {
    type Target = Su2Field;

    fn deref(&self) -> &Su2Field {
        &self.links
    }
}

impl<C> DerefMut for ChiralField<C> {
    fn deref_mut(&mut self) -> &mut Su2Field {
        &mut self.links
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use std::sync::Arc;
    use crate::link_variable::{Quat, Su2};

    /// E field with the basis frame E_0 = 1, E_1 = i, E_2 = j, E_3 = k.
    fn basis_frame(lat: &Arc<Lattice>) -> QuatField {
        let basis = [
            Quat::new(1.0, 0.0, 0.0, 0.0),
            Quat::new(0.0, 1.0, 0.0, 0.0),
            Quat::new(0.0, 0.0, 1.0, 0.0),
            Quat::new(0.0, 0.0, 0.0, 1.0),
        ];
        QuatField::from_fn(lat, |_, m| basis[m.0])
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

    #[test]
    fn chiral_field_indexes_through_to_links() {
        let lat = Arc::new(Lattice::cubic(2));
        let mut l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        let q = Su2::from_scaled_axis(Vector3::new(0.1, 0.2, 0.3));
        l[(Site(3), Dir(1))] = q;
        assert_eq!(l[(Site(3), Dir(1))], q);
        assert_eq!(l[(Site(3), Dir(0))], Su2::identity());
    }
}
