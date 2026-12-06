//! Chiral SU(2) fields: the left (L) and right (R) factors of Spin(4).
//!
//! L and R are both SU(2) link fields, but they enter the action differently.
//! The chirality is a zero-size type tag on the field, [`ChiralField<C>`],
//! so functions select the left or right formula from the field's type, and
//! passing an L field where an R field is expected does not compile. A chiral
//! field dereferences to its [`Su2Field`], so indexing, plaquettes and
//! projection work on it unchanged.
//!
//! This file only defines the tags. Formulas that differ between L and R live
//! with the field they compute from, as a trait implemented for [`Left`] and
//! [`Right`] there.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

use crate::link_variable::Su2Field;

/// Tag for the left SU(2) factor.
#[derive(Clone, Copy, Debug)]
pub struct Left;

/// Tag for the right SU(2) factor.
#[derive(Clone, Copy, Debug)]
pub struct Right;

/// Marker for the two chirality tags. `Sync` lets fields tagged with it be
/// read from several threads.
pub trait Chirality: Sync {}

impl Chirality for Left {}

impl Chirality for Right {}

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
    use crate::lattice::{Dir, Lattice, Site};
    use crate::link_variable::Su2;
    use nalgebra::Vector3;
    use std::sync::Arc;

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
