//! The action: one file per term, each built from several fields.
//!
//! | term | file | continuum |
//! |---|---|---|
//! | S_beta  | [`curvature_squared`] | R^2 |
//! | S_kappa | [`einstein_hilbert`]  | R |
//! | S_gamma | [`torsion`]           | torsion penalty |
//! | S_lambda| [`cosmological`]      | cosmological constant |
//!
//! Each term has a per-site function (`*_at`) and a sum over all sites, run
//! in parallel (rayon). The derivation is in `doc/notes/fields_and_action.md`.

use crate::chiral::{LField, RField};
use crate::vielbein::EField;

pub mod cosmological;
pub mod curvature_squared;
pub mod einstein_hilbert;
pub mod torsion;

#[cfg(test)]
mod testing;

/// The action: the couplings of the four terms. The terms are methods taking
/// the fields, which are passed in rather than stored so that updates can
/// change them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Action {
    /// Coupling of the curvature squared term.
    pub beta: f64,
    /// Coupling of the Einstein-Hilbert term.
    pub kappa: f64,
    /// Coupling of the torsion term.
    pub gamma: f64,
    /// Coupling of the cosmological term.
    pub lambda: f64,
}

impl Action {
    /// S_beta, the L and R parts together.
    pub fn curvature_squared(&self, l: &LField, r: &RField, e: &EField) -> f64 {
        curvature_squared::curvature_squared(l, e, self.beta)
            + curvature_squared::curvature_squared(r, e, self.beta)
    }

    /// S_kappa, the L and R parts together.
    pub fn einstein_hilbert(&self, l: &LField, r: &RField, e: &EField) -> f64 {
        einstein_hilbert::gravity(l, e, self.kappa) + einstein_hilbert::gravity(r, e, self.kappa)
    }

    /// S_gamma.
    pub fn torsion(&self, l: &LField, r: &RField, e: &EField) -> f64 {
        torsion::torsion(l, r, e, self.gamma)
    }

    /// S_lambda.
    pub fn cosmological(&self, e: &EField) -> f64 {
        cosmological::cosmological(e, self.lambda)
    }

    /// The total action S_beta + S_kappa + S_gamma + S_lambda.
    pub fn total(&self, l: &LField, r: &RField, e: &EField) -> f64 {
        self.curvature_squared(l, r, e)
            + self.einstein_hilbert(l, r, e)
            + self.torsion(l, r, e)
            + self.cosmological(e)
    }
}
