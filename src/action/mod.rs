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

pub mod cosmological;
pub mod curvature_squared;
pub mod einstein_hilbert;
pub mod torsion;

#[cfg(test)]
mod testing;
