//! The action: one file per term, each built from several fields.
//!
//! | term | file | continuum |
//! |---|---|---|
//! | S_beta  | [`curvature_squared`] | R^2 |
//! | S_kappa | [`einstein_hilbert`]  | R |
//! | S_gamma | [`torsion`]           | torsion penalty |
//! | S_lambda| [`cosmological`]      | cosmological constant |
//! | S_measure | [`measure`]        | invariant measure for E, no coupling |
//!
//! Each term has a per-site function (`*_at`) and a sum over all sites, run
//! in parallel (rayon). The derivation is in `doc/notes/fields_and_action.md`.
//!
//! All per-site terms sit at the forward corner, so a link (x, m) of any field
//! enters only the site terms at x and at x - n for n != m. [`Action::local`]
//! sums those, and its change equals the change of [`Action::total`] when
//! that one link changes.

use nalgebra::Vector3;

use crate::chiral::{LField, RField};
use crate::lattice::{Dir, LinkField, Site};
use crate::link_variable::Quat;
use crate::vielbein::EField;

pub mod cosmological;
pub mod curvature_squared;
pub mod einstein_hilbert;
pub mod measure;
pub mod torsion;

#[cfg(test)]
mod testing;

/// The action: the couplings of the four terms (the measure term has none). The terms are methods taking
/// the fields, which are passed in rather than stored so that updates can
/// change them.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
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

    /// S_measure, the invariant measure for E written as an action term.
    pub fn measure(&self, e: &EField) -> f64 {
        measure::measure(e)
    }

    /// The total action S_beta + S_kappa + S_gamma + S_lambda + S_measure.
    pub fn total(&self, l: &LField, r: &RField, e: &EField) -> f64 {
        self.curvature_squared(l, r, e)
            + self.einstein_hilbert(l, r, e)
            + self.torsion(l, r, e)
            + self.cosmological(e)
            + self.measure(e)
    }

    /// All terms of the action at site x, both chiralities.
    pub fn total_at(&self, l: &LField, r: &RField, e: &EField, x: Site) -> f64 {
        curvature_squared::curvature_squared_at(l, e, x, self.beta)
            + curvature_squared::curvature_squared_at(r, e, x, self.beta)
            + einstein_hilbert::gravity_at(l, e, x, self.kappa)
            + einstein_hilbert::gravity_at(r, e, x, self.kappa)
            + torsion::torsion_at(l, r, e, x, self.gamma)
            + cosmological::cosmological_at(e, x, self.lambda)
            + measure::measure_at(e, x)
    }

    /// Force on every L link: dS/dt along U -> exp(t e_k) U, all terms.
    pub fn force_l(&self, l: &LField, r: &RField, e: &EField) -> LinkField<Vector3<f64>> {
        LinkField::par_from_fn(l.lattice(), |x, m| {
            curvature_squared::curvature_squared_force_rotation(l, e, x, m, self.beta)
                + einstein_hilbert::gravity_force_rotation(l, e, x, m, self.kappa)
                + torsion::torsion_force_l(l, r, e, x, m, self.gamma)
        })
    }

    /// Force on every R link: dS/dt along U -> exp(t e_k) U, all terms.
    pub fn force_r(&self, l: &LField, r: &RField, e: &EField) -> LinkField<Vector3<f64>> {
        LinkField::par_from_fn(r.lattice(), |x, m| {
            curvature_squared::curvature_squared_force_rotation(r, e, x, m, self.beta)
                + einstein_hilbert::gravity_force_rotation(r, e, x, m, self.kappa)
                + torsion::torsion_force_r(l, r, e, x, m, self.gamma)
        })
    }

    /// Force on every E link: dS/dE_{x,m,a} as a quaternion, all terms and
    /// both chiralities.
    pub fn force_e(&self, l: &LField, r: &RField, e: &EField) -> LinkField<Quat> {
        LinkField::par_from_fn(e.lattice(), |x, m| {
            curvature_squared::curvature_squared_force_e(l, e, x, m, self.beta)
                + curvature_squared::curvature_squared_force_e(r, e, x, m, self.beta)
                + einstein_hilbert::gravity_force_e(l, e, x, m, self.kappa)
                + einstein_hilbert::gravity_force_e(r, e, x, m, self.kappa)
                + torsion::torsion_force_e(l, r, e, x, m, self.gamma)
                + cosmological::cosmological_force_e(e, x, m, self.lambda)
                + measure::measure_force_e(e, x, m)
        })
    }

    /// The part of the action that depends on the link (x, m): [`total_at`]
    /// summed over the sites in [`sites_touching`].
    ///
    /// [`total_at`]: Action::total_at
    pub fn local(&self, l: &LField, r: &RField, e: &EField, x: Site, m: Dir) -> f64 {
        sites_touching(e, x, m).into_iter().map(|y| self.total_at(l, r, e, y)).sum()
    }
}

/// The sites whose terms contain the link (x, m): x and x - n for n != m,
/// without repeats (a direction of extent 1 gives x - n = x).
pub fn sites_touching(e: &EField, x: Site, m: Dir) -> Vec<Site> {
    let lat = e.lattice();
    let mut sites = vec![x];
    sites.extend(Dir::ALL.into_iter().filter(|&n| n != m).map(|n| lat.down(x, n)));
    sites.sort_by_key(|y| y.0);
    sites.dedup();
    sites
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::link_variable::update;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;
    use crate::action::testing::random_fields;

    const ACTION: Action = Action { beta: 1.3, kappa: 0.7, gamma: 0.9, lambda: 1.1 };

    /// Checks that changing link (x, m) of one field changes `local` and
    /// `total` by the same amount, for `change` applied to the fields.
    fn check_local_difference(
        l: &mut LField, r: &mut RField, e: &mut EField, x: Site, m: Dir,
        change: impl FnOnce(&mut LField, &mut RField, &mut EField),
    ) {
        let (local_old, total_old) = (ACTION.local(l, r, e, x, m), ACTION.total(l, r, e));
        change(l, r, e);
        let (local_new, total_new) = (ACTION.local(l, r, e, x, m), ACTION.total(l, r, e));
        let (d_local, d_total) = (local_new - local_old, total_new - total_old);
        assert_relative_eq!(d_local, d_total, epsilon = 1e-9 * total_old.abs().max(1.0));
        assert!(d_total.abs() > 1e-6, "the change should be visible: {d_total}");
    }

    #[test]
    fn total_is_sum_of_total_at() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(12);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let sum: f64 = lat.sites().map(|x| ACTION.total_at(&l, &r, &e, x)).sum();
        assert_relative_eq!(sum, ACTION.total(&l, &r, &e), max_relative = 1e-12);
    }

    #[test]
    fn sites_touching_drops_repeats_on_extent_one() {
        let lat = Arc::new(Lattice::new([3, 1, 3, 2]));
        let e = EField::filled(&lat, crate::link_variable::Quat::new(1.0, 0.0, 0.0, 0.0));
        let x = lat.index([1, 0, 1, 1]);
        assert_eq!(sites_touching(&e, x, Dir(0)).len(), 3);
        assert_eq!(sites_touching(&e, x, Dir(1)).len(), 4);
    }

    #[test]
    fn local_difference_matches_total_difference() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(13);
        let (mut l, mut r, mut e) = random_fields(&lat, &mut rng);
        for i in 0..12 {
            let x = Site((7 * i) % lat.volume());
            let m = Dir(i % 4);
            let new_l = update(l[(x, m)], &mut rng, 0.5);
            let new_r = update(r[(x, m)], &mut rng, 0.5);
            let new_e = update(e[(x, m)], &mut rng, 0.5);
            check_local_difference(&mut l, &mut r, &mut e, x, m, |l, _, _| l[(x, m)] = new_l);
            check_local_difference(&mut l, &mut r, &mut e, x, m, |_, r, _| r[(x, m)] = new_r);
            check_local_difference(&mut l, &mut r, &mut e, x, m, |_, _, e| e[(x, m)] = new_e);
        }
    }
}
