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
//!
//! [`Action::term_forces`] gives the forces of each term separately, for
//! diagnostics.
//!
//! With a ghost slice ([`crate::lattice::Boundary`]), the sums run over
//! [`crate::lattice::Lattice::sites`] and the forces vanish on frozen links.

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

    /// The terms at site x separately, both chiralities summed:
    /// [S_beta, S_kappa, S_gamma, S_lambda, S_measure]. For diagnostics.
    pub fn terms_at(&self, l: &LField, r: &RField, e: &EField, x: Site) -> [f64; 5] {
        [
            curvature_squared::curvature_squared_at(l, e, x, self.beta)
                + curvature_squared::curvature_squared_at(r, e, x, self.beta),
            einstein_hilbert::gravity_at(l, e, x, self.kappa) + einstein_hilbert::gravity_at(r, e, x, self.kappa),
            torsion::torsion_at(l, r, e, x, self.gamma),
            cosmological::cosmological_at(e, x, self.lambda),
            measure::measure_at(e, x),
        ]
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
    /// Zero on frozen boundary links.
    pub fn force_l(&self, l: &LField, r: &RField, e: &EField) -> LinkField<Vector3<f64>> {
        let lat = l.lattice();
        LinkField::par_from_fn(lat, |x, m| {
            if lat.is_frozen(x, m) {
                return Vector3::zeros();
            }
            curvature_squared::curvature_squared_force_rotation(l, e, x, m, self.beta)
                + einstein_hilbert::gravity_force_rotation(l, e, x, m, self.kappa)
                + torsion::torsion_force_l(l, r, e, x, m, self.gamma)
        })
    }

    /// Force on every R link: dS/dt along U -> exp(t e_k) U, all terms.
    /// Zero on frozen boundary links.
    pub fn force_r(&self, l: &LField, r: &RField, e: &EField) -> LinkField<Vector3<f64>> {
        let lat = r.lattice();
        LinkField::par_from_fn(lat, |x, m| {
            if lat.is_frozen(x, m) {
                return Vector3::zeros();
            }
            curvature_squared::curvature_squared_force_rotation(r, e, x, m, self.beta)
                + einstein_hilbert::gravity_force_rotation(r, e, x, m, self.kappa)
                + torsion::torsion_force_r(l, r, e, x, m, self.gamma)
        })
    }

    /// Force on every E link: dS/dE_{x,m,a} as a quaternion, all terms and
    /// both chiralities. Zero on frozen boundary links.
    pub fn force_e(&self, l: &LField, r: &RField, e: &EField) -> LinkField<Quat> {
        let lat = e.lattice();
        LinkField::par_from_fn(lat, |x, m| {
            if lat.is_frozen(x, m) {
                return Quat::new(0.0, 0.0, 0.0, 0.0);
            }
            curvature_squared::curvature_squared_force_e(l, e, x, m, self.beta)
                + curvature_squared::curvature_squared_force_e(r, e, x, m, self.beta)
                + einstein_hilbert::gravity_force_e(l, e, x, m, self.kappa)
                + einstein_hilbert::gravity_force_e(r, e, x, m, self.kappa)
                + torsion::torsion_force_e(l, r, e, x, m, self.gamma)
                + cosmological::cosmological_force_e(e, x, m, self.lambda)
                + measure::measure_force_e(e, x, m)
        })
    }

    /// Forces of each term on the link (x, m), in the order of [`TERM_NAMES`]:
    /// for each term the force on L, on R (both as in [`Action::force_l`])
    /// and on E (as in [`Action::force_e`]). Terms without a force on a field
    /// give zero there. They sum to the total forces. Zero on frozen links.
    pub fn term_forces(&self, l: &LField, r: &RField, e: &EField, x: Site, m: Dir) -> [TermForce; 5] {
        let zero = TermForce { l: Vector3::zeros(), r: Vector3::zeros(), e: Quat::new(0.0, 0.0, 0.0, 0.0) };
        if e.lattice().is_frozen(x, m) {
            return [zero; 5];
        }
        [
            TermForce {
                l: curvature_squared::curvature_squared_force_rotation(l, e, x, m, self.beta),
                r: curvature_squared::curvature_squared_force_rotation(r, e, x, m, self.beta),
                e: curvature_squared::curvature_squared_force_e(l, e, x, m, self.beta)
                    + curvature_squared::curvature_squared_force_e(r, e, x, m, self.beta),
            },
            TermForce {
                l: einstein_hilbert::gravity_force_rotation(l, e, x, m, self.kappa),
                r: einstein_hilbert::gravity_force_rotation(r, e, x, m, self.kappa),
                e: einstein_hilbert::gravity_force_e(l, e, x, m, self.kappa)
                    + einstein_hilbert::gravity_force_e(r, e, x, m, self.kappa),
            },
            TermForce {
                l: torsion::torsion_force_l(l, r, e, x, m, self.gamma),
                r: torsion::torsion_force_r(l, r, e, x, m, self.gamma),
                e: torsion::torsion_force_e(l, r, e, x, m, self.gamma),
            },
            TermForce { e: cosmological::cosmological_force_e(e, x, m, self.lambda), ..zero },
            TermForce { e: measure::measure_force_e(e, x, m), ..zero },
        ]
    }

    /// The part of the action that depends on the link (x, m): [`total_at`]
    /// summed over the sites in [`sites_touching`].
    ///
    /// [`total_at`]: Action::total_at
    pub fn local(&self, l: &LField, r: &RField, e: &EField, x: Site, m: Dir) -> f64 {
        sites_touching(e, x, m).into_iter().map(|y| self.total_at(l, r, e, y)).sum()
    }
}

/// Names of the action terms, in the order of [`Action::term_forces`].
pub const TERM_NAMES: [&str; 5] = ["beta", "kappa", "gamma", "lambda", "measure"];

/// The force of one action term on one link: on L, on R and on E.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TermForce {
    /// Force on the L link.
    pub l: Vector3<f64>,
    /// Force on the R link.
    pub r: Vector3<f64>,
    /// Force on the E link, dS/dE as a quaternion.
    pub e: Quat,
}

/// The sites whose terms contain the link (x, m): x and x - n for n != m,
/// without repeats (a direction of extent 1 gives x - n = x), and only
/// sites in the action (not the ghost slice of the open boundary).
pub fn sites_touching(e: &EField, x: Site, m: Dir) -> Vec<Site> {
    let lat = e.lattice();
    let mut sites = vec![x];
    sites.extend(Dir::ALL.into_iter().filter(|&n| n != m).map(|n| lat.down(x, n)));
    sites.retain(|&y| lat.in_action(y));
    sites.sort_by_key(|y| y.0);
    sites.dedup();
    sites
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{Boundary, Lattice};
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
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(12);
        let (l, r, e) = random_fields(&lat, &mut rng);
        let sum: f64 = lat.sites().map(|x| ACTION.total_at(&l, &r, &e, x)).sum();
        assert_relative_eq!(sum, ACTION.total(&l, &r, &e), max_relative = 1e-12);
    }

    #[test]
    fn terms_at_sum_to_total_at() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(13);
        let (l, r, e) = random_fields(&lat, &mut rng);
        for x in lat.sites() {
            let terms: f64 = ACTION.terms_at(&l, &r, &e, x).iter().sum();
            assert_relative_eq!(terms, ACTION.total_at(&l, &r, &e, x), max_relative = 1e-12);
        }
    }

    #[test]
    fn sites_touching_drops_repeats_on_extent_one() {
        let lat = Arc::new(Lattice::new([3, 1, 3, 2], crate::lattice::Boundary::Periodic));
        let e = EField::filled(&lat, crate::link_variable::Quat::new(1.0, 0.0, 0.0, 0.0));
        let x = lat.index([1, 0, 1, 1]);
        assert_eq!(sites_touching(&e, x, Dir(0)).len(), 3);
        assert_eq!(sites_touching(&e, x, Dir(1)).len(), 4);
    }

    #[test]
    fn local_difference_matches_total_difference() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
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

    /// Random L and R, and E near the flat frame so that every frame in the
    /// action is invertible, on a [3, 2, 2, 2] lattice with a ghost slice.
    fn boundary_fields(boundary: Boundary, rng: &mut StdRng) -> (LField, RField, EField) {
        let lat = Arc::new(Lattice::new([3, 2, 2, 2], boundary));
        let l = crate::rotation::random(&lat, rng, 0.5);
        let r = crate::rotation::random(&lat, rng, 0.5);
        let noise = crate::vielbein::random(&lat, rng, 0.3);
        let flat = crate::vielbein::flat(&lat);
        let e = EField::from_fn(&lat, |x, m| {
            if lat.is_frozen(x, m) { flat[(x, m)] } else { flat[(x, m)] + noise[(x, m)] }
        });
        (l, r, e)
    }

    /// Dynamical links next to the ghost slice: all directions at a site of
    /// t = T - 1 and of t = 0, and the ghost time link when it is dynamical.
    fn boundary_links(lat: &Lattice) -> Vec<(Site, Dir)> {
        let t = lat.size()[0];
        let mut links = Vec::new();
        for m in Dir::ALL {
            links.push((lat.index([t - 1, 1, 0, 1]), m));
            links.push((lat.index([0, 0, 1, 1]), m));
        }
        let ghost = lat.index([t, 1, 1, 0]);
        if !lat.is_frozen(ghost, Dir(0)) {
            links.push((ghost, Dir(0)));
        }
        links
    }

    #[test]
    fn local_difference_matches_total_difference_at_boundaries() {
        for boundary in [Boundary::Open, Boundary::Unit] {
            let mut rng = StdRng::seed_from_u64(14);
            let (mut l, mut r, mut e) = boundary_fields(boundary, &mut rng);
            let lat = l.lattice().clone();
            for (x, m) in boundary_links(&lat) {
                let new_l = update(l[(x, m)], &mut rng, 0.3);
                let new_r = update(r[(x, m)], &mut rng, 0.3);
                let new_e = update(e[(x, m)], &mut rng, 0.3);
                // Under the open boundary L and R on the time link into the
                // ghost slice enter no term, so the change may be zero.
                for which in 0..3 {
                    let (local_old, total_old) = (ACTION.local(&l, &r, &e, x, m), ACTION.total(&l, &r, &e));
                    match which {
                        0 => l[(x, m)] = new_l,
                        1 => r[(x, m)] = new_r,
                        _ => e[(x, m)] = new_e,
                    }
                    let (local_new, total_new) = (ACTION.local(&l, &r, &e, x, m), ACTION.total(&l, &r, &e));
                    assert_relative_eq!(
                        local_new - local_old, total_new - total_old, epsilon = 1e-9 * total_old.abs().max(1.0)
                    );
                }
            }
        }
    }

    #[test]
    fn forces_match_finite_differences_at_boundaries() {
        use crate::action::testing::{fd_e, fd_rotation};
        for boundary in [Boundary::Open, Boundary::Unit] {
            let mut rng = StdRng::seed_from_u64(15);
            let (l, r, e) = boundary_fields(boundary, &mut rng);
            let (fl, fr, fe) = (ACTION.force_l(&l, &r, &e), ACTION.force_r(&l, &r, &e), ACTION.force_e(&l, &r, &e));
            for (x, m) in boundary_links(l.lattice()) {
                for k in 0..3 {
                    let fd = fd_rotation(&l, x, m, k, |l| ACTION.local(l, &r, &e, x, m));
                    assert_relative_eq!(fl[(x, m)][k], fd, epsilon = 1e-5, max_relative = 1e-5);
                    let fd = fd_rotation(&r, x, m, k, |r| ACTION.local(&l, r, &e, x, m));
                    assert_relative_eq!(fr[(x, m)][k], fd, epsilon = 1e-5, max_relative = 1e-5);
                }
                for a in 0..4 {
                    let fd = fd_e(&e, x, m, a, |e| ACTION.local(&l, &r, e, x, m));
                    assert_relative_eq!(fe[(x, m)].coords[(a + 3) % 4], fd, epsilon = 1e-5, max_relative = 1e-5);
                }
            }
        }
    }

    #[test]
    fn forces_vanish_on_frozen_links() {
        for boundary in [Boundary::Open, Boundary::Unit] {
            let mut rng = StdRng::seed_from_u64(16);
            let (l, r, e) = boundary_fields(boundary, &mut rng);
            let lat = l.lattice().clone();
            let (fl, fr, fe) = (ACTION.force_l(&l, &r, &e), ACTION.force_r(&l, &r, &e), ACTION.force_e(&l, &r, &e));
            for x in (0..lat.volume()).map(Site) {
                for m in Dir::ALL.into_iter().filter(|&m| lat.is_frozen(x, m)) {
                    assert_eq!(fl[(x, m)].norm() + fr[(x, m)].norm() + fe[(x, m)].norm(), 0.0);
                }
            }
        }
    }

    #[test]
    fn unit_configuration_with_unit_boundary() {
        // Every plaquette is 1 and every torsion vanishes, also at the ghost
        // sites, and |det E_x| = 1: only S_lambda = lambda * (sites) remains,
        // with the ghost slice counted.
        let lat = Arc::new(Lattice::new([3, 2, 2, 2], Boundary::Unit));
        let (l, r, e) = (crate::rotation::identity(&lat), crate::rotation::identity(&lat), crate::vielbein::flat(&lat));
        assert_eq!(lat.sites().count(), 32);
        assert_relative_eq!(ACTION.total(&l, &r, &e), ACTION.lambda * 32.0, epsilon = 1e-12);
        // No force on L and R; on E only the volume terms (S_lambda, S_measure).
        let volume_only = Action { beta: 0.0, kappa: 0.0, gamma: 0.0, lambda: ACTION.lambda };
        let (fl, fr) = (ACTION.force_l(&l, &r, &e), ACTION.force_r(&l, &r, &e));
        let (fe, fv) = (ACTION.force_e(&l, &r, &e), volume_only.force_e(&l, &r, &e));
        for x in (0..lat.volume()).map(Site) {
            for m in Dir::ALL {
                assert!(fl[(x, m)].norm() < 1e-12 && fr[(x, m)].norm() < 1e-12);
                assert!((fe[(x, m)] - fv[(x, m)]).norm() < 1e-12);
            }
        }
    }
}
