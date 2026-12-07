//! Metropolis updates of single links.
//!
//! Each update proposes a new value for one link of L, R or E, computes the
//! change of the action from [`Action::local`], the terms at the few sites
//! that contain the link, and keeps the new value with probability
//! min(1, exp(-Delta S)). Frozen boundary links are never changed: their
//! update returns false.

use rand::Rng;
use rand_distr::{Distribution, StandardUniform};

use crate::action::Action;
use crate::chiral::{LField, RField};
use crate::lattice::{Dir, Site};
use crate::link_variable::update;
use crate::vielbein::EField;

/// Metropolis test: true with probability min(1, exp(-delta_s)).
pub fn accept<R: Rng + ?Sized>(delta_s: f64, rng: &mut R) -> bool {
    if delta_s <= 0.0 {
        return true;
    }
    let u: f64 = StandardUniform.sample(rng);
    u < (-delta_s).exp()
}

/// Keeps the proposed `link` if accepted, otherwise restores `old`.
fn keep_or_restore<T, R: Rng + ?Sized>(link: &mut T, old: T, delta_s: f64, rng: &mut R) -> bool {
    let accepted = accept(delta_s, rng);
    if !accepted {
        *link = old;
    }
    accepted
}

/// Metropolis update of the L link (x, m) with step size `eps`. Returns
/// whether the proposal was accepted.
#[allow(clippy::too_many_arguments)]
pub fn update_l<R: Rng + ?Sized>(
    action: &Action, l: &mut LField, r: &RField, e: &EField, x: Site, m: Dir, eps: f64, rng: &mut R,
) -> bool {
    if l.lattice().is_frozen(x, m) {
        return false;
    }
    let s_old = action.local(l, r, e, x, m);
    let old = l[(x, m)];
    l[(x, m)] = update(old, rng, eps);
    let delta_s = action.local(l, r, e, x, m) - s_old;
    keep_or_restore(&mut l[(x, m)], old, delta_s, rng)
}

/// Metropolis update of the R link (x, m) with step size `eps`. Returns
/// whether the proposal was accepted.
#[allow(clippy::too_many_arguments)]
pub fn update_r<R: Rng + ?Sized>(
    action: &Action, l: &LField, r: &mut RField, e: &EField, x: Site, m: Dir, eps: f64, rng: &mut R,
) -> bool {
    if r.lattice().is_frozen(x, m) {
        return false;
    }
    let s_old = action.local(l, r, e, x, m);
    let old = r[(x, m)];
    r[(x, m)] = update(old, rng, eps);
    let delta_s = action.local(l, r, e, x, m) - s_old;
    keep_or_restore(&mut r[(x, m)], old, delta_s, rng)
}

/// Metropolis update of the E link (x, m) with step size `eps`. Returns
/// whether the proposal was accepted.
#[allow(clippy::too_many_arguments)]
pub fn update_e<R: Rng + ?Sized>(
    action: &Action, l: &LField, r: &RField, e: &mut EField, x: Site, m: Dir, eps: f64, rng: &mut R,
) -> bool {
    if e.lattice().is_frozen(x, m) {
        return false;
    }
    let s_old = action.local(l, r, e, x, m);
    let old = e[(x, m)];
    e[(x, m)] = update(old, rng, eps);
    let delta_s = action.local(l, r, e, x, m) - s_old;
    keep_or_restore(&mut e[(x, m)], old, delta_s, rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::{rotation, vielbein};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    const ZERO: Action = Action { beta: 0.0, kappa: 0.0, gamma: 0.0, lambda: 0.0 };
    const ONE: Action = Action { beta: 1.0, kappa: 1.0, gamma: 1.0, lambda: 1.0 };

    #[test]
    fn frozen_links_are_never_updated() {
        for boundary in [crate::lattice::Boundary::Open, crate::lattice::Boundary::Unit] {
            let mut rng = StdRng::seed_from_u64(9);
            let lat = Arc::new(Lattice::new([3, 2, 3, 2], boundary));
            let (mut l, mut r) = (rotation::random(&lat, &mut rng, 0.5), rotation::random(&lat, &mut rng, 0.5));
            let mut e = vielbein::flat(&lat);
            let (l0, r0, e0) = (l.clone(), r.clone(), e.clone());
            for x in (0..lat.volume()).map(Site) {
                for m in Dir::ALL.into_iter().filter(|&m| lat.is_frozen(x, m)) {
                    assert!(!update_l(&ONE, &mut l, &r, &e, x, m, 0.3, &mut rng));
                    assert!(!update_r(&ONE, &l, &mut r, &e, x, m, 0.3, &mut rng));
                    assert!(!update_e(&ONE, &l, &r, &mut e, x, m, 0.3, &mut rng));
                    assert_eq!((l[(x, m)], r[(x, m)], e[(x, m)]), (l0[(x, m)], r0[(x, m)], e0[(x, m)]));
                }
            }
        }
    }

    fn fields(rng: &mut StdRng) -> (LField, RField, EField) {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let l = rotation::random(&lat, rng, 0.5);
        let r = rotation::random(&lat, rng, 0.5);
        let e = vielbein::random(&lat, rng, 1.0);
        (l, r, e)
    }

    #[test]
    fn accept_always_for_non_positive_delta() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..100 {
            assert!(accept(0.0, &mut rng));
            assert!(accept(-3.0, &mut rng));
        }
    }

    #[test]
    fn accept_never_for_huge_delta() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..100 {
            assert!(!accept(1e6, &mut rng));
        }
    }

    #[test]
    fn zero_couplings_accept_every_rotation_proposal() {
        // The measure term has no coupling and depends only on E, so with zero
        // couplings the action does not depend on L and R.
        let mut rng = StdRng::seed_from_u64(3);
        let (mut l, mut r, e) = fields(&mut rng);
        for i in 0..10 {
            let (x, m) = (Site(i), Dir(i % 4));
            assert!(update_l(&ZERO, &mut l, &r, &e, x, m, 0.3, &mut rng));
            assert!(update_r(&ZERO, &l, &mut r, &e, x, m, 0.3, &mut rng));
        }
    }

    #[test]
    fn flag_matches_whether_link_changed() {
        // Large steps get both accepted and rejected proposals.
        let mut rng = StdRng::seed_from_u64(4);
        let (mut l, mut r, mut e) = fields(&mut rng);
        let (mut accepted, mut rejected) = (0, 0);
        for i in 0..36 {
            let (x, m) = (Site(i), Dir(i % 4));
            let (ol, or, oe) = (l[(x, m)], r[(x, m)], e[(x, m)]);
            let al = update_l(&ONE, &mut l, &r, &e, x, m, 2.0, &mut rng);
            let ar = update_r(&ONE, &l, &mut r, &e, x, m, 2.0, &mut rng);
            let ae = update_e(&ONE, &l, &r, &mut e, x, m, 2.0, &mut rng);
            assert_eq!(al, l[(x, m)] != ol);
            assert_eq!(ar, r[(x, m)] != or);
            assert_eq!(ae, e[(x, m)] != oe);
            for a in [al, ar, ae] {
                if a { accepted += 1 } else { rejected += 1 }
            }
        }
        assert!(accepted > 0 && rejected > 0, "accepted {accepted}, rejected {rejected}");
    }
}
