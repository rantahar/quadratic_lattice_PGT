//! Hybrid Monte Carlo: leapfrog trajectories of L, R and E with a global
//! accept/reject step.
//!
//! Each link has a momentum in its algebra: p_L and p_R in R^3, p_E in R^4,
//! with H = 1/2 sum |p|^2 + S. The equations of motion use the same
//! parametrization as the forces and the Metropolis step:
//!
//!   U -> exp(dt p) U  (the SU(2) `step`),   E -> E + dt p_E,   p -> p - dt F,
//!
//! where F is the derivative of S along that step ([`Action::force_l`] and
//! friends). Leapfrog with these updates is reversible and volume preserving,
//! so accepting with probability min(1, exp(-Delta H)) is exact for any dt.
//!
//! For thermalization there are two variants without the accept/reject step:
//! [`forced_trajectory`] with random momenta (a hot start) and
//! [`descent_trajectory`] starting from zero momenta, which moves downhill in
//! the action (a cold start).
//!
//! Frozen boundary links have zero momentum and force and never move.
//!
//! [`adaptive_trajectory`] adapts the step size to the force along the
//! trajectory, for thermalization while the stiffness of the fields changes.
//! The step follows the recursion of the reversible adaptive leapfrog: with
//! f = sum |F|^2 at each kick, s -> f^2 / s (a reflection in ln s, so s stays
//! positive) and eps -> eps s_old / s_new.
//! The recursion is reversible inside a trajectory when the final s and eps
//! are carried back, but a new trajectory restarts from s = f, so the
//! adaptive trajectory is not exact HMC. It is meant for thermalization,
//! followed by fixed-step [`trajectory`] runs.

use nalgebra::Vector3;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::action::Action;
use crate::chiral::{LField, RField};
use crate::lattice::{Dir, LinkField, Site};
use crate::link_variable::{LinkVariable, Quat};
use crate::metropolis::accept;
use crate::vielbein::EField;

/// Momenta of the three fields.
#[derive(Clone, Debug)]
pub struct Momenta {
    /// Momenta of L, one algebra vector per link.
    pub l: LinkField<Vector3<f64>>,
    /// Momenta of R, one algebra vector per link.
    pub r: LinkField<Vector3<f64>>,
    /// Momenta of E, one quaternion per link.
    pub e: LinkField<Quat>,
}

impl Momenta {
    /// Momenta with independent standard Gaussian components, on the lattice
    /// of `e`. Zero on frozen boundary links.
    pub fn gaussian<R: Rng + ?Sized>(e: &EField, rng: &mut R) -> Self {
        let lat = e.lattice();
        let mut g = || -> f64 { StandardNormal.sample(rng) };
        let mut l = LinkField::from_fn(lat, |_, _| Vector3::new(g(), g(), g()));
        let mut r = LinkField::from_fn(lat, |_, _| Vector3::new(g(), g(), g()));
        let mut e = LinkField::from_fn(lat, |_, _| Quat::new(g(), g(), g(), g()));
        for x in (0..lat.volume()).map(Site) {
            for m in Dir::ALL.into_iter().filter(|&m| lat.is_frozen(x, m)) {
                l[(x, m)] = Vector3::zeros();
                r[(x, m)] = Vector3::zeros();
                e[(x, m)] = Quat::new(0.0, 0.0, 0.0, 0.0);
            }
        }
        Self { l, r, e }
    }

    /// Zero momenta on the lattice of `e`.
    pub fn zero(e: &EField) -> Self {
        let lat = e.lattice();
        Self {
            l: LinkField::filled(lat, Vector3::zeros()),
            r: LinkField::filled(lat, Vector3::zeros()),
            e: LinkField::filled(lat, Quat::new(0.0, 0.0, 0.0, 0.0)),
        }
    }

    /// Kinetic energy 1/2 sum |p|^2.
    pub fn kinetic(&self) -> f64 {
        let lat = self.e.lattice();
        let mut sum = 0.0;
        for x in lat.sites() {
            for m in Dir::ALL {
                sum += self.l[(x, m)].norm_squared() + self.r[(x, m)].norm_squared() + self.e[(x, m)].norm_squared();
            }
        }
        0.5 * sum
    }

    /// Flips the sign of every momentum.
    pub fn negate(&mut self) {
        let lat = self.e.lattice().clone();
        for x in lat.sites() {
            for m in Dir::ALL {
                self.l[(x, m)] = -self.l[(x, m)];
                self.r[(x, m)] = -self.r[(x, m)];
                self.e[(x, m)] = -self.e[(x, m)];
            }
        }
    }
}

/// Forces on L, R and E at the current fields.
struct Forces {
    l: LinkField<Vector3<f64>>,
    r: LinkField<Vector3<f64>>,
    e: LinkField<Quat>,
}

impl Forces {
    /// Computes all forces.
    fn new(action: &Action, l: &LField, r: &RField, e: &EField) -> Self {
        Self { l: action.force_l(l, r, e), r: action.force_r(l, r, e), e: action.force_e(l, r, e) }
    }

    /// Sum of |F|^2 over all links and fields; frozen links have zero force.
    fn norm_squared(&self) -> f64 {
        let mut sum = 0.0;
        for x in self.e.lattice().sites() {
            for m in Dir::ALL {
                sum += self.l[(x, m)].norm_squared() + self.r[(x, m)].norm_squared() + self.e[(x, m)].norm_squared();
            }
        }
        sum
    }

    /// Momentum step p -> p - h F.
    fn kick(&self, p: &mut Momenta, h: f64) {
        for x in self.e.lattice().sites() {
            for m in Dir::ALL {
                p.l[(x, m)] -= self.l[(x, m)] * h;
                p.r[(x, m)] -= self.r[(x, m)] * h;
                p.e[(x, m)] -= self.e[(x, m)] * h;
            }
        }
    }
}

/// Momentum step p -> p - h F, with all forces at the current fields.
fn kick(action: &Action, l: &LField, r: &RField, e: &EField, p: &mut Momenta, h: f64) {
    Forces::new(action, l, r, e).kick(p, h);
}

/// Field step U -> exp(h p) U, E -> E + h p_E, skipping frozen boundary links.
fn drift(l: &mut LField, r: &mut RField, e: &mut EField, p: &Momenta, h: f64) {
    let lat = e.lattice().clone();
    for x in lat.sites() {
        for m in Dir::ALL.into_iter().filter(|&m| !lat.is_frozen(x, m)) {
            l[(x, m)] = l[(x, m)].step(&(p.l[(x, m)] * h));
            r[(x, m)] = r[(x, m)].step(&(p.r[(x, m)] * h));
            e[(x, m)] += p.e[(x, m)] * h;
        }
    }
}

/// Leapfrog integration of `n_steps` steps of size `dt`: a half kick, then
/// alternating drifts and kicks, ending with a half kick.
#[allow(clippy::too_many_arguments)]
pub fn leapfrog(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, p: &mut Momenta, n_steps: usize, dt: f64,
) {
    kick(action, l, r, e, p, dt / 2.0);
    for i in 0..n_steps {
        drift(l, r, e, p, dt);
        let h = if i + 1 == n_steps { dt / 2.0 } else { dt };
        kick(action, l, r, e, p, h);
    }
}

/// Integrates from momenta `p` and returns Delta H.
#[allow(clippy::too_many_arguments)]
fn integrate(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, mut p: Momenta, n_steps: usize, dt: f64,
) -> f64 {
    let h0 = p.kinetic() + action.total(l, r, e);
    leapfrog(action, l, r, e, &mut p, n_steps, dt);
    p.kinetic() + action.total(l, r, e) - h0
}

/// State of the adaptive step: the step size and the force scale s.
#[derive(Clone, Copy, Debug, PartialEq)]
struct StepState {
    eps: f64,
    s: f64,
}

/// Adaptive leapfrog of `n_steps` steps from the step state `st`. Each step
/// is a half drift, a half kick, the step update (eps -> eps s / s',
/// s' = f^2 / s with f = sum |F|^2 at the kick point), a half kick and a
/// half drift with the new step. Returns the final step state and the total
/// integration time, or `None` (fields and momenta then partially updated)
/// if s becomes zero or non-finite, which happens only when the force does.
#[allow(clippy::too_many_arguments)]
fn adaptive_leapfrog(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, p: &mut Momenta, n_steps: usize,
    mut st: StepState,
) -> Option<(StepState, f64)> {
    let mut time = 0.0;
    for _ in 0..n_steps {
        drift(l, r, e, p, st.eps / 2.0);
        time += st.eps / 2.0;
        let forces = Forces::new(action, l, r, e);
        forces.kick(p, st.eps / 2.0);
        let f = forces.norm_squared();
        let s_new = f * f / st.s;
        if s_new <= 0.0 || !s_new.is_finite() {
            return None;
        }
        st = StepState { eps: st.eps * st.s / s_new, s: s_new };
        forces.kick(p, st.eps / 2.0);
        drift(l, r, e, p, st.eps / 2.0);
        time += st.eps / 2.0;
    }
    Some((st, time))
}

/// One HMC trajectory with the adaptive step size, for thermalization: draws
/// momenta, integrates `n_steps` adaptive steps starting from step `eps0`
/// and s = sum |F|^2 at the start, and accepts with probability
/// min(1, exp(-Delta H)), restoring the old fields on rejection. Not exact
/// HMC (see the module doc). Returns whether it was accepted, Delta H and
/// the mean step (trajectory length / `n_steps`). If s becomes zero or
/// non-finite the trajectory is rejected with Delta H = infinity and mean step `eps0`.
#[allow(clippy::too_many_arguments)]
pub fn adaptive_trajectory<R: Rng + ?Sized>(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, n_steps: usize, eps0: f64, rng: &mut R,
) -> (bool, f64, f64) {
    let (l0, r0, e0) = (l.clone(), r.clone(), e.clone());
    let mut p = Momenta::gaussian(e, rng);
    let h0 = p.kinetic() + action.total(l, r, e);
    let start = StepState { eps: eps0, s: Forces::new(action, l, r, e).norm_squared() };
    let Some((_, time)) = adaptive_leapfrog(action, l, r, e, &mut p, n_steps, start) else {
        (*l, *r, *e) = (l0, r0, e0);
        return (false, f64::INFINITY, eps0);
    };
    let delta_h = p.kinetic() + action.total(l, r, e) - h0;
    let accepted = accept(delta_h, rng);
    if !accepted {
        (*l, *r, *e) = (l0, r0, e0);
    }
    (accepted, delta_h, time / n_steps as f64)
}

/// One HMC trajectory of length `n_steps * dt`: draws momenta, integrates,
/// and accepts with probability min(1, exp(-Delta H)), restoring the old
/// fields on rejection. Returns whether it was accepted and Delta H.
#[allow(clippy::too_many_arguments)]
pub fn trajectory<R: Rng + ?Sized>(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, n_steps: usize, dt: f64, rng: &mut R,
) -> (bool, f64) {
    let (l0, r0, e0) = (l.clone(), r.clone(), e.clone());
    let p = Momenta::gaussian(e, rng);
    let delta_h = integrate(action, l, r, e, p, n_steps, dt);
    let accepted = accept(delta_h, rng);
    if !accepted {
        (*l, *r, *e) = (l0, r0, e0);
    }
    (accepted, delta_h)
}

/// An HMC trajectory from random momenta that is always kept, for a hot
/// start. Returns Delta H.
#[allow(clippy::too_many_arguments)]
pub fn forced_trajectory<R: Rng + ?Sized>(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, n_steps: usize, dt: f64, rng: &mut R,
) -> f64 {
    let p = Momenta::gaussian(e, rng);
    integrate(action, l, r, e, p, n_steps, dt)
}

/// A trajectory from zero momenta that is always kept, for a cold start: the
/// fields move downhill in the action. Returns the change of the action.
pub fn descent_trajectory(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, n_steps: usize, dt: f64,
) -> f64 {
    let s0 = action.total(l, r, e);
    integrate(action, l, r, e, Momenta::zero(e), n_steps, dt);
    action.total(l, r, e) - s0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::{rotation, vielbein};
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;

    const ACTION: Action = Action { beta: 1.0, kappa: 0.5, gamma: 1.0, lambda: 0.5 };

    #[test]
    fn trajectories_keep_frozen_links_and_move_the_others() {
        use crate::lattice::{Boundary, Site};
        for boundary in [Boundary::Open, Boundary::Unit] {
            let mut rng = StdRng::seed_from_u64(31);
            let lat = Arc::new(Lattice::new([3, 2, 3, 2], boundary));
            let mut l = rotation::random(&lat, &mut rng, 0.3);
            let mut r = rotation::random(&lat, &mut rng, 0.3);
            let noise = vielbein::random(&lat, &mut rng, 0.1);
            let flat = vielbein::flat(&lat);
            let mut e = EField::from_fn(&lat, |x, m| {
                if lat.is_frozen(x, m) { flat[(x, m)] } else { flat[(x, m)] + noise[(x, m)] }
            });
            let (l0, r0, e0) = (l.clone(), r.clone(), e.clone());
            forced_trajectory(&ACTION, &mut l, &mut r, &mut e, 10, 0.02, &mut rng);
            for x in (0..lat.volume()).map(Site) {
                for m in Dir::ALL {
                    let same = (l[(x, m)] == l0[(x, m)], r[(x, m)] == r0[(x, m)], e[(x, m)] == e0[(x, m)]);
                    if lat.is_frozen(x, m) {
                        assert_eq!(same, (true, true, true), "frozen link {x:?} {m:?} moved");
                    } else {
                        // Includes the ghost time link of the unit boundary.
                        assert_eq!(same, (false, false, false), "link {x:?} {m:?} did not move");
                    }
                }
            }
        }
    }

    /// Smooth fields: L, R near 1 and E near the basis frame.
    fn fields(rng: &mut StdRng) -> (LField, RField, EField) {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let l = rotation::random(&lat, rng, 0.3);
        let r = rotation::random(&lat, rng, 0.3);
        let noise = vielbein::random(&lat, rng, 0.1);
        let e = EField::from_fn(&lat, |x, m| vielbein::basis(m.0) + noise[(x, m)]);
        (l, r, e)
    }

    /// Delta H of one leapfrog trajectory from the given start.
    fn delta_h(l: &LField, r: &RField, e: &EField, p: &Momenta, n_steps: usize, dt: f64) -> f64 {
        let (mut l, mut r, mut e, mut p) = (l.clone(), r.clone(), e.clone(), p.clone());
        let h0 = p.kinetic() + ACTION.total(&l, &r, &e);
        leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, n_steps, dt);
        p.kinetic() + ACTION.total(&l, &r, &e) - h0
    }

    #[test]
    fn leapfrog_is_reversible() {
        let mut rng = StdRng::seed_from_u64(20);
        let (l0, r0, e0) = fields(&mut rng);
        let p0 = Momenta::gaussian(&e0, &mut rng);
        let (mut l, mut r, mut e, mut p) = (l0.clone(), r0.clone(), e0.clone(), p0.clone());
        leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, 5, 0.02);
        p.negate();
        leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, 5, 0.02);
        p.negate();
        for x in l0.lattice().sites() {
            for m in Dir::ALL {
                assert_relative_eq!(l[(x, m)], l0[(x, m)], epsilon = 1e-10);
                assert_relative_eq!(r[(x, m)], r0[(x, m)], epsilon = 1e-10);
                assert_relative_eq!(e[(x, m)], e0[(x, m)], epsilon = 1e-10);
                assert_relative_eq!(p.l[(x, m)], p0.l[(x, m)], epsilon = 1e-9);
                assert_relative_eq!(p.r[(x, m)], p0.r[(x, m)], epsilon = 1e-9);
                assert_relative_eq!(p.e[(x, m)], p0.e[(x, m)], epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn delta_h_scales_as_dt_squared() {
        let mut rng = StdRng::seed_from_u64(21);
        let (l, r, e) = fields(&mut rng);
        let p = Momenta::gaussian(&e, &mut rng);
        let coarse = delta_h(&l, &r, &e, &p, 4, 0.025);
        let fine = delta_h(&l, &r, &e, &p, 8, 0.0125);
        let ratio = coarse / fine;
        assert!((3.0..5.0).contains(&ratio), "Delta H {coarse} -> {fine}, ratio {ratio}");
    }

    #[test]
    fn small_steps_give_small_delta_h() {
        let mut rng = StdRng::seed_from_u64(22);
        let (l, r, e) = fields(&mut rng);
        let p = Momenta::gaussian(&e, &mut rng);
        let h = p.kinetic() + ACTION.total(&l, &r, &e);
        let dh = delta_h(&l, &r, &e, &p, 10, 0.001);
        assert!(dh.abs() < 1e-4 * h.abs(), "Delta H {dh} for H {h}");
    }

    #[test]
    fn rejected_trajectory_restores_fields() {
        // A huge step makes Delta H huge, so the trajectory is rejected.
        let mut rng = StdRng::seed_from_u64(23);
        let (l0, r0, e0) = fields(&mut rng);
        let (mut l, mut r, mut e) = (l0.clone(), r0.clone(), e0.clone());
        let (accepted, dh) = trajectory(&ACTION, &mut l, &mut r, &mut e, 2, 1.0, &mut rng);
        assert!(!accepted, "Delta H {dh}");
        let x = crate::lattice::Site(4);
        assert_eq!(l[(x, Dir(1))], l0[(x, Dir(1))]);
        assert_eq!(e[(x, Dir(2))], e0[(x, Dir(2))]);
    }

    #[test]
    fn adaptive_leapfrog_is_reversible_with_carried_step_state() {
        let mut rng = StdRng::seed_from_u64(40);
        let (l0, r0, e0) = fields(&mut rng);
        let p0 = Momenta::gaussian(&e0, &mut rng);
        let (mut l, mut r, mut e, mut p) = (l0.clone(), r0.clone(), e0.clone(), p0.clone());
        let start = StepState { eps: 0.02, s: Forces::new(&ACTION, &l, &r, &e).norm_squared() };
        let (end, _) = adaptive_leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, 5, start).unwrap();
        assert_ne!(end.eps, start.eps, "step did not adapt");
        p.negate();
        let (back, _) = adaptive_leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, 5, end).unwrap();
        p.negate();
        assert_relative_eq!(back.eps, start.eps, max_relative = 1e-9);
        assert_relative_eq!(back.s, start.s, max_relative = 1e-9);
        for x in l0.lattice().sites() {
            for m in Dir::ALL {
                assert_relative_eq!(l[(x, m)], l0[(x, m)], epsilon = 1e-10);
                assert_relative_eq!(r[(x, m)], r0[(x, m)], epsilon = 1e-10);
                assert_relative_eq!(e[(x, m)], e0[(x, m)], epsilon = 1e-10);
                assert_relative_eq!(p.e[(x, m)], p0.e[(x, m)], epsilon = 1e-9);
                assert_relative_eq!(p.l[(x, m)], p0.l[(x, m)], epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn adaptive_step_shrinks_when_the_force_grows() {
        // The step is normalized to the force at the start (eps s stays
        // constant), so only growth of the force relative to s shrinks it.
        // Starting with s at a quarter of the force mimics a force that has
        // grown fourfold.
        let mut rng = StdRng::seed_from_u64(41);
        let (l, r, e) = fields(&mut rng);
        let p = Momenta::gaussian(&e, &mut rng);
        let f0 = Forces::new(&ACTION, &l, &r, &e).norm_squared();
        let final_step = |s: f64| {
            let (mut l, mut r, mut e, mut p) = (l.clone(), r.clone(), e.clone(), p.clone());
            let st = StepState { eps: 0.01, s };
            adaptive_leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, 1, st).unwrap().0.eps
        };
        let (steady, grown) = (final_step(f0), final_step(f0 / 4.0));
        assert!(grown < 0.5 * steady, "step {grown} after growth vs {steady}");
    }

    #[test]
    fn descent_lowers_the_action() {
        let mut rng = StdRng::seed_from_u64(24);
        let (mut l, mut r, mut e) = fields(&mut rng);
        let ds = descent_trajectory(&ACTION, &mut l, &mut r, &mut e, 5, 0.01);
        assert!(ds < 0.0, "action change {ds}");
    }

    #[test]
    fn forced_trajectory_keeps_the_new_fields() {
        let mut rng = StdRng::seed_from_u64(25);
        let (l0, r0, e0) = fields(&mut rng);
        let (mut l, mut r, mut e) = (l0.clone(), r0.clone(), e0.clone());
        forced_trajectory(&ACTION, &mut l, &mut r, &mut e, 2, 1.0, &mut rng);
        let x = crate::lattice::Site(4);
        assert_ne!(l[(x, Dir(1))], l0[(x, Dir(1))]);
        assert_ne!(e[(x, Dir(2))], e0[(x, Dir(2))]);
    }
}
