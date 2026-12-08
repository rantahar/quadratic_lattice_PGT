//! Hybrid Monte Carlo: leapfrog trajectories of L, R and E with a global
//! accept/reject step.
//!
//! The fields are stored as everywhere else: L and R as unit quaternions and
//! E as a general quaternion per link. Only the coordinates that HMC moves in
//! differ for E. We write each E link in polar form,
//!
//!   E = e^sigma q,   sigma = ln|E| in R,   q = E / |E| in SU(2),
//!
//! and integrate sigma and q instead of the four components of E. The reason
//! is the step size: the length of E sets the local lattice spacing a, and
//! for the scale-invariant parts of the action (the beta and measure terms)
//! the stiffness in E grows as 1/a^2, so a fixed step in E is only right at
//! one volume. In sigma and q a global rescaling E -> c E is the shift
//! sigma -> sigma + ln c, and those parts of the action give the same forces
//! at every volume. In other words, we take the logarithm of the part of E
//! that changes over orders of magnitude and simulate with that. E is never
//! stored as (sigma, q): the step is applied to E directly.
//!
//! The flat measure of E in polar form is d^4E = e^{4 sigma} d sigma dq, with
//! dq the Haar measure. So in these coordinates the target distribution is
//! exp(-S - S_jac) d sigma dq with the Jacobian term ([`jacobian`])
//!
//!   S_jac = -4 sum_{x,mu} sigma_mu(x) = -4 sum_{x,mu} ln|E_mu(x)|,
//!
//! which is the same distribution exp(-S) d^4E as before. S_jac is part of H,
//! not of the physical action: it does not appear in [`Action`] or in the
//! measurements.
//!
//! Each link has a momentum in its algebra: p_L, p_R and p_q in R^3 and
//! p_sigma in R, with H = 1/2 sum |p|^2 + S + S_jac. The equations of motion
//! are
//!
//!   U -> exp(dt p) U   (the SU(2) `step`, for L and R),
//!   E -> e^{dt p_sigma} exp(dt p_q) E,
//!   p -> p - dt F,
//!
//! where F is the derivative of S + S_jac along that step. For L and R these
//! are [`Action::force_l`] and [`Action::force_r`]. For E they are projections
//! of the gradient dS/dE ([`Action::force_e`]) on the two directions of the
//! step: F_sigma = dS/dE . E - 4 along the scaling, and
//! (F_q)_k = dS/dE . (T_k E) along the rotation exp(t e_k), where
//! T_k = (0, e_k / 2) is its generator as a quaternion. The scaling and the
//! rotation commute, and each preserves its measure (d sigma and the Haar
//! measure), so leapfrog with these updates is reversible and volume
//! preserving, and accepting with probability min(1, exp(-Delta H)) is exact
//! for any dt.
//!
//! For thermalization there are two variants of the accept/reject step:
//! [`weighted_trajectory`] accepts with min(1, exp(-weight Delta H)), which
//! keeps every trajectory at weight 0 (a hot start) and is [`trajectory`] at
//! weight 1, and [`descent_trajectory`] starts from zero momenta, always
//! keeps the result and moves downhill in S + S_jac (a cold start).
//!
//! Frozen boundary links have zero momentum and force, never move, and are
//! left out of S_jac.
//!
//! Near a degenerate frame (det E_x -> 0) the forces grow without bound, and
//! a single step can make a frame exactly singular or non-finite, where the
//! action is not defined. The integration then stops and the trajectory
//! counts as Delta H = infinity: [`trajectory`] and [`weighted_trajectory`]
//! reject it, and [`descent_trajectory`] restores the old fields. This keeps HMC
//! exact, since the reversed trajectory meets the same singularity.

use nalgebra::Vector3;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::action::{Action, TERM_NAMES};
use crate::chiral::{LField, RField};
use crate::lattice::{Dir, LinkField, Site};
use crate::link_variable::{LinkVariable, Quat, Su2};
use crate::metropolis::accept;
use crate::vielbein::{self, EField};

/// Power of |E| in the flat measure of one E link in polar form,
/// d^4E = |E|^4 d ln|E| dq.
const JACOBIAN_POWER: f64 = 4.0;

/// Momenta of the three fields.
#[derive(Clone, Debug)]
pub struct Momenta {
    /// Momenta of L, one algebra vector per link.
    pub l: LinkField<Vector3<f64>>,
    /// Momenta of R, one algebra vector per link.
    pub r: LinkField<Vector3<f64>>,
    /// Momenta of sigma = ln|E|, one number per link.
    pub e_sigma: LinkField<f64>,
    /// Momenta of the direction q = E / |E|, one algebra vector per link.
    pub e_q: LinkField<Vector3<f64>>,
}

impl Momenta {
    /// Momenta with independent standard Gaussian components, on the lattice
    /// of `e`. Zero on frozen boundary links.
    pub fn gaussian<R: Rng + ?Sized>(e: &EField, rng: &mut R) -> Self {
        let lat = e.lattice();
        let mut g = || -> f64 { StandardNormal.sample(rng) };
        let mut l = LinkField::from_fn(lat, |_, _| Vector3::new(g(), g(), g()));
        let mut r = LinkField::from_fn(lat, |_, _| Vector3::new(g(), g(), g()));
        let mut e_sigma = LinkField::from_fn(lat, |_, _| g());
        let mut e_q = LinkField::from_fn(lat, |_, _| Vector3::new(g(), g(), g()));
        for x in (0..lat.volume()).map(Site) {
            for m in Dir::ALL.into_iter().filter(|&m| lat.is_frozen(x, m)) {
                l[(x, m)] = Vector3::zeros();
                r[(x, m)] = Vector3::zeros();
                e_sigma[(x, m)] = 0.0;
                e_q[(x, m)] = Vector3::zeros();
            }
        }
        Self { l, r, e_sigma, e_q }
    }

    /// Zero momenta on the lattice of `e`.
    pub fn zero(e: &EField) -> Self {
        let lat = e.lattice();
        Self {
            l: LinkField::filled(lat, Vector3::zeros()),
            r: LinkField::filled(lat, Vector3::zeros()),
            e_sigma: LinkField::filled(lat, 0.0),
            e_q: LinkField::filled(lat, Vector3::zeros()),
        }
    }

    /// Kinetic energy 1/2 sum |p|^2.
    pub fn kinetic(&self) -> f64 {
        let lat = self.l.lattice();
        let mut sum = 0.0;
        for x in lat.sites() {
            for m in Dir::ALL {
                sum += self.l[(x, m)].norm_squared()
                    + self.r[(x, m)].norm_squared()
                    + self.e_sigma[(x, m)].powi(2)
                    + self.e_q[(x, m)].norm_squared();
            }
        }
        0.5 * sum
    }

    /// Flips the sign of every momentum.
    pub fn negate(&mut self) {
        let lat = self.l.lattice().clone();
        for x in lat.sites() {
            for m in Dir::ALL {
                self.l[(x, m)] = -self.l[(x, m)];
                self.r[(x, m)] = -self.r[(x, m)];
                self.e_sigma[(x, m)] = -self.e_sigma[(x, m)];
                self.e_q[(x, m)] = -self.e_q[(x, m)];
            }
        }
    }
}

/// Jacobian term of the polar coordinates of E (see the module doc):
/// S_jac = -4 sum ln|E| over the links that are not frozen. Part of H, not
/// of the action.
pub fn jacobian(e: &EField) -> f64 {
    let lat = e.lattice();
    let mut sum = 0.0;
    for x in lat.sites() {
        for m in Dir::ALL.into_iter().filter(|&m| !lat.is_frozen(x, m)) {
            sum += e[(x, m)].norm().ln();
        }
    }
    -JACOBIAN_POWER * sum
}

/// The HMC step of one E link: E -> e^sigma exp(a) E, a scaling of its
/// length by e^sigma and a left rotation by the SU(2) element exp(a) (the
/// same exponential as the SU(2) `step`).
fn scale_rotate(e: Quat, sigma: f64, a: &Vector3<f64>) -> Quat {
    Su2::from_scaled_axis(*a).into_inner() * e * sigma.exp()
}

/// Projection of the gradient `grad` = dS/dE of one E link on the HMC step
/// (see the module doc): grad . E along sigma and
/// (F_q)_k = grad . (T_k E) with T_k = (0, e_k / 2) along q. Without the
/// Jacobian term.
fn project_on_step(grad: &Quat, e: &Quat) -> (f64, Vector3<f64>) {
    let f_q = Vector3::from_fn(|k, _| {
        let t = Quat::from_imag(Vector3::ith(k, 0.5));
        grad.coords.dot(&(t * e).coords)
    });
    (grad.coords.dot(&e.coords), f_q)
}

/// Forces on sigma and q of one E link from the gradient `grad` = dS/dE:
/// the projection [`project_on_step`], with the Jacobian force -4 added on
/// sigma.
fn polar_force(grad: &Quat, e: &Quat) -> (f64, Vector3<f64>) {
    let (f_sigma, f_q) = project_on_step(grad, e);
    (f_sigma - JACOBIAN_POWER, f_q)
}

/// Size of the force of each action term, for diagnostics: the root mean
/// square over the links that are not frozen of
/// sqrt(|F_L|^2 + |F_R|^2 + F_sigma^2 + |F_q|^2), in the coordinates HMC
/// moves in. The names are [`TERM_NAMES`] followed by "jacobian", whose
/// force is -4 on every sigma.
pub fn force_norms(action: &Action, l: &LField, r: &RField, e: &EField) -> Vec<(&'static str, f64)> {
    let lat = e.lattice();
    let mut sums = [0.0; TERM_NAMES.len()];
    let mut n = 0usize;
    for x in lat.sites() {
        for m in Dir::ALL.into_iter().filter(|&m| !lat.is_frozen(x, m)) {
            n += 1;
            for (sum, f) in sums.iter_mut().zip(action.term_forces(l, r, e, x, m)) {
                let (f_sigma, f_q) = project_on_step(&f.e, &e[(x, m)]);
                *sum += f.l.norm_squared() + f.r.norm_squared() + f_sigma * f_sigma + f_q.norm_squared();
            }
        }
    }
    let mut norms: Vec<_> = TERM_NAMES.iter().zip(sums).map(|(&name, s)| (name, (s / n as f64).sqrt())).collect();
    norms.push(("jacobian", JACOBIAN_POWER));
    norms
}

/// Forces on L, R, sigma and q at the current fields.
struct Forces {
    l: LinkField<Vector3<f64>>,
    r: LinkField<Vector3<f64>>,
    e_sigma: LinkField<f64>,
    e_q: LinkField<Vector3<f64>>,
}

impl Forces {
    /// Computes all forces. Frozen links have zero gradient in E, and their
    /// constant Jacobian part is left out, so their forces are zero.
    fn new(action: &Action, l: &LField, r: &RField, e: &EField) -> Self {
        let lat = e.lattice();
        let grad = action.force_e(l, r, e);
        let polar = |x: Site, m: Dir| {
            if lat.is_frozen(x, m) { (0.0, Vector3::zeros()) } else { polar_force(&grad[(x, m)], &e[(x, m)]) }
        };
        Self {
            l: action.force_l(l, r, e),
            r: action.force_r(l, r, e),
            e_sigma: LinkField::from_fn(lat, |x, m| polar(x, m).0),
            e_q: LinkField::from_fn(lat, |x, m| polar(x, m).1),
        }
    }

    /// Momentum step p -> p - h F.
    fn kick(&self, p: &mut Momenta, h: f64) {
        for x in self.l.lattice().sites() {
            for m in Dir::ALL {
                p.l[(x, m)] -= self.l[(x, m)] * h;
                p.r[(x, m)] -= self.r[(x, m)] * h;
                p.e_sigma[(x, m)] -= self.e_sigma[(x, m)] * h;
                p.e_q[(x, m)] -= self.e_q[(x, m)] * h;
            }
        }
    }
}

/// Momentum step p -> p - h F, with all forces at the current fields.
fn kick(action: &Action, l: &LField, r: &RField, e: &EField, p: &mut Momenta, h: f64) {
    Forces::new(action, l, r, e).kick(p, h);
}

/// Field step U -> exp(h p) U for L and R and
/// E -> e^{h p_sigma} exp(h p_q) E, skipping frozen boundary links.
fn drift(l: &mut LField, r: &mut RField, e: &mut EField, p: &Momenta, h: f64) {
    let lat = e.lattice().clone();
    for x in lat.sites() {
        for m in Dir::ALL.into_iter().filter(|&m| !lat.is_frozen(x, m)) {
            l[(x, m)] = l[(x, m)].step(&(p.l[(x, m)] * h));
            r[(x, m)] = r[(x, m)].step(&(p.r[(x, m)] * h));
            e[(x, m)] = scale_rotate(e[(x, m)], p.e_sigma[(x, m)] * h, &(p.e_q[(x, m)] * h));
        }
    }
}

/// Whether every frame E_x in the action has a finite, non-zero
/// determinant, so that the action and the forces are defined.
fn frames_regular(e: &EField) -> bool {
    e.lattice().sites().all(|x| {
        let d = vielbein::det(e, x);
        d.is_finite() && d != 0.0
    })
}

/// Leapfrog integration of `n_steps` steps of size `dt`: a half kick, then
/// alternating drifts and kicks, ending with a half kick. Returns false, with
/// the fields and momenta partially updated, if a drift makes a frame
/// singular or non-finite ([`frames_regular`]); the integration stops there.
#[allow(clippy::too_many_arguments)]
pub fn leapfrog(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, p: &mut Momenta, n_steps: usize, dt: f64,
) -> bool {
    kick(action, l, r, e, p, dt / 2.0);
    for i in 0..n_steps {
        drift(l, r, e, p, dt);
        if !frames_regular(e) {
            return false;
        }
        let h = if i + 1 == n_steps { dt / 2.0 } else { dt };
        kick(action, l, r, e, p, h);
    }
    true
}

/// The Hamiltonian H = 1/2 sum |p|^2 + S + S_jac.
fn hamiltonian(action: &Action, l: &LField, r: &RField, e: &EField, p: &Momenta) -> f64 {
    p.kinetic() + action.total(l, r, e) + jacobian(e)
}

/// Integrates from momenta `p` and returns Delta H: infinity if the
/// integration stopped at a singular frame (the fields are then partially
/// updated) or if Delta H is not a number.
#[allow(clippy::too_many_arguments)]
fn integrate(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, mut p: Momenta, n_steps: usize, dt: f64,
) -> f64 {
    let h0 = hamiltonian(action, l, r, e, &p);
    if !leapfrog(action, l, r, e, &mut p, n_steps, dt) {
        return f64::INFINITY;
    }
    let delta_h = hamiltonian(action, l, r, e, &p) - h0;
    if delta_h.is_nan() { f64::INFINITY } else { delta_h }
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

/// An HMC trajectory for thermalization, accepted with probability
/// min(1, exp(-weight Delta H)): weight 1 is [`trajectory`], weight 0 keeps
/// every trajectory (a hot start), and between them large
/// increases of H are still suppressed. A trajectory that reaches a singular
/// frame is always rejected. Not exact for weight != 1. Returns whether it
/// was accepted and Delta H.
#[allow(clippy::too_many_arguments)]
pub fn weighted_trajectory<R: Rng + ?Sized>(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, n_steps: usize, dt: f64, weight: f64,
    rng: &mut R,
) -> (bool, f64) {
    let (l0, r0, e0) = (l.clone(), r.clone(), e.clone());
    let p = Momenta::gaussian(e, rng);
    let delta_h = integrate(action, l, r, e, p, n_steps, dt);
    let accepted = delta_h.is_finite() && accept(weight * delta_h, rng);
    if !accepted {
        (*l, *r, *e) = (l0, r0, e0);
    }
    (accepted, delta_h)
}

/// A trajectory from zero momenta that is always kept, for a cold start: the
/// fields move downhill in S + S_jac. If it reaches a singular frame the old
/// fields are restored and the result is infinity. Returns the change of
/// the action S.
pub fn descent_trajectory(
    action: &Action, l: &mut LField, r: &mut RField, e: &mut EField, n_steps: usize, dt: f64,
) -> f64 {
    let (l0, r0, e0) = (l.clone(), r.clone(), e.clone());
    let s0 = action.total(l, r, e);
    if integrate(action, l, r, e, Momenta::zero(e), n_steps, dt) == f64::INFINITY {
        (*l, *r, *e) = (l0, r0, e0);
        return f64::INFINITY;
    }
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
            weighted_trajectory(&ACTION, &mut l, &mut r, &mut e, 10, 0.02, 0.0, &mut rng);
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
        let h0 = hamiltonian(&ACTION, &l, &r, &e, &p);
        leapfrog(&ACTION, &mut l, &mut r, &mut e, &mut p, n_steps, dt);
        hamiltonian(&ACTION, &l, &r, &e, &p) - h0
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
                assert_relative_eq!(p.e_sigma[(x, m)], p0.e_sigma[(x, m)], epsilon = 1e-9);
                assert_relative_eq!(p.e_q[(x, m)], p0.e_q[(x, m)], epsilon = 1e-9);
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
    fn polar_e_forces_match_finite_differences() {
        // Moves one E link along the HMC step and compares the change of
        // S + S_jac with the projected forces.
        let mut rng = StdRng::seed_from_u64(26);
        let (l, r, e) = fields(&mut rng);
        let forces = Forces::new(&ACTION, &l, &r, &e);
        let (x, m) = (crate::lattice::Site(5), Dir(2));
        let h = 1e-5;
        let s_along = |sigma: f64, a: Vector3<f64>| {
            let mut e = e.clone();
            e[(x, m)] = scale_rotate(e[(x, m)], sigma, &a);
            ACTION.total(&l, &r, &e) + jacobian(&e)
        };
        let fd_sigma = (s_along(h, Vector3::zeros()) - s_along(-h, Vector3::zeros())) / (2.0 * h);
        assert_relative_eq!(forces.e_sigma[(x, m)], fd_sigma, max_relative = 1e-6);
        for k in 0..3 {
            let a = Vector3::ith(k, h);
            let fd = (s_along(0.0, a) - s_along(0.0, -a)) / (2.0 * h);
            assert_relative_eq!(forces.e_q[(x, m)][k], fd, max_relative = 1e-6, epsilon = 1e-8);
        }
    }

    #[test]
    fn scale_rotate_scales_the_length_and_keeps_it_under_rotation() {
        let e = Quat::new(0.3, -1.2, 0.5, 2.0);
        let moved = scale_rotate(e, 0.7, &Vector3::new(0.4, -0.1, 0.9));
        assert_relative_eq!(moved.norm(), e.norm() * 0.7_f64.exp(), max_relative = 1e-12);
    }

    #[test]
    fn term_forces_sum_to_the_total_force() {
        let mut rng = StdRng::seed_from_u64(25);
        let (l, r, e) = fields(&mut rng);
        let (x, m) = (crate::lattice::Site(3), Dir(1));
        let terms = ACTION.term_forces(&l, &r, &e, x, m);
        let sum_e = terms.iter().fold(Quat::new(0.0, 0.0, 0.0, 0.0), |s, f| s + f.e);
        let sum_l = terms.iter().fold(Vector3::zeros(), |s, f| s + f.l);
        let sum_r = terms.iter().fold(Vector3::zeros(), |s, f| s + f.r);
        assert_relative_eq!(sum_e, ACTION.force_e(&l, &r, &e)[(x, m)], epsilon = 1e-10);
        assert_relative_eq!(sum_l, ACTION.force_l(&l, &r, &e)[(x, m)], epsilon = 1e-10);
        assert_relative_eq!(sum_r, ACTION.force_r(&l, &r, &e)[(x, m)], epsilon = 1e-10);
    }

    #[test]
    fn a_zero_link_makes_the_frames_singular() {
        let mut rng = StdRng::seed_from_u64(28);
        let (_, _, mut e) = fields(&mut rng);
        assert!(frames_regular(&e));
        e[(crate::lattice::Site(2), Dir(3))] = Quat::new(0.0, 0.0, 0.0, 0.0);
        assert!(!frames_regular(&e));
    }

    #[test]
    fn descent_lowers_the_action() {
        let mut rng = StdRng::seed_from_u64(24);
        let (mut l, mut r, mut e) = fields(&mut rng);
        let ds = descent_trajectory(&ACTION, &mut l, &mut r, &mut e, 5, 0.01);
        assert!(ds < 0.0, "action change {ds}");
    }

    #[test]
    fn weighted_trajectory_at_weight_zero_keeps_the_new_fields() {
        let mut rng = StdRng::seed_from_u64(26);
        let (l0, r0, e0) = fields(&mut rng);
        let (mut l, mut r, mut e) = (l0.clone(), r0.clone(), e0.clone());
        let (accepted, dh) = weighted_trajectory(&ACTION, &mut l, &mut r, &mut e, 2, 0.1, 0.0, &mut rng);
        assert!(accepted && dh.is_finite(), "Delta H {dh}");
        let x = crate::lattice::Site(4);
        assert_ne!(e[(x, Dir(2))], e0[(x, Dir(2))]);
    }

    #[test]
    fn weighted_trajectory_rejects_a_singular_frame_at_weight_zero() {
        let mut rng = StdRng::seed_from_u64(25);
        let (l0, r0, e0) = fields(&mut rng);
        let (mut l, mut r, mut e) = (l0.clone(), r0.clone(), e0.clone());
        let (accepted, dh) = weighted_trajectory(&ACTION, &mut l, &mut r, &mut e, 2, 1.0, 0.0, &mut rng);
        assert!(!accepted && dh == f64::INFINITY, "Delta H {dh}");
        let x = crate::lattice::Site(4);
        assert_eq!(l[(x, Dir(1))], l0[(x, Dir(1))]);
        assert_eq!(e[(x, Dir(2))], e0[(x, Dir(2))]);
    }
}
