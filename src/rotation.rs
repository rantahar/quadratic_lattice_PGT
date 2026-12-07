//! The rotation fields L and R and quantities derived from them.
//!
//! L and R are [`ChiralField`](crate::chiral::ChiralField)s: SU(2) link
//! fields tagged with their chirality. Quantities that are the same for both
//! work on the underlying [`Su2Field`]; quantities that differ are traits
//! implemented for the chirality tags.
//!
//! With the open boundary, plaquettes that touch the ghost slice count as
//! zero ([`plaquette_vanishes`]); the action uses them through
//! [`im_plaquette`] and [`plaquette_derivative`].

use std::sync::Arc;

use nalgebra::Vector3;
use rand::Rng;

use crate::chiral::ChiralField;
use crate::lattice::{Boundary, Dir, Lattice, Site};
use crate::link_variable::{Quat, Su2, Su2Field, update};

/// Plaquette U_pq(x) = U_p(x) U_q(x+p) U_p(x+q)† U_q(x)† of an SU(2) field.
pub fn plaquette(u: &Su2Field, x: Site, p: Dir, q: Dir) -> Su2 {
    let lat = u.lattice();
    u[(x, p)] * u[(lat.up(x, p), q)] * u[(lat.up(x, q), p)].inverse() * u[(x, q)].inverse()
}

/// Whether the plaquette (p, q) at x counts as zero: with the open boundary,
/// when it contains a frozen link of the ghost slice.
pub fn plaquette_vanishes(lat: &Lattice, x: Site, p: Dir, q: Dir) -> bool {
    lat.boundary() == Boundary::Open
        && (lat.is_frozen(x, p) || lat.is_frozen(lat.up(x, p), q) || lat.is_frozen(lat.up(x, q), p) || lat.is_frozen(x, q))
}

/// Im P_pq(x), zero for a plaquette that vanishes at the open boundary.
pub fn im_plaquette(u: &Su2Field, x: Site, p: Dir, q: Dir) -> Vector3<f64> {
    if plaquette_vanishes(u.lattice(), x, p, q) { Vector3::zeros() } else { plaquette(u, x, p, q).imag() }
}

/// Derivatives of the plaquette P_pq(y) with respect to the link (x, m) of
/// the same field: d/dt P at t = 0 with U_{x,m} -> exp(t e_k) U_{x,m}, the
/// step of [`crate::link_variable::LinkVariable`], for k = 0, 1, 2.
///
/// Moving the generator g to the front of the path, P -> (B g B†) P, where B
/// is the product of the path up to where g sits: before U, or after U† for
/// a link traversed backwards (where g† = 1 - e_k t/2 + ...). The derivative
/// of exp(t e_k) is the pure quaternion e_k/2. Zero if the plaquette does not
/// contain the link, or vanishes at the open boundary.
pub fn plaquette_derivative(u: &Su2Field, y: Site, p: Dir, q: Dir, x: Site, m: Dir) -> [Quat; 3] {
    let lat = u.lattice();
    if plaquette_vanishes(lat, y, p, q) {
        return [Quat::new(0.0, 0.0, 0.0, 0.0); 3];
    }
    let path = [(y, p, false), (lat.up(y, p), q, false), (lat.up(y, q), p, true), (y, q, true)];
    let factor = |(s, d, back): (Site, Dir, bool)| {
        let v = *u[(s, d)].quaternion();
        if back { v.conjugate() } else { v }
    };
    let plaq = path.iter().fold(Quat::identity(), |acc, &l| acc * factor(l));
    let mut deriv = [Quat::new(0.0, 0.0, 0.0, 0.0); 3];
    let mut prefix = Quat::identity();
    for &(s, d, back) in &path {
        let f = factor((s, d, back));
        if (s, d) == (x, m) {
            let (b, sign) = if back { (prefix * f, -1.0) } else { (prefix, 1.0) };
            for (k, dk) in deriv.iter_mut().enumerate() {
                let mut v = nalgebra::Vector3::zeros();
                v[k] = 0.5;
                *dk += b * Quat::from_imag(v) * b.conjugate() * plaq * sign;
            }
        }
        prefix = prefix * f;
    }
    deriv
}

/// Polyakov loop in direction m: 1/2 Tr of the product of the links around
/// the torus in direction m, averaged over the starting sites with
/// coordinate m equal to 0, off the ghost slice. It is the rotation picked
/// up going around the torus, 1 for no rotation. With a ghost slice, the
/// loop in direction 0 is the T links from slice 0 to the ghost slice.
pub fn polyakov(u: &Su2Field, m: Dir) -> f64 {
    let lat = u.lattice();
    let starts: Vec<Site> = lat.sites().filter(|&x| lat.coords(x)[m.0] == 0 && !lat.is_ghost(x)).collect();
    let mut sum = 0.0;
    for &x0 in &starts {
        let mut hol = Su2::identity();
        let mut y = x0;
        for _ in 0..lat.size()[m.0] {
            hol *= u[(y, m)];
            y = lat.up(y, m);
        }
        sum += hol.quaternion().w;
    }
    sum / starts.len() as f64
}

/// L or R with every link the identity.
pub fn identity<C>(lattice: &Arc<Lattice>) -> ChiralField<C> {
    ChiralField::new(Su2Field::filled(lattice, Su2::identity()))
}

/// Random L or R configuration: each link is the identity moved by one random
/// step of size `eps`. Frozen boundary links are the identity.
pub fn random<C, R: Rng + ?Sized>(lattice: &Arc<Lattice>, rng: &mut R, eps: f64) -> ChiralField<C> {
    ChiralField::new(Su2Field::from_fn(lattice, |x, m| {
        let u = update(Su2::identity(), rng, eps);
        if lattice.is_frozen(x, m) { Su2::identity() } else { u }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use approx::assert_relative_eq;
    use nalgebra::Vector3;
    use std::sync::Arc;

    #[test]
    fn plaquette_derivative_matches_finite_difference() {
        use crate::link_variable::LinkVariable;
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let mut rng = StdRng::seed_from_u64(14);
        let u: Su2Field = Su2Field::from_fn(&lat, |_, _| update(Su2::identity(), &mut rng, 1.0));
        let y = lat.index([1, 0, 2, 1]);
        let (p, q) = (Dir(0), Dir(1));
        let h = 1e-6;
        // The four links of the plaquette, and one link not in it.
        let links = [(y, p), (lat.up(y, p), q), (lat.up(y, q), p), (y, q), (y, Dir(2))];
        for (x, m) in links {
            let deriv = plaquette_derivative(&u, y, p, q, x, m);
            for (k, dk) in deriv.iter().enumerate() {
                let mut a = Vector3::zeros();
                a[k] = h;
                let (mut up, mut dn) = (u.clone(), u.clone());
                up[(x, m)] = u[(x, m)].step(&a);
                dn[(x, m)] = u[(x, m)].step(&-a);
                let fd = (*plaquette(&up, y, p, q).quaternion() - *plaquette(&dn, y, p, q).quaternion()) / (2.0 * h);
                assert_relative_eq!(*dk, fd, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn polyakov_of_identity_is_one() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let u = Su2Field::filled(&lat, Su2::identity());
        for m in Dir::ALL {
            assert_relative_eq!(polyakov(&u, m), 1.0);
        }
    }

    #[test]
    fn polyakov_of_constant_rotation_is_cos_of_total_angle() {
        // Every link a rotation by angle 0.3 about one axis: the loop of
        // extent 3 is the half angle 3 * 0.15 in 1/2 Tr.
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], crate::lattice::Boundary::Periodic));
        let q = Su2::from_scaled_axis(Vector3::new(0.0, 0.0, 0.3));
        let u = Su2Field::filled(&lat, q);
        assert_relative_eq!(polyakov(&u, Dir(0)), (3.0 * 0.15_f64).cos(), epsilon = 1e-12);
        assert_relative_eq!(polyakov(&u, Dir(1)), (2.0 * 0.15_f64).cos(), epsilon = 1e-12);
    }

    #[test]
    fn plaquette_of_single_link_excitation() {
        let lat = Arc::new(Lattice::cubic(3));
        let x0 = lat.index([1, 1, 1, 1]);
        let q = Su2::from_scaled_axis(Vector3::new(0.2, -0.4, 0.3));
        let mut l = Su2Field::filled(&lat, Su2::identity());
        l[(x0, Dir(2))] = q;
        assert_relative_eq!(plaquette(&l, x0, Dir(2), Dir(3)), q, epsilon = 1e-15);
        assert_relative_eq!(plaquette(&l, x0, Dir(0), Dir(2)), q.inverse(), epsilon = 1e-15);
        assert_relative_eq!(plaquette(&l, lat.down(x0, Dir(0)), Dir(0), Dir(2)), q, epsilon = 1e-15);
        assert_relative_eq!(plaquette(&l, x0, Dir(0), Dir(1)), Su2::identity());
    }
}
