//! The rotation fields L and R and quantities derived from them.
//!
//! L and R are [`ChiralField`](crate::chiral::ChiralField)s: SU(2) link
//! fields tagged with their chirality. Quantities that are the same for both
//! work on the underlying [`Su2Field`]; quantities that differ are traits
//! implemented for the chirality tags.

use std::sync::Arc;

use rand::Rng;

use crate::chiral::ChiralField;
use crate::lattice::{Dir, Lattice, Site};
use crate::link_variable::{Su2, Su2Field, update};

/// Plaquette U_pq(x) = U_p(x) U_q(x+p) U_p(x+q)† U_q(x)† of an SU(2) field.
pub fn plaquette(u: &Su2Field, x: Site, p: Dir, q: Dir) -> Su2 {
    let lat = u.lattice();
    u[(x, p)] * u[(lat.up(x, p), q)] * u[(lat.up(x, q), p)].inverse() * u[(x, q)].inverse()
}

/// Polyakov loop in direction m: 1/2 Tr of the product of the links around
/// the torus in direction m, averaged over the starting sites with
/// coordinate m equal to 0. It is the rotation picked up going around the
/// torus, 1 for no rotation.
pub fn polyakov(u: &Su2Field, m: Dir) -> f64 {
    let lat = u.lattice();
    let starts: Vec<Site> = lat.sites().filter(|&x| lat.coords(x)[m.0] == 0).collect();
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

/// Random L or R configuration: each link is the identity moved by one random
/// step of size `eps`.
pub fn random<C, R: Rng + ?Sized>(lattice: &Arc<Lattice>, rng: &mut R, eps: f64) -> ChiralField<C> {
    ChiralField::new(Su2Field::from_fn(lattice, |_, _| update(Su2::identity(), rng, eps)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use approx::assert_relative_eq;
    use nalgebra::Vector3;
    use std::sync::Arc;

    #[test]
    fn polyakov_of_identity_is_one() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let u = Su2Field::filled(&lat, Su2::identity());
        for m in Dir::ALL {
            assert_relative_eq!(polyakov(&u, m), 1.0);
        }
    }

    #[test]
    fn polyakov_of_constant_rotation_is_cos_of_total_angle() {
        // Every link a rotation by angle 0.3 about one axis: the loop of
        // extent 3 is the half angle 3 * 0.15 in 1/2 Tr.
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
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
