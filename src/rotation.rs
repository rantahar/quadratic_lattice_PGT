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
