//! Observables built from several fields.
//!
//! The length of the torus in direction m is the translation part of the
//! Poincare holonomy around it. Starting at x0 and going around,
//!
//!   b = sum_t (L_{x0} ... L_{x_t - 1}) E_{x_t} (L... -> R...)†,
//!
//! each E link transported back to x0 with L on the left and R on the right.
//! A rotation at x0 changes b to Lambda_L b Lambda_R†, so |b| is invariant.

use crate::chiral::{LField, RField};
use crate::lattice::{Dir, Site};
use crate::link_variable::{Quat, Su2};
use crate::vielbein::EField;

/// Length of the torus in direction m, |b| averaged over the starting sites
/// with coordinate m equal to 0.
pub fn torus_length(l: &LField, r: &RField, e: &EField, m: Dir) -> f64 {
    let lat = e.lattice();
    let starts: Vec<Site> = lat.sites().filter(|&x| lat.coords(x)[m.0] == 0).collect();
    let mut sum = 0.0;
    for &x0 in &starts {
        let (mut hol_l, mut hol_r) = (Su2::identity(), Su2::identity());
        let mut b = Quat::new(0.0, 0.0, 0.0, 0.0);
        let mut y = x0;
        for _ in 0..lat.size()[m.0] {
            b += *hol_l.quaternion() * e[(y, m)] * hol_r.quaternion().conjugate();
            hol_l *= l[(y, m)];
            hol_r *= r[(y, m)];
            y = lat.up(y, m);
        }
        sum += b.norm();
    }
    sum / starts.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::link_variable::Su2Field;
    use approx::assert_relative_eq;
    use std::sync::Arc;

    #[test]
    fn flat_unit_frame_has_lattice_extent_as_length() {
        let lat = Arc::new(Lattice::new([3, 2, 5, 4]));
        let l = LField::new(Su2Field::filled(&lat, Su2::identity()));
        let r = RField::new(Su2Field::filled(&lat, Su2::identity()));
        let e = EField::from_fn(&lat, |_, m| {
            let mut c = [0.0; 4];
            c[m.0] = 1.0;
            Quat::new(c[0], c[1], c[2], c[3])
        });
        for m in Dir::ALL {
            assert_relative_eq!(torus_length(&l, &r, &e, m), lat.size()[m.0] as f64, epsilon = 1e-12);
        }
    }

    #[test]
    fn length_is_rotation_invariant() {
        use crate::{rotation, vielbein};
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let mut rng = StdRng::seed_from_u64(11);
        let l: LField = rotation::random(&lat, &mut rng, 1.0);
        let r: RField = rotation::random(&lat, &mut rng, 1.0);
        let e = vielbein::random(&lat, &mut rng, 1.0);
        let h_l: Vec<Su2> = lat.sites().map(|_| crate::link_variable::update(Su2::identity(), &mut rng, 1.0)).collect();
        let h_r: Vec<Su2> = lat.sites().map(|_| crate::link_variable::update(Su2::identity(), &mut rng, 1.0)).collect();
        let l2 = LField::new(Su2Field::from_fn(&lat, |x, m| h_l[x.0] * l[(x, m)] * h_l[lat.up(x, m).0].inverse()));
        let r2 = RField::new(Su2Field::from_fn(&lat, |x, m| h_r[x.0] * r[(x, m)] * h_r[lat.up(x, m).0].inverse()));
        let e2 = EField::from_fn(&lat, |x, m| *h_l[x.0].quaternion() * e[(x, m)] * h_r[x.0].quaternion().conjugate());
        for m in Dir::ALL {
            assert_relative_eq!(torus_length(&l2, &r2, &e2, m), torus_length(&l, &r, &e, m), max_relative = 1e-10);
        }
    }
}
