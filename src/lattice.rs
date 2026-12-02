//! Periodic 4D hypercubic lattice: site indexing and link storage.
//!
//! Sites are numbered 0..volume with direction 0 running fastest. A site is
//! either a flat index (`usize`) or a coordinate array `[usize; DIM]`.
//! Directions are plain labels `m` in `0..DIM`. All shifts wrap around
//! periodically, so the lattice is a 4-torus (T^3 x S^1 in the thermal
//! setup, where the extents may differ per direction).

use std::ops::{Index, IndexMut};

/// Number of space-time dimensions.
pub const DIM: usize = 4;

/// Geometry of a periodic hypercubic lattice with extents `size[m]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lattice {
    size: [usize; DIM],
}

impl Lattice {
    /// Creates a lattice with the given extent in each direction.
    ///
    /// Panics if any extent is zero.
    pub fn new(size: [usize; DIM]) -> Self {
        assert!(size.iter().all(|&l| l > 0), "lattice extents must be positive");
        Self { size }
    }

    /// Creates an L^4 lattice.
    pub fn cubic(l: usize) -> Self {
        Self::new([l; DIM])
    }

    /// Extent in each direction.
    pub fn size(&self) -> [usize; DIM] {
        self.size
    }

    /// Number of sites.
    pub fn volume(&self) -> usize {
        self.size.iter().product()
    }

    /// Flat index of the site with coordinates `x` (each taken modulo the extent).
    pub fn index(&self, x: [usize; DIM]) -> usize {
        let mut i = 0;
        for m in (0..DIM).rev() {
            i = i * self.size[m] + x[m] % self.size[m];
        }
        i
    }

    /// Coordinates of the site with flat index `i`.
    pub fn coords(&self, mut i: usize) -> [usize; DIM] {
        let mut x = [0; DIM];
        for m in 0..DIM {
            x[m] = i % self.size[m];
            i /= self.size[m];
        }
        x
    }

    /// The site one step from `i` in direction `m`: x+m.
    pub fn up(&self, i: usize, m: usize) -> usize {
        let mut x = self.coords(i);
        x[m] = (x[m] + 1) % self.size[m];
        self.index(x)
    }

    /// The site one step from `i` against direction `m`: x-m.
    pub fn down(&self, i: usize, m: usize) -> usize {
        let mut x = self.coords(i);
        x[m] = (x[m] + self.size[m] - 1) % self.size[m];
        self.index(x)
    }

    /// Iterator over all flat site indices.
    pub fn sites(&self) -> std::ops::Range<usize> {
        0..self.volume()
    }
}

/// One value of type `T` per link (x, m), stored contiguously.
///
/// Indexed as `field[(x, m)]` with `x` a flat site index and `m` a direction.
#[derive(Clone, Debug)]
pub struct LinkField<T> {
    data: Vec<T>,
}

impl<T: Clone> LinkField<T> {
    /// Creates a field on `lattice` with every link set to `value`.
    pub fn filled(lattice: &Lattice, value: T) -> Self {
        Self {
            data: vec![value; lattice.volume() * DIM],
        }
    }
}

impl<T> LinkField<T> {
    /// Creates a field on `lattice` with link (x, m) set to `f(x, m)`.
    pub fn from_fn(lattice: &Lattice, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let data = lattice
            .sites()
            .flat_map(|x| (0..DIM).map(move |m| (x, m)))
            .map(|(x, m)| f(x, m))
            .collect();
        Self { data }
    }
}

impl<T> Index<(usize, usize)> for LinkField<T> {
    type Output = T;

    fn index(&self, (x, m): (usize, usize)) -> &T {
        &self.data[x * DIM + m]
    }
}

impl<T> IndexMut<(usize, usize)> for LinkField<T> {
    fn index_mut(&mut self, (x, m): (usize, usize)) -> &mut T {
        &mut self.data[x * DIM + m]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Random lattice extents, small enough to keep tests fast, including 1 and 2.
    fn extents() -> impl Strategy<Value = [usize; DIM]> {
        prop::array::uniform4(1usize..7)
    }

    /// A random lattice together with a random site index on it.
    fn lattice_and_site() -> impl Strategy<Value = (Lattice, usize)> {
        extents().prop_flat_map(|size| {
            let lat = Lattice::new(size);
            (Just(lat), 0..lat.volume())
        })
    }

    #[test]
    fn index_layout_direction_zero_fastest() {
        let lat = Lattice::new([2, 3, 4, 5]);
        assert_eq!(lat.index([0, 0, 0, 0]), 0);
        assert_eq!(lat.index([1, 0, 0, 0]), 1);
        assert_eq!(lat.index([0, 1, 0, 0]), 2);
        assert_eq!(lat.index([0, 0, 1, 0]), 6);
        assert_eq!(lat.index([0, 0, 0, 1]), 24);
        assert_eq!(lat.index([1, 2, 3, 4]), 1 + 2 * 2 + 3 * 6 + 4 * 24);
        assert_eq!(lat.index([1, 2, 3, 4]), lat.volume() - 1);
    }

    #[test]
    fn index_wraps_coordinates() {
        let lat = Lattice::new([2, 3, 4, 5]);
        assert_eq!(lat.index([3, 5, 9, 11]), lat.index([1, 2, 1, 1]));
    }

    #[test]
    fn up_and_down_wrap_at_boundary() {
        let lat = Lattice::new([2, 3, 4, 5]);
        let corner = lat.index([1, 2, 3, 4]);
        assert_eq!(lat.up(corner, 0), lat.index([0, 2, 3, 4]));
        assert_eq!(lat.up(corner, 3), lat.index([1, 2, 3, 0]));
        let origin = lat.index([0, 0, 0, 0]);
        assert_eq!(lat.down(origin, 1), lat.index([0, 2, 0, 0]));
        assert_eq!(lat.down(origin, 2), lat.index([0, 0, 3, 0]));
    }

    #[test]
    fn shift_on_extent_one_is_identity() {
        let lat = Lattice::new([1, 3, 1, 2]);
        for x in lat.sites() {
            assert_eq!(lat.up(x, 0), x);
            assert_eq!(lat.down(x, 2), x);
        }
    }

    #[test]
    fn link_field_from_fn_places_values() {
        let lat = Lattice::new([2, 1, 3, 2]);
        let f = LinkField::from_fn(&lat, |x, m| (x, m));
        for x in lat.sites() {
            for m in 0..DIM {
                assert_eq!(f[(x, m)], (x, m));
            }
        }
    }

    #[test]
    fn link_field_index_mut_touches_one_link() {
        let lat = Lattice::cubic(2);
        let mut f = LinkField::filled(&lat, 0);
        f[(5, 2)] = 7;
        for x in lat.sites() {
            for m in 0..DIM {
                let expected = if (x, m) == (5, 2) { 7 } else { 0 };
                assert_eq!(f[(x, m)], expected);
            }
        }
    }

    proptest! {
        #[test]
        fn coords_index_round_trip((lat, i) in lattice_and_site()) {
            let x = lat.coords(i);
            for m in 0..DIM {
                prop_assert!(x[m] < lat.size()[m]);
            }
            prop_assert_eq!(lat.index(x), i);
        }

        #[test]
        fn down_inverts_up((lat, i) in lattice_and_site(), m in 0..DIM) {
            prop_assert_eq!(lat.down(lat.up(i, m), m), i);
            prop_assert_eq!(lat.up(lat.down(i, m), m), i);
        }

        #[test]
        fn up_changes_only_direction_m((lat, i) in lattice_and_site(), m in 0..DIM) {
            let x = lat.coords(i);
            let y = lat.coords(lat.up(i, m));
            for n in 0..DIM {
                let expected = if n == m { (x[n] + 1) % lat.size()[n] } else { x[n] };
                prop_assert_eq!(y[n], expected);
            }
        }

        #[test]
        fn shifts_commute((lat, i) in lattice_and_site(), m in 0..DIM, n in 0..DIM) {
            prop_assert_eq!(lat.up(lat.up(i, m), n), lat.up(lat.up(i, n), m));
        }

        #[test]
        fn going_around_returns_home((lat, i) in lattice_and_site(), m in 0..DIM) {
            let mut j = i;
            for _ in 0..lat.size()[m] {
                j = lat.up(j, m);
            }
            prop_assert_eq!(j, i);
        }
    }
}
