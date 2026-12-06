//! Periodic 4D hypercubic lattice: site indexing and link storage.
//!
//! Sites are numbered 0..volume with direction 0 running fastest. A site is
//! either a [`Site`] (flat index) or a coordinate array `[usize; DIM]`.
//! Directions are [`Dir`] labels in `0..DIM`. All shifts wrap around
//! periodically, so the lattice is a 4-torus (T^3 x S^1 in the thermal
//! setup, where the extents may differ per direction).

use std::ops::{Index, IndexMut};
use std::sync::Arc;

use rayon::prelude::*;

/// Number of space-time dimensions.
pub const DIM: usize = 4;

/// A lattice site, given by its flat index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Site(pub usize);

/// A direction label in `0..DIM`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Dir(pub usize);

impl Dir {
    /// All directions, in order: `for m in Dir::ALL`.
    pub const ALL: [Dir; DIM] = {
        let mut all = [Dir(0); DIM];
        let mut m = 0;
        while m < DIM {
            all[m] = Dir(m);
            m += 1;
        }
        all
    };
}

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

    /// The site with coordinates `x` (each taken modulo the extent).
    pub fn index(&self, x: [usize; DIM]) -> Site {
        let mut i = 0;
        for m in (0..DIM).rev() {
            i = i * self.size[m] + x[m] % self.size[m];
        }
        Site(i)
    }

    /// Coordinates of site `x`.
    pub fn coords(&self, x: Site) -> [usize; DIM] {
        let mut i = x.0;
        let mut c = [0; DIM];
        for m in 0..DIM {
            c[m] = i % self.size[m];
            i /= self.size[m];
        }
        c
    }

    /// The site one step from `x` in direction `m`: x+m.
    pub fn up(&self, x: Site, m: Dir) -> Site {
        let mut c = self.coords(x);
        c[m.0] = (c[m.0] + 1) % self.size[m.0];
        self.index(c)
    }

    /// The site one step from `x` against direction `m`: x-m.
    pub fn down(&self, x: Site, m: Dir) -> Site {
        let mut c = self.coords(x);
        c[m.0] = (c[m.0] + self.size[m.0] - 1) % self.size[m.0];
        self.index(c)
    }

    /// Iterator over all sites. It does not borrow the lattice (`use<>`), so
    /// a field can be modified inside a loop over its own lattice's sites.
    pub fn sites(&self) -> impl Iterator<Item = Site> + use<> {
        (0..self.volume()).map(Site)
    }

    /// Parallel (rayon) iterator over all sites, for reductions such as
    /// `lat.par_sites().map(|x| term(x)).sum::<f64>()`.
    pub fn par_sites(&self) -> impl IndexedParallelIterator<Item = Site> + use<> {
        (0..self.volume()).into_par_iter().map(Site)
    }
}

/// One value of type `T` per link (x, m) of a lattice, stored contiguously.
///
/// The field shares ownership of the lattice it is defined on through an
/// [`Arc`]: all fields on a lattice point to the same `Lattice`, which lives
/// as long as any of them. Indexed as `field[(x, m)]` with `x` a [`Site`]
/// and `m` a [`Dir`].
#[derive(Clone, Debug)]
pub struct LinkField<T> {
    lattice: Arc<Lattice>,
    data: Vec<T>,
}

impl<T: Clone> LinkField<T> {
    /// Creates a field on `lattice` with every link set to `value`.
    pub fn filled(lattice: &Arc<Lattice>, value: T) -> Self {
        Self {
            lattice: Arc::clone(lattice),
            data: vec![value; lattice.volume() * DIM],
        }
    }
}

impl<T> LinkField<T> {
    /// Creates a field on `lattice` with link (x, m) set to `f(x, m)`.
    pub fn from_fn(lattice: &Arc<Lattice>, mut f: impl FnMut(Site, Dir) -> T) -> Self {
        let mut data = Vec::with_capacity(lattice.volume() * DIM);
        for x in lattice.sites() {
            for m in Dir::ALL {
                data.push(f(x, m));
            }
        }
        Self { lattice: Arc::clone(lattice), data }
    }

    /// Like [`LinkField::from_fn`], with the links computed in parallel.
    pub fn par_from_fn(lattice: &Arc<Lattice>, f: impl Fn(Site, Dir) -> T + Sync) -> Self
    where
        T: Send,
    {
        let data = (0..lattice.volume() * DIM)
            .into_par_iter()
            .map(|i| f(Site(i / DIM), Dir(i % DIM)))
            .collect();
        Self { lattice: Arc::clone(lattice), data }
    }

    /// The lattice this field is defined on.
    pub fn lattice(&self) -> &Arc<Lattice> {
        &self.lattice
    }
}

impl<T> Index<(Site, Dir)> for LinkField<T> {
    type Output = T;

    fn index(&self, (x, m): (Site, Dir)) -> &T {
        &self.data[x.0 * DIM + m.0]
    }
}

impl<T> IndexMut<(Site, Dir)> for LinkField<T> {
    fn index_mut(&mut self, (x, m): (Site, Dir)) -> &mut T {
        &mut self.data[x.0 * DIM + m.0]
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

    /// A random lattice together with a random site on it.
    fn lattice_and_site() -> impl Strategy<Value = (Lattice, Site)> {
        extents().prop_flat_map(|size| {
            let lat = Lattice::new(size);
            (Just(lat), (0..lat.volume()).prop_map(Site))
        })
    }

    /// A random direction.
    fn dir() -> impl Strategy<Value = Dir> {
        (0..DIM).prop_map(Dir)
    }

    #[test]
    fn dir_all_lists_directions_in_order() {
        assert_eq!(Dir::ALL, [Dir(0), Dir(1), Dir(2), Dir(3)]);
    }

    #[test]
    fn index_layout_direction_zero_fastest() {
        let lat = Lattice::new([2, 3, 4, 5]);
        assert_eq!(lat.index([0, 0, 0, 0]), Site(0));
        assert_eq!(lat.index([1, 0, 0, 0]), Site(1));
        assert_eq!(lat.index([0, 1, 0, 0]), Site(2));
        assert_eq!(lat.index([0, 0, 1, 0]), Site(6));
        assert_eq!(lat.index([0, 0, 0, 1]), Site(24));
        assert_eq!(lat.index([1, 2, 3, 4]), Site(1 + 2 * 2 + 3 * 6 + 4 * 24));
        assert_eq!(lat.index([1, 2, 3, 4]), Site(lat.volume() - 1));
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
        assert_eq!(lat.up(corner, Dir(0)), lat.index([0, 2, 3, 4]));
        assert_eq!(lat.up(corner, Dir(3)), lat.index([1, 2, 3, 0]));
        let origin = lat.index([0, 0, 0, 0]);
        assert_eq!(lat.down(origin, Dir(1)), lat.index([0, 2, 0, 0]));
        assert_eq!(lat.down(origin, Dir(2)), lat.index([0, 0, 3, 0]));
    }

    #[test]
    fn shift_on_extent_one_is_identity() {
        let lat = Lattice::new([1, 3, 1, 2]);
        for x in lat.sites() {
            assert_eq!(lat.up(x, Dir(0)), x);
            assert_eq!(lat.down(x, Dir(2)), x);
        }
    }

    #[test]
    fn par_sites_matches_sites() {
        let lat = Lattice::new([2, 3, 1, 2]);
        let par: Vec<Site> = lat.par_sites().collect();
        let seq: Vec<Site> = lat.sites().collect();
        assert_eq!(par, seq);
    }

    #[test]
    fn link_field_from_fn_places_values() {
        let lat = Arc::new(Lattice::new([2, 1, 3, 2]));
        let f = LinkField::from_fn(&lat, |x, m| (x, m));
        for x in lat.sites() {
            for m in Dir::ALL {
                assert_eq!(f[(x, m)], (x, m));
            }
        }
    }

    #[test]
    fn link_field_index_mut_touches_one_link() {
        let lat = Arc::new(Lattice::cubic(2));
        let mut f = LinkField::filled(&lat, 0);
        f[(Site(5), Dir(2))] = 7;
        for x in lat.sites() {
            for m in Dir::ALL {
                let expected = if (x, m) == (Site(5), Dir(2)) { 7 } else { 0 };
                assert_eq!(f[(x, m)], expected);
            }
        }
    }

    #[test]
    fn par_from_fn_matches_from_fn() {
        let lat = Arc::new(Lattice::new([3, 2, 3, 2]));
        let f = |x: Site, m: Dir| 10 * x.0 + m.0;
        let (a, b) = (LinkField::from_fn(&lat, f), LinkField::par_from_fn(&lat, f));
        for x in lat.sites() {
            for m in Dir::ALL {
                assert_eq!(a[(x, m)], b[(x, m)]);
            }
        }
    }

    #[test]
    fn link_fields_share_one_lattice() {
        let lat = Arc::new(Lattice::cubic(2));
        let f = LinkField::filled(&lat, 0);
        let g = LinkField::filled(&lat, 1.0);
        assert!(Arc::ptr_eq(f.lattice(), g.lattice()));
    }

    proptest! {
        #[test]
        fn coords_index_round_trip((lat, x) in lattice_and_site()) {
            let c = lat.coords(x);
            for m in 0..DIM {
                prop_assert!(c[m] < lat.size()[m]);
            }
            prop_assert_eq!(lat.index(c), x);
        }

        #[test]
        fn down_inverts_up((lat, x) in lattice_and_site(), m in dir()) {
            prop_assert_eq!(lat.down(lat.up(x, m), m), x);
            prop_assert_eq!(lat.up(lat.down(x, m), m), x);
        }

        #[test]
        fn up_changes_only_direction_m((lat, x) in lattice_and_site(), m in dir()) {
            let c = lat.coords(x);
            let d = lat.coords(lat.up(x, m));
            for n in 0..DIM {
                let expected = if n == m.0 { (c[n] + 1) % lat.size()[n] } else { c[n] };
                prop_assert_eq!(d[n], expected);
            }
        }

        #[test]
        fn shifts_commute((lat, x) in lattice_and_site(), m in dir(), n in dir()) {
            prop_assert_eq!(lat.up(lat.up(x, m), n), lat.up(lat.up(x, n), m));
        }

        #[test]
        fn going_around_returns_home((lat, x) in lattice_and_site(), m in dir()) {
            let mut y = x;
            for _ in 0..lat.size()[m.0] {
                y = lat.up(y, m);
            }
            prop_assert_eq!(y, x);
        }
    }
}
