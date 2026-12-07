//! 4D hypercubic lattice: site indexing, boundary conditions and link storage.
//!
//! Sites are numbered 0..volume with direction 0 running fastest. A site is
//! either a [`Site`] (flat index) or a coordinate array `[usize; DIM]`.
//! Directions are [`Dir`] labels in `0..DIM`. All shifts wrap around
//! periodically, so the stored lattice is a 4-torus (T^3 x S^1 in the
//! thermal setup, where the extents may differ per direction).
//!
//! Direction 0 is time. With a [`Boundary`] other than periodic, one extra
//! ghost slice t = T is stored in the time direction. Through the periodic
//! wrap it is both the slice above t = T - 1 and the slice below t = 0, and
//! holds the fixed values outside the lattice. Its spatial links are frozen;
//! its time link, from t = -1 into slice 0, is dynamical for the unit
//! boundary and frozen for the open one.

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

/// Boundary condition in the time direction (direction 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Boundary {
    /// The lattice wraps around like a torus, no ghost slice.
    #[default]
    Periodic,
    /// Everything outside vanishes: E = 0 on the ghost slice, plaquettes
    /// touching it count as zero and the terms at ghost sites are dropped.
    Open,
    /// The links outside are the unit configuration: L = R = 1 and
    /// E = sigma_mu on the ghost slice. The terms at ghost sites count.
    Unit,
}

/// Geometry of a hypercubic lattice with extents `size[m]` and a boundary
/// condition in the time direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lattice {
    /// Physical extents.
    size: [usize; DIM],
    /// Stored extents: `size` plus the ghost slice in direction 0.
    stored: [usize; DIM],
    boundary: Boundary,
}

impl Lattice {
    /// Creates a lattice with the given extent in each direction and the
    /// given boundary condition in direction 0.
    ///
    /// Panics if any extent is zero.
    pub fn new(size: [usize; DIM], boundary: Boundary) -> Self {
        assert!(size.iter().all(|&l| l > 0), "lattice extents must be positive");
        let mut stored = size;
        if boundary != Boundary::Periodic {
            stored[0] += 1;
        }
        Self { size, stored, boundary }
    }

    /// Creates a periodic L^4 lattice.
    pub fn cubic(l: usize) -> Self {
        Self::new([l; DIM], Boundary::Periodic)
    }

    /// Physical extent in each direction, without the ghost slice.
    pub fn size(&self) -> [usize; DIM] {
        self.size
    }

    /// The boundary condition in direction 0.
    pub fn boundary(&self) -> Boundary {
        self.boundary
    }

    /// Number of stored sites, including the ghost slice. Site indexes run
    /// over 0..volume.
    pub fn volume(&self) -> usize {
        self.stored.iter().product()
    }

    /// Whether x is on the ghost slice.
    pub fn is_ghost(&self, x: Site) -> bool {
        self.boundary != Boundary::Periodic && x.0 % self.stored[0] == self.size[0]
    }

    /// Whether the link (x, m) holds a fixed boundary value: the spatial
    /// links of the ghost slice, and for the open boundary also its time link.
    pub fn is_frozen(&self, x: Site, m: Dir) -> bool {
        self.is_ghost(x) && (m.0 != 0 || self.boundary == Boundary::Open)
    }

    /// Whether the terms at site x enter the action: every site except the
    /// ghost slice of the open boundary.
    pub fn in_action(&self, x: Site) -> bool {
        !(self.boundary == Boundary::Open && self.is_ghost(x))
    }

    /// The site with coordinates `x` (each taken modulo the extent).
    pub fn index(&self, x: [usize; DIM]) -> Site {
        let mut i = 0;
        for m in (0..DIM).rev() {
            i = i * self.stored[m] + x[m] % self.stored[m];
        }
        Site(i)
    }

    /// Coordinates of site `x`.
    pub fn coords(&self, x: Site) -> [usize; DIM] {
        let mut i = x.0;
        let mut c = [0; DIM];
        for m in 0..DIM {
            c[m] = i % self.stored[m];
            i /= self.stored[m];
        }
        c
    }

    /// The site one step from `x` in direction `m`: x+m.
    pub fn up(&self, x: Site, m: Dir) -> Site {
        let mut c = self.coords(x);
        c[m.0] = (c[m.0] + 1) % self.stored[m.0];
        self.index(c)
    }

    /// The site one step from `x` against direction `m`: x-m.
    pub fn down(&self, x: Site, m: Dir) -> Site {
        let mut c = self.coords(x);
        c[m.0] = (c[m.0] + self.stored[m.0] - 1) % self.stored[m.0];
        self.index(c)
    }

    /// Number of sites whose terms enter the action ([`Lattice::in_action`]),
    /// and the map from 0..that number to those sites.
    fn action_sites(&self) -> (usize, impl Fn(usize) -> Site + Send + Sync + use<>) {
        let n0 = if self.boundary == Boundary::Open { self.size[0] } else { self.stored[0] };
        let s0 = self.stored[0];
        (n0 * self.volume() / s0, move |i| Site(i % n0 + s0 * (i / n0)))
    }

    /// Iterator over the sites whose terms enter the action: all stored
    /// sites, except the ghost slice of the open boundary. It does not
    /// borrow the lattice (`use<>`), so a field can be modified inside a loop
    /// over its own lattice's sites.
    pub fn sites(&self) -> impl Iterator<Item = Site> + use<> {
        let (n, site) = self.action_sites();
        (0..n).map(site)
    }

    /// Parallel (rayon) iterator over the same sites as [`Lattice::sites`],
    /// for reductions such as `lat.par_sites().map(|x| term(x)).sum::<f64>()`.
    pub fn par_sites(&self) -> impl IndexedParallelIterator<Item = Site> + use<> {
        let (n, site) = self.action_sites();
        (0..n).into_par_iter().map(site)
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
        for x in (0..lattice.volume()).map(Site) {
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
            let lat = Lattice::new(size, Boundary::Periodic);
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
        let lat = Lattice::new([2, 3, 4, 5], Boundary::Periodic);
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
        let lat = Lattice::new([2, 3, 4, 5], Boundary::Periodic);
        assert_eq!(lat.index([3, 5, 9, 11]), lat.index([1, 2, 1, 1]));
    }

    #[test]
    fn up_and_down_wrap_at_boundary() {
        let lat = Lattice::new([2, 3, 4, 5], Boundary::Periodic);
        let corner = lat.index([1, 2, 3, 4]);
        assert_eq!(lat.up(corner, Dir(0)), lat.index([0, 2, 3, 4]));
        assert_eq!(lat.up(corner, Dir(3)), lat.index([1, 2, 3, 0]));
        let origin = lat.index([0, 0, 0, 0]);
        assert_eq!(lat.down(origin, Dir(1)), lat.index([0, 2, 0, 0]));
        assert_eq!(lat.down(origin, Dir(2)), lat.index([0, 0, 3, 0]));
    }

    #[test]
    fn shift_on_extent_one_is_identity() {
        let lat = Lattice::new([1, 3, 1, 2], Boundary::Periodic);
        for x in lat.sites() {
            assert_eq!(lat.up(x, Dir(0)), x);
            assert_eq!(lat.down(x, Dir(2)), x);
        }
    }

    #[test]
    fn par_sites_matches_sites() {
        let lat = Lattice::new([2, 3, 1, 2], Boundary::Periodic);
        let par: Vec<Site> = lat.par_sites().collect();
        let seq: Vec<Site> = lat.sites().collect();
        assert_eq!(par, seq);
    }

    #[test]
    fn link_field_from_fn_places_values() {
        let lat = Arc::new(Lattice::new([2, 1, 3, 2], Boundary::Periodic));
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
        let lat = Arc::new(Lattice::new([3, 2, 3, 2], Boundary::Periodic));
        let f = |x: Site, m: Dir| 10 * x.0 + m.0;
        let (a, b) = (LinkField::from_fn(&lat, f), LinkField::par_from_fn(&lat, f));
        for x in lat.sites() {
            for m in Dir::ALL {
                assert_eq!(a[(x, m)], b[(x, m)]);
            }
        }
    }

    #[test]
    fn ghost_slice_is_above_last_and_below_first_slice() {
        for boundary in [Boundary::Open, Boundary::Unit] {
            let lat = Lattice::new([3, 2, 2, 2], boundary);
            assert_eq!(lat.size(), [3, 2, 2, 2]);
            assert_eq!(lat.volume(), 32);
            let top = lat.index([2, 1, 0, 1]);
            let ghost = lat.up(top, Dir(0));
            assert!(lat.is_ghost(ghost) && !lat.is_ghost(top));
            assert_eq!(lat.down(lat.index([0, 1, 0, 1]), Dir(0)), ghost);
            assert!(lat.is_frozen(ghost, Dir(1)) && !lat.is_frozen(top, Dir(1)) && !lat.is_frozen(top, Dir(0)));
            assert_eq!(lat.is_frozen(ghost, Dir(0)), boundary == Boundary::Open);
        }
    }

    #[test]
    fn sites_skip_the_ghost_slice_only_for_open() {
        let open = Lattice::new([3, 2, 2, 2], Boundary::Open);
        let sites: Vec<Site> = open.sites().collect();
        assert_eq!(sites.len(), 24);
        assert!(sites.iter().all(|&x| !open.is_ghost(x) && open.in_action(x)));
        assert_eq!(open.par_sites().collect::<Vec<_>>(), sites);
        let unit = Lattice::new([3, 2, 2, 2], Boundary::Unit);
        assert_eq!(unit.sites().collect::<Vec<_>>(), (0..32).map(Site).collect::<Vec<_>>());
        let periodic = Lattice::new([3, 2, 2, 2], Boundary::Periodic);
        assert!(periodic.sites().all(|x| !periodic.is_ghost(x)) && periodic.sites().count() == 24);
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
