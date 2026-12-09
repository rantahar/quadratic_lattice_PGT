# Quadratic Lattice PGT

Rust implementation of a lattice simulation. A Poincare gauge model with
a quadratic term and a plaquette torsion term. Samples a Thermal distribution
in 4 dimensions, i.e. a Euclidean hypercubic lattice geometry with local
Metropolis updates.

The main purpose of this work was to try out and learn rust, although I
also wanted to try out this model of quantum general relativity. A
significant part of the code is written using AI tools and chunks are
written by a human who does not know the language. Take it with a huge
grain of salt.

## Build

Requires a Rust toolchain (for example from rustup) and a C compiler/linker
(`cc`), which build scripts of some dependencies need.

```
cargo build
cargo test
```

Alternatively, `pixi.toml` defines an environment with Rust and a C compiler
from conda-forge, for systems that lack them. It will also carry other
non-Rust tools added later (for example CUDA). Prefix commands with
`pixi run`:

```
pixi run cargo build
pixi run cargo test
```

## Layout

- `src/lib.rs`: library root.
- `src/lattice.rs`: periodic 4D lattice geometry (site indexing, neighbours
  x±m) and `LinkField<T>`, which stores one value per link (x, m).
- `src/main.rs`: executable entry point.

## Model

### Conventions

- Site x: 4 periodic integer coordinates. Direction labels m, n, p, q run over
  0..3. Labels never transform. x+m means one step from x in direction m.
- Quaternion q = (q0, qv), with qv a 3-vector, in Hamilton's convention
  (as in nalgebra): i j = k. It corresponds to q0 - i qv.sigma.
- Product: (a0,av)(b0,bv) = (a0 b0 - av.bv, a0 bv + b0 av + av x bv).
- Conjugate: q† = (q0, -qv). vec(q) = qv. The scalar part is q0.
- Relation to the original specification and Python prototype, which used
  the product with a minus on the cross product: with phi(q) = (q0, -qv), a
  prototype configuration (L, R, E) corresponds to (phi(R), phi(L), E) here.
  E keeps its components; L and R swap roles. All action terms and det e
  keep their values under this map.

### Fields (per link x, m): 10 numbers

- L_m(x): unit quaternion (left SU(2) factor of Spin(4)).
- R_m(x): unit quaternion (right SU(2) factor).
- E_m(x): general quaternion, a real 4-vector with frame index a = 0..3. It is
  the displacement from x to x+m, written in the local frame at x.

Transport: (L_m(x), R_m(x)) carries a frame vector V from x+m to x as
V -> L_m(x) V R_m(x)†. The reverse link is the group inverse
(L†, R†, -L† E R).

### Gauge symmetry (local frame rotation per site)

With unit quaternions h_L(x), h_R(x):

    L_m(x) -> h_L(x) L_m(x) h_L(x+m)†
    R_m(x) -> h_R(x) R_m(x) h_R(x+m)†
    E_m(x) -> h_L(x) E_m(x) h_R(x)†

The simulation does not perform these transformations; they serve as a
correctness test.

### Derived quantities at site x

- Plaquettes: PL_pq(x) = L_p(x) L_q(x+p) L_p(x+q)† L_q(x)†, and the same for
  R. PL_qp = PL_pq†.
- Areas: aL_mn = vec(E_m E_n†), aR_mn = vec(E_m† E_n). The scalar part of
  E_m E_n† is the Gram matrix G_mn = E_m.E_n (the lattice metric).
- Volume: det e = (1/2) [aL_01 . aL_23 - aR_01 . aR_23], which equals the
  4x4 determinant of M[a][m] = (E_m)_a.
- Torsion (closure defect):
  T_mn(x) = E_m(x) + L_m(x) E_n(x+m) R_m(x)† - E_n(x) - L_n(x) E_m(x+n) R_n(x)†.
  This is another plaquette term that can be used in the action. It only
  appears with the spinor representation.

### Action

S = sum_x [S_grav + S_vol + S_tors + S_plaq], with

    S_grav = (kappa/2) eps_mnpq [aR_mn.vec(PR_pq) - aL_mn.vec(PL_pq)]
    S_vol  = lambda det e
    S_tors = gamma mu sum_{m<n} |T_mn|^2
    S_plaq = beta sum_{p<q} [2 - (PL_pq)_0 - (PR_pq)_0]

S_grav is the Palatini form of Einstein-Hilbert, -kappa det(e) R in the
continuum. Couplings: kappa = 1/(16 pi G), lambda = Lambda/(8 pi G), mu and
beta. Any update that gives det e(x) <= 0 is rejected.

## Results

What should we expect? Every terms has a dependence on volume, and pushing
volume to $0$ is strongly preferred. Entropy would actually prevent this,
but the measure counters it and allows the volume to dissappear.

This is a natural consequence of how the theory is set up. Finite temperature
means we are looking for a thermal equalibrium, but we also allow the
temperature itself to be a variable in the simulation. This is required for
the symmetries to hold, but it makes the whole setup questionable.



## License

MIT, see `LICENSE`.
