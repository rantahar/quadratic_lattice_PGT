//! Simulation driver: builds the fields, runs updates and records
//! measurements.
//!
//! The update is either an HMC trajectory of all fields or a Metropolis step
//! that updates one randomly chosen link of each of L, R and E. A run is
//! `thermalization` updates followed by `steps` measured updates. Every
//! update is measured: the action terms, the acceptance, the volume, the
//! torus lengths and the Polyakov loops of L and R are written as one row of a
//! CSV file, with a `thermalized` column that is 0 during thermalization and 1
//! after. During thermalization the action terms and the volume are printed
//! every `print_every` updates, with the block means of S per site and the
//! volume over the last `print_every` updates and the previous block; at the
//! end a warning is printed if the last two blocks differ by more than their
//! combined standard error. After thermalization every update is printed.
//!
//! The start is set by `[start] method`: "unit" (L = R = 1, E the flat unit
//! frame), "random", "hot" (unit, thermalized with a weighted accept, see
//! below) or "cold" (random, then `updates` trajectories from zero momenta,
//! which move downhill in the action).
//!
//! With HMC, every trajectory has `[hmc] steps` leapfrog steps, starting from
//! the step `length / steps`. During thermalization the step is tuned towards
//! `target_acceptance` after each trajectory; after it the step is frozen.
//! With a hot start the thermalization trajectories are also accepted with
//! min(1, exp(-w Delta H)), the weight w ramping geometrically from `weight`
//! to 1 over the first `RAMP_FRACTION` of the thermalization ([`ramp`]); the
//! rest of the thermalization and all measured trajectories are exact.
//!
//! `boundary` sets the boundary condition in the time direction (direction
//! 0): "periodic" (the default), "open" or "unit".
//!
//! Parameters come from a TOML file (`params.toml` by default); `-n` and `-o`
//! override the number of updates and the output file. `--debug` adds a
//! line per site with every action term at every print ([`print_sites`]) and,
//! at the end, the links at and around the most degenerate frame
//! ([`print_worst_site`]).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use clap::Parser;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};
use serde::Deserialize;

use quadratic_lattice_pgt::action::Action;
use quadratic_lattice_pgt::chiral::{LField, RField};
use quadratic_lattice_pgt::hmc::{descent_trajectory, force_norms, weighted_trajectory};
use quadratic_lattice_pgt::lattice::{Boundary, DIM, Dir, Lattice, Site};
use quadratic_lattice_pgt::link_variable::Quat;
use quadratic_lattice_pgt::metropolis::{update_e, update_l, update_r};
use quadratic_lattice_pgt::observables::torus_length;
use quadratic_lattice_pgt::vielbein::EField;
use quadratic_lattice_pgt::{rotation, vielbein};

/// Fraction of the thermalization over which the accept weight of a hot
/// start ramps up to 1; the rest is thermalized with the exact accept step.
const RAMP_FRACTION: f64 = 0.5;

/// Command line arguments.
#[derive(Parser)]
struct Args {
    /// Parameter file.
    #[arg(short, default_value = "params.toml")]
    c: PathBuf,

    /// Number of updates, overrides `steps` in the parameter file.
    #[arg(short)]
    n: Option<usize>,

    /// CSV file for the measurements, overrides `output` in the parameter file.
    #[arg(short)]
    o: Option<PathBuf>,

    /// Print every action term, det E, det Q and sigma per site at every
    /// print ([`print_sites`]), and the links around the most degenerate
    /// site at the end ([`print_worst_site`]); meant for small lattices.
    #[arg(long)]
    debug: bool,
}

/// The parameter file.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    size: [usize; DIM],
    /// Boundary condition in the time direction, periodic if not given.
    #[serde(default)]
    boundary: Boundary,
    seed: u64,
    algorithm: Algorithm,
    /// Updates before measuring: written with `thermalized` = 0, printed every
    /// `print_every` with block means.
    #[serde(default)]
    thermalization: usize,
    /// Measured updates after thermalization, one CSV row each.
    steps: usize,
    /// Updates between prints during thermalization, and the block length of
    /// the thermalization check.
    print_every: usize,
    /// Sites with |det Q| below this count as almost singular
    /// (`singular_sites` in the CSV); 1e-6 if not given.
    #[serde(default = "default_singular_cutoff")]
    singular_cutoff: f64,
    output: PathBuf,
    start: Start,
    metropolis_step: Steps,
    hmc: Hmc,
    action: Action,
}

/// The update algorithm.
#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Algorithm {
    Hmc,
    Metropolis,
}

/// Start configuration.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    method: StartMethod,
    /// Width of the random configuration (random and cold).
    eps: f64,
    /// Descent trajectories of the cold start.
    updates: usize,
    /// Hot start: the accept weight at the start of thermalization, ramping
    /// to 1 ([`ramp`]); 0 keeps every trajectory that does not reach a
    /// singular frame.
    #[serde(default)]
    weight: f64,
}

/// How the fields start.
#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum StartMethod {
    Unit,
    Random,
    Hot,
    Cold,
}

/// Metropolis step sizes per field.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Steps {
    l: f64,
    r: f64,
    e: f64,
}

/// HMC trajectory: initial total length and number of leapfrog steps, and
/// the acceptance the step is tuned to during thermalization, at the given
/// rate.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hmc {
    length: f64,
    steps: usize,
    #[serde(default = "default_target_acceptance")]
    target_acceptance: f64,
    #[serde(default = "default_tuning_rate")]
    tuning_rate: f64,
}

/// Default |det Q| below which a site counts as almost singular.
fn default_singular_cutoff() -> f64 {
    1e-6
}

/// Default acceptance for tuning the step.
fn default_target_acceptance() -> f64 {
    0.8
}

/// Default rate of the step tuning: the step is multiplied by
/// exp(rate (accepted - target)) after each thermalization trajectory.
fn default_tuning_rate() -> f64 {
    0.1
}

/// The current fields.
struct Fields {
    l: LField,
    r: RField,
    e: EField,
}

/// Builds the start configuration. Hot starts from the unit configuration
/// (its weight acts in thermalization); cold uses the HMC trajectory
/// parameters and prints the change of S of each descent trajectory.
fn start(action: &Action, lat: &Arc<Lattice>, s: &Start, hmc: &Hmc, rng: &mut StdRng) -> Fields {
    let mut f = match s.method {
        StartMethod::Unit | StartMethod::Hot => {
            Fields { l: rotation::identity(lat), r: rotation::identity(lat), e: vielbein::flat(lat) }
        }
        StartMethod::Random | StartMethod::Cold => Fields {
            l: rotation::random(lat, rng, s.eps),
            r: rotation::random(lat, rng, s.eps),
            e: vielbein::random(lat, rng, s.eps),
        },
    };
    if s.method == StartMethod::Cold {
        let dt = hmc.length / hmc.steps as f64;
        for i in 1..=s.updates {
            let ds = descent_trajectory(action, &mut f.l, &mut f.r, &mut f.e, hmc.steps, dt);
            println!("cold start {i:4}  dS {ds:12.4}");
        }
    }
    f
}

/// Column names of the acceptance statistics for each algorithm.
fn acceptance_names(algorithm: Algorithm) -> &'static [&'static str] {
    match algorithm {
        Algorithm::Hmc => &["acc", "dH", "exp_minus_dH"],
        Algorithm::Metropolis => &["acc_L", "acc_R", "acc_E"],
    }
}

/// Column names of the CSV file, matching [`measure`].
fn header(algorithm: Algorithm) -> Vec<String> {
    let mut h: Vec<String> = ["step", "thermalized", "S_beta", "S_kappa", "S_gamma", "S_lambda", "S_measure", "S_per_site"]
        .map(String::from)
        .to_vec();
    h.extend(acceptance_names(algorithm).iter().map(|s| s.to_string()));
    h.push("volume".into());
    h.push("singular_sites".into());
    for name in ["length", "polyakov_L", "polyakov_R"] {
        h.extend((0..DIM).map(|m| format!("{name}_{m}")));
    }
    h
}

/// Measures everything in [`header`], and prints the action terms, the
/// volume and the number of almost singular sites (|det Q| below
/// `singular_cutoff`) if `print`, followed by [`print_diagnostics`].
/// `acceptance` holds the values named by [`acceptance_names`].
#[allow(clippy::too_many_arguments)]
fn measure(
    action: &Action, step: usize, thermalized: bool, f: &Fields, acceptance: &[f64], print: bool, singular_cutoff: f64,
) -> Vec<f64> {
    let (l, r, e) = (&f.l, &f.r, &f.e);
    let s_beta = action.curvature_squared(l, r, e);
    let s_kappa = action.einstein_hilbert(l, r, e);
    let s_gamma = action.torsion(l, r, e);
    let s_lambda = action.cosmological(e);
    let s_measure = action.measure(e);
    let per_site = action.total(l, r, e) / e.lattice().sites().count() as f64;
    let volume = vielbein::volume(e);
    let singular = e.lattice().sites().filter(|&x| vielbein::shape(e, x) < singular_cutoff).count();
    if print {
        println!(
            "{step:6}  S_beta {s_beta:12.4}  S_kappa {s_kappa:10.4}  S_gamma {s_gamma:12.4}  \
             S_lambda {s_lambda:9.4}  S_measure {s_measure:10.4}  S/site {per_site:10.4}  volume {volume:11.4e}  \
             singular {singular}"
        );
        print_diagnostics(action, f);
    }
    let mut row = vec![step as f64, thermalized as u8 as f64, s_beta, s_kappa, s_gamma, s_lambda, s_measure, per_site];
    row.extend_from_slice(acceptance);
    row.push(volume);
    row.push(singular as f64);
    row.extend(Dir::ALL.map(|m| torus_length(l, r, e, m)));
    row.extend(Dir::ALL.map(|m| rotation::polyakov(l, m)));
    row.extend(Dir::ALL.map(|m| rotation::polyakov(r, m)));
    row
}

/// Prints the size of the force of each action term ([`force_norms`]), the
/// mean of sigma = ln|E| and the mean and minimum over sites of the frame
/// shape |det Q_x| ([`vielbein::shape`]). Not written to the CSV.
fn print_diagnostics(action: &Action, f: &Fields) {
    let forces: Vec<String> =
        force_norms(action, &f.l, &f.r, &f.e).iter().map(|(name, v)| format!("{name} {v:.3e}")).collect();
    let shapes: Vec<f64> = f.e.lattice().sites().map(|x| vielbein::shape(&f.e, x)).collect();
    let mean_shape = shapes.iter().sum::<f64>() / shapes.len() as f64;
    let min_shape = shapes.iter().cloned().fold(f64::INFINITY, f64::min);
    println!(
        "        |F| {}  sigma mean {:.4}  |det Q| mean {mean_shape:.4e} min {min_shape:.4e}",
        forces.join("  "),
        vielbein::mean_log_length(&f.e)
    );
}

/// Prints one line per site: the coordinates, the action terms
/// ([`Action::terms_at`]), det E, the shape |det Q| ([`vielbein::shape`]) and
/// sigma = ln|E| of the four links. Not written to the CSV.
fn print_sites(action: &Action, f: &Fields) {
    let lat = f.e.lattice();
    for x in lat.sites() {
        let [b, k, g, l, m] = action.terms_at(&f.l, &f.r, &f.e, x);
        let sigma: Vec<String> = Dir::ALL.iter().map(|&mu| format!("{:8.4}", f.e[(x, mu)].norm().ln())).collect();
        println!(
            "  site {:?}  S_beta {b:11.4e}  S_kappa {k:11.4e}  S_gamma {g:11.4e}  S_lambda {l:11.4e}  \
             S_measure {m:11.4e}  det E {:11.4e}  |det Q| {:11.4e}  sigma {}",
            lat.coords(x),
            vielbein::det(&f.e, x),
            vielbein::shape(&f.e, x),
            sigma.join(" ")
        );
    }
}

/// Quaternion components (w, i, j, k) for printing.
fn fmt_quat(q: &Quat) -> String {
    format!("({:11.4e} {:11.4e} {:11.4e} {:11.4e})", q.w, q.i, q.j, q.k)
}

/// Prints the links E, L and R in every direction at the site with the
/// smallest |det Q| ([`vielbein::shape`]) and at its 8 neighbours, with
/// |det Q| of each site. Not written to the CSV.
fn print_worst_site(f: &Fields) {
    let lat = f.e.lattice();
    let worst = lat
        .sites()
        .min_by(|&a, &b| vielbein::shape(&f.e, a).total_cmp(&vielbein::shape(&f.e, b)))
        .expect("non-empty lattice");
    let neighbours = Dir::ALL.into_iter().flat_map(|m| [lat.up(worst, m), lat.down(worst, m)]);
    for x in std::iter::once(worst).chain(neighbours) {
        let role = if x == worst { "worst" } else { "neighbour" };
        println!("{role} site {:?}  |det Q| {:.4e}", lat.coords(x), vielbein::shape(&f.e, x));
        for m in Dir::ALL {
            println!(
                "    mu {}  E {}  L {}  R {}",
                m.0,
                fmt_quat(&f.e[(x, m)]),
                fmt_quat(f.l[(x, m)].quaternion()),
                fmt_quat(f.r[(x, m)].quaternion())
            );
        }
    }
}

/// One Metropolis step: one random link of each field, never a frozen
/// boundary link. Returns whether each of the L, R and E proposals was
/// accepted, as 0 or 1.
fn metropolis_step(action: &Action, f: &mut Fields, step: &Steps, rng: &mut StdRng) -> [f64; 3] {
    let lat = f.e.lattice().clone();
    let site = Uniform::new(0, lat.volume()).expect("non-empty lattice");
    let dir = Uniform::new(0, DIM).expect("non-zero dimension");
    let pick = |rng: &mut StdRng| loop {
        let (x, m) = (Site(site.sample(rng)), Dir(dir.sample(rng)));
        if !lat.is_frozen(x, m) {
            break (x, m);
        }
    };
    let (xl, ml) = pick(rng);
    let (xr, mr) = pick(rng);
    let (xe, me) = pick(rng);
    let al = update_l(action, &mut f.l, &f.r, &f.e, xl, ml, step.l, rng);
    let ar = update_r(action, &f.l, &mut f.r, &f.e, xr, mr, step.r, rng);
    let ae = update_e(action, &f.l, &f.r, &mut f.e, xe, me, step.e, rng);
    [al, ar, ae].map(|a| a as u8 as f64)
}

/// Accept weight of thermalization trajectory `step` of `n`: w0^(1 - t),
/// with t = step / (RAMP_FRACTION n) capped at 1, so the weight ramps
/// geometrically from `w0` to 1 and stays at 1 for the rest.
fn ramp(w0: f64, step: usize, n: usize) -> f64 {
    let t = (step as f64 / (RAMP_FRACTION * n as f64)).min(1.0);
    w0.powf(1.0 - t)
}

/// One fixed-step HMC trajectory of step `dt`, accepted with
/// min(1, exp(-weight Delta H)) (exact for weight 1); if `tune`, `dt` is
/// then multiplied by exp(rate (accepted - target)). Prints Delta H, the
/// decision and the weight, and returns the accept flag (0 or 1), Delta H
/// and exp(-Delta H).
#[allow(clippy::too_many_arguments)]
fn hmc_step(
    action: &Action, step: usize, f: &mut Fields, hmc: &Hmc, dt: &mut f64, tune: bool, weight: f64, rng: &mut StdRng,
) -> [f64; 3] {
    let (accepted, dh) = weighted_trajectory(action, &mut f.l, &mut f.r, &mut f.e, hmc.steps, *dt, weight, rng);
    let decision = if accepted { "accepted" } else { "rejected" };
    println!("trajectory {step:6}  dH {dh:12.6}  {decision}  step {:.3e}  weight {weight:.3e}", *dt);
    if tune {
        *dt *= (hmc.tuning_rate * (accepted as u8 as f64 - hmc.target_acceptance)).exp();
    }
    [accepted as u8 as f64, dh, (-dh).exp()]
}

/// Mean and standard error of `x` (zero error for fewer than two values).
fn mean_err(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    if x.len() < 2 {
        return (mean, 0.0);
    }
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Block means of S per site and the volume during thermalization, for
/// checking that they have settled.
#[derive(Default)]
struct Blocks {
    current: (Vec<f64>, Vec<f64>),
    previous: Option<((f64, f64), (f64, f64))>,
}

impl Blocks {
    /// Adds one measured S per site and volume.
    fn push(&mut self, s: f64, volume: f64) {
        self.current.0.push(s);
        self.current.1.push(volume);
    }

    /// Closes the current block: prints its means next to the previous
    /// block's, and returns whether the two agree within their combined
    /// standard error (true for the first block).
    fn close(&mut self) -> bool {
        let now = (mean_err(&self.current.0), mean_err(&self.current.1));
        self.current = Default::default();
        let fmt = |(m, e): (f64, f64)| format!("{m:.4} +- {e:.4}");
        let fmt_e = |(m, e): (f64, f64)| format!("{m:.4e} +- {e:.2e}");
        let agree = |(a, ea): (f64, f64), (b, eb): (f64, f64)| (a - b).abs() <= (ea * ea + eb * eb).sqrt();
        let settled = match self.previous {
            Some(prev) => {
                println!(
                    "block  S/site {} (previous {})  volume {} (previous {})",
                    fmt(now.0), fmt(prev.0), fmt_e(now.1), fmt_e(prev.1)
                );
                agree(now.0, prev.0) && agree(now.1, prev.1)
            }
            None => {
                println!("block  S/site {}  volume {}", fmt(now.0), fmt_e(now.1));
                true
            }
        };
        self.previous = Some(now);
        settled
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let text = std::fs::read_to_string(&args.c).with_context(|| format!("reading {}", args.c.display()))?;
    let p: Params = toml::from_str(&text).with_context(|| format!("parsing {}", args.c.display()))?;
    let steps = args.n.unwrap_or(p.steps);
    let output = args.o.unwrap_or(p.output);
    let action = p.action;

    let lat = Arc::new(Lattice::new(p.size, p.boundary));
    let mut rng = StdRng::seed_from_u64(p.seed);
    let mut f = start(&action, &lat, &p.start, &p.hmc, &mut rng);

    let mut out = csv::Writer::from_path(&output)?;
    let names = header(p.algorithm);
    let column = |name: &str| names.iter().position(|h| h == name).expect("column in header");
    let (i_s, i_volume) = (column("S_per_site"), column("volume"));
    out.write_record(&names)?;
    measure(&action, 0, false, &f, &[0.0; 3], true, p.singular_cutoff);
    if args.debug {
        print_sites(&action, &f);
    }
    let mut dt = p.hmc.length / p.hmc.steps as f64;
    let mut blocks = Blocks::default();
    for step in 1..=p.thermalization + steps {
        let thermalized = step > p.thermalization;
        let weight = if p.start.method == StartMethod::Hot && !thermalized {
            ramp(p.start.weight, step, p.thermalization)
        } else {
            1.0
        };
        let stats = match p.algorithm {
            Algorithm::Hmc => hmc_step(&action, step, &mut f, &p.hmc, &mut dt, !thermalized, weight, &mut rng),
            Algorithm::Metropolis => metropolis_step(&action, &mut f, &p.metropolis_step, &mut rng),
        };
        let print = thermalized || step % p.print_every == 0;
        let row = measure(&action, step, thermalized, &f, &stats, print, p.singular_cutoff);
        if args.debug && print {
            print_sites(&action, &f);
        }
        out.serialize(&row)?;
        out.flush()?;
        if !thermalized {
            blocks.push(row[i_s], row[i_volume]);
            if step % p.print_every == 0 {
                let settled = blocks.close();
                if step + p.print_every > p.thermalization && !settled {
                    println!("warning: S/site or volume not settled at the end of thermalization");
                }
            }
        }
        if step == p.thermalization && p.algorithm == Algorithm::Hmc {
            println!("step size frozen at {dt:.6e}");
        }
    }
    if args.debug {
        print_worst_site(&f);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_goes_geometrically_from_the_start_weight_to_one() {
        let n = 200;
        assert_eq!(ramp(1e-6, 0, n), 1e-6);
        assert!((ramp(1e-6, 50, n) - 1e-3).abs() < 1e-12);
        assert_eq!(ramp(1e-6, 100, n), 1.0);
        assert_eq!(ramp(1e-6, 150, n), 1.0);
    }
}
