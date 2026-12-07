//! Simulation driver: builds the fields, runs updates and records
//! measurements.
//!
//! The update is either an HMC trajectory of all fields or a Metropolis step
//! that updates one randomly chosen link of each of L, R and E. A run is
//! `thermalization` updates followed by `steps` measured updates. During
//! thermalization the action terms and the volume are printed every
//! `print_every` updates but not written. After it every update is measured:
//! the action terms, the acceptance, the volume, the torus lengths and the
//! Polyakov loops of L and R are printed and written as one row of a CSV
//! file.
//!
//! The start is set by `[start] method`: "unit" (L = R = 1, E the flat unit
//! frame), "random", "hot" (unit, then `updates` HMC trajectories that are
//! always kept) or "cold" (random, then `updates` trajectories from zero
//! momenta, which move downhill in the action).
//!
//! With HMC, the first `[hmc] adaptive_trajectories` trajectories adapt the
//! step size to the force along the trajectory (not exact; for
//! thermalization). After each one the initial step is tuned towards
//! `target_acceptance`. After the last one the step is frozen at its mean
//! step and the rest are exact fixed-step trajectories with `steps` steps.
//!
//! `boundary` sets the boundary condition in the time direction (direction
//! 0): "periodic" (the default), "open" or "unit".
//!
//! Parameters come from a TOML file (`params.toml` by default); `-n` and `-o`
//! override the number of updates and the output file.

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
use quadratic_lattice_pgt::hmc::{adaptive_trajectory, descent_trajectory, forced_trajectory, trajectory};
use quadratic_lattice_pgt::lattice::{Boundary, DIM, Dir, Lattice, Site};
use quadratic_lattice_pgt::metropolis::{update_e, update_l, update_r};
use quadratic_lattice_pgt::observables::torus_length;
use quadratic_lattice_pgt::vielbein::EField;
use quadratic_lattice_pgt::{rotation, vielbein};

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
    /// Updates before measuring: printed every `print_every`, not written.
    #[serde(default)]
    thermalization: usize,
    /// Measured updates after thermalization, one CSV row each.
    steps: usize,
    print_every: usize,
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
    /// Trajectories without accept/reject (hot and cold).
    updates: usize,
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

/// HMC trajectory: total length and number of leapfrog steps, and the
/// adaptive thermalization: number of adaptive trajectories and the
/// acceptance their initial step is tuned to, at the given rate.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hmc {
    length: f64,
    steps: usize,
    #[serde(default)]
    adaptive_trajectories: usize,
    #[serde(default = "default_target_acceptance")]
    target_acceptance: f64,
    #[serde(default = "default_tuning_rate")]
    tuning_rate: f64,
}

/// Default acceptance for tuning the adaptive step.
fn default_target_acceptance() -> f64 {
    0.8
}

/// Default rate of the step tuning: the step is multiplied by
/// exp(rate (accepted - target)) after each adaptive trajectory.
fn default_tuning_rate() -> f64 {
    0.1
}

/// Step size of the HMC run: the initial step of the adaptive trajectories,
/// tuned after each one, and the fixed step after them.
struct HmcStep {
    dt: f64,
    adaptive_left: usize,
}

/// The current fields.
struct Fields {
    l: LField,
    r: RField,
    e: EField,
}

/// Builds the start configuration. Hot and cold use the HMC trajectory
/// parameters and print the change of H or S of each trajectory.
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
    let dt = hmc.length / hmc.steps as f64;
    for i in 1..=s.updates {
        match s.method {
            StartMethod::Hot => {
                let dh = forced_trajectory(action, &mut f.l, &mut f.r, &mut f.e, hmc.steps, dt, rng);
                println!("hot start {i:4}  dH {dh:12.4}");
            }
            StartMethod::Cold => {
                let ds = descent_trajectory(action, &mut f.l, &mut f.r, &mut f.e, hmc.steps, dt);
                println!("cold start {i:4}  dS {ds:12.4}");
            }
            StartMethod::Unit | StartMethod::Random => break,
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
    let mut h: Vec<String> = ["step", "S_beta", "S_kappa", "S_gamma", "S_lambda", "S_measure", "S_per_site"]
        .map(String::from)
        .to_vec();
    h.extend(acceptance_names(algorithm).iter().map(|s| s.to_string()));
    h.push("volume".into());
    for name in ["length", "polyakov_L", "polyakov_R"] {
        h.extend((0..DIM).map(|m| format!("{name}_{m}")));
    }
    h
}

/// Measures everything in [`header`] and prints the action terms and the
/// volume. `acceptance` holds the block averages named by
/// [`acceptance_names`].
fn measure(action: &Action, step: usize, f: &Fields, acceptance: &[f64]) -> Vec<f64> {
    let (l, r, e) = (&f.l, &f.r, &f.e);
    let s_beta = action.curvature_squared(l, r, e);
    let s_kappa = action.einstein_hilbert(l, r, e);
    let s_gamma = action.torsion(l, r, e);
    let s_lambda = action.cosmological(e);
    let s_measure = action.measure(e);
    let per_site = action.total(l, r, e) / e.lattice().sites().count() as f64;
    let volume = vielbein::volume(e);
    println!(
        "{step:6}  S_beta {s_beta:12.4}  S_kappa {s_kappa:10.4}  S_gamma {s_gamma:12.4}  \
         S_lambda {s_lambda:9.4}  S_measure {s_measure:10.4}  S/site {per_site:10.4}  volume {volume:9.4}"
    );
    let mut row = vec![step as f64, s_beta, s_kappa, s_gamma, s_lambda, s_measure, per_site];
    row.extend_from_slice(acceptance);
    row.push(volume);
    row.extend(Dir::ALL.map(|m| torus_length(l, r, e, m)));
    row.extend(Dir::ALL.map(|m| rotation::polyakov(l, m)));
    row.extend(Dir::ALL.map(|m| rotation::polyakov(r, m)));
    row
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

/// One HMC trajectory, adaptive while `st.adaptive_left > 0` and fixed-step
/// after. Prints Delta H and the decision (and the mean step of adaptive
/// trajectories), for tuning the step size, and returns the accept flag
/// (0 or 1), Delta H and exp(-Delta H).
fn hmc_step(action: &Action, step: usize, f: &mut Fields, hmc: &Hmc, st: &mut HmcStep, rng: &mut StdRng) -> [f64; 3] {
    let decision = |accepted: bool| if accepted { "accepted" } else { "rejected" };
    let (accepted, dh) = if st.adaptive_left > 0 {
        let (accepted, dh, mean) = adaptive_trajectory(action, &mut f.l, &mut f.r, &mut f.e, hmc.steps, st.dt, rng);
        println!("trajectory {step:6}  dH {dh:12.6}  {}  adaptive, mean step {mean:.3e}", decision(accepted));
        st.adaptive_left -= 1;
        if st.adaptive_left == 0 {
            st.dt = mean;
            println!("step size frozen at {mean:.6e}");
        } else {
            st.dt *= (hmc.tuning_rate * (accepted as u8 as f64 - hmc.target_acceptance)).exp();
        }
        (accepted, dh)
    } else {
        let (accepted, dh) = trajectory(action, &mut f.l, &mut f.r, &mut f.e, hmc.steps, st.dt, rng);
        println!("trajectory {step:6}  dH {dh:12.6}  {}", decision(accepted));
        (accepted, dh)
    };
    [accepted as u8 as f64, dh, (-dh).exp()]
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
    out.write_record(header(p.algorithm))?;
    measure(&action, 0, &f, &[0.0; 3]);
    let mut hmc = HmcStep { dt: p.hmc.length / p.hmc.steps as f64, adaptive_left: p.hmc.adaptive_trajectories };
    for step in 1..=p.thermalization + steps {
        let stats = match p.algorithm {
            Algorithm::Hmc => hmc_step(&action, step, &mut f, &p.hmc, &mut hmc, &mut rng),
            Algorithm::Metropolis => metropolis_step(&action, &mut f, &p.metropolis_step, &mut rng),
        };
        if step <= p.thermalization {
            if step % p.print_every == 0 {
                measure(&action, step, &f, &stats);
            }
        } else {
            out.serialize(measure(&action, step, &f, &stats))?;
            out.flush()?;
        }
    }
    Ok(())
}
