use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::exp::SimdExp;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::interest::duffie_kan_jump_exp::DuffieKanJumpExp;
use stochastic_rs_stochastic::jump::bates::Bates;
use stochastic_rs_stochastic::params::Drift;
use stochastic_rs_stochastic::params::VarianceBoundary;
use stochastic_rs_stochastic::volatility::bns::Bns;
use stochastic_rs_stochastic::volatility::hkde::Hkde;
use stochastic_rs_stochastic::volatility::svcgmy::Svcgmy;

use super::*;

/// Kou's double-exponential jump sizes have no closed-form aggregate, so the kernel sums them
/// in a bounded loop; this pins that the sum carries the law of the host's per-jump draws.
#[test]
fn kou_jump_heston_agrees_with_the_cpu_law() {
  let build = || {
    Hkde::<f32, _>::new(
      0.02,
      2.0,
      0.04,
      0.3,
      -0.7,
      0.04,
      3.0,
      0.4,
      25.0,
      20.0,
      253,
      100.0,
      Some(1.0),
      VarianceBoundary::Absorption,
      Deterministic::new(131),
    )
  };
  let device = build().on::<Device>().sample_par(M);
  assert!(
    device.iter().all(|p| p[1].iter().all(|&v| v >= 0.0)),
    "the truncated variance went negative"
  );
  assert!(
    device.iter().all(|p| p[0].iter().all(|&v| v > 0.0)),
    "the log-price form let the spot reach zero"
  );
  let host = build().sample_par(M);
  agrees(
    terminal_mean(&host, 0),
    terminal_mean(&device, 0),
    0.05,
    "Kou-jump Heston terminal spot",
  );
  agrees(
    terminal_mean(&host, 1),
    terminal_mean(&device, 1),
    0.08,
    "Kou-jump Heston terminal variance",
  );
}

/// The jump-augmented Duffie-Kan model: the host walks its jump times and the device draws a
/// Poisson count per step, the same law for a memoryless wait; the second factor's mean pins it.
#[test]
fn jump_duffie_kan_agrees_with_the_cpu_law() {
  let build = || {
    DuffieKanJumpExp::<f32, _>::new(
      0.5,
      0.2,
      0.1,
      -0.3,
      -0.5,
      0.1,
      0.02,
      0.1,
      0.05,
      -0.3,
      0.01,
      0.08,
      3.0,
      0.01,
      253,
      Some(0.03),
      Some(0.01),
      Some(1.0),
      Deterministic::new(137),
    )
  };
  let device = build().on::<Device>().sample_par(M);
  let host = build().sample_par(M);
  for (c, what) in [(0usize, "rate"), (1, "jumping factor")] {
    agrees(
      terminal_mean(&host, c),
      terminal_mean(&device, c),
      0.10,
      &format!("jump Duffie-Kan terminal {what}"),
    );
  }
}

/// The BNS variance is driven by gamma jumps the kernel draws as one gamma of `count` times
/// the shape. The variance is of order one, so the spot is compared through its mean logarithm.
#[test]
fn barndorff_nielsen_shephard_agrees_with_the_cpu_law() {
  let build = || {
    Bns::<f32, _>::new(
      100.0,
      0.04,
      2.0,
      0.02,
      8.0,
      1.0,
      253,
      Some(1.0),
      Deterministic::new(229),
    )
  };
  let device = build().on::<Device>().sample_par(M);
  assert!(
    device.iter().all(|p| p[1].iter().all(|&v| v >= 0.0)),
    "the gamma-driven variance went negative"
  );
  assert!(
    device.iter().all(|p| p[0].iter().all(|&v| v > 0.0)),
    "the log-Euler asset let the spot reach zero"
  );
  let host = build().sample_par(M);
  let mean_log = |paths: &[[Array1<f32>; 2]]| {
    let last = paths[0][0].len() - 1;
    paths.iter().map(|p| (p[0][last] as f64).ln()).sum::<f64>() / paths.len() as f64
  };
  agrees(
    mean_log(&host),
    mean_log(&device),
    0.05,
    "BNS terminal log-spot",
  );
  agrees(
    terminal_mean(&host, 1),
    terminal_mean(&device, 1),
    0.08,
    "BNS terminal variance",
  );
}

/// Bates (1996) in the spot: the jumps multiply the spot by `1 + Y` for a normal `Y`,
/// compounded across a step's jumps, which the kernels draw as a product law, not a sum.
#[test]
fn bates_1996_agrees_with_the_cpu_law() {
  for boundary in [VarianceBoundary::Absorption, VarianceBoundary::Reflect] {
    let build = || {
      Bates::<f32, _, _>::new(
        Drift::Mu(0.02),
        3.0,
        -0.02,
        0.08,
        2.0,
        0.3,
        -0.7,
        SimdNormal::<f32>::new(-0.02, 0.05),
        253,
        100.0,
        0.04,
        Some(1.0),
        boundary,
        Deterministic::new(97),
      )
    };
    const PATHS: usize = 3 * M;
    let device = build().on::<Device>().sample_par(PATHS);
    assert!(
      device.iter().all(|p| p[1].iter().all(|&v| v >= 0.0)),
      "the variance went negative (boundary: {boundary:?})"
    );
    let host = build().sample_par(PATHS);
    agrees(
      terminal_mean(&host, 0),
      terminal_mean(&device, 0),
      0.02,
      "Bates 1996 terminal spot",
    );
    agrees(
      terminal_mean(&host, 1),
      terminal_mean(&device, 1),
      0.05,
      "Bates 1996 terminal variance",
    );
    let spread = |paths: &[[Array1<f32>; 2]]| {
      let n = paths.len() as f64;
      let mean = terminal_mean(paths, 0);
      (paths
        .iter()
        .map(|p| (p[0][252] as f64 - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
    };
    agrees(
      spread(&host),
      spread(&device),
      0.06,
      "Bates 1996 spot spread",
    );
  }
}

/// Where the Feller condition fails, the truncated variance sits at zero for a share of paths
/// and the reflected one bounces: each agrees with its own host and the two shares differ.
#[test]
fn bates_1996_reflection_moves_the_boundary() {
  let share_at_zero = |paths: &[[Array1<f32>; 2]]| {
    paths.iter().filter(|p| p[1][252] < 1e-4).count() as f64 / paths.len() as f64
  };
  let mut shares = [0.0f64; 2];
  for (k, boundary) in [VarianceBoundary::Absorption, VarianceBoundary::Reflect]
    .into_iter()
    .enumerate()
  {
    let build = || {
      Bates::<f32, _, _>::new(
        Drift::Mu(0.02),
        0.0,
        0.0,
        0.005,
        2.0,
        0.6,
        -0.5,
        SimdNormal::<f32>::new(-0.02, 0.05),
        253,
        100.0,
        0.04,
        Some(1.0),
        boundary,
        Deterministic::new(101),
      )
    };
    const PATHS: usize = 3 * M;
    let device = build().on::<Device>().sample_par(PATHS);
    let host = build().sample_par(PATHS);
    let (h, d) = (share_at_zero(&host), share_at_zero(&device));
    assert!(
      (h - d).abs() < 0.03,
      "Bates 1996 share of variances at zero (boundary: {boundary:?}): host {h}, device {d}"
    );
    shares[k] = d;
  }
  assert!(
    shares[0] - shares[1] > 0.1,
    "truncation and reflection are indistinguishable here: {shares:?}"
  );
}

/// Several jumps a step is where a product law differs from a sum: `∏(1 + Y) − 1` carries the
/// cross terms, which lift the mean log-spot by about a quarter here, a hundred standard errors.
#[test]
fn bates_1996_compounds_several_jumps_a_step() {
  let build = || {
    Bates::<f32, _, _>::new(
      Drift::Mu(0.02),
      30.0,
      0.2,
      0.08,
      2.0,
      0.3,
      -0.5,
      SimdExp::<f32>::new(5.0),
      26,
      100.0,
      0.04,
      Some(1.0),
      VarianceBoundary::Absorption,
      Deterministic::new(103),
    )
  };
  const PATHS: usize = 3 * M;
  let device = build().on::<Device>().sample_par(PATHS);
  let host = build().sample_par(PATHS);
  assert!(
    device.iter().all(|p| p[0].iter().all(|&s| s > 0.0)),
    "positive multiplicative jumps cannot take the spot below zero"
  );
  let mean_log_spot = |paths: &[[Array1<f32>; 2]]| {
    paths.iter().map(|p| (p[0][25] as f64).ln()).sum::<f64>() / paths.len() as f64
  };
  let (h, d) = (mean_log_spot(&host), mean_log_spot(&device));
  assert!(
    (h - d).abs() < 0.06,
    "Bates 1996 mean log-spot under compounding jumps: host {h}, device {d}"
  );
}

/// CGMY under an exactly stepped CIR variance: the log-price's spread pins the live sizing. The
/// jump law's kurtosis exceeds twenty, so spread and mean are held against the quartiles.
#[test]
fn stochastic_volatility_cgmy_agrees_with_the_cpu_law() {
  let build = || {
    Svcgmy::<f32, _>::new(
      2.0,
      6.0,
      0.5,
      2.0,
      0.04,
      0.2,
      0.3,
      253,
      256,
      Some(0.0),
      0.04,
      Some(1.0),
      Deterministic::new(233),
    )
  };
  const PATHS: usize = 3 * M;
  let device = build().on::<Device>().sample_par(PATHS);
  let host = build().sample_par(PATHS);
  assert_eq!(device.len(), PATHS);
  assert!(
    device.iter().all(|p| p[1].iter().all(|&v| v >= 0.0)),
    "the exact variance step went negative"
  );
  // The reported log-price is `y + ρ v`, so its start is `x0` up to the
  // rounding of `−ρ v0 + ρ v0` in single precision.
  assert!(
    device
      .iter()
      .all(|p| p[0][0].abs() < 1e-6 && (p[1][0] - 0.04).abs() < 1e-7),
    "every path starts at x0 and v0"
  );
  agrees(
    terminal_mean(&host, 1),
    terminal_mean(&device, 1),
    0.03,
    "SV-CGMY terminal variance",
  );
  let spread = |paths: &[[Array1<f32>; 2]], row: usize| {
    let n = paths.len() as f64;
    let mean = terminal_mean(paths, row);
    (paths
      .iter()
      .map(|p| (p[row][252] as f64 - mean).powi(2))
      .sum::<f64>()
      / n)
      .sqrt()
  };
  agrees(
    spread(&host, 1),
    spread(&device, 1),
    0.06,
    "SV-CGMY variance spread",
  );
  let iqr = |paths: &[[Array1<f32>; 2]], at: usize| {
    let mut values = paths.iter().map(|p| p[0][at] as f64).collect::<Vec<f64>>();
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    values[values.len() * 3 / 4] - values[values.len() / 4]
  };
  agrees(
    iqr(&host, 252),
    iqr(&device, 252),
    0.06,
    "SV-CGMY log-price interquartile range",
  );
  agrees(
    iqr(&host, 63),
    iqr(&device, 63),
    0.06,
    "SV-CGMY quarter-horizon log-price interquartile range",
  );
  let scale = iqr(&host, 252);
  let (h, d) = (terminal_mean(&host, 0), terminal_mean(&device, 0));
  assert!(
    (h - d).abs() < 0.05 * scale,
    "SV-CGMY terminal log-price: host {h}, device {d} against a range of {scale}"
  );
  standard_given_the_clock(&device, 0.3, 0.04, "SV-CGMY on the device");
}

/// `Y_T / √V̂` per path, the jump part `L̂ − ρ (v − v0)` over the root of its clock
/// `Δt Σ v_{t_k}`, on a unit horizon.
fn given_the_clock(paths: &[[Array1<f32>; 2]], rho: f64, v0: f64) -> Vec<f64> {
  let last = paths[0][0].len() - 1;
  paths
    .iter()
    .map(|[x, v]| {
      let clock = v.iter().take(last).map(|&a| a as f64).sum::<f64>() / last as f64;
      (x[last] as f64 - rho * (v[last] as f64 - v0)) / clock.sqrt()
    })
    .collect()
}

/// The jump part over the root of its clock has mean 0 and variance 1 by Kim's law, within five
/// standard errors.
fn standard_given_the_clock(paths: &[[Array1<f32>; 2]], rho: f64, v0: f64, what: &str) {
  let w = given_the_clock(paths, rho, v0);
  let n = w.len() as f64;
  let mean = w.iter().sum::<f64>() / n;
  let m2 = w.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / n;
  let m4 = w.iter().map(|a| (a - mean).powi(4)).sum::<f64>() / n;
  let (mean_se, spread_se) = ((m2 / n).sqrt(), ((m4 - m2 * m2) / n).sqrt());
  assert!(
    mean.abs() < 5.0 * mean_se,
    "{what}: mean given the clock {mean} ± {mean_se}, the law says 0"
  );
  assert!(
    (m2 - 1.0).abs() < 5.0 * spread_se,
    "{what}: variance given the clock {m2} ± {spread_se}, the law says 1"
  );
}

/// Above `α = 1` the series alone has mean −0.70 and variance 0.76 at `J = 256`. The three
/// lengths put the device's cut past both tempering lengths, between them and before both.
#[test]
fn stochastic_volatility_cgmy_carries_its_remainder_above_one() {
  let build = |j: usize| {
    Svcgmy::<f32, _>::new(
      2.0,
      6.0,
      1.5,
      2.0,
      1.0,
      1.0,
      0.3,
      65,
      j,
      Some(0.0),
      1.0,
      Some(1.0),
      Deterministic::new(241),
    )
  };
  for j in [1, 3, 256] {
    let device = build(j).on::<Device>().sample_par(3 * M);
    assert!(
      device.iter().all(|p| p[0].iter().all(|a| a.is_finite())),
      "a device path left the reals at J = {j}"
    );
    standard_given_the_clock(&device, 0.3, 1.0, &format!("SV-CGMY at α = 1.5, J = {j}"));
  }
}

/// The sample's third cumulant and its standard error from its own moments,
/// `Var m₃ = (m₆ − m₃² − 6 m₄ m₂ + 9 m₂³) / P`.
fn third_cumulant(w: &[f64]) -> (f64, f64) {
  let n = w.len() as f64;
  let mean = w.iter().sum::<f64>() / n;
  let moment = |p: i32| w.iter().map(|a| (a - mean).powi(p)).sum::<f64>() / n;
  let (m2, m3, m4, m6) = (moment(2), moment(3), moment(4), moment(6));
  (
    m3,
    ((m6 - m3 * m3 - 6.0 * m4 * m2 + 9.0 * m2.powi(3)) / n).sqrt(),
  )
}

/// A device keeps on average as many terms as the host, so a short series has the host's shape:
/// at `α = 0.2` the third cumulants of `Y_T / √V̂` agree within five standard errors.
#[test]
fn a_short_stochastic_volatility_cgmy_series_has_the_hosts_shape() {
  const PATHS: usize = 400_000;
  let build = |j: usize| {
    Svcgmy::<f32, _>::new(
      2.0,
      6.0,
      0.2,
      2.0,
      1.0,
      1.0,
      0.3,
      17,
      j,
      Some(0.0),
      1.0,
      Some(1.0),
      Deterministic::new(263),
    )
  };
  for j in [8, 64] {
    let (host, host_se) = third_cumulant(&given_the_clock(&build(j).sample_par(PATHS), 0.3, 1.0));
    let device = build(j).on::<Device>().sample_par(PATHS);
    let (device, device_se) = third_cumulant(&given_the_clock(&device, 0.3, 1.0));
    let band = 5.0 * host_se.hypot(device_se);
    assert!(
      (host - device).abs() < band,
      "J = {j}: third cumulant given the clock, host {host}, device {device} (band {band})"
    );
  }
}

/// Below one degree of freedom the host draws the variance from a Poisson mixture the kernels
/// do not carry, so the device build samples on the host and is the host build to the bit.
#[test]
fn a_thin_variance_keeps_the_stochastic_volatility_cgmy_on_the_host() {
  let build = || {
    Svcgmy::<f32, _>::new(
      2.0,
      6.0,
      0.5,
      0.5,
      0.01,
      0.4,
      0.3,
      64,
      64,
      Some(0.0),
      0.04,
      Some(1.0),
      Deterministic::new(239),
    )
  };
  assert_eq!(build().on::<Device>().sample_par(8), build().sample_par(8));
}

/// Past 402 terms the level that reaches `j` takes more draws than the kernels' cells hold, so
/// the device build samples on the host and is the host build to the bit.
#[test]
fn a_long_series_keeps_the_stochastic_volatility_cgmy_on_the_host() {
  let build = || {
    Svcgmy::<f32, _>::new(
      2.0,
      6.0,
      0.5,
      2.0,
      0.04,
      0.2,
      0.3,
      64,
      403,
      Some(0.0),
      0.04,
      Some(1.0),
      Deterministic::new(269),
    )
  };
  assert!(!build().on::<Device>().device_ready());
  assert_eq!(build().on::<Device>().sample_par(8), build().sample_par(8));
}
