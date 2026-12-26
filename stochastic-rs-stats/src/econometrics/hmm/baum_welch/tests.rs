use ndarray::Array1;
use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::settled;
use crate::econometrics::GaussianHmm;

fn noise(seed: u64, n: usize) -> Array1<f64> {
  let mut z = vec![0.0; n];
  SimdNormal::<f64>::new(0.0, 1.0)
    .seeded(&Deterministic::new(seed))
    .fill_slice(&mut z);
  Array1::from(z)
}

fn apart() -> GaussianHmm {
  GaussianHmm::new(
    array![0.5, 0.5],
    array![[0.9, 0.1], [0.1, 0.9]],
    array![-1.0, 1.0],
    array![1.0, 1.0],
  )
}

/// On 300 points of noise EM gains under `tol` a step at rate 0.994 from step 858 on, with 160
/// `tol` still ahead: one step's gain is no bound on what is left.
#[test]
fn a_slow_fit_is_not_converged_while_its_gain_is_ahead() {
  let (y, tol) = (noise(5, 300), 1e-6);
  let mut hmm = apart();
  let fit = hmm.baum_welch(y.view(), 900, tol).unwrap();
  assert!(!fit.converged, "{fit:?}");
  assert_eq!(fit.message, "iteration cap reached");
  let here = hmm.log_likelihood(y.view());
  let ahead = hmm
    .baum_welch(y.view(), 10_000, 0.0)
    .unwrap()
    .log_likelihood
    - here;
  assert!(ahead > 100.0 * tol, "{ahead:e}");
}

/// Run on, the same fit converges where Aitken's estimate of the rest is `tol`, and the rest is.
#[test]
fn a_slow_fit_converges_with_tol_left() {
  let (y, tol) = (noise(5, 300), 1e-6);
  let mut hmm = apart();
  let fit = hmm.baum_welch(y.view(), 10_000, tol).unwrap();
  assert!(fit.converged && fit.iterations > 900, "{fit:?}");
  assert_eq!(fit.message, "converged");
  let ahead = hmm
    .baum_welch(y.view(), 10_000, 0.0)
    .unwrap()
    .log_likelihood
    - fit.log_likelihood;
  assert!((0.0..2.0 * tol).contains(&ahead), "{ahead:e}");
}

/// A quiet and a loud regime of 250 points from splitmix64 uniforms, the loud one a third of
/// the starts.
fn two_regimes(seed: u64) -> Array1<f64> {
  let mut state = seed;
  let mut uniform = || {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
  };
  let (stay, means, stds) = ([0.95, 0.90], [0.05, -0.10], [0.5, 1.5]);
  let mut regime = usize::from(uniform() < 1.0 / 3.0);
  Array1::from_iter((0..250).map(|_| {
    let (u1, u2) = (uniform(), uniform());
    let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    let x = means[regime] + stds[regime] * normal;
    if uniform() > stay[regime] {
      regime = 1 - regime;
    }
    x
  }))
}

/// From the sample's two ends EM slows to gains of `2.5e-7` with its initial distribution on the
/// wrong state, `0.47` under the other: the fit runs on to the point further updates keep.
#[test]
fn a_fit_with_its_initial_distribution_on_the_wrong_state_runs_on() {
  let (y, tol) = (two_regimes(0x4000_0006), 1e-6);
  let (low, high) = y
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
      (l.min(*v), h.max(*v))
    });
  let sd = y.std(1.0);
  let mut hmm = GaussianHmm::new(
    array![0.5, 0.5],
    array![[0.5, 0.5], [0.5, 0.5]],
    array![high, low],
    array![sd, sd],
  );
  let fit = hmm.baum_welch(y.view(), 200, tol).unwrap();
  assert!(fit.converged, "{fit:?}");
  let ahead = hmm
    .baum_welch(y.view(), 10_000, 0.0)
    .unwrap()
    .log_likelihood
    - fit.log_likelihood;
  assert!((0.0..2.0 * tol).contains(&ahead), "{ahead:e}");
}

/// A state the initial distribution excludes has `γ₁/π = 0/0`, which the reading of `π` leaves out.
#[test]
fn a_model_that_excludes_a_state_from_its_start_converges() {
  let (y, tol) = (two_regimes(0x4000_0001), 1e-6);
  let (mean, sd) = (y.mean().unwrap(), y.std(1.0));
  let mut hmm = GaussianHmm::new(
    array![1.0, 0.0],
    array![[0.9, 0.1], [0.1, 0.9]],
    array![mean - 0.25 * sd, mean + 0.25 * sd],
    array![0.6 * sd, 1.4 * sd],
  );
  let fit = hmm.baum_welch(y.view(), 200, tol).unwrap();
  assert!(fit.converged, "{fit:?}");
  let ahead = hmm
    .baum_welch(y.view(), 10_000, 0.0)
    .unwrap()
    .log_likelihood
    - fit.log_likelihood;
  assert!((0.0..2.0 * tol).contains(&ahead), "{ahead:e}");
}

/// A state that takes twelve equal observations has no variance to estimate but the floor's.
#[test]
fn a_state_on_the_variance_floor_reads_the_bound() {
  let y = noise(12, 60).mapv(|v| if v.abs() < 0.25 { 0.125 } else { v });
  let mut hmm = GaussianHmm::new(
    array![0.5, 0.5],
    array![[0.5, 0.5], [0.5, 0.5]],
    array![0.125, 0.0],
    array![0.05, 1.0],
  );
  let fit = hmm.baum_welch(y.view(), 500, 1e-6).unwrap();
  assert!(!fit.converged, "{fit:?}");
  assert_eq!(fit.message, "stopped at the bound of std[0]");
  assert!(fit.iterations < 500, "{fit:?}");
}

/// With `tol = 0` the fit runs until a step's gain is the rounding of the sum.
#[test]
fn a_fit_run_to_rounding_converges_at_zero_tolerance() {
  let y = Array1::from_iter((0..200).map(|t| [-2.0, 2.0][(t / 40) % 2] + 0.5 * noise(4, 200)[t]));
  let mut hmm = apart();
  let fit = hmm.baum_welch(y.view(), 10_000, 0.0).unwrap();
  assert!(fit.converged && fit.iterations < 10_000, "{fit:?}");
}

/// Two updates give two gains at best, and no rate before the third log-likelihood is read.
#[test]
fn two_updates_read_the_cap() {
  let y = noise(5, 300);
  let mut hmm = apart();
  let fit = hmm.baum_welch(y.view(), 2, 1e-6).unwrap();
  assert_eq!((fit.iterations, fit.converged), (2, false));
  assert_eq!(fit.message, "iteration cap reached");
}

/// The reported log-likelihood is the returned model's, at a convergence and at the cap.
#[test]
fn the_log_likelihood_is_the_returned_models() {
  let y = Array1::from_iter((0..200).map(|t| [-2.0, 2.0][(t / 40) % 2] + 0.5 * noise(4, 200)[t]));
  for max_iter in [0, 1, 500] {
    let mut hmm = apart();
    let fit = hmm.baum_welch(y.view(), max_iter, 1e-8).unwrap();
    assert_eq!(fit.converged, max_iter == 500, "{fit:?}");
    assert_eq!(
      fit.log_likelihood.to_bits(),
      hmm.log_likelihood(y.view()).to_bits(),
      "max_iter = {max_iter}"
    );
  }
}

/// A rate outside `[0, 1)` or without three log-likelihoods is no estimate; a gain within the
/// rounding is none left.
#[test]
fn aitkens_estimate_needs_a_linear_rate() {
  assert!(settled([0.0, 1.0, 1.5], 1.0, 1e-12));
  assert!(!settled([0.0, 1.0, 1.5], 0.4, 1e-12));
  assert!(!settled([0.0, 1.0, 2.5], 10.0, 1e-12));
  assert!(!settled([0.0, 1.0, 0.5], 10.0, 1e-12));
  assert!(!settled([f64::NAN, 1.0, 1.0], 10.0, 1e-12));
  assert!(!settled([0.0, 1.0, f64::NAN], 10.0, 1e-12));
  assert!(settled([0.0, 1.0, 1.0 + 1e-13], 0.0, 1e-12));
  assert!(settled([1.0, 1.0, 1.0], 0.0, 1e-12));
  assert!(!settled([1.0, 1.0, 1.5], 10.0, 1e-12));
}
