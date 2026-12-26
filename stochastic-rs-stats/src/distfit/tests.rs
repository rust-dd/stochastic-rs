use ndarray::Array1;

use super::*;
use crate::StatsError;
use crate::optim::certificate::bar;

/// Integer LCG uniforms, bit-identical to the Python generator behind the
/// reference optima below.
fn lcg(seed: u64, n: usize) -> Vec<f64> {
  let mut x = seed;
  (0..n)
    .map(|_| {
      x = (1_103_515_245 * x + 12_345) % 2_147_483_648;
      x as f64 / 2_147_483_648.0
    })
    .collect()
}

/// Twelve-uniform normal proxies through `x = 0.05 + 0.6 z - 0.1 z² + c z³`: `c = 0.2` is heavy
/// tailed, and `c = 0.03` keeps the skew-t's η off its boundary.
fn skewed_sample(cubic: f64) -> Array1<f64> {
  let u = lcg(17, 12 * 1_500);
  (0..1_500)
    .map(|t| {
      let z = u[12 * t..12 * t + 12].iter().sum::<f64>() - 6.0;
      0.05 + 0.6 * z - 0.1 * z * z + cubic * z * z * z
    })
    .collect()
}

/// An AR(1) path of [`normals`]' shocks from zero.
fn reverting(seed: u64, n: usize, phi: f64) -> Vec<f64> {
  let shocks = normals(seed, n);
  let mut x = vec![0.0; n];
  for t in 1..n {
    x[t] = phi * x[t - 1] + shocks[t];
  }
  x
}

fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
  assert!((got - want).abs() < tol, "{what}: {got} vs {want}");
}

#[test]
fn samples_are_bit_identical_to_the_python_generator() {
  let x = skewed_sample(0.2);
  assert_close(x[0], -1.480_411_019_663_611_8, 1e-13, "x[0]");
  assert_close(x[1_499], 0.222_922_189_986_181_77, 1e-13, "x[1499]");
  let x2 = skewed_sample(0.03);
  assert_close(x2[0], -1.040_191_321_436_558_8, 1e-13, "x2[0]");
  assert_close(x2[1_499], 0.218_595_920_201_029_36, 1e-13, "x2[1499]");
}

/// A normal sample whose lowest start runs to the normal law, `0.42` under an interior maximum
/// that five of the nine starts reach and `0.039` over the log-normal a branch ends on.
#[test]
fn johnson_su_reads_its_other_starts_where_the_first_does_not_converge() {
  let x = normals(1037, 250).into_iter().map(|z| 0.01 + 0.02 * z);
  let fit = fit_johnson_su(x.collect::<Array1<f64>>().view()).unwrap();
  assert!(fit.converged, "{}", fit.message);
  assert!(
    fit.log_likelihood > 633.154_007_743 + 0.03,
    "{}",
    fit.log_likelihood
  );
}

/// Against a tightly converged `scipy.optimize` Nelder–Mead on the same log-likelihood;
/// `scipy.stats.johnsonsu.fit` lands within 3e-5 of it.
#[test]
fn johnson_su_fit_matches_the_scipy_optimum() {
  let fit = fit_johnson_su(skewed_sample(0.2).view()).unwrap();
  assert!(fit.converged);
  assert_eq!(fit.message, "converged");
  assert_eq!(fit.nobs, 1_500);
  let loglik = -2_207.705_168_550_967_3;
  assert!(
    fit.log_likelihood >= loglik - 1e-6,
    "{}",
    fit.log_likelihood
  );
  assert_close(fit.log_likelihood, loglik, 1e-5, "log-likelihood");
  assert_close(fit.gamma, 0.260_943_669_141_750_43, 5e-4, "gamma");
  assert_close(fit.delta, 0.876_365_866_049_264_5, 5e-4, "delta");
  assert_close(fit.xi, 0.221_269_271_922_239_47, 5e-4, "xi");
  assert_close(fit.lambda, 0.566_675_921_447_501_7, 5e-4, "lambda");
  assert!(fit.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
  assert_close(fit.aic, 8.0 - 2.0 * fit.log_likelihood, 1e-9, "aic");
}

/// Splitmix64 uniforms inside `(0, 1)`, so that every build reads one sample.
fn uniforms(seed: u64, n: usize) -> Vec<f64> {
  let mut state = seed;
  let uniform = |_| {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
  };
  (0..n).map(uniform).collect()
}

/// Box–Muller normals from [`uniforms`], two to a draw.
fn normals(seed: u64, n: usize) -> Vec<f64> {
  let normal = |u: &[f64]| (-2.0 * u[0].ln()).sqrt() * (2.0 * std::f64::consts::PI * u[1]).cos();
  uniforms(seed, 2 * n).chunks(2).map(normal).collect()
}

/// `x` with each value moved by a whole number of units in its last place, from −8 to 8.
fn nudged(x: &[f64], seed: u64) -> Vec<f64> {
  let moves = uniforms(0xa11 + seed, x.len());
  let moved = x.iter().zip(moves).map(|(v, u)| {
    let units = (u * 17.0).floor() as i64 - 8;
    f64::from_bits((v.to_bits() as i64 + if *v == 0.0 { 0 } else { units }) as u64)
  });
  moved.collect()
}

/// 250 evenly spaced points in `(−1, 1)`: symmetric and flatter than a normal sample, so the
/// normal law fits them better than any variance gamma law of a positive `ν`.
fn lattice() -> Vec<f64> {
  (0..250)
    .map(|j| f64::from(2 * j + 1 - 250) / 250.0)
    .collect()
}

/// Eleven kinds of series on one draw of normals, from a random walk to a level of `1e8` under
/// noise of `1e-7`, whose spread is a few spacings of the doubles there.
fn families(seed: u64, n: usize) -> Vec<(&'static str, Vec<f64>)> {
  let e = normals(seed, n);
  let ar = |phi: f64| {
    let mut x = vec![0.0; n];
    for t in 1..n {
      x[t] = phi * x[t - 1] + e[t];
    }
    x
  };
  let of = |x: &[f64], map: &dyn Fn(usize, f64) -> f64| {
    let mapped = x.iter().enumerate().map(|(t, v)| map(t, *v));
    mapped.collect::<Vec<_>>()
  };
  let walk = e.iter().scan(0.0, |sum, v| {
    *sum += v;
    Some(*sum)
  });
  let (walk, ar5) = (walk.collect::<Vec<_>>(), ar(0.5));
  vec![
    ("walk", walk.clone()),
    ("ar0.5", ar5.clone()),
    ("ar0.9", ar(0.9)),
    ("ar0.99", ar(0.99)),
    ("noise", e.clone()),
    ("trend+ar", of(&ar5, &|t, v| 0.05 * t as f64 + v)),
    ("prices", of(&walk, &|_, v| 100.0 * (0.01 * v).exp())),
    ("level 1e3", of(&ar5, &|_, v| 1e3 + v)),
    ("level 1e8 noise 1e-7", of(&e, &|_, v| 1e8 + 1e-7 * v)),
    ("ou-like", of(&ar(0.97), &|_, v| 0.04 + 0.002 * v)),
    ("positive", of(&ar(0.9), &|_, v| 0.05 * (0.2 * v).exp())),
  ]
}

/// An AR(0.9) path of 100 points, whose best Johnson SU law is the log-normal limit.
fn ar_path() -> Array1<f64> {
  Array1::from(families(3, 100).swap_remove(2).1)
}

/// A simplex's own stop leaves this fit inside at `−217.8827`; its ridge runs on to the log-normal
/// law, which the fit reaches and names, at one likelihood whatever the scale.
#[test]
fn johnson_su_follows_its_ridge_to_the_log_normal_law() {
  let fit = fit_johnson_su(ar_path().view()).unwrap();
  assert!(fit.log_likelihood > -217.75, "{}", fit.log_likelihood);
  assert!(!fit.converged, "{}", fit.message);
  assert_eq!(fit.message, "lambda is not identified");
  let scaled = fit_johnson_su(ar_path().mapv(|v| 1e-6 * v).view()).unwrap();
  let shifted = scaled.log_likelihood + 100.0 * 1e-6_f64.ln();
  assert!((shifted - fit.log_likelihood).abs() < 1e-6, "{shifted}");
}

/// The parameters a fit returns carry the log-likelihood it reports, at a limit of the family
/// too: their density summed over the sample is that likelihood within the first-order check's bar.
#[test]
fn johnson_su_parameters_reproduce_the_reported_log_likelihood() {
  for seed in 1..=3 {
    for (name, series) in families(seed, 50) {
      let fit = fit_johnson_su(Array1::from(series.clone()).view()).unwrap();
      let level = (fit.delta / fit.lambda).ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
      let density = |v: &f64| {
        let u = (v - fit.xi) / fit.lambda;
        level - u.hypot(1.0).ln() - 0.5 * (fit.gamma + fit.delta * u.asinh()).powi(2)
      };
      let (own, reported) = (series.iter().map(density).sum::<f64>(), fit.log_likelihood);
      assert!(
        (own - reported).abs() <= bar(reported, 50),
        "{name}, seed {seed}: {own} against {reported}, {}",
        fit.message
      );
    }
  }
}

/// The best Johnson SU law of these 250 normal values lies on a log-normal branch, `0.83` above
/// what the starts at the sample's centre reach: a start on each branch finds it.
#[test]
fn johnson_su_reaches_a_log_normal_branch_from_its_own_starts() {
  let y = Array1::from_iter(normals(1014, 250).iter().map(|z| 0.01 + 0.02 * z));
  let fit = fit_johnson_su(y.view()).unwrap();
  assert!(fit.log_likelihood > 634.69, "{}", fit.log_likelihood);
}

/// A symmetric draw through `exp(s z)` at `s = 3e-4` sits `1/s` spreads off its log-normal law's
/// threshold; its best Johnson SU law is inside the family, `2.07` above that log-normal's.
#[test]
fn johnson_su_reaches_the_interior_optimum_of_a_sample_far_from_zero() {
  let s = 3e-4;
  let x = normals(0xed6e, 1000)
    .into_iter()
    .flat_map(|z| [(s * z).exp(), (-s * z).exp()]);
  let fit = fit_johnson_su(Array1::from_iter(x).view()).unwrap();
  assert!(fit.converged, "{}", fit.message);
  assert_close(
    fit.log_likelihood,
    13_377.571_342_204,
    1e-6,
    "log-likelihood",
  );
}

/// This symmetric draw's kurtosis, 2.96, is under every Johnson SU law's, so its best law is the
/// normal limit wherever it sits: at zero and at one neither converges, at one likelihood.
#[test]
fn johnson_su_reads_a_sample_alike_at_zero_and_at_one() {
  let (s, z) = (1e-2, normals(0xed0a, 1000));
  let fit = |level: f64| {
    let x = z.iter().flat_map(|z| [level + s * z, level - s * z]);
    fit_johnson_su(Array1::from_iter(x).view()).unwrap()
  };
  let (zero, one) = (fit(0.0), fit(1.0));
  assert!(
    !zero.converged && !one.converged,
    "{} | {}",
    zero.message,
    one.message
  );
  assert_close(
    one.log_likelihood,
    zero.log_likelihood,
    1e-6,
    "log-likelihood",
  );
}

/// Against `scipy.optimize` Nelder–Mead on `arch`'s `SkewStudent` log-likelihood with location
/// and scale.
#[test]
fn skew_t_fit_matches_the_arch_optimum() {
  let fit = fit_skew_t(skewed_sample(0.03).view()).unwrap();
  assert!(fit.converged);
  assert_eq!(fit.message, "converged");
  let loglik = -1_538.591_372_939_148_2;
  assert!(
    fit.log_likelihood >= loglik - 1e-6,
    "{}",
    fit.log_likelihood
  );
  assert_close(fit.log_likelihood, loglik, 1e-5, "log-likelihood");
  assert_close(fit.mu, -0.069_018_291_705_388_34, 5e-4, "mu");
  assert_close(fit.sigma, 0.736_023_498_453_124_9, 5e-4, "sigma");
  assert_close(fit.eta, 6.697_173_403_367_799, 5e-3, "eta");
  assert_close(fit.lambda, -0.437_618_601_032_002_3, 5e-4, "lambda");
  assert!(fit.eta > 2.0 && fit.lambda.abs() < 1.0);
  assert!(fit.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
  assert_close(
    fit.bic,
    4.0 * 1_500_f64.ln() - 2.0 * fit.log_likelihood,
    1e-9,
    "bic",
  );
}

/// Against scipy's Nelder–Mead on the Bessel-form VG log-density (`scipy.special.kve`): both land
/// on the same cusp in μ, the best of the 1,500, and the fit here ends `1.7e-5` above scipy's.
#[test]
fn variance_gamma_fit_matches_the_scipy_optimum() {
  let fit = fit_variance_gamma(skewed_sample(0.2).view()).unwrap();
  assert!(fit.converged);
  assert_eq!(fit.message, "converged");
  let loglik = -2_215.084_505_676_344_6;
  assert!(
    fit.log_likelihood >= loglik - 1e-6,
    "{}",
    fit.log_likelihood
  );
  assert_close(fit.log_likelihood, loglik, 5e-5, "log-likelihood");
  assert_close(fit.sigma, 1.209_304_845_131_462, 5e-4, "sigma");
  assert_close(fit.nu, 1.545_582_185_003_798, 1e-3, "nu");
  assert_close(fit.theta, -0.248_374_498_213_412_4, 5e-4, "theta");
  assert_close(fit.mu, 0.157_844_590_842_724_4, 5e-4, "mu");
  assert!(fit.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
}

/// A mean-reverting path of fifty points whose best law is a gamma, `σ = 0`: the fit rests on
/// that bound at every power of two, with the same bits after the rescaling.
#[test]
fn variance_gamma_on_a_gamma_law_stops_at_the_bound_of_sigma_at_every_power_of_two() {
  let x = reverting(1, 50, 0.97);
  let fit = |k: i32| {
    let scaled = x.iter().map(|v| (0.04 + 0.002 * v) * 2f64.powi(k));
    fit_variance_gamma(scaled.collect::<Array1<f64>>().view()).unwrap()
  };
  let base = fit(0);
  assert_eq!(
    (base.converged, base.message.as_str()),
    (false, "stopped at the bound of sigma")
  );
  for k in -4..=8 {
    let (moved, c) = (fit(k), 2f64.powi(k));
    assert_eq!(moved.message, base.message, "2^{k}");
    let pairs = [
      (moved.sigma, base.sigma * c),
      (moved.nu, base.nu),
      (moved.theta, base.theta * c),
      (moved.mu, base.mu * c),
    ];
    for (got, want) in pairs {
      assert_eq!(got.to_bits(), want.to_bits(), "2^{k}: {got} against {want}");
    }
  }
}

/// A near-normal path of a hundred points at `1e-6`, a gamma law `26` deviations from its origin:
/// the same bound, with `σ̂` far under the unit the sample is fitted at.
#[test]
fn variance_gamma_on_a_near_normal_gamma_law_stops_at_the_bound_of_sigma() {
  let x = reverting(3, 100, 0.99).into_iter().map(|v| 1e-6 * v);
  let fit = fit_variance_gamma(x.collect::<Array1<f64>>().view()).unwrap();
  assert_eq!(
    (fit.converged, fit.message.as_str()),
    (false, "stopped at the bound of sigma")
  );
}

/// Draws at `ν = ½`, the clock a quarter of four squared normals: an interior fit, four errors.
#[test]
fn variance_gamma_fit_of_its_own_law_converges_within_four_standard_errors() {
  let draws = normals(7, 5 * 4_000);
  let x = draws.chunks(5).map(|z| {
    let clock = 0.25 * z[..4].iter().map(|v| v * v).sum::<f64>();
    0.001 - 0.005 * clock + 0.02 * clock.sqrt() * z[4]
  });
  let fit = fit_variance_gamma(x.collect::<Array1<f64>>().view()).unwrap();
  assert_eq!(fit.message, "converged");
  let pairs = [
    (fit.sigma, 0.02),
    (fit.nu, 0.5),
    (fit.theta, -0.005),
    (fit.mu, 0.001),
  ];
  for (i, (got, truth)) in pairs.into_iter().enumerate() {
    let off = (got - truth).abs() / fit.std_errors[i];
    assert!(off < 4.0, "parameter {i} is {off} errors off");
  }
}

/// The lattice as it is and under eight streams of last-bit moves: one word, and the normal law's
/// one representative, the sample's mean and deviation at no drift.
#[test]
fn variance_gamma_on_a_lattice_reads_the_normal_law_whatever_its_last_bits() {
  let streams = (0..8).map(|seed| nudged(&lattice(), seed));
  for x in [lattice()].into_iter().chain(streams) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let rest = x.iter().map(|v| v - mean).sum::<f64>() / n;
    let square = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let spread = (square - rest * rest).sqrt();
    let fit = fit_variance_gamma(Array1::from(x).view()).unwrap();
    assert_eq!(
      (fit.converged, fit.message.as_str()),
      (false, "nu is not identified")
    );
    assert_eq!((fit.theta, fit.mu, fit.sigma), (0.0, mean, spread));
    assert!(fit.nu < 2e-8, "{}", fit.nu);
  }
}

/// The lattice with its largest value from `4.4e304` to `1.1e307`: its mean and deviation are
/// doubles there, and so is the fit.
#[test]
fn variance_gamma_on_a_lattice_near_the_largest_double_is_fitted() {
  let mean = lattice().iter().sum::<f64>() / 250.0;
  for k in [1012, 1016, 1020] {
    let x = lattice().into_iter().map(|v| v * 2f64.powi(k));
    let fit = fit_variance_gamma(x.collect::<Array1<f64>>().view()).unwrap();
    assert_eq!(fit.message, "nu is not identified", "2^{k}");
    assert_eq!((fit.theta, fit.mu), (0.0, mean * 2f64.powi(k)), "2^{k}");
  }
}

/// A normal sample whose best law is `4.3e-3` above the normal law and `8e-4` above a gamma law,
/// both inside the `5e-3` at which a limit fits as well: a limit is named and the estimate kept.
#[test]
fn variance_gamma_within_reach_of_two_limits_names_one_and_keeps_its_estimate() {
  let x = normals(1004, 250).into_iter().map(|z| 0.01 + 0.02 * z);
  let fit = fit_variance_gamma(x.collect::<Array1<f64>>().view()).unwrap();
  let limits = ["stopped at the bound of sigma", "nu is not identified"];
  assert!(
    !fit.converged && limits.contains(&fit.message.as_str()),
    "{}",
    fit.message
  );
  assert!(fit.theta != 0.0);
}

/// A scan climbs from where it starts and from the best of the places it reads evenly through
/// the sample, each place once; among equals the lower place stands.
#[test]
fn a_scan_for_the_location_follows_the_better_observations() {
  let cusps = (0..1_000).map(f64::from).collect::<Vec<_>>();
  let reads = std::cell::Cell::new(0);
  let valley = |v: f64| {
    reads.set(reads.get() + 1);
    (v - 700.0).abs()
  };
  assert_eq!(variance_gamma::seat(&cusps, 100, 30, valley), (0.0, 700.0));
  // Every 34th place, 11 of them outside the 70 to 744 that the two climbs read.
  assert_eq!(reads.get(), 744 - 70 + 1 + 11);
  let flat = |v: f64| f64::from(u8::from(v != 400.0 && v != 410.0));
  assert_eq!(variance_gamma::seat(&cusps, 405, 10, flat), (0.0, 400.0));
  // A better peak far past the reach of the start is read from the even place beside it.
  let two = |v: f64| (v - 100.0).abs().min((v - 700.0).abs() - 50.0);
  assert_eq!(variance_gamma::seat(&cusps, 100, 30, two), (-50.0, 700.0));
  // One whose even places are no better than the start's is not.
  let narrow = |v: f64| (v - 100.0).abs().min((v - 700.0).abs() - 1.0);
  assert_eq!(variance_gamma::seat(&cusps, 100, 30, narrow), (0.0, 100.0));
}

/// A climb refits each seat once, from the neighbour it was reached by, on from each lower seat
/// until its reach is read on both sides; a second climb reads none again, and a slope ends it.
#[test]
fn a_climb_refits_the_seats_beside_the_lowest_from_their_neighbours() {
  let reads = std::cell::Cell::new(0);
  let valley = |place: usize, from: Option<(usize, &usize)>| {
    reads.set(reads.get() + 1);
    assert!(from.is_none_or(|(inner, law)| inner.abs_diff(place) == 1 && *law == inner));
    (place.abs_diff(700) as f64, place)
  };
  let mut read = vec![None; 1_000];
  assert_eq!(
    variance_gamma::refits::climb(&mut read, 680, (16, 256), valley),
    700
  );
  // Places 664 to 696, then on to 712 from 696, and to 716 from 700.
  assert_eq!(reads.get(), 716 - 664 + 1);
  assert_eq!(
    variance_gamma::refits::climb(&mut read, 690, (16, 256), valley),
    700
  );
  assert_eq!(reads.get(), 716 - 664 + 1);
  let slope = |place: usize, _: Option<(usize, &usize)>| (-(place as f64), place);
  // Forty refits: 84 to 116, then seven of the sixteen past 116.
  let mut read = vec![None; 1_000];
  assert_eq!(
    variance_gamma::refits::climb(&mut read, 100, (16, 40), slope),
    123
  );
  assert_eq!(read.iter().flatten().count(), 40);
}

/// A held reading rising either side of place 500 with six dips planted, its law the place.
fn planted(place: usize) -> (f64, usize) {
  let dip = [300, 420, 505, 610, 700, 750].contains(&place);
  (
    place.abs_diff(500) as f64 - if dip { 30.0 } else { 0.0 },
    place,
  )
}

/// The read dip is left, the next four are taken lowest first, the lower place among equals, and
/// the sixth is left; the lowest reading is the read one's; an end dips, a valueless place never.
#[test]
fn a_screen_takes_the_lowest_unread_dips_of_the_held_reading() {
  let mut read = vec![None::<(f64, usize)>; 1_000];
  read[500] = Some((0.0, 500));
  read[505] = Some((0.0, 505));
  let (dips, lowest) = variance_gamma::refits::dips(&read, 500, (256, 4), planted);
  assert_eq!(
    (dips, lowest),
    (vec![420, 610, 300, 700], (505, (-25.0, 505)))
  );
  let rising = |place: usize| (place as f64, place);
  assert_eq!(
    variance_gamma::refits::dips(&read, 10, (20, 2), rising).0,
    vec![0]
  );
  let valueless = |place: usize| (NO_VALUE, place);
  assert!(
    variance_gamma::refits::dips(&read, 10, (20, 2), valueless)
      .0
      .is_empty()
  );
}

/// A round refits its climb's 33 seats, its four rungs and its screen's four dips, each once, and
/// takes the lowest point read: a dip's refit, or a held reading under its climbed seat's refit.
#[test]
fn a_round_refits_its_climb_its_rungs_and_its_dips_and_takes_the_lowest() {
  let refit = |deep: Option<usize>| {
    move |place: usize, _: Option<(usize, &usize)>| {
      let low = place.abs_diff(500) as f64 - if Some(place) == deep { 200.0 } else { 0.0 };
      (low, place)
    }
  };
  let mut read = vec![None; 1_000];
  let place = variance_gamma::refits::refit_round(
    &mut read,
    500,
    (16, 64, 256, 4),
    planted,
    refit(Some(610)),
  );
  assert_eq!(place, 610);
  assert_eq!(read.iter().flatten().count(), 33 + 4 + 4);
  let rungs_and_dips = [244, 436, 564, 756, 300, 420, 610, 700];
  assert!(rungs_and_dips.iter().all(|place| read[*place].is_some()));
  assert!(read[750].is_none());
  let mut read = vec![None; 1_000];
  let place =
    variance_gamma::refits::refit_round(&mut read, 500, (16, 64, 256, 4), planted, refit(None));
  assert_eq!((place, read[505]), (505, Some((-25.0, 505))));
}

#[test]
fn rejects_a_short_series() {
  assert_eq!(
    fit_johnson_su(Array1::from(vec![1.0_f64, 2.0, 3.0]).view()).unwrap_err(),
    StatsError::InsufficientData { needed: 10, got: 3 }
  );
}

#[test]
fn rejects_a_constant_series() {
  assert_eq!(
    fit_skew_t(Array1::from(vec![1.0_f64; 20]).view()).unwrap_err(),
    StatsError::DegenerateData("constant sample")
  );
}
