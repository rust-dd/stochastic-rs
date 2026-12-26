//! Stein's intrinsic embedding with the support radii of Kroese & Botev (2015), §4.4,
//! Table 1, arXiv:1308.0399. Enlarging the periodic grid keeps the output lags fixed.

use ndarray::Array1;
use ndarray::Array2;
use ndrustfft::FftHandler;
use ndrustfft::ndfft;
use num_complex::Complex;

use crate::traits::FloatExt;

/// Only these output grids use the device pipeline, even when padding would
/// happen to produce power-of-two transform lengths on a different grid.
pub(super) fn device_grid((m, n): (usize, usize)) -> bool {
  (m - 1).is_power_of_two() && (n - 1).is_power_of_two()
}

/// The output and the periodic grid can have different shapes. For small fields the
/// coordinates use a larger unit and both random terms include its Hurst scaling.
#[derive(Debug)]
pub(super) struct Embedding<T> {
  pub(super) output: (usize, usize),
  pub(super) roots: Array2<T>,
  pub(super) span: T,
  pub(super) correction: T,
}

impl<T: FloatExt> Embedding<T> {
  pub(super) fn new(hurst: T, rows: usize, cols: usize, r: T) -> Self {
    let output = (rows, cols);
    let (rho, c2) = covariance::<T, false>(hurst, r);
    if let Some(roots) = compact(hurst, output, r, rho, c2) {
      return Self {
        output,
        roots,
        span: r,
        correction: (T::from_usize_(2) * c2).sqrt(),
      };
    }
    Self::extended(hurst.to_f64().unwrap(), output, r.to_f64().unwrap())
  }

  fn extended(hurst: f64, output: (usize, usize), r: f64) -> Self {
    // At span 1/√2 even the diagonal stays inside the unit disk. Self-similarity
    // bounds the required padding as r tends to zero, without losing small increments.
    let span = r.max(std::f64::consts::FRAC_1_SQRT_2);
    let amplitude = if r == span {
      1.0
    } else {
      r.powf(hurst) / span.powf(hurst)
    };
    let support = if hurst <= 0.75 { 1.0 } else { r.max(2.0) };
    let (m, n) = output;
    let radix_two = device_grid(output);
    let axis = |k: usize| {
      let step = span / k as f64;
      let half = (k - 1).max((support / step).ceil() as usize);
      let half = if radix_two {
        half.next_power_of_two()
      } else {
        half
      };
      Array1::from_shape_fn(half + 1, |i| i as f64 * step)
    };
    let (rho, c2) = covariance::<f64, true>(hurst, support);
    // Evaluate the extended spectrum in f64 even for f32 output. On thin grids the
    // negative roundoff of an f32 transform can exceed the shortest-lag variance.
    let spectrum = spectrum(&axis(m), &axis(n), rho);
    let cells = spectrum.len() as f64;
    let lost = spectrum
      .iter()
      .map(|z| {
        if z.re.is_finite() {
          (-z.re).max(0.0)
        } else {
          f64::NAN
        }
      })
      .sum::<f64>()
      / cells;
    let shortest = (span / m.max(n) as f64).min(1.0);
    // A clipped normalized eigenvalue contributes at most four times its mass
    // to any increment variance, since the Fourier weight is 4 sin²(π k·h).
    assert!(
      4.0 * lost <= f64::EPSILON.sqrt() * 2.0 * shortest.powf(2.0 * hurst),
      "Fbs embedding has excess negative spectral mass {lost} on {m} × {n}, H = {hurst}, r = {r}"
    );
    let roots = spectrum.mapv(|z| T::from_f64_fast(amplitude * (z.re.max(0.0) / cells).sqrt()));
    Self {
      output,
      roots,
      span: T::from_f64_fast(span),
      correction: T::from_f64_fast(amplitude * (2.0 * c2).sqrt()),
    }
  }
}

/// Keep the original lattice, arithmetic and random stream when its spectrum is valid.
/// A constant covariance caused by cancellation can have a nonnegative spectrum too.
fn compact<T: FloatExt>(
  hurst: T,
  (m, n): (usize, usize),
  r: T,
  rho: impl Fn(T, T) -> T,
  c2: T,
) -> Option<Array2<T>> {
  let tx = Array1::linspace(r / T::from_usize_(n), r, n);
  let ty = Array1::linspace(r / T::from_usize_(m), r, m);
  let zero = T::zero();
  for t in [&tx, &ty] {
    let step = r / T::from_usize_(t.len());
    if step <= T::one() {
      let expected = step.powf(T::from_usize_(2) * hurst);
      let lag = t[1] - t[0];
      let actual = rho(zero, zero) - rho(lag, zero) + c2 * lag * lag;
      if expected == zero || (actual - expected).abs() > T::machine_epsilon().sqrt() * expected {
        return None;
      }
    }
  }
  let spectrum = spectrum(&ty, &tx, rho);
  if spectrum.iter().any(|z| z.re < zero || !z.re.is_finite()) {
    return None;
  }
  let scale = T::from_usize_(4) * T::from_usize_(m - 1) * T::from_usize_(n - 1);
  Some(spectrum.mapv(|z| (z.re / scale).sqrt()))
}

fn spectrum<T: FloatExt>(
  y: &Array1<T>,
  x: &Array1<T>,
  rho: impl Fn(T, T) -> T,
) -> Array2<Complex<T>> {
  let cov = Array2::from_shape_fn((y.len(), x.len()), |(i, j)| rho(x[j] - x[0], y[i] - y[0]));
  let (rows, cols) = (2 * (y.len() - 1), 2 * (x.len() - 1));
  let mut mirrored = Array2::from_shape_fn((rows, cols), |(i, j)| {
    Complex::new(cov[[i.min(rows - i), j.min(cols - j)]], T::zero())
  });
  let mut tmp = Array2::zeros((rows, cols));
  ndfft(&mirrored, &mut tmp, &FftHandler::<T>::new(rows), 0);
  ndfft(&tmp, &mut mirrored, &FftHandler::<T>::new(cols), 1);
  mirrored
}

/// Compute the coefficients once, before allocating the covariance grid.
fn covariance<T: FloatExt, const EXTENDED: bool>(hurst: T, r: T) -> (impl Fn(T, T) -> T, T) {
  let one = T::one();
  let two = T::from_usize_(2);
  let three = T::from_usize_(3);
  let half = one / two;
  let alpha = two * hurst;
  let one_point_five = three * half;

  let (beta, c2, c0) = if alpha <= one_point_five {
    let c2 = alpha * half;
    let c0 = one - alpha * half;
    (T::zero(), c2, c0)
  } else {
    assert!(
      r > one,
      "r must satisfy `r > 1` when `hurst > 0.75`, got r = {r:?}, hurst = {hurst:?}"
    );
    let denominator = three * r * (r * r - one);
    assert!(
      denominator.is_finite(),
      "r must satisfy `3r(r² − 1) is finite` when `hurst > 0.75`, got r = {r:?}"
    );
    let beta = alpha * (two - alpha) / denominator;
    let c2 = (alpha - beta * (r - one).powi(2) * (r + two)) * half;
    let c0 = beta * (r - one).powi(3) + one - c2;
    (beta, c2, c0)
  };

  // Near H = 1 the two order-one powers in the inner branch almost cancel.
  // Compute 1 − c₂ directly, and factor d² out of d² − d^α.
  let stable = (EXTENDED && alpha > one_point_five).then(|| {
    let delta = (two - alpha + beta * (r - one).powi(2) * (r + two)) * half;
    (delta, beta * (r - one).powi(3))
  });
  let rho = move |dx: T, dy: T| {
    let dist = (dx * dx + dy * dy).sqrt();
    if dist <= one {
      if let Some((delta, tail)) = stable {
        if dist == T::zero() {
          return tail + delta;
        }
        let d2 = dist * dist;
        return tail + delta * (one - d2) - d2 * ((alpha - two) * dist.ln()).exp_m1();
      }
      c0 - dist.powf(alpha) + c2 * dist * dist
    } else if beta > T::zero() && dist <= r {
      beta * (r - dist).powi(3) / dist
    } else {
      T::zero()
    }
  };
  (rho, c2)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Recover the variogram from the squared Fourier weights and the independent linear term.
  fn check<T: FloatExt>(h: T, r: T, m: usize, n: usize, rel: f64) {
    let field = Embedding::new(h, m, n, r);
    let (a, b) = field.roots.dim();
    assert!(a >= 2 * (m - 1) && b >= 2 * (n - 1));
    for (row, col) in [(0, 1), (1, 0), (1, 1), (m - 1, n - 1)] {
      let lag = (row as f64 / m as f64).hypot(col as f64 / n as f64);
      let distance = r.to_f64().unwrap() * lag;
      if distance > 1.0 {
        continue;
      }
      let target = 2.0 * distance.powf(2.0 * h.to_f64().unwrap());
      let periodic = field
        .roots
        .indexed_iter()
        .map(|((i, j), root)| {
          let turns = (i * row) as f64 / a as f64 + (j * col) as f64 / b as f64;
          (2.0 * root.to_f64().unwrap() * (std::f64::consts::PI * turns).sin()).powi(2)
        })
        .sum::<f64>();
      let linear = field.correction.to_f64().unwrap() * field.span.to_f64().unwrap() * lag;
      let actual = periodic + linear * linear;
      assert!(
        (actual / target - 1.0).abs() < rel,
        "{m} × {n}, H = {h:?}, r = {r:?}, lag ({row}, {col}): {actual} vs {target}"
      );
    }
  }

  #[test]
  fn both_precisions_preserve_small_increments_on_short_and_thin_grids() {
    for (m, n, h, r) in [
      (8, 8, 0.7, 0.5),
      (9, 17, 0.75, 1.0),
      (9, 9, 0.7, 1e-20),
      (3, 4097, 0.9, 2.0),
      (17, 5, 0.95, 1.001),
      (7, 20, 0.9, 1.5),
    ] {
      check::<f64>(h, r, m, n, 2e-8);
      check::<f32>(h as f32, r as f32, m, n, 3e-5);
    }
    check(0.75_f64.next_up(), 1.0_f64.next_up(), 17, 9, 1e-10);
    check(1.0_f64.next_down(), 2.0, 9, 17, 1e-10);
    check(0.999_999_9, 1.1, 3, 8193, 2e-8);
  }

  #[test]
  fn only_the_invalid_spectrum_needs_extra_cells() {
    let valid = Embedding::new(0.9_f64, 8, 8, 2.0);
    assert_eq!(valid.roots.dim(), (14, 14));
    let padded = Embedding::new(0.7_f64, 9, 17, 0.5);
    assert_eq!(padded.output, (9, 17));
    assert_eq!(padded.roots.dim(), (32, 64));
  }
}
