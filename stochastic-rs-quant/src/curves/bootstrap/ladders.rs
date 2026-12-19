//! Fuzz ladders for the global solve: a 6-month deposit and swaps on one of six pillar sets, 2 to
//! 100 bp of noise on levels from 0 to 8 %.

use crate::calendar::Frequency;
use crate::curves::discount_curve::DiscountCurve;
use crate::curves::types::BootstrapInstrument;
use crate::curves::types::InterpolationMethod;
use crate::traits::RealExt;

pub(super) const GLOBAL: [InterpolationMethod; 2] = [
  InterpolationMethod::CubicSplineOnZeroRates,
  InterpolationMethod::MonotoneConvex,
];

/// Seeded with 7, case `i` of [`ladder`] is fixed: the counts the tests assert are of these.
pub(super) struct Lcg(pub(super) u64);

impl Lcg {
  pub(super) fn uniform(&mut self) -> f64 {
    self.0 = self
      .0
      .wrapping_mul(6_364_136_223_846_793_005)
      .wrapping_add(1_442_695_040_888_963_407);
    (self.0 >> 11) as f64 / (1_u64 << 53) as f64
  }
}

pub(super) struct Ladder {
  pub(super) quotes: Vec<BootstrapInstrument<f64>>,
  /// Swaps at `1, 1.5, 2, 29.5, 30`, where Gauss–Seidel sweeps oscillate.
  pub(super) uneven: bool,
  pub(super) noise: f64,
}

pub(super) fn ladder(rng: &mut Lcg, case: usize) -> Ladder {
  let kind = case % 6;
  let frequency = if rng.uniform() < 0.5 {
    Frequency::SemiAnnual
  } else {
    Frequency::Annual
  };
  let maturities = match kind {
    0 => vec![2.0, 5.0, 10.0, 30.0],
    1 => (1..=30).map(f64::from).collect(),
    2 => vec![1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0],
    3 => vec![
      1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0,
    ],
    4 => vec![1.0, 1.5, 2.0, 29.5, 30.0],
    _ => (1..=10).map(|i| f64::from(i) * 5.0).collect::<Vec<_>>(),
  };
  let level = 0.08 * rng.uniform();
  let noise = [0.0002, 0.001, 0.003, 0.01][(rng.uniform() * 4.0) as usize % 4];
  let deposit = level + noise * (rng.uniform() - 0.5);
  let mut quotes = vec![BootstrapInstrument::Deposit {
    maturity: 0.5,
    rate: deposit,
  }];
  let mut rate = level;
  for maturity in maturities {
    rate += noise * (rng.uniform() - 0.5) * 2.0;
    quotes.push(BootstrapInstrument::Swap {
      maturity,
      rate,
      frequency,
    });
  }
  Ladder {
    quotes,
    uneven: kind == 4,
    noise,
  }
}

/// The quote `curve` implies for `quote`, by the quote's own definition, beside the quote.
pub(super) fn implied<T: RealExt>(
  curve: &DiscountCurve<T>,
  quote: &BootstrapInstrument<T>,
) -> (T, T) {
  match *quote {
    BootstrapInstrument::Deposit { maturity, rate } => (
      (T::one() / curve.discount_factor(maturity) - T::one()) / maturity,
      rate,
    ),
    BootstrapInstrument::Swap {
      maturity,
      rate,
      frequency,
    } => (curve.par_rate(maturity, frequency), rate),
    _ => unreachable!("the fuzz ladders hold deposits and swaps"),
  }
}

/// The largest distance of `curve`'s implied quotes from `quotes`.
pub(super) fn worst_miss<T: RealExt>(
  curve: &DiscountCurve<T>,
  quotes: &[BootstrapInstrument<T>],
) -> T {
  T::max_or_nan_fold(quotes.iter().map(|quote| {
    let (implied, rate) = implied(curve, quote);
    (implied - rate).abs()
  }))
}
