//! Run `cargo run --example plot_sabr_smile` for one smile and a comparison across expiries.
use plotly::Layout;
use plotly::Plot;
use plotly::Scatter;
use plotly::common::Line;
use plotly::common::Marker;
use plotly::common::Mode;
use plotly::layout::Axis;
use stochastic_rs::distributions::RealExt;
use stochastic_rs::quant::calibration::Calibrated;
use stochastic_rs::quant::pricing::sabr::SabrParams;
use stochastic_rs::quant::pricing::sabr::forward_fx;
use stochastic_rs::quant::pricing::sabr::hagan_implied_vol;
use stochastic_rs::quant::vol_surface::sabr_smile::SabrSmileCalibrator;
use stochastic_rs::quant::vol_surface::sabr_smile::SabrSmileQuotes;
use stochastic_rs::quant::vol_surface::sabr_smile::SmileFit;

const SPOT: f64 = 1.1;
const DOMESTIC: f64 = 0.02;
const FOREIGN: f64 = 0.01;
const BETA: f64 = 1.0;
const CASES: [(&str, SabrSmileQuotes); 2] = [
  ("1Y", SabrSmileQuotes::new(1.0, 0.1, -0.01, 0.003)),
  ("2Y", SabrSmileQuotes::new(2.0, 0.11, -0.008, 0.004)),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let fits = SabrSmileCalibrator::calibrate_many(SPOT, DOMESTIC, FOREIGN, BETA, &CASES)?;
  std::fs::create_dir_all("target")?;
  for (path, count) in [
    ("target/sabr_smile.html", 1),
    ("target/sabr_smiles.html", CASES.len()),
  ] {
    let plot = smile_plot(&CASES[..count], &fits[..count]);
    std::fs::write(path, plot.to_html())?;
    println!("Wrote {path}");
  }
  Ok(())
}

fn smile_plot(
  cases: &[(&str, SabrSmileQuotes)],
  fits: &[Calibrated<SabrParams, SmileFit>],
) -> Plot {
  assert_eq!(cases.len(), fits.len());
  let single = cases.len() == 1;
  let colors = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
  ];
  let mut plot = Plot::new();
  for (i, ((label, quote), fit)) in cases.iter().zip(fits).enumerate() {
    let k = &fit.diagnostics.strikes;
    let lo = k.k_rr_put.min_or_nan(k.k_bf_put).min_or_nan(k.k_atm);
    let hi = k.k_rr_call.max_or_nan(k.k_bf_call).max_or_nan(k.k_atm);
    let (left, right) = if single {
      (lo * 0.95, hi * 1.05)
    } else {
      let pad = (hi - lo) * 0.25;
      ((lo - pad).max_or_nan(1e-6), hi + pad)
    };
    let forward = forward_fx(SPOT, quote.tau, DOMESTIC, FOREIGN);
    let vol = |strike| hagan_implied_vol(strike, forward, quote.tau, &fit.params);
    let xs = (0..200)
      .map(|j| left + (right - left) * f64::from(j) / 199.0)
      .collect::<Vec<_>>();
    let ys = xs
      .iter()
      .map(|&strike| {
        let v = vol(strike);
        // Hagan's expansion can diverge outside a tenor's quoted strikes.
        if single || (v > 0.0 && v < 3.0 * quote.sigma_atm) {
          v
        } else {
          f64::NAN
        }
      })
      .collect();
    let line = Scatter::new(xs, ys).mode(Mode::Lines);
    if single {
      plot.add_trace(line.name(format!("Sabr beta={BETA}")));
      continue;
    }
    let color = colors[i % colors.len()];
    plot.add_trace(line.name(*label).line(Line::new().color(color)));
    let strikes = [k.k_atm, k.k_rr_call, k.k_rr_put, k.k_bf_call, k.k_bf_put];
    plot.add_trace(
      Scatter::new(strikes.to_vec(), strikes.map(vol).to_vec())
        .mode(Mode::Markers)
        .marker(Marker::new().color(color).size(8))
        .show_legend(false),
    );
  }
  let (title, x_title, y_title) = if single {
    (
      "Sabr Smile".to_owned(),
      "Strike price",
      "Implied volatility",
    )
  } else {
    (
      format!("Sabr Smile (β={BETA}) — ATM/RR/BF calibrated strikes"),
      "Strike",
      "Implied vol",
    )
  };
  plot.set_layout(
    Layout::new()
      .title(title)
      .x_axis(Axis::new().title(x_title))
      .y_axis(Axis::new().title(y_title)),
  );
  plot
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn plots_one_curve_per_tenor_and_the_calibrated_strikes() {
    let fits = SabrSmileCalibrator::calibrate_many(SPOT, DOMESTIC, FOREIGN, BETA, &CASES).unwrap();
    let one = smile_plot(&CASES[..1], &fits[..1]).to_json();
    assert_eq!(one.matches("\"mode\":\"lines\"").count(), 1);
    let many = smile_plot(&CASES, &fits).to_json();
    for label in ["1Y", "2Y"] {
      assert!(many.contains(&format!("\"name\":\"{label}\"")));
    }
    assert_eq!(many.matches("\"mode\":\"lines\"").count(), 2);
    assert_eq!(many.matches("\"mode\":\"markers\"").count(), 2);
  }
}
