//! Run `cargo run --example plot_surface_fit` to compare observed and predicted volatility smiles.
use plotly::Layout;
use plotly::Plot;
use plotly::Scatter;
use plotly::common::DashType;
use plotly::common::Line;
use plotly::common::Mode;
use plotly::layout::GridPattern;
use plotly::layout::LayoutGrid;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let strikes = [0.9, 1.0, 1.1];
  let maturities = [0.5, 1.0, 2.0];
  // Each maturity occupies one row of strikes, as in StochVolNn::predict_surface.
  let actual = [0.24, 0.20, 0.19, 0.23, 0.205, 0.20, 0.22, 0.21, 0.205];
  let predicted = [
    0.238, 0.201, 0.192, 0.231, 0.205, 0.199, 0.219, 0.211, 0.206,
  ];
  let plot = surface_fit(&strikes, &maturities, &actual, &predicted)?;
  let path = "target/surface_fit.html";
  std::fs::create_dir_all("target")?;
  std::fs::write(path, plot.to_html())?;
  println!("Wrote {path}");
  Ok(())
}

fn surface_fit(
  strikes: &[f64],
  maturities: &[f64],
  actual: &[f32],
  predicted: &[f32],
) -> Result<Plot, &'static str> {
  if strikes.is_empty() || maturities.is_empty() {
    return Err("strikes and maturities must be non-empty");
  }
  let expected = strikes.len() * maturities.len();
  if actual.len() != expected || predicted.len() != expected {
    return Err("expected one observed and one predicted volatility per strike and maturity");
  }

  let mut plot = Plot::new();
  for (i, maturity) in maturities.iter().enumerate() {
    let axis = i + 1;
    let start = i * strikes.len();
    let row = start..start + strikes.len();
    for (name, values, line) in [
      ("Actual", actual, Line::new().color("#1f77b4")),
      (
        "Pred",
        predicted,
        Line::new().color("#d62728").dash(DashType::Dash),
      ),
    ] {
      let vols = values[row.clone()].iter().copied().map(f64::from).collect();
      plot.add_trace(
        Scatter::new(strikes.to_vec(), vols)
          .name(format!("{name} T={maturity:.2}"))
          .mode(Mode::Lines)
          .line(line)
          .x_axis(format!("x{axis}"))
          .y_axis(format!("y{axis}"))
          .show_legend(i == 0),
      );
    }
  }

  let rows = maturities.len().div_ceil(2);
  plot.set_layout(
    Layout::new()
      .height(rows * 360)
      .width(1040)
      .title("Implied volatility fit")
      .grid(
        LayoutGrid::new()
          .rows(rows)
          .columns(2)
          .pattern(GridPattern::Independent),
      ),
  );
  Ok(plot)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn writes_one_panel_per_maturity() {
    let iv = [0.2_f32; 9];
    let html = surface_fit(&[0.9, 1.0, 1.1], &[0.5, 1.0, 2.0], &iv, &iv)
      .unwrap()
      .to_html();
    for t in ["0.50", "1.00", "2.00"] {
      assert_eq!(html.matches(&format!("Actual T={t}")).count(), 1);
      assert_eq!(html.matches(&format!("Pred T={t}")).count(), 1);
    }
    assert_eq!(html.matches("Actual T=").count(), 3);
    assert_eq!(html.matches("Pred T=").count(), 3);
  }

  #[test]
  fn rejects_empty_or_mismatched_surfaces() {
    assert!(surface_fit(&[], &[1.0], &[], &[]).is_err());
    assert!(surface_fit(&[1.0], &[], &[], &[]).is_err());
    assert!(surface_fit(&[0.9, 1.0], &[1.0], &[0.2], &[0.2, 0.2]).is_err());
    assert!(surface_fit(&[0.9, 1.0], &[1.0], &[0.2, 0.2], &[0.2]).is_err());
  }
}
