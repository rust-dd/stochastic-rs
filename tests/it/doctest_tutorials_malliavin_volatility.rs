// docs: tutorials/malliavin-greeks
//! On this uniform grid the default frequency window covers a full discrete Fourier basis.

use stochastic_rs::quant::fourier_malliavin::FmVol;

#[test]
fn integrated_variance() {
  let times: Vec<_> = (0..128).map(|i| i as f64 / 127.0).collect();
  let logs: Vec<_> = times
    .iter()
    .map(|t| 0.2 * (std::f64::consts::TAU * t).sin())
    .collect();
  let model = FmVol::new(&logs, &times, 1.0);
  let integrated = model.integrated_variance();
  let realized: f64 = logs
    .windows(2)
    .map(|pair| (pair[1] - pair[0]).powi(2))
    .sum();
  let spot = model.spot_variance(&[0.25, 0.5, 0.75], None);
  assert!((integrated - realized).abs() < 1e-12);
  println!("integrated = {integrated:.9}, spot = {spot:.6}");
}
