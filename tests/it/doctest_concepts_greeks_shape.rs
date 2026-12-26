// docs: concepts/traits#greeksext-and-the-greeks-aggregator
//! Backs the `Greeks` field list on the traits-overview concept page; `Greeks` is a plain `f64`
//! struct (not generic over `T`), with named fields available to callers.

use stochastic_rs::traits::Greeks;

#[test]
fn greeks_has_the_nine_documented_fields() {
  let g = Greeks::new(0.5, 0.1, 0.2, -0.05, 0.3, 0.4, 0.05, 0.6, -0.02);
  let fields = [
    g.delta, g.gamma, g.vega, g.theta, g.rho, g.vanna, g.charm, g.volga, g.veta,
  ];
  assert!(g.components().map(|(_, v)| v).eq(fields));
}
