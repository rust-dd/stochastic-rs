// docs: concepts/prelude
use stochastic_rs::prelude::*;

#[test]
fn use_the_prelude_to_name_a_backend() {
  fn check<B: Backend>() {}
  check::<Cpu>();
}
