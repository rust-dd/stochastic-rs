use stochastic_rs_stochastic::numerics::DiffusionProcessFn;
use stochastic_rs_stochastic::numerics::Function2D;
use stochastic_rs_stochastic::numerics::ItoCalculator;
use stochastic_rs_stochastic::numerics::Mlmc;

#[test]
fn mlmc_setters_preserve_the_scalar_type_and_other_options() {
  let settings = Mlmc::<f32>::new(0.1, 1, 3, 16)
    .with_epsilon(0.25)
    .with_l_min(2)
    .with_l_max(4)
    .with_n0(8);
  assert_eq!(settings.epsilon, 0.25_f32);
  assert_eq!((settings.l_min, settings.l_max, settings.n0), (2, 4, 8));
}

#[test]
#[should_panic(expected = "l_max must satisfy `l_max >= l_min`")]
fn mlmc_setters_check_the_level_range() {
  let _ = Mlmc::new(0.1, 1, 3, 16).with_l_min(4);
}

#[test]
fn ito_transform_uses_the_replacement_process_and_function() {
  let process = |drift, diffusion| DiffusionProcessFn {
    drift: Box::new(move |_, _| drift),
    diffusion: Box::new(move |_, _| diffusion),
    jump_term: None,
  };
  let initial = Function2D {
    eval: Box::new(|_, x| x),
  };
  let calc = ItoCalculator::new(process(1.0, 1.0), initial, 0.5)
    .with_process(process(3.0, 4.0))
    .with_function(Function2D {
      eval: Box::new(|t, x| t + 2.0 * x),
    })
    .with_h(0.25);
  assert_eq!(calc.h, 0.25);
  let result = calc.ito_transform(0.0, 1.0);
  assert_eq!((result.drift_term, result.diffusion_term), (7.0, 8.0));
}
