//! `compile_fail` checks: checked inputs cannot be overwritten directly.

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::barrier::McBarrierPricer;
///
/// let mut pricer = McBarrierPricer::new(0.2, 4_000, 32);
/// pricer.sigma = -1.0;
/// pricer.n_paths = 0;
/// pricer.n_steps = 0;
/// ```
pub struct McBarrierPricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::cliquet::McCliquetPricer;
///
/// let mut pricer = McCliquetPricer::new(0.2, 4_000);
/// pricer.sigma = -1.0;
/// pricer.n_paths = 0;
/// ```
pub struct McCliquetPricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::autocallable::AutocallablePricer;
///
/// let mut pricer = AutocallablePricer::new(0.2, 4_000, 4);
/// pricer.sigma = -1.0;
/// pricer.n_paths = 0;
/// pricer.steps_per_period = 0;
/// ```
pub struct AutocallablePricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use ndarray::array;
/// use stochastic_rs_quant::pricing::rainbow::McRainbowPricer;
/// use stochastic_rs_quant::pricing::rainbow::RainbowPayoff;
///
/// let rho = array![[1.0, 0.5], [0.5, 1.0]];
/// let mut pricer = McRainbowPricer::new(RainbowPayoff::CallOnMax, array![0.2, 0.3], rho, 4_000);
/// pricer.sigma = array![-1.0, 0.3];
/// pricer.n_paths = 0;
/// ```
pub struct McRainbowPricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::spread::McSpreadPricer;
///
/// let mut pricer = McSpreadPricer::new(0.3, 0.2, 0.5, 4_000);
/// pricer.sigma1 = -1.0;
/// pricer.sigma2 = -1.0;
/// pricer.rho = f64::NAN;
/// pricer.n_paths = 0;
/// ```
pub struct McSpreadPricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use ndarray::array;
/// use stochastic_rs_quant::pricing::basket::BasketAverageType;
/// use stochastic_rs_quant::pricing::basket::McBasketPricer;
///
/// let rho = array![[1.0, 0.5], [0.5, 1.0]];
/// let weights = array![0.5, 0.5];
/// let average = BasketAverageType::Arithmetic;
/// let mut pricer = McBasketPricer::new(weights, average, array![0.2, 0.3], rho, 4_000);
/// pricer.sigma = array![-1.0, 0.3];
/// pricer.n_paths = 0;
/// ```
pub struct McBasketPricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::malliavin_gbm::GbmMalliavinPricer;
///
/// let mut pricer = GbmMalliavinPricer::new(0.2, 2_000, 64, 0.5);
/// pricer.sigma = -1.0;
/// pricer.n_paths = 0;
/// pricer.n_steps = 1;
/// pricer.t_eval = 0.0;
/// ```
pub struct GbmMalliavinPricerIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::heston::HestonParams;
/// use stochastic_rs_quant::pricing::malliavin_greeks::HestonMalliavinGreeks;
///
/// let params = HestonParams::new(0.04, 2.0, 0.04, 0.3, -0.7);
/// let mut greeks = HestonMalliavinGreeks::new(params, 100.0, 100.0, 0.05, 1.0, 2_000, 32);
/// greeks.params.sigma = 0.0;
/// greeks.n_paths = 0;
/// greeks.n_steps = 1;
/// ```
pub struct HestonMalliavinGreeksIsSetThroughNew;

/// ```compile_fail,E0616
/// use ndarray::Array2;
/// use stochastic_rs_quant::pricing::malliavin_thalmaier::AssetParams;
/// use stochastic_rs_quant::pricing::malliavin_thalmaier::MtGreeks;
/// use stochastic_rs_quant::pricing::malliavin_thalmaier::MultiHestonParams;
///
/// let asset = AssetParams::new(100.0, 0.04, 1.0, 0.04, 0.0, 0.0);
/// let cross_corr = Array2::<f64>::eye(1);
/// let assets = vec![asset];
/// let params = MultiHestonParams::new(assets, cross_corr, 0.0, 1.0, 9);
/// let mut engine = MtGreeks::new(params, 0.01, 16);
/// engine.params.tau = -1.0;
/// engine.h = 0.0;
/// engine.n_paths = 0;
/// ```
pub struct MtGreeksIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::calibration::rbergomi::RBergomiCalibrationConfig;
/// use stochastic_rs_quant::calibration::rbergomi::RBergomiCalibrator;
/// use stochastic_rs_quant::calibration::rbergomi::RBergomiParams;
/// use stochastic_rs_quant::calibration::rbergomi::RBergomiXi0;
///
/// let xi0 = RBergomiXi0::Constant(0.04);
/// let start = RBergomiParams::new(0.1, -0.7, 2.0, xi0);
/// let config = RBergomiCalibrationConfig::default();
/// let mut calibrator = RBergomiCalibrator::new(100.0, 0.01, 0.0, start, Vec::new(), config);
/// calibrator.config.n_paths = 0;
/// ```
pub struct RBergomiCalibratorIsSetThroughNew;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::pricing::BsmCoc;
/// use stochastic_rs_quant::pricing::BsmPricer;
///
/// let mut pricer = BsmPricer::new(0.2, BsmCoc::Merton1973);
/// pricer.sigma = -0.1;
/// ```
pub struct BsmVolatilityIsChecked;

/// ```compile_fail,E0616
/// use stochastic_rs_quant::curves::NelsonSiegel;
///
/// let mut curve = NelsonSiegel::new(0.03_f64, -0.02, 0.01, 1.0);
/// curve.lambda = 0.0;
/// ```
pub struct CurveDecayIsChecked;

/// ```compile_fail,E0594
/// use stochastic_rs_quant::instruments::option::TreeCouponSchedule;
///
/// let schedule = TreeCouponSchedule::new(vec![2], vec![0.5_f64]);
/// schedule.accrual_factors()[0] = 0.0;
/// ```
pub struct ScheduleInputsAreBorrowedReadOnly;
