//! PyO3 cdylib registering the `PyXxx` wrappers that `py_distribution!` / `py_process_*!` generate
//! in the distributions and stochastic crates; build with maturin for the module `stochastic_rs`.

use pyo3::prelude::*;

#[pymodule]
#[pyo3(name = "stochastic_rs")]
fn stochastic_rs_python(m: &Bound<'_, PyModule>) -> PyResult<()> {
  // Distributions
  use stochastic_rs_distributions::alpha_stable::PyAlphaStable;
  use stochastic_rs_distributions::beta::PyBeta;
  use stochastic_rs_distributions::binomial::PyBinomial;
  use stochastic_rs_distributions::cauchy::PyCauchy;
  use stochastic_rs_distributions::chi_square::PyChiSquared;
  use stochastic_rs_distributions::exp::PyExp;
  use stochastic_rs_distributions::gamma::PyGamma;
  use stochastic_rs_distributions::generalized_hyperbolic::PyGeneralizedHyperbolic;
  use stochastic_rs_distributions::generalized_inverse_gauss::PyGig;
  use stochastic_rs_distributions::geometric::PyGeometric;
  use stochastic_rs_distributions::gev::PyGev;
  use stochastic_rs_distributions::gpd::PyGpd;
  use stochastic_rs_distributions::hypergeometric::PyHypergeometric;
  use stochastic_rs_distributions::inverse_gauss::PyInverseGauss;
  use stochastic_rs_distributions::johnson_su::PyJohnsonSu;
  use stochastic_rs_distributions::lognormal::PyLogNormal;
  use stochastic_rs_distributions::normal::PyNormal;
  use stochastic_rs_distributions::normal_inverse_gauss::PyNormalInverseGauss;
  use stochastic_rs_distributions::pareto::PyPareto;
  use stochastic_rs_distributions::poisson::PyPoissonD;
  use stochastic_rs_distributions::qmc::sobol::PySobolSeq;
  use stochastic_rs_distributions::skew_t::PySkewT;
  use stochastic_rs_distributions::studentt::PyStudentT;
  use stochastic_rs_distributions::tempered_stable::PyTemperedStable;
  use stochastic_rs_distributions::uniform::PyUniform;
  use stochastic_rs_distributions::variance_gamma::PyVarianceGamma;
  use stochastic_rs_distributions::weibull::PyWeibull;
  // Stochastic — autoregressive
  use stochastic_rs_stochastic::autoregressive::agarch::PyAgarch;
  use stochastic_rs_stochastic::autoregressive::ar::PyARp;
  use stochastic_rs_stochastic::autoregressive::arch::PyArch;
  use stochastic_rs_stochastic::autoregressive::arima::PyArima;
  use stochastic_rs_stochastic::autoregressive::egarch::PyEgarch;
  use stochastic_rs_stochastic::autoregressive::garch::PyGarch;
  use stochastic_rs_stochastic::autoregressive::gjr_garch::PyGjrGarch;
  use stochastic_rs_stochastic::autoregressive::ma::PyMAq;
  use stochastic_rs_stochastic::autoregressive::sarima::PySarima;
  use stochastic_rs_stochastic::correlation::teng::PyTengSCP;
  use stochastic_rs_stochastic::diffusion::ait_sahalia::PyAitSahalia;
  use stochastic_rs_stochastic::diffusion::bessel::PyBessel;
  use stochastic_rs_stochastic::diffusion::bessel::PySquaredBessel;
  // Stochastic — diffusion
  use stochastic_rs_stochastic::diffusion::cev::PyCev;
  use stochastic_rs_stochastic::diffusion::cfou::PyCfou;
  use stochastic_rs_stochastic::diffusion::cir::PyCir;
  use stochastic_rs_stochastic::diffusion::ckls::PyCkls;
  use stochastic_rs_stochastic::diffusion::displaced_diffusion::PyDisplacedDiffusion;
  use stochastic_rs_stochastic::diffusion::fcir::PyFcir;
  use stochastic_rs_stochastic::diffusion::feller_logistic::PyFellerLogistic;
  use stochastic_rs_stochastic::diffusion::feller_root::PyFellerRoot;
  use stochastic_rs_stochastic::diffusion::fgbm::PyFgbm;
  use stochastic_rs_stochastic::diffusion::fjacobi::PyFJacobi;
  use stochastic_rs_stochastic::diffusion::fou::PyFou;
  use stochastic_rs_stochastic::diffusion::fouque::PyFouqueOU2D;
  use stochastic_rs_stochastic::diffusion::gbm::PyGbm;
  use stochastic_rs_stochastic::diffusion::gbm_ih::PyGbmIh;
  use stochastic_rs_stochastic::diffusion::gbm_log::PyGbmLog;
  use stochastic_rs_stochastic::diffusion::gompertz::PyGompertz;
  use stochastic_rs_stochastic::diffusion::hyperbolic::PyHyperbolic;
  use stochastic_rs_stochastic::diffusion::hyperbolic2::PyHyperbolic2;
  use stochastic_rs_stochastic::diffusion::jacobi::PyJacobi;
  use stochastic_rs_stochastic::diffusion::kimura::PyKimura;
  use stochastic_rs_stochastic::diffusion::linear_sde::PyLinearSDE;
  use stochastic_rs_stochastic::diffusion::logistic::PyLogistic;
  use stochastic_rs_stochastic::diffusion::modified_cir::PyModifiedCIR;
  use stochastic_rs_stochastic::diffusion::multi_gbm::PyMultiGbm;
  use stochastic_rs_stochastic::diffusion::nonlinear_sde::PyNonLinearSDE;
  use stochastic_rs_stochastic::diffusion::ou::PyOu;
  use stochastic_rs_stochastic::diffusion::pearson::PyPearson;
  use stochastic_rs_stochastic::diffusion::quadratic::PyQuadratic;
  use stochastic_rs_stochastic::diffusion::radial_ou::PyRadialOU;
  use stochastic_rs_stochastic::diffusion::three_half::PyThreeHalf;
  use stochastic_rs_stochastic::diffusion::verhulst::PyVerhulst;
  use stochastic_rs_stochastic::diffusion::wishart::PyWishart;
  // Stochastic — interest rates
  use stochastic_rs_stochastic::interest::adg::PyAdg;
  use stochastic_rs_stochastic::interest::black_karasinski::PyBlackKarasinski;
  use stochastic_rs_stochastic::interest::cheyette::PyCheyette;
  use stochastic_rs_stochastic::interest::cir_pp::PyCirPlusPlus;
  use stochastic_rs_stochastic::interest::duffie_kan::PyDuffieKan;
  use stochastic_rs_stochastic::interest::duffie_kan_jump_exp::PyDuffieKanJumpExp;
  use stochastic_rs_stochastic::interest::fvasicek::PyFVasicek;
  use stochastic_rs_stochastic::interest::hjm::PyHjm;
  use stochastic_rs_stochastic::interest::ho_lee::PyHoLee;
  use stochastic_rs_stochastic::interest::hull_white::PyHullWhite;
  use stochastic_rs_stochastic::interest::hull_white_2f::PyHullWhite2F;
  use stochastic_rs_stochastic::interest::vasicek::PyVasicek;
  use stochastic_rs_stochastic::interest::wu_zhang::PyWuZhangD;
  // Stochastic — jump
  use stochastic_rs_stochastic::jump::bates::PyBates;
  use stochastic_rs_stochastic::jump::bates::PyBatesSvj;
  use stochastic_rs_stochastic::jump::bilateral_gamma::PyBilateralGamma;
  use stochastic_rs_stochastic::jump::bilateral_gamma::PyBilateralGammaMotion;
  use stochastic_rs_stochastic::jump::cgmy::PyCgmy;
  use stochastic_rs_stochastic::jump::cts::PyCts;
  use stochastic_rs_stochastic::jump::hawkes_jd::PyHawkesJD;
  use stochastic_rs_stochastic::jump::jump_fou::PyJumpFou;
  use stochastic_rs_stochastic::jump::jump_fou_custom::PyJumpFOUCustom;
  use stochastic_rs_stochastic::jump::kobol::PyKoBoL;
  use stochastic_rs_stochastic::jump::kou::PyKou;
  use stochastic_rs_stochastic::jump::levy_diffusion::PyLevyDiffusion;
  use stochastic_rs_stochastic::jump::merton::PyMerton;
  use stochastic_rs_stochastic::jump::mjd_log::PyMjdLog;
  use stochastic_rs_stochastic::jump::nig::PyNig;
  use stochastic_rs_stochastic::jump::rdts::PyRdts;
  use stochastic_rs_stochastic::jump::vg::PyVg;
  use stochastic_rs_stochastic::mc::brownian_bridge_qmc::PyBrownianBridgeQmc;
  // Stochastic — noise
  use stochastic_rs_stochastic::noise::cfgns::PyCfgns;
  use stochastic_rs_stochastic::noise::cgns::PyCgns;
  use stochastic_rs_stochastic::noise::fgn::PyFgn;
  use stochastic_rs_stochastic::noise::gn::PyGn;
  use stochastic_rs_stochastic::noise::mcgns::PyMcgns;
  use stochastic_rs_stochastic::noise::wn::PyWn;
  // Stochastic — process
  use stochastic_rs_stochastic::process::bm::PyBm;
  use stochastic_rs_stochastic::process::brownian_bridge::PyBrownianBridge;
  use stochastic_rs_stochastic::process::cbms::PyCbms;
  use stochastic_rs_stochastic::process::ccustom::PyCompoundCustom;
  use stochastic_rs_stochastic::process::cfbms::PyCfbms;
  use stochastic_rs_stochastic::process::cpoisson::PyCompoundPoisson;
  use stochastic_rs_stochastic::process::customjt::PyCustomJt;
  use stochastic_rs_stochastic::process::fbm::PyFbm;
  use stochastic_rs_stochastic::process::hawkes::PyHawkes;
  use stochastic_rs_stochastic::process::lfsm::PyLfsm;
  use stochastic_rs_stochastic::process::poisson::PyPoisson;
  use stochastic_rs_stochastic::process::subordinator::alpha_stable::PyAlphaStableSubordinator;
  use stochastic_rs_stochastic::process::subordinator::ctrw::PyCtrw;
  use stochastic_rs_stochastic::process::subordinator::gamma_subordinator::PyGammaSubordinator;
  use stochastic_rs_stochastic::process::subordinator::ig_subordinator::PyIGSubordinator;
  use stochastic_rs_stochastic::process::subordinator::inverse_alpha_stable::PyInverseAlphaStableSubordinator;
  use stochastic_rs_stochastic::process::subordinator::poisson_subordinator::PyPoissonSubordinator;
  use stochastic_rs_stochastic::process::subordinator::tempered_stable::PyTemperedStableSubordinator;
  use stochastic_rs_stochastic::rough::lifted_heston::PyLiftedHeston;
  use stochastic_rs_stochastic::volterra::PyVolterra;
  // Stochastic — sheet
  use stochastic_rs_stochastic::sheet::fbs::PyFbs;
  // Stochastic — volatility
  use stochastic_rs_stochastic::volatility::bergomi::PyBergomi;
  use stochastic_rs_stochastic::volatility::fheston::PyRoughHeston;
  use stochastic_rs_stochastic::volatility::heston::PyHeston;
  use stochastic_rs_stochastic::volatility::heston_hull_white_2f::PyHestonHullWhite2F;
  use stochastic_rs_stochastic::volatility::heston_log::PyHestonLog;
  use stochastic_rs_stochastic::volatility::heston_slv::PyHestonSlv;
  use stochastic_rs_stochastic::volatility::rough_bergomi::PyRoughBergomi;
  use stochastic_rs_stochastic::volatility::sabr::PySabr;
  use stochastic_rs_stochastic::volatility::svcgmy::PySvcgmy;

  m.add_class::<PyFbm>()?;
  m.add_class::<PyLfsm>()?;
  m.add_class::<PyBm>()?;
  m.add_class::<PyCbms>()?;
  m.add_class::<PyCfbms>()?;
  m.add_class::<PyPoisson>()?;
  m.add_class::<PyHawkes>()?;
  m.add_class::<PyCustomJt>()?;
  m.add_class::<PyCompoundPoisson>()?;
  m.add_class::<PyCompoundCustom>()?;
  m.add_class::<PyLiftedHeston>()?;
  m.add_class::<PyVolterra>()?;
  m.add_class::<PyAlphaStableSubordinator>()?;
  m.add_class::<PyInverseAlphaStableSubordinator>()?;
  m.add_class::<PyPoissonSubordinator>()?;
  m.add_class::<PyGammaSubordinator>()?;
  m.add_class::<PyIGSubordinator>()?;
  m.add_class::<PyTemperedStableSubordinator>()?;
  m.add_class::<PyCtrw>()?;
  m.add_class::<PyFgn>()?;
  m.add_class::<PyGn>()?;
  m.add_class::<PyWn>()?;
  m.add_class::<PyCgns>()?;
  m.add_class::<PyMcgns>()?;
  m.add_class::<PyCfgns>()?;
  m.add_class::<PyCev>()?;
  m.add_class::<PyCfou>()?;
  m.add_class::<PyCir>()?;
  m.add_class::<PyFcir>()?;
  m.add_class::<PyFellerLogistic>()?;
  m.add_class::<PyFgbm>()?;
  m.add_class::<PyFJacobi>()?;
  m.add_class::<PyFou>()?;
  m.add_class::<PyFouqueOU2D>()?;
  m.add_class::<PyGbm>()?;
  m.add_class::<PyMultiGbm>()?;
  m.add_class::<PyWishart>()?;
  m.add_class::<PyGbmIh>()?;
  m.add_class::<PyGbmLog>()?;
  m.add_class::<PyGompertz>()?;
  m.add_class::<PyJacobi>()?;
  m.add_class::<PyKimura>()?;
  m.add_class::<PyOu>()?;
  m.add_class::<PyQuadratic>()?;
  m.add_class::<PyVerhulst>()?;
  m.add_class::<PyCgmy>()?;
  m.add_class::<PyCts>()?;
  m.add_class::<PyNig>()?;
  m.add_class::<PyRdts>()?;
  m.add_class::<PyVg>()?;
  m.add_class::<PyMerton>()?;
  m.add_class::<PyMjdLog>()?;
  m.add_class::<PyKoBoL>()?;
  m.add_class::<PyKou>()?;
  m.add_class::<PyLevyDiffusion>()?;
  m.add_class::<PyBates>()?;
  m.add_class::<PyBilateralGamma>()?;
  m.add_class::<PyBilateralGammaMotion>()?;
  m.add_class::<PyJumpFou>()?;
  m.add_class::<PyJumpFOUCustom>()?;
  m.add_class::<PyBatesSvj>()?;
  m.add_class::<PyBergomi>()?;
  m.add_class::<PyHeston>()?;
  m.add_class::<PyHestonHullWhite2F>()?;
  m.add_class::<PyHestonLog>()?;
  m.add_class::<PyHestonSlv>()?;
  m.add_class::<PyRoughBergomi>()?;
  m.add_class::<PySabr>()?;
  m.add_class::<PyRoughHeston>()?;
  m.add_class::<PySvcgmy>()?;
  m.add_class::<PyAitSahalia>()?;
  m.add_class::<PyBessel>()?;
  m.add_class::<PyBrownianBridge>()?;
  m.add_class::<PyCkls>()?;
  m.add_class::<PyDisplacedDiffusion>()?;
  m.add_class::<PyFellerRoot>()?;
  m.add_class::<PyHawkesJD>()?;
  m.add_class::<PyHyperbolic>()?;
  m.add_class::<PyHyperbolic2>()?;
  m.add_class::<PyLinearSDE>()?;
  m.add_class::<PyLogistic>()?;
  m.add_class::<PyModifiedCIR>()?;
  m.add_class::<PyNonLinearSDE>()?;
  m.add_class::<PyPearson>()?;
  m.add_class::<PyRadialOU>()?;
  m.add_class::<PySquaredBessel>()?;
  m.add_class::<PyTengSCP>()?;
  m.add_class::<PyThreeHalf>()?;
  m.add_class::<PyDuffieKan>()?;
  m.add_class::<PyDuffieKanJumpExp>()?;
  m.add_class::<PyFVasicek>()?;
  m.add_class::<PyVasicek>()?;
  m.add_class::<PyWuZhangD>()?;
  m.add_class::<PyAdg>()?;
  m.add_class::<PyHjm>()?;
  m.add_class::<PyHoLee>()?;
  m.add_class::<PyHullWhite>()?;
  m.add_class::<PyHullWhite2F>()?;
  m.add_class::<PyBlackKarasinski>()?;
  m.add_class::<PyCirPlusPlus>()?;
  m.add_class::<PyCheyette>()?;
  m.add_class::<PyAgarch>()?;
  m.add_class::<PySobolSeq>()?;
  m.add_class::<PyBrownianBridgeQmc>()?;
  m.add_class::<PyARp>()?;
  m.add_class::<PyArch>()?;
  m.add_class::<PyArima>()?;
  m.add_class::<PyEgarch>()?;
  m.add_class::<PyGarch>()?;
  m.add_class::<PyMAq>()?;
  m.add_class::<PySarima>()?;
  m.add_class::<PyGjrGarch>()?;
  m.add_class::<PyFbs>()?;
  m.add_class::<PyBeta>()?;
  m.add_class::<PyAlphaStable>()?;
  m.add_class::<PyCauchy>()?;
  m.add_class::<PyChiSquared>()?;
  m.add_class::<PyExp>()?;
  m.add_class::<PyGamma>()?;
  m.add_class::<PyGeneralizedHyperbolic>()?;
  m.add_class::<PyGig>()?;
  m.add_class::<PyGev>()?;
  m.add_class::<PyGpd>()?;
  m.add_class::<PyInverseGauss>()?;
  m.add_class::<PyJohnsonSu>()?;
  m.add_class::<PyLogNormal>()?;
  m.add_class::<PyNormal>()?;
  m.add_class::<PyNormalInverseGauss>()?;
  m.add_class::<PyPareto>()?;
  m.add_class::<PySkewT>()?;
  m.add_class::<PyStudentT>()?;
  m.add_class::<PyTemperedStable>()?;
  m.add_class::<PyUniform>()?;
  m.add_class::<PyVarianceGamma>()?;
  m.add_class::<PyWeibull>()?;
  m.add_class::<PyBinomial>()?;
  m.add_class::<PyGeometric>()?;
  m.add_class::<PyHypergeometric>()?;
  m.add_class::<PyPoissonD>()?;

  use stochastic_rs_quant::python::PyAsianPricer;
  use stochastic_rs_quant::python::PyAssetOrNothingPricer;
  use stochastic_rs_quant::python::PyBachelierPricer;
  use stochastic_rs_quant::python::PyBarrierPricer;
  use stochastic_rs_quant::python::PyBatesFourier;
  use stochastic_rs_quant::python::PyBjerksundStensland2002Pricer;
  use stochastic_rs_quant::python::PyBsmCalibrator;
  use stochastic_rs_quant::python::PyBsmFourier;
  use stochastic_rs_quant::python::PyBsmPricer;
  use stochastic_rs_quant::python::PyCarrMadanPricer;
  use stochastic_rs_quant::python::PyCashOrNothingPricer;
  use stochastic_rs_quant::python::PyCgmyFourier;
  use stochastic_rs_quant::python::PyCirBond;
  use stochastic_rs_quant::python::PyCliquetPricer;
  use stochastic_rs_quant::python::PyCompoundPricer;
  use stochastic_rs_quant::python::PyCosEngine;
  use stochastic_rs_quant::python::PyDoubleBarrierPricer;
  use stochastic_rs_quant::python::PyDoubleHestonCalibrator;
  use stochastic_rs_quant::python::PyDoubleHestonFourier;
  use stochastic_rs_quant::python::PyDrawdownStats;
  use stochastic_rs_quant::python::PyEssviSurface;
  use stochastic_rs_quant::python::PyExpectedShortfall;
  use stochastic_rs_quant::python::PyFixedLookbackPricer;
  use stochastic_rs_quant::python::PyFloatingLookbackPricer;
  use stochastic_rs_quant::python::PyGapPricer;
  use stochastic_rs_quant::python::PyHestonAdiPricer;
  use stochastic_rs_quant::python::PyHestonCalibrator;
  use stochastic_rs_quant::python::PyHestonFourier;
  use stochastic_rs_quant::python::PyHestonPricer;
  use stochastic_rs_quant::python::PyHestonSlvCalibrationResult;
  use stochastic_rs_quant::python::PyHestonSlvCalibrator;
  use stochastic_rs_quant::python::PyHestonSlvPricer;
  use stochastic_rs_quant::python::PyHkdeCalibrator;
  use stochastic_rs_quant::python::PyHkdeFourier;
  use stochastic_rs_quant::python::PyHscmCalibrator;
  use stochastic_rs_quant::python::PyHscmMarketOption;
  use stochastic_rs_quant::python::PyHscmModel;
  use stochastic_rs_quant::python::PyHullWhiteBond;
  use stochastic_rs_quant::python::PyHullWhiteCallableBond;
  use stochastic_rs_quant::python::PyImpliedVolSurface;
  use stochastic_rs_quant::python::PyKirkSpreadPricer;
  use stochastic_rs_quant::python::PyKouFourier;
  use stochastic_rs_quant::python::PyLeverageSurface;
  use stochastic_rs_quant::python::PyLevyCalibrator;
  use stochastic_rs_quant::python::PyMarketSlice;
  use stochastic_rs_quant::python::PyMcBarrierPricer;
  use stochastic_rs_quant::python::PyMcEstimate;
  use stochastic_rs_quant::python::PyMerton1976Pricer;
  use stochastic_rs_quant::python::PyMertonJdFourier;
  use stochastic_rs_quant::python::PyNigFourier;
  use stochastic_rs_quant::python::PyQuantoPricer;
  use stochastic_rs_quant::python::PyRBergomiCalibrator;
  use stochastic_rs_quant::python::PySabrCalibrator;
  use stochastic_rs_quant::python::PySabrPricer;
  use stochastic_rs_quant::python::PySimpleChooserPricer;
  use stochastic_rs_quant::python::PySsviCalibrator;
  use stochastic_rs_quant::python::PySsviParams;
  use stochastic_rs_quant::python::PySuperSharePricer;
  use stochastic_rs_quant::python::PySviCalibrator;
  use stochastic_rs_quant::python::PySviRawParams;
  use stochastic_rs_quant::python::PySvjCalibrator;
  use stochastic_rs_quant::python::PyVaR;
  use stochastic_rs_quant::python::PyVarianceGammaFourier;
  use stochastic_rs_quant::python::PyVarianceSwapPricer;
  use stochastic_rs_quant::python::PyVasicekBond;

  m.add_class::<PyBsmPricer>()?;
  m.add_class::<PyBachelierPricer>()?;
  m.add_class::<PyHestonPricer>()?;
  m.add_class::<PyHestonAdiPricer>()?;
  m.add_class::<PyLeverageSurface>()?;
  m.add_class::<PyHestonSlvPricer>()?;
  m.add_class::<PySabrPricer>()?;
  m.add_class::<PyMerton1976Pricer>()?;
  m.add_class::<PyQuantoPricer>()?;
  m.add_class::<PyAsianPricer>()?;
  m.add_class::<PyBarrierPricer>()?;
  m.add_class::<PyCashOrNothingPricer>()?;
  m.add_class::<PyAssetOrNothingPricer>()?;
  m.add_class::<PyFloatingLookbackPricer>()?;
  m.add_class::<PyBjerksundStensland2002Pricer>()?;
  m.add_class::<PyVarianceSwapPricer>()?;
  m.add_class::<PyBsmFourier>()?;
  m.add_class::<PyHestonFourier>()?;
  m.add_class::<PyDoubleHestonFourier>()?;
  m.add_class::<PyHkdeFourier>()?;
  m.add_class::<PyVarianceGammaFourier>()?;
  m.add_class::<PyCgmyFourier>()?;
  m.add_class::<PyMertonJdFourier>()?;
  m.add_class::<PyKouFourier>()?;
  m.add_class::<PyNigFourier>()?;
  m.add_class::<PyBatesFourier>()?;
  m.add_class::<PyCarrMadanPricer>()?;
  m.add_class::<PyCosEngine>()?;
  m.add_class::<PyVasicekBond>()?;
  m.add_class::<PyCirBond>()?;
  m.add_class::<PyHullWhiteBond>()?;
  m.add_class::<PyHullWhiteCallableBond>()?;
  m.add_class::<PyMarketSlice>()?;
  m.add_class::<PyBsmCalibrator>()?;
  m.add_class::<PyHestonCalibrator>()?;
  m.add_class::<PyHestonSlvCalibrator>()?;
  m.add_class::<PyHestonSlvCalibrationResult>()?;
  m.add_class::<PySabrCalibrator>()?;
  m.add_class::<PySvjCalibrator>()?;
  m.add_class::<PyDoubleHestonCalibrator>()?;
  m.add_class::<PyLevyCalibrator>()?;
  m.add_class::<PySviRawParams>()?;
  m.add_class::<PySsviParams>()?;
  m.add_class::<PyCompoundPricer>()?;
  m.add_class::<PySimpleChooserPricer>()?;
  m.add_class::<PyCliquetPricer>()?;
  m.add_class::<PyGapPricer>()?;
  m.add_class::<PySuperSharePricer>()?;
  m.add_class::<PyFixedLookbackPricer>()?;
  m.add_class::<PyDoubleBarrierPricer>()?;
  m.add_class::<PyMcBarrierPricer>()?;
  m.add_class::<PyMcEstimate>()?;
  m.add_class::<PyKirkSpreadPricer>()?;
  m.add_class::<PyImpliedVolSurface>()?;
  m.add_class::<PySviCalibrator>()?;
  m.add_class::<PySsviCalibrator>()?;
  m.add_class::<PyEssviSurface>()?;
  m.add_class::<PyHkdeCalibrator>()?;
  m.add_class::<PyHscmModel>()?;
  m.add_class::<PyHscmMarketOption>()?;
  m.add_class::<PyHscmCalibrator>()?;
  m.add_class::<PyRBergomiCalibrator>()?;
  m.add_class::<PyVaR>()?;
  m.add_class::<PyExpectedShortfall>()?;
  m.add_class::<PyDrawdownStats>()?;

  use stochastic_rs_quant::python::PyAlmgrenChrissPlan;
  use stochastic_rs_quant::python::PyBlackKarasinskiSwaptionCalibrator;
  use stochastic_rs_quant::python::PyBusinessDayConvention;
  use stochastic_rs_quant::python::PyCalendar;
  use stochastic_rs_quant::python::PyCdoTranche;
  use stochastic_rs_quant::python::PyCdsIndex;
  use stochastic_rs_quant::python::PyCgmysvCalibrator;
  use stochastic_rs_quant::python::PyDayCount;
  use stochastic_rs_quant::python::PyDiscountCurve;
  use stochastic_rs_quant::python::PyExposureProfile;
  use stochastic_rs_quant::python::PyG2ppSwaptionCalibrator;
  use stochastic_rs_quant::python::PyHullWhiteSwapExposure;
  use stochastic_rs_quant::python::PyHullWhiteSwaptionCalibrator;
  use stochastic_rs_quant::python::PyKyleEquilibrium;
  use stochastic_rs_quant::python::PyMultiCurve;
  use stochastic_rs_quant::python::PyNelsonSiegel;
  use stochastic_rs_quant::python::PyOrderBook;
  use stochastic_rs_quant::python::PySabrCapletCalibrator;
  use stochastic_rs_quant::python::PySchedule;
  use stochastic_rs_quant::python::PyScheduleBuilder;
  use stochastic_rs_quant::python::PySurvivalCurve;
  use stochastic_rs_quant::python::PySvensson;
  use stochastic_rs_quant::python::PyZeroCouponInflationCurve;
  m.add_class::<PyAlmgrenChrissPlan>()?;
  m.add_class::<PyKyleEquilibrium>()?;
  m.add_class::<PyOrderBook>()?;
  m.add_class::<PyDiscountCurve>()?;
  m.add_class::<PySurvivalCurve>()?;
  m.add_class::<PyMultiCurve>()?;
  m.add_class::<PyCdsIndex>()?;
  m.add_class::<PyCdoTranche>()?;
  m.add_class::<PyExposureProfile>()?;
  m.add_class::<PyHullWhiteSwapExposure>()?;
  m.add_class::<PyHullWhiteSwaptionCalibrator>()?;
  m.add_class::<PyBlackKarasinskiSwaptionCalibrator>()?;
  m.add_class::<PyG2ppSwaptionCalibrator>()?;
  m.add_class::<PyNelsonSiegel>()?;
  m.add_class::<PySvensson>()?;
  m.add_class::<PyZeroCouponInflationCurve>()?;
  m.add_class::<PySabrCapletCalibrator>()?;
  m.add_class::<PyCgmysvCalibrator>()?;
  m.add_class::<PyDayCount>()?;
  m.add_class::<PyBusinessDayConvention>()?;
  m.add_class::<PyCalendar>()?;
  m.add_class::<PyScheduleBuilder>()?;
  m.add_class::<PySchedule>()?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::py_days_between,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::py_easter_sunday,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::py_imm_date,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::multi_period_kyle,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::roll_spread,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::effective_spread,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::corwin_schultz_spread,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::propagator_price_impact,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::ledoit_wolf_shrinkage,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::sample_covariance,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::empirical_cvar,
    m
  )?)?;
  {
    use stochastic_rs_quant::python::PyFamaMacBeth;
    use stochastic_rs_quant::python::PyPairsStrategy;
    use stochastic_rs_quant::python::PyPca;
    m.add_class::<PyPca>()?;
    m.add_class::<PyFamaMacBeth>()?;
    m.add_class::<PyPairsStrategy>()?;
  }

  use stochastic_rs_copulas::python::PyClayton;
  use stochastic_rs_copulas::python::PyEmpiricalCopula2D;
  use stochastic_rs_copulas::python::PyFrank;
  use stochastic_rs_copulas::python::PyGumbel;
  use stochastic_rs_copulas::python::PyIndependence;

  m.add_class::<PyClayton>()?;
  m.add_class::<PyGumbel>()?;
  m.add_class::<PyFrank>()?;
  m.add_class::<PyIndependence>()?;
  m.add_class::<PyEmpiricalCopula2D>()?;
  m.add_class::<stochastic_rs_copulas::python::PyBb1>()?;
  m.add_class::<stochastic_rs_copulas::python::PyBb7>()?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::fit_vine,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::copula_gof,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::pseudo_observations,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_stochastic::euler::python::probe_device,
    m
  )?)?;

  #[cfg(feature = "ai")]
  {
    m.add_class::<stochastic_rs_ai::python::PyHestonNn>()?;
    m.add_class::<stochastic_rs_ai::python::PyRBergomiNn>()?;
    m.add_class::<stochastic_rs_ai::python::PyOneFactorNn>()?;
    m.add_function(pyo3::wrap_pyfunction!(
      stochastic_rs_ai::python::calibrate_surrogate,
      m
    )?)?;
  }
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::kendall_tau_matrix,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::tau_matrix_to_corr_matrix,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::tau_to_corr,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_copulas::python::corr_to_tau,
    m
  )?)?;

  use stochastic_rs_stats::python::PyAndersonDarling;
  use stochastic_rs_stats::python::PyBNSJumpTest;
  use stochastic_rs_stats::python::PyBipowerVariation;
  use stochastic_rs_stats::python::PyDfa;
  use stochastic_rs_stats::python::PyFdResult;
  use stochastic_rs_stats::python::PyFouEstimate;
  use stochastic_rs_stats::python::PyFukasawaHurst;
  use stochastic_rs_stats::python::PyGaussianKDE;
  use stochastic_rs_stats::python::PyGph;
  use stochastic_rs_stats::python::PyHestonMLE;
  use stochastic_rs_stats::python::PyHestonNMLECEKF;
  use stochastic_rs_stats::python::PyHiguchi;
  use stochastic_rs_stats::python::PyHurstResult;
  use stochastic_rs_stats::python::PyJarqueBera;
  use stochastic_rs_stats::python::PyRealizedKernel;
  use stochastic_rs_stats::python::PyRealizedMoments;
  use stochastic_rs_stats::python::PyRescaledRange;
  use stochastic_rs_stats::python::PyShapiroFrancia;
  use stochastic_rs_stats::python::PyTwoScaleRV;
  use stochastic_rs_stats::python::PyVariations;
  use stochastic_rs_stats::python::PyVariogram;
  use stochastic_rs_stats::python::PyWavelet;
  use stochastic_rs_stats::python::PyWhittle;

  m.add_class::<PyJarqueBera>()?;
  m.add_class::<PyAndersonDarling>()?;
  m.add_class::<PyShapiroFrancia>()?;
  m.add_class::<PyFukasawaHurst>()?;
  m.add_class::<PyFouEstimate>()?;
  m.add_class::<PyHurstResult>()?;
  m.add_class::<PyRescaledRange>()?;
  m.add_class::<PyDfa>()?;
  m.add_class::<PyGph>()?;
  m.add_class::<PyWavelet>()?;
  m.add_class::<PyFdResult>()?;
  m.add_class::<PyHiguchi>()?;
  m.add_class::<PyVariogram>()?;
  m.add_class::<PyWhittle>()?;
  m.add_class::<PyVariations>()?;
  m.add_class::<PyHestonMLE>()?;
  m.add_class::<PyHestonNMLECEKF>()?;
  m.add_class::<PyRealizedMoments>()?;
  m.add_class::<PyBipowerVariation>()?;
  m.add_class::<PyBNSJumpTest>()?;
  m.add_class::<PyRealizedKernel>()?;
  m.add_class::<PyTwoScaleRV>()?;
  m.add_class::<PyGaussianKDE>()?;

  use stochastic_rs_stats::python::PyCusum;
  use stochastic_rs_stats::python::PyPelt;
  use stochastic_rs_stats::python::PyPeriodogramFFT;
  use stochastic_rs_stats::python::PyPreAveragedVariance;
  m.add_class::<PyCusum>()?;
  m.add_class::<PyPelt>()?;
  m.add_class::<PyPeriodogramFFT>()?;
  m.add_class::<PyPreAveragedVariance>()?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_stats::python::random_walk_metropolis,
    m
  )?)?;
  {
    use stochastic_rs_stats::python::PyADFTest;
    use stochastic_rs_stats::python::PyERSTest;
    use stochastic_rs_stats::python::PyEngleGranger;
    use stochastic_rs_stats::python::PyEwmaVariance;
    use stochastic_rs_stats::python::PyGarchFit;
    use stochastic_rs_stats::python::PyGaussianHmm;
    use stochastic_rs_stats::python::PyGevFit;
    use stochastic_rs_stats::python::PyGpdFit;
    use stochastic_rs_stats::python::PyGpdPwm;
    use stochastic_rs_stats::python::PyGranger;
    use stochastic_rs_stats::python::PyHarRv;
    use stochastic_rs_stats::python::PyHillEstimator;
    use stochastic_rs_stats::python::PyJohansen;
    use stochastic_rs_stats::python::PyJohnsonSuFit;
    use stochastic_rs_stats::python::PyKPSSTest;
    use stochastic_rs_stats::python::PyLeeMyklandJumpTest;
    use stochastic_rs_stats::python::PyLeybourneMcCabeTest;
    use stochastic_rs_stats::python::PyPhillipsPerronTest;
    use stochastic_rs_stats::python::PyPotFit;
    use stochastic_rs_stats::python::PySkewTFit;
    use stochastic_rs_stats::python::PyVarianceGammaFit;
    use stochastic_rs_stats::python::PyVecm;
    m.add_class::<PyADFTest>()?;
    m.add_class::<PyKPSSTest>()?;
    m.add_class::<PyPhillipsPerronTest>()?;
    m.add_class::<PyERSTest>()?;
    m.add_class::<PyLeybourneMcCabeTest>()?;
    m.add_class::<PyEwmaVariance>()?;
    m.add_class::<PyLeeMyklandJumpTest>()?;
    m.add_class::<PyHarRv>()?;
    m.add_class::<PyEngleGranger>()?;
    m.add_class::<PyJohansen>()?;
    m.add_class::<PyVecm>()?;
    m.add_class::<PyGranger>()?;
    m.add_class::<PyGaussianHmm>()?;
    m.add_class::<PyGarchFit>()?;
    m.add_class::<PyHillEstimator>()?;
    m.add_class::<PyGpdFit>()?;
    m.add_class::<PyPotFit>()?;
    m.add_class::<PyGevFit>()?;
    m.add_class::<PyGpdPwm>()?;
    m.add_class::<PyJohnsonSuFit>()?;
    m.add_class::<PySkewTFit>()?;
    m.add_class::<PyVarianceGammaFit>()?;
    m.add_function(pyo3::wrap_pyfunction!(
      stochastic_rs_stats::python::block_maxima,
      m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
      stochastic_rs_stats::python::mean_excess,
      m
    )?)?;
  }

  Ok(())
}
