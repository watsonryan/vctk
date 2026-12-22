/**
 * @file test_historical.cpp
 * @brief Check the historical VDP policy against a serial reference fit.
 * @author Watson
 */
#include <cassert>
#include <vctk/vctk.hpp>

using Eigen::MatrixXd;

int main() {
  // Reference from the serial b5ad7dd Gaussian and stick kernels. Hold the
  // initial assignments fixed to isolate one full M step followed by one E
  // step.
  MatrixXd x(6, 2), seed(6, 2);
  x << -10.2, .1, -7.75, -.5, -.7, .3, 1.8, -.5, 4.125, .1, 11.9, .5;
  seed.col(0) << 1., .75, .625, .125, .25, .0625;
  seed.col(1) = 1. - seed.col(0).array();
  MatrixXd expected(6, 2);
  expected << .9544420077461635, .045557992253836624, .83492486475719974,
      .16507513524280043, .46039133788550324, .53960866211449687,
      .23344308248167361, .76655691751832633, .14203449718748423,
      .85796550281251616, .013388592164151477, .98661140783584889;
  vctk::FitOptions options;
  options.execution = vctk::Execution::serial;
  options.arithmetic = vctk::Arithmetic::historical_vdp;
  options.max_components = 2;
  options.max_iterations = 1;
  int snapshots = 0;
  options.posterior_callback = [&](const vctk::PosteriorSnapshot &s) {
    ++snapshots;
    assert(s.parameter_responsibilities == seed);
    assert(s.responsibilities.isApprox(expected, 1.e-13));
    assert(std::abs(s.covariances[0](0, 0) - 22.885150628060469) < 1.e-12);
  };
  auto fit = vctk::fit_vdp(x, options, {.initial = &seed});
  assert(fit && snapshots == 1);
  assert(fit->responsibilities.isApprox(expected, 1.e-13));

  // At this offset raw products round away the within-cluster scatter.
  // The stable default must still recover it.
  MatrixXd shifted(4, 1);
  shifted << 99999999., 100000001., 99999999., 100000001.;
  options.posterior_callback = {};
  options.max_components = 1;
  auto raw = vctk::fit_vdp(shifted, options);
  auto stable = vctk::fit_vdp(shifted);
  assert(raw && stable);
  assert(raw->model.covariances()[0](0, 0) == 1600000000000000.25);
  assert(stable->model.covariances()[0](0, 0) == 1600000000000001.);

  const double weights[]{1., 1., 1., 1., 1., 1.};
  assert(!vctk::fit_vdp(x, options, {.weights = weights}));
  const std::vector<MatrixXd> cov(6, MatrixXd::Identity(2, 2));
  assert(!vctk::fit_vdp(x, options, {.covariances = cov}));
  options.sparse = true;
  assert(!vctk::fit_vdp(x, options));
  options.sparse = false;
  assert(!vctk::fit_bgmm(x, options));
  options.execution = vctk::Execution::automatic;
  assert(!vctk::fit_vdp(x, options));
}
