/**
 * @file test_regression.cpp
 * @brief Regression cases for inference, numerical stability and worker
 * failures.
 * @author Watson
 */
#include <cmath>
#include <iomanip>
#include <iostream>
#include <probutils.hpp>
#include <string_view>
#include <vctk.hpp>
#include <vctk/inference/fit.hpp>
#include <vector>

using Eigen::MatrixXd;
using Eigen::VectorXd;

/// @brief A weighted projection must propose the same split as the repeated
/// rows.
int weighted_bemm() {
  MatrixXd x(6, 1), repeated(82, 1);
  x << 0., .01, .02, .03, 3., 100.;
  constexpr double weights[] = {20, 20, 20, 20, 1, 1};
  int row = 0;
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < weights[i]; ++j)
      repeated(row++, 0) = x(i, 0);
  vctk::FitOptions opts;
  opts.max_components = 2;
  opts.execution = vctk::Execution::serial;
  auto a = vctk::fit_bemm(x, opts, {.weights = weights});
  auto b = vctk::fit_bemm(repeated, opts);
  if (!a || !b)
    return 1;
  std::cout << "BEMM weighted K=" << a->model.weights.size()
            << " expanded K=" << b->model.weights.size() << '\n';
  return a->model.weights.size() == 2 && b->model.weights.size() == 2 &&
                 a->model.rates.isApprox(b->model.rates, 1.e-10) &&
                 a->model.weights.isApprox(b->model.weights, 1.e-10) &&
                 std::abs(a->diagnostics.objective - b->diagnostics.objective) <
                     1.e-9
             ? 0
             : 1;
}

/// @brief A finite reciprocal scale can still overflow when multiplied by
/// shape.
int exponential_overflow() {
  vctk::FitOptions opts;
  opts.max_components = 2;
  opts.execution = vctk::Execution::serial;
  opts.prior_width = 1.e-308;
  auto fit = vctk::fit_bemm(MatrixXd::Zero(1, 1), opts);
  if (fit) {
    std::cout << "Unexpected exponential rate " << fit->model.rates(0, 0)
              << '\n';
    return 1;
  }
  return fit.error().code == vctk::ErrorCode::NumericalFailure ? 0 : 1;
}

/// @brief A retained component crossing below the sparse threshold must be
/// refit.
int sparse_consistency() {
  MatrixXd x(40, 1), q, dense_q;
  for (int i = 0; i < 40; ++i)
    x(i, 0) = (i < 38 ? -1.5 : 1.5) + .2 * (i % 7 - 3);
  vctk::VbemOptions o;
  o.max_clusters = 2;
  o.max_vbem_iters = 1;
  o.split_refine_iters = 1;
  o.deterministic = true;
  o.posterior_policy = vctk::PosteriorPolicy::consistent;
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> c;
  const auto dense_f = vctk::learnVDP(x, dense_q, weights, c, 1., o);
  o.sparse = true;
  o.zero_cutoff = 3.47673;
  const auto f = vctk::learnVDP(x, q, weights, c, 1., o);
  if (c.size() != 2 || !q.isApprox(dense_q) ||
      weights.getNk().minCoeff() >= o.zero_cutoff)
    return 1;
  std::cout << "Sparse assignment counts=" << q.colwise().sum()
            << " posterior counts=" << c[0].getN() << " " << c[1].getN()
            << " objective difference=" << f - dense_f << '\n';
  for (int k = 0; k < 2; ++k) {
    const double mass = q.col(k).sum();
    if (std::abs(c[k].getN() - mass) > 1.e-10 ||
        std::abs(weights.getNk()(k) - mass) > 1.e-10)
      return 1;
  }
  return std::abs(f - dense_f) < 1.e-10 ? 0 : 1;
}

/// Run a review case with new caller state.
int probe(std::string_view test) {
  vctk::VbemOptions opts;
  opts.n_threads = 1;
  MatrixXd q;
  std::vector<distributions::GaussWish> clusters;
  distributions::StickBreak w;

  if (test == "axes") {
    // Five repetitions of each of eight cube corners per group.
    MatrixXd x(80, 3);
    for (int i = 0; i < 80; ++i) {
      for (int j = 0; j < 3; ++j)
        x(i, j) = ((i >> j) & 1) ? .125 : -.125;
      x(i, 0) += i < 40 ? -8.0 : 8.0;
    }
    opts.max_clusters = 2;
    opts.max_vbem_iters = 100;
    const double fx = vctk::learnVDP(x, q, w, clusters, 1., opts);
    const auto kx = clusters.size();
    const MatrixXd gram = q * q.transpose();
    x.col(0).swap(x.col(1));
    const double fy = vctk::learnVDP(x, q, w, clusters, 1., opts);
    std::cout << "x K=" << kx << " F=" << fx << "  y K=" << clusters.size()
              << " F=" << fy << '\n';
    return kx == 2 && clusters.size() == kx &&
                   gram.isApprox(q * q.transpose()) && std::abs(fy - fx) < 1.e-8
               ? 0
               : 1;
  }
  if (test == "zero") {
    distributions::Dirichlet dw;
    std::vector<distributions::ExpGamma> exp;
    for (int cap : {1, 100, -1}) {
      opts.max_vbem_iters = cap;
      std::cout << "cap=" << cap << std::flush;
      const double f =
          vctk::learnBEMM(MatrixXd::Zero(1, 1), q, dw, exp, 1., opts);
      std::cout << " F=" << f << std::endl;
      if (!std::isfinite(f) || std::abs(f) > 1e-12)
        return 1;
    }
    return 0;
  }
  if (test == "worker") {
    opts.n_threads = 2;
    opts.max_vbem_iters = 10;
    MatrixXd x(2, 1);
    x << 1.e200, -1.e200;
    try {
      (void)vctk::learnVDP(x, q, w, clusters, 1., opts);
    } catch (const vctk::RuntimeError &e) {
      std::cout << "caught " << e.what() << '\n';
      return e.code() == vctk::ErrorCode::NumericalFailure && q.size() == 0 ? 0
                                                                            : 1;
    }
    return 1;
  }
  if (test == "diagonal") {
    distributions::NormGamma g(1., 1);
    MatrixXd x(2, 1);
    x << -1., 1.;
    g.addobs(VectorXd::Ones(2), x);
    g.update();
    std::cout << "getcov=" << g.getcov() << "  inverse expected precision=1\n";
    return std::abs(g.getcov()(0) - 1.) < 1.e-12 ? 0 : 1;
  }
  if (test == "mass") {
    using namespace vctk::merge;
    MixtureComponent a{100, 60, .6, Eigen::RowVectorXd::Zero(1),
                       MatrixXd::Identity(1, 1)};
    MixtureComponent b{100, 40, .4, Eigen::RowVectorXd::Constant(1, 20.),
                       MatrixXd::Identity(1, 1)};
    const auto prior = pruneMixtureModel({a, b}, 1);
    MatrixXd x(20, 1);
    for (int i = 0; i < 20; ++i)
      x(i, 0) = 1.05 + (i % 2 ? 1. : -1.);
    opts.max_clusters = 1;
    (void)vctk::learnVDP(x, q, w, clusters, 1., opts);
    const auto result = mergeMixtureModel(x, q, prior, clusters, w, .05, 1);
    if (result.size() != 1 || result.front().component_obs != 80)
      return 1;
    const double expected = 20. * clusters.front().getmean()(0) / 80.;
    std::cout << "merged mean=" << result.front().mean(0)
              << "  count-weighted mean=" << expected << '\n';
    return std::abs(result.front().mean(0) - expected) < 1.e-10 ? 0 : 1;
  }
  return 2;
}

int main() {
  int failures = weighted_bemm();
  failures += exponential_overflow();
  failures += sparse_consistency();
  for (auto name : {"axes", "zero", "worker", "diagonal", "mass"})
    if (probe(name) != 0)
      ++failures;
  return failures == 0 ? 0 : 1;
}
