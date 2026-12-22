/**
 * @file test_distributions.cpp
 * @brief Tests for variational mixture weights and conjugate component
 * distributions.
 * @author Watson
 */
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include "distributions.hpp"

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;

/// @brief A truncated two-component stick assigns its full remainder to the
/// tail.
void test_weight_posteriors() {
  distributions::GDirichlet g;
  distributions::Dirichlet d;
  g.update(Eigen::ArrayXd::Ones(2));
  d.update(Eigen::ArrayXd::Ones(2));
  assert(g.Elogweight().isApprox(d.Elogweight(), 1e-13));
  assert(std::abs(g.fenergy() - d.fenergy()) < 1e-13);
  distributions::StickBreak s;
  Eigen::ArrayXd masses(3);
  masses << 1.e16, 1.5, 1.;
  s.update(masses);
  assert(s.Elogweight().allFinite());
  // ψ(2) − ψ(3) + ψ(2) − ψ(5/2) is independent of the first mass.
  constexpr double difference = 2. * std::numbers::ln2 - 13. / 6.;
  assert(std::abs(s.Elogweight()[2] - s.Elogweight()[1] - difference) < 1e-12);
}

/// @brief Check inverse mean precision, posterior covariance and predictive
/// covariance.
void test_covariances() {
  MatrixXd x(2, 1);
  x << -1, 1;
  const auto q = VectorXd::Ones(2);
  distributions::NormGamma diagonal(1., 1);
  distributions::GaussWish full(1., 1);
  const auto check = [&](auto &c, double expected) {
    try {
      (void)c.predictive_covariance();
      throw std::logic_error("undefined covariance returned");
    } catch (const std::domain_error &) {
    }
    c.addobs(q, x);
    c.update();
    assert(std::abs(c.inverse_expected_precision()(0, 0) - 1.) < 1e-12);
    assert(c.getcov() == c.inverse_expected_precision());
    assert(std::abs(c.expected_covariance()(0, 0) - expected) < 1e-12);
    assert(std::abs(c.predictive_covariance()(0, 0) - (4. / 3) * expected) <
           1e-12);
    c.clearobs();
    assert(c.getN() == 0. && std::abs(c.fenergy()) < 1e-12);
  };
  check(diagonal, 2.);
  check(full, 3.);
}

/// @brief Compare the weighted correction and likelihood against closed forms.
void test_uncertain_observations() {
  MatrixXd x(3, 2);
  x << -1, 2, 2, 0, 3, 1;
  VectorXd q(3);
  q << .2, .4, .8;
  MatrixXd cov(2, 2);
  cov << .8, .2, .2, .3;
  const std::vector<MatrixXd> corrections{cov, 2 * cov, 3 * cov};
  distributions::GaussWish plain(1., 2), integrated(1., 2);
  plain.addobs(q, x);
  plain.update();
  integrated.addobs(q, x, corrections);
  integrated.update();
  assert(integrated.getmean() == plain.getmean());
  const MatrixXd diff = integrated.getcov() - plain.getcov();
  assert(diff.isApprox(cov * (q(0) + 2 * q(1) + 3 * q(2)) / (q.sum() + 2.),
                       1e-12));
  const VectorXd point = plain.Eloglike(x);
  const VectorXd corrected = plain.Eloglike(x, corrections);
  const double penalty = .5 * plain.getcov().ldlt().solve(cov).trace();
  for (Eigen::Index i = 0; i < 3; ++i) {
    assert(std::abs(point(i) - corrected(i) - (i + 1) * penalty) < 1e-12);
  }
  const std::vector<MatrixXd> zeros(3, MatrixXd::Zero(2, 2));
  assert(plain.Eloglike(x, zeros) == point);
  try {
    (void)plain.Eloglike(
        x, std::vector<MatrixXd>(corrections.begin(), corrections.begin() + 2));
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::logic_error("accepted missing covariance");
}

/// @brief Prevent callers from bypassing validation with an unchecked span.
template <typename C>
concept UncheckedBatch =
    requires(C c, VectorXd q, MatrixXd x, std::span<const MatrixXd> batch) {
      c.addobs(q, x, batch);
      c.Eloglike(x, batch);
    };
static_assert(!UncheckedBatch<distributions::GaussWish>);

/// @brief Direct callers must validate every uncertain observation.
void test_checked_uncertainty() {
  using distributions::GaussWish;
  using X = Eigen::Ref<const MatrixXd>;
  using Q = Eigen::Ref<const VectorXd>;
  using Cov = std::vector<MatrixXd>;
  // Bind exact signatures. A conversion to a span alone cannot satisfy these.
  void (*validate)(X, const Cov &) =
      &distributions::detail::validate_sample_covariance;
  void (GaussWish::*add)(Q, X, const Cov &) = &GaussWish::addobs;
  VectorXd (GaussWish::*score)(X, const Cov &) const = &GaussWish::Eloglike;
  const auto rejects = [](auto call) {
    try {
      call();
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::logic_error("accepted invalid uncertain observations");
  };
  GaussWish component(1., 2);
  const MatrixXd x = MatrixXd::Identity(2, 2);
  const VectorXd q = VectorXd::Ones(2);
  const Cov valid{MatrixXd::Zero(2, 2), MatrixXd::Identity(2, 2)};
  validate(x, valid);
  (component.*add)(q, x, valid);
  component.update();
  const MatrixXd before = component.getcov();
  const auto scores = (component.*score)(x, valid);
  assert(scores.allFinite() && scores(0) == component.Eloglike(x)(0));
  const auto invalid = [&](const MatrixXd &data, const Cov &cov) {
    rejects([&] { validate(data, cov); });
    rejects([&] { (component.*add)(q, data, cov); });
    rejects([&] { (void)(component.*score)(data, cov); });
  };
  invalid(MatrixXd(0, 2), {});
  invalid(MatrixXd(2, 0), Cov(2, MatrixXd(0, 0)));
  invalid(MatrixXd::Constant(2, 2, std::numeric_limits<double>::infinity()),
          valid);
  invalid(x, {});
  invalid(x, {x});
  invalid(x, {x, MatrixXd::Identity(1, 1)});
  MatrixXd bad = x;
  bad(0, 1) = 1e-16;
  invalid(x, {x, bad});
  bad = x;
  bad(0, 0) = -1e-16;
  invalid(x, {x, bad});
  bad(0, 0) = std::numeric_limits<double>::quiet_NaN();
  invalid(x, {x, bad});
  rejects([&] { component.addobs(q, x, {}); });
  rejects([&] { (void)component.Eloglike(x, {}); });
  rejects([&] { component.addobs(q.head(1), x, valid); });
  rejects([&] { component.addobs(-q, x, valid); });
  rejects([&] { component.addobs(bad.col(0), x, valid); });
  component.update();
  assert(component.getN() == 2. && component.getcov() == before);
}

/// @brief Verify small scatter against a large offset and across multiple
/// batches.
void test_centered_scatter() {
  constexpr Eigen::Index n = 4096;
  const VectorXd q = VectorXd::Constant(n, .5);
  MatrixXd x(n, 2);
  for (Eigen::Index i = 0; i < n; ++i) {
    x(i, 0) = 1.e8 + (i < n / 2 ? -1. : 1.);
    x(i, 1) = (i % 2 == 0 ? -.25 : .25);
  }
  const double mass = q.sum();
  const auto check = [&](auto c, double prior_dof) {
    auto chunks = c;
    c.addobs(q, x);
    c.update();
    chunks.addobs(q.head(n / 2), x.topRows(n / 2));
    chunks.addobs(q.tail(n / 2), x.bottomRows(n / 2));
    chunks.update();
    const double expected =
        (prior_dof + mass + (mass / (mass + 1.)) * 1.e16) / (mass + prior_dof);
    assert(std::abs(c.getcov()(0, 0) - expected) < .01);
    assert(c.getcov().isApprox(chunks.getcov(), 1e-14));
    assert(c.Eloglike(x).allFinite());
    assert(c.Eloglike(x).isApprox(chunks.Eloglike(x), 1e-12));
  };
  check(distributions::GaussWish(1., 2), 2.);
  check(distributions::NormGamma(1., 2), 2.);
}

void test_ctor_validation() {
  bool threw = false;

  try {
    distributions::ExpGamma bad(0.0, 2);
    (void)bad;
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    distributions::GaussWish bad(1.0, 0);
    (void)bad;
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    distributions::NormGamma bad(1.0, 0);
    (void)bad;
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
}

void test_gdirichlet_empty_update_validation() {
  distributions::GDirichlet gd;
  bool threw = false;
  try {
    Eigen::ArrayXd empty(0);
    gd.update(empty);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
}

void test_read_path_dimension_validation() {
  const Eigen::MatrixXd badX = Eigen::MatrixXd::Zero(4, 3);
  bool threw = false;

  distributions::GaussWish gw(1.0, 2);
  try {
    (void)gw.Eloglike(badX);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)gw.splitobs(badX);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  distributions::NormGamma ng(1.0, 2);
  threw = false;
  try {
    (void)ng.Eloglike(badX);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)ng.splitobs(badX);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  distributions::ExpGamma eg(1.0, 2);
  threw = false;
  try {
    (void)eg.Eloglike(badX);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)eg.splitobs(badX);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
}

void test_eloglike_behavior() {
  Eigen::MatrixXd Xtrain(4, 1);
  Xtrain << -0.1, 0.0, 0.1, 0.2;
  Eigen::VectorXd q = Eigen::VectorXd::Ones(Xtrain.rows());

  Eigen::MatrixXd Xprobe(2, 1);
  Xprobe << 0.05, 3.0;

  distributions::GaussWish gw(1.0, 1);
  gw.addobs(q, Xtrain);
  gw.update();
  Eigen::VectorXd gw_ll = gw.Eloglike(Xprobe);
  assert(gw_ll.size() == Xprobe.rows());
  assert(gw_ll.allFinite());
  assert(gw_ll(0) > gw_ll(1));

  distributions::NormGamma ng(1.0, 1);
  ng.addobs(q, Xtrain);
  ng.update();
  Eigen::VectorXd ng_ll = ng.Eloglike(Xprobe);
  assert(ng_ll.size() == Xprobe.rows());
  assert(ng_ll.allFinite());
  assert(ng_ll(0) > ng_ll(1));

  Eigen::MatrixXd Xexp(4, 1);
  Xexp << 0.1, 0.2, 0.3, 0.4;
  distributions::ExpGamma eg(1.0, 1);
  eg.addobs(q, Xexp);
  eg.update();

  Eigen::MatrixXd Xprobe_exp(2, 1);
  Xprobe_exp << 0.15, 2.0;
  Eigen::VectorXd eg_ll = eg.Eloglike(Xprobe_exp);
  assert(eg_ll.size() == Xprobe_exp.rows());
  assert(eg_ll.allFinite());
  assert(eg_ll(0) > eg_ll(1));
}

} // namespace

int main() {
  test_weight_posteriors();
  test_covariances();
  test_uncertain_observations();
  test_checked_uncertainty();
  test_centered_scatter();
  test_ctor_validation();
  test_gdirichlet_empty_update_validation();
  test_read_path_dimension_validation();
  test_eloglike_behavior();

  std::cout << "All distributions tests passed ✔️\n";
  return 0;
}
