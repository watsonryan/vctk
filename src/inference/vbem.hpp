/**
 * @file vbem.hpp
 * @brief Weighted VBEM updates, in-place normalization and objective
 * evaluation.
 * @author Watson
 */
#pragma once
#include "execution.hpp"
#include "historical.hpp"
#include "probabilities.hpp"
#include <cmath>
#include <concepts>
#include <distributions.hpp>
#include <limits>
#include <optional>
#include <probutils.hpp>

namespace vctk::detail {
using Eigen::ArrayXd;
using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

/// @brief Views into validated observations or a candidate's subset.
struct Batch {
  Eigen::Ref<const MatrixXd> x;
  std::span<const double> weights;
  std::span<const MatrixXd> covariance;
  // Only validated batches may take the fast path through Gaussian kernels.
  void accumulate(distributions::GaussWish &component,
                  Eigen::Ref<const VectorXd> q) const {
    component.addobs_validated(q, x, covariance);
  }
  VectorXd score(const distributions::GaussWish &component) const {
    return component.eloglike_validated(x, covariance);
  }
  double mass(Index i) const { return weights.empty() ? 1. : weights[i]; }
  auto frequencies() const {
    return Eigen::Map<const VectorXd>(weights.data(), x.rows());
  }
  ArrayXd counts(const MatrixXd &q) const {
    if (weights.empty())
      return q.colwise().sum().transpose().array();
    return (q.transpose() * frequencies()).array();
  }
};

/// @brief Requirements for component posteriors in the common loop.
template <class C>
concept Component = requires(C &c, const MatrixXd &x, const VectorXd &q) {
  c.clearobs();
  c.addobs(q, x);
  c.update();
  { c.fenergy() } -> std::convertible_to<double>;
  { c.Eloglike(x) } -> std::same_as<VectorXd>;
  c.splitobs(x);
};

template <Component C>
VectorXd likelihood(const C &component, const Batch &data) {
  if constexpr (std::same_as<C, distributions::GaussWish>)
    return data.score(component);
  else
    return component.Eloglike(data.x);
}

/// @brief Reused across passes. The assignment matrix doubles as log-score
/// storage.
struct Workspace {
  VectorXd offset;
  VectorXd sums;
  MatrixXd parameter_q;
};

/// @brief Estimate the posterior at fixed q. Each component owns its
/// accumulator.
template <class W, Component C>
void maximize(const Batch &data, const MatrixXd &q, W &w, std::vector<C> &c,
              const FitOptions &opts, const Executor &executor,
              bool fit_all = false) {
  const ArrayXd nk = data.counts(q);
  w.update(nk);
  executor.each(q.cols(), data.x.size(), [&](Index k) {
    auto &component = c[k];
    component.clearobs();
    if (fit_all || !opts.sparse || nk(k) >= opts.zero_cutoff) {
      auto add = [&](Eigen::Ref<const VectorXd> mass) {
        if constexpr (std::same_as<C, distributions::GaussWish>)
          data.accumulate(component, mass);
        else
          component.addobs(mass, data.x);
      };
      if (data.weights.empty())
        add(q.col(k));
      else
        add(q.col(k).cwiseProduct(data.frequencies()));
    }
    component.update();
  });
}

/// @brief Evaluate one E step with the selected normalization order.
template <class W, Component C>
double expectation(const Batch &data, MatrixXd &q, const W &w,
                   const std::vector<C> &c, const FitOptions &opts,
                   const Executor &executor, Workspace &work) {
  const auto &logs = w.Elogweight();
  if (opts.sparse && (w.getNk() < opts.zero_cutoff).all())
    throw std::runtime_error("Sparse update excluded every component");
  executor.each(q.cols(), data.x.size(), [&](Index k) {
    if (opts.sparse && w.getNk()(k) < opts.zero_cutoff)
      q.col(k).setConstant(-std::numeric_limits<double>::infinity());
    else {
      q.col(k) = likelihood(c[k], data).array() + logs(k);
      // A row maximum can mask NaNs in all but one component.
      if (!q.col(k).allFinite())
        throw std::runtime_error("Nonfinite component log score");
    }
  });
  if constexpr (std::same_as<C, HistoricalGaussian>) {
    work.offset = probutils::logsumexp(q);
    for (Index k = 0; k < q.cols(); ++k)
      q.col(k) = (q.col(k).array() - work.offset.array()).exp();
    return -work.offset.sum();
  }
  work.offset = q.rowwise().maxCoeff();
  if (!work.offset.allFinite())
    throw std::runtime_error("No finite assignment score");
  if (q.cols() == 1)
    q.setOnes();
  else {
    work.sums.setZero(q.rows());
    for (Index k = 0; k < q.cols(); ++k) {
      q.col(k) = (q.col(k) - work.offset).array().exp();
      work.sums += q.col(k);
    }
    if (!work.sums.allFinite() || (work.sums.array() <= 0).any())
      throw std::runtime_error("Invalid assignment normalizer");
    work.offset.array() += work.sums.array().log();
    work.sums = work.sums.cwiseInverse();
    q.array().colwise() *= work.sums.array();
  }
  if (data.weights.empty())
    return -work.offset.sum();
  return -work.offset.dot(data.frequencies());
}

/// @brief Add KL terms and reject overflow before making convergence decisions.
template <class W, Component C>
double energy(const W &w, const std::vector<C> &c, double latent) {
  double penalty = 0.;
  for (const auto &component : c)
    penalty += component.fenergy();
  const double value = w.fenergy() + penalty + latent;
  if (!std::isfinite(value))
    throw std::runtime_error("Nonfinite variational objective");
  return value;
}

/// @brief At fixed assignments the latent energy must include categorical
/// entropy.
template <class W, Component C>
double finalize(const Batch &data, const MatrixXd &q, W &w, std::vector<C> &c,
                const FitOptions &opts, const Executor &executor) {
  // Sparse activation controls the search. Every retained assignment
  // contributes to its reported posterior, even if the last E step crossed
  // zero_cutoff.
  maximize(data, q, w, c, opts, executor, /*fit_all=*/true);
  VectorXd contributions(q.cols());
  executor.each(q.cols(), data.x.size(), [&](Index k) {
    const VectorXd ll = likelihood(c[k], data);
    double sum = 0.;
    for (Index i = 0; i < q.rows(); ++i) {
      const double p = q(i, k);
      if (p > 0.)
        sum += data.mass(i) * p * (std::log(p) - w.Elogweight()(k) - ll(i));
    }
    contributions(k) = sum;
  });
  return energy(w, c, contributions.sum());
}

/// @brief Error with a more specific cause than the current stage.
struct Failure {
  ErrorCode code;
  std::string message;
  std::optional<double> free_energy{};
};

/// @brief Immutable controls and per-fit accounting shared by main and
/// candidate fits.
struct Solver {
  const FitOptions &options;
  FitDiagnostics &report;
  Executor executor{options, report};
  int pass{};

  template <class W, Component C>
  double iterate(const Batch &data, MatrixXd &q, W &w, std::vector<C> &c,
                 int limit, Workspace &work, bool main_fit) const {
    c.assign(q.cols(), C(options.prior_width, data.x.cols()));
    double previous = std::numeric_limits<double>::infinity();
    for (std::size_t i = 1;; ++i) {
      maximize(data, q, w, c, options, executor);
      if (main_fit && options.posterior_callback) {
        // The E step overwrites every entry. Keep the M-step input by
        // exchanging buffers instead of copying N by K entries per iteration.
        work.parameter_q.swap(q);
        q.resize(data.x.rows(), static_cast<Index>(c.size()));
      }
      const double latent = expectation(data, q, w, c, options, executor, work);
      if (auto checked = validate_assignments(q, work.sums); !checked)
        throw Failure{main_fit ? checked.error().code : ErrorCode::SplitFailure,
                      checked.error().message +
                          " (vbem_iter=" + std::to_string(i - 1) + ")",
                      main_fit ? std::optional{latent} : std::nullopt};
      const double f = energy(w, c, latent);
      ++report.iterations;
      if (main_fit && options.record_history)
        report.history.push_back({pass, static_cast<int>(q.cols()), f});
      if (i > 1) {
        const double delta = f - previous;
        const double scale = std::abs(previous);
        if (delta > options.absolute_tolerance + options.fenergy_delta * scale)
          throw Failure{
              main_fit ? ErrorCode::FreeEnergyIncrease
                       : ErrorCode::SplitFailure,
              "Free energy increase (vbem_iter=" + std::to_string(i - 1) + ")",
              main_fit ? std::optional{f} : std::nullopt};
        if (std::abs(delta) <=
            options.absolute_tolerance + options.tolerance * scale) {
          if (main_fit)
            report.converged = true;
          return f;
        }
      }
      if (limit > 0 && i >= static_cast<std::size_t>(limit)) {
        if (main_fit)
          report.converged = false;
        return f;
      }
      previous = f;
    }
  }
};
} // namespace vctk::detail
