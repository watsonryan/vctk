/**
 * @file search.hpp
 * @brief Component pruning and objective-based split proposals for a fitted
 * mixture.
 * @author Watson
 */
#pragma once
#include "comutils.hpp"
#include "vbem.hpp"

namespace vctk::detail {
/// @brief Condition assignment rows on retained support and preserve component
/// order.
template <class W, Component C>
bool prune(const Batch &data, MatrixXd &q, W &weights, std::vector<C> &c,
           const Solver &solver) {
  const FitOptions &o = solver.options;
  ArrayXd counts(q.cols());
  if (o.posterior_policy == PosteriorPolicy::consistent)
    counts = data.counts(q);
  else
    for (Index k = 0; k < q.cols(); ++k)
      counts(k) = c[k].getN();
  Eigen::ArrayXi dropped, kept;
  comutils::arrfind(counts < o.pruning_cutoff, dropped, kept);
  if (dropped.size() == 0)
    return false;
  if (kept.size() == 0)
    throw std::runtime_error("Pruning would remove every component");
  MatrixXd reduced = q(Eigen::indexing::all, kept);
  const VectorXd mass = reduced.rowwise().sum();
  if (!mass.allFinite() || (mass.array() <= 0).any())
    throw std::runtime_error("No surviving assignment mass for an observation");
  reduced.array().colwise() /= mass.array();
  for (Index i = dropped.size(); i > 0; --i)
    c.erase(c.begin() + dropped(i - 1));
  weights.update(data.counts(reduced));
  q = std::move(reduced);
  solver.report.pruned_components += dropped.size();
  return true;
}

/// @brief Rank by failed attempts then free-energy contribution.
/// Reconstruct the last log scores from log q and log normalizers when the
/// support is unchanged.
template <class W, Component C>
bool split(const Batch &data, MatrixXd &q, const W &weights,
           const std::vector<C> &c, const Solver &solver,
           std::vector<int> &tally, double f, const VectorXd *log_norm) {
  const auto &o = solver.options;
  const Index K = q.cols();
  if (o.max_components >= 0 && K >= o.max_components)
    return false;
  tally.resize(K, 0);
  std::vector<comutils::GreedOrder> order;
  for (Index k = 0; k < K; ++k) {
    double score = 0.;
    if (log_norm) {
      for (Index i = 0; i < q.rows(); ++i) {
        const double p = q(i, k);
        if (p > 0.)
          score += data.mass(i) * p * (std::log(p) + (*log_norm)(i));
      }
    } else {
      const VectorXd ll = likelihood(c[k], data);
      for (Index i = 0; i < q.rows(); ++i)
        if (q(i, k) > 0.)
          score += data.mass(i) * q(i, k) * (ll(i) + weights.Elogweight()(k));
    }
    const double contribution = c[k].fenergy() - score;
    if (!std::isfinite(contribution))
      throw std::runtime_error("Nonfinite proposal score");
    order.push_back({static_cast<int>(k), tally[k], contribution});
  }
  std::stable_sort(order.begin(), order.end());
  Workspace scratch;
  W trial_weights;
  std::vector<C> trial;
  for (const auto &candidate : order) {
    const Index k = candidate.k;
    ++tally[k];
    if (c[k].getN() < o.min_split_cluster_obs)
      continue;
    MatrixXd subset;
    const auto map = comutils::partobs(data.x, q.col(k).array() > .5, subset);
    if (subset.rows() / 2 < o.min_split_partition_obs)
      continue;
    std::vector<double> mass;
    if (!data.weights.empty()) {
      mass.reserve(map.size());
      for (auto i : map)
        mass.push_back(data.mass(i));
    }
    const auto side = [&]() -> distributions::ArrayXb {
      if constexpr (std::same_as<C, distributions::GaussWish>) {
        if (o.arithmetic == Arithmetic::stable_projected) {
          // The two children have different stick positions. Anchor the
          // retained child to an observation before classifying exact zeros.
          const auto projection = c[k].split_projections(subset);
          if (!projection.allFinite())
            throw std::runtime_error("Nonfinite split projection");
          Index anchor;
          projection.cwiseAbs().maxCoeff(&anchor);
          if (projection(anchor) < 0.)
            return projection.array() <= 0.;
          return projection.array() >= 0.;
        }
      }
      if constexpr (std::same_as<C, distributions::ExpGamma>)
        return c[k].splitobs(subset, mass);
      else
        return c[k].splitobs(subset);
    }();
    const Index count = side.count();
    if (std::min(count, subset.rows() - count) < o.min_split_partition_obs)
      continue;

    const auto cov = comutils::subset_covariances(data.covariance, map);
    MatrixXd local(subset.rows(), 2);
    local.col(0) = side.template cast<double>();
    local.col(1) = 1. - local.col(0).array();
    solver.iterate({subset, mass, cov}, local, trial_weights, trial,
                   o.split_refine_iters, scratch, false);
    if (!comutils::anyempty(trial)) {
      auto augmented =
          comutils::auglabels(k, map, local.col(1).array() > .5, q);
      const double proposed =
          solver.iterate(data, augmented, trial_weights, trial,
                         o.split_evaluate_iters, scratch, false);
      if (!comutils::anyempty(trial) &&
          f - proposed > o.min_split_improvement * std::abs(f)) {
        q = std::move(augmented);
        tally[k] = 0;
        ++solver.report.accepted_splits;
        return true;
      }
    }
    ++solver.report.rejected_splits;
  }
  return false;
}
} // namespace vctk::detail
