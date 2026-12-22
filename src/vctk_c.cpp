/**
 * @file vctk_c.cpp
 * @brief Translate row-major C input and solver failures at the language
 * boundary.
 * @author Watson
 */
#include "vctk_c.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <utility>

#include <Eigen/Core>

#include <vctk/inference/fit.hpp>

namespace {

/// @brief Write a bounded diagnostic including a trailing NUL when space
/// allows.
void write_error(char *out, const int cap, const char *msg) {
  if (out == nullptr || cap <= 0) {
    return;
  }
  const std::size_t n = std::min<std::size_t>(std::strlen(msg), cap - 1);
  std::memcpy(out, msg, n);
  out[n] = '\0';
}

/// @brief Reset the optional output buffer before fitting.
void clear_error(char *out, const int cap) {
  if (out != nullptr && cap > 0) {
    out[0] = '\0';
  }
}

template <typename Fn>
int run_with_status(char *error_message_out, const int error_message_capacity,
                    Fn &&fn) {
  try {
    return std::invoke(std::forward<Fn>(fn));
  } catch (const std::invalid_argument &e) {
    write_error(error_message_out, error_message_capacity, e.what());
    return VCTK_STATUS_INVALID_ARGUMENT;
  } catch (const std::runtime_error &e) {
    write_error(error_message_out, error_message_capacity, e.what());
    return VCTK_STATUS_RUNTIME_ERROR;
  } catch (const std::exception &e) {
    write_error(error_message_out, error_message_capacity, e.what());
    return VCTK_STATUS_UNKNOWN_ERROR;
  } catch (...) {
    constexpr const char *kMsg = "unknown exception";
    write_error(error_message_out, error_message_capacity, kMsg);
    return VCTK_STATUS_UNKNOWN_ERROR;
  }
}

} // namespace

vctk_vbem_options_c vctk_default_options(void) {
  const vctk::FitOptions o;
  // Preserve the C ABI and its unlimited default iteration budget.
  return {-1,
          o.split_refine_iters,
          o.max_components,
          o.n_threads,
          o.min_split_cluster_obs,
          o.min_split_partition_obs,
          o.tolerance,
          o.fenergy_delta,
          o.zero_cutoff,
          o.pruning_cutoff,
          o.min_split_improvement,
          o.execution == vctk::Execution::serial,
          o.sparse};
}

int vctk_learn_vdp_labels(const double *x_row_major, const int n, const int d,
                          const vctk_vbem_options_c *opts, int *labels_out,
                          const int labels_len, int *n_clusters_out,
                          double *free_energy_out, char *error_message_out,
                          const int error_message_capacity) {
  clear_error(error_message_out, error_message_capacity);

  if (x_row_major == nullptr || opts == nullptr || labels_out == nullptr ||
      n_clusters_out == nullptr || free_energy_out == nullptr) {
    write_error(error_message_out, error_message_capacity,
                "null pointer argument");
    return VCTK_STATUS_BAD_PARAMETER;
  }
  if (n <= 0 || d <= 0 || labels_len < n) {
    write_error(error_message_out, error_message_capacity,
                "invalid shape or output length");
    return VCTK_STATUS_BAD_PARAMETER;
  }

  return run_with_status(error_message_out, error_message_capacity, [&]() {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>
        X(x_row_major, n, d);

    if (!std::isfinite(opts->prune_zero_cutoff) ||
        !std::isfinite(opts->min_split_improvement))
      throw std::invalid_argument("Split and pruning controls must be finite");
    vctk::FitOptions cpp_opts;
    cpp_opts.posterior_policy = vctk::PosteriorPolicy::terminal;
    cpp_opts.max_iterations = opts->max_vbem_iters;
    cpp_opts.split_refine_iters = opts->split_refine_iters;
    cpp_opts.max_components = opts->max_clusters;
    cpp_opts.n_threads = opts->n_threads;
    if (opts->min_split_cluster_obs > 0)
      cpp_opts.min_split_cluster_obs = opts->min_split_cluster_obs;
    if (opts->min_split_partition_obs > 0)
      cpp_opts.min_split_partition_obs = opts->min_split_partition_obs;
    cpp_opts.tolerance = opts->converge;
    cpp_opts.fenergy_delta = opts->fenergy_delta;
    cpp_opts.zero_cutoff = opts->zero_cutoff;
    if (opts->prune_zero_cutoff > 0)
      cpp_opts.pruning_cutoff = opts->prune_zero_cutoff;
    if (opts->min_split_improvement >= 0.)
      cpp_opts.min_split_improvement = opts->min_split_improvement;
    if (opts->deterministic)
      cpp_opts.execution = vctk::Execution::serial;
    cpp_opts.sparse = (opts->sparse != 0);

    auto fit = vctk::fit_vdp(X, cpp_opts);
    if (!fit) {
      write_error(error_message_out, error_message_capacity,
                  fit.error().message.c_str());
      return fit.error().code == vctk::ErrorCode::InvalidArgument
                 ? VCTK_STATUS_INVALID_ARGUMENT
                 : VCTK_STATUS_RUNTIME_ERROR;
    }

    for (int i = 0; i < n; ++i) {
      Eigen::Index idx = 0;
      (void)fit->responsibilities.row(i).maxCoeff(&idx);
      labels_out[i] = static_cast<int>(idx);
    }
    *n_clusters_out = static_cast<int>(fit->model.size());
    *free_energy_out = fit->diagnostics.objective;
    return VCTK_STATUS_OK;
  });
}
