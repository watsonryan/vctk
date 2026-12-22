/**
 * @file execution.hpp
 * @brief Bounded component loops with deterministic error propagation after the
 * barrier.
 * @author Watson
 */
#pragma once
#include <algorithm>
#include <exception>
#include <vctk/inference/fit.hpp>
#if defined(VCTK_HAS_OPENMP)
#include <omp.h>
#endif
namespace vctk::detail {
/// @brief Keep single-component fits and small batches off the OpenMP runtime.
class Executor {
public:
  Executor(const FitOptions &options, FitDiagnostics &report)
      : limit_(options.execution == Execution::serial ? 1 : options.n_threads),
        report_(report) {}

  /// @brief Each iteration owns its output. Report the first failing index
  /// after joining.
  template <class Fn>
  void each(Eigen::Index count, [[maybe_unused]] Eigen::Index cells,
            Fn &&fn) const {
#if defined(VCTK_HAS_OPENMP)
    if (limit_ != 1 && count > 1 && (limit_ > 1 || cells >= 32768)) {
      const int threads = std::min<int>(
          static_cast<int>(count), limit_ > 0 ? limit_ : omp_get_max_threads());
      if (threads > 1) {
        std::vector<std::exception_ptr> failures(count);
        int team = 1;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (Eigen::Index k = 0; k < count; ++k) {
          if (k == 0)
            team = omp_get_num_threads();
          try {
            fn(k);
          } catch (...) {
            failures[k] = std::current_exception();
          }
        }
        report_.peak_threads = std::max(team, report_.peak_threads);
        for (const auto &failure : failures)
          if (failure)
            std::rethrow_exception(failure);
        return;
      }
    }
#endif
    for (Eigen::Index k = 0; k < count; ++k)
      fn(k);
  }

private:
  [[maybe_unused]] int limit_;
  [[maybe_unused]] FitDiagnostics &report_;
};
} // namespace vctk::detail
