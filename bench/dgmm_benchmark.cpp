/**
 * @file dgmm_benchmark.cpp
 * @brief Measure diagonal model export, batch scoring and serialized size as D
 * grows.
 * @author Watson
 */
#include <vctk/vctk.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

/// @brief Hold the assignment seed, number of fitting passes and worker count
/// fixed.
void measure(Eigen::Index dimensions) {
  constexpr int rows = 64, groups = 4, repetitions = 5;
  Eigen::MatrixXd samples(rows, dimensions);
  Eigen::MatrixXd seed = Eigen::MatrixXd::Zero(rows, groups);
  for (int i = 0; i < rows; ++i) {
    seed(i, i % groups) = 1.;
    for (Eigen::Index j = 0; j < dimensions; ++j)
      samples(i, j) = 2. * (i % groups) - 3. + .01 * ((i + 7 * j) % 13 - 6);
  }
  vctk::FitOptions options;
  options.execution = vctk::Execution::serial;
  options.max_components = groups;
  options.max_iterations = 1;
  std::array<double, repetitions> fit_ms{}, score_ms{};
  double density = 0.;
  std::size_t bytes = 0;
  for (int i = -1; i < repetitions; ++i) {
    const auto start = Clock::now();
    auto fit = vctk::fit_dgmm(samples, options, {.initial = &seed});
    const auto fitted = Clock::now();
    if (!fit || fit->model.size() != groups)
      throw std::runtime_error("DGMM benchmark could not retain all groups");
    auto score = fit->model.score(samples);
    const auto scored = Clock::now();
    if (!score)
      throw std::runtime_error(score.error().message);
    if (i < 0) {
      // Serialize once outside the measured region.
      std::ostringstream archive;
      if (!fit->model.save(archive))
        throw std::runtime_error("DGMM benchmark could not save the model");
      bytes = archive.view().size();
      density = *score;
      continue;
    }
    fit_ms[i] = Milliseconds(fitted - start).count();
    score_ms[i] = Milliseconds(scored - fitted).count();
  }
  std::ranges::sort(fit_ms);
  std::ranges::sort(score_ms);
  std::cout << rows << ',' << dimensions << ',' << groups << ','
            << fit_ms[repetitions / 2] << ',' << score_ms[repetitions / 2]
            << ',' << bytes << ',' << density << '\n';
}
} // namespace

/// @brief Write one CSV row per feature count, with one warmup and five timed
/// fits.
int main() {
  std::cout << "n,d,k,fit_ms,score_ms,model_bytes,mean_log_density\n"
            << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (auto d : {128, 512, 1024})
    measure(d);
}
