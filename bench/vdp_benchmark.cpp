/**
 * @file vdp_benchmark.cpp
 * @brief Measure repeated VDP fits across component worker limits.
 * @author Watson
 */
#include <CLI/CLI.hpp>
#include <Eigen/Core>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <numeric>
#include <random>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <vector>

#include <cmath>
#include <iomanip>
#include <limits>
#include <vctk/vctk.hpp>

namespace {

using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

/// @brief Fixed synthetic generator and optimization settings for a sweep.
struct BenchConfig {
  unsigned seed{42};
  int warmup{1};
  int n{10000};
  int d{8};
  int k_true{8};
  int reps{5};
  int max_clusters{24};
  int max_iters{150};
  int split_refine_iters{20};
  std::vector<int> thread_counts{1, 2, 4, 8};
  std::string csv_path{"build/bench/vdp_bench.csv"};
};

/// @brief Durations in milliseconds. Quality checks run outside the timed fit.
struct BenchResult {
  vctk::FitDiagnostics diagnostics;
  double row_error{};
  double score{};
  int n{0};
  int d{0};
  int k_true{0};
  int threads{0};
  int run_idx{0};
  int clusters_found{0};
  double free_energy{0.0};
  double elapsed_ms{0.0};
};

struct ArgParseResult {
  int exit_code{0};
  bool should_exit{false};
};

/// @brief Parse worker limits, reserving zero for automatic scheduling.
std::vector<int> parse_threads(const std::string &value) {
  std::vector<int> out;
  const std::string &s = value;
  std::size_t start = 0;
  while (start < s.size()) {
    const std::size_t comma = s.find(',', start);
    const std::size_t end = (comma == std::string::npos) ? s.size() : comma;
    if (end == start) {
      throw std::invalid_argument("empty entry in --threads");
    }
    const int t = std::stoi(s.substr(start, end - start));
    if (t < 0) {
      throw std::invalid_argument("thread count must be >= 0");
    }
    out.push_back(t);
    start = end + 1;
  }
  if (out.empty()) {
    throw std::invalid_argument("no thread counts provided");
  }
  return out;
}

/// @brief Read and validate the workload and solver options.
ArgParseResult parse_args(int argc, char **argv, BenchConfig &cfg) {
  std::string thread_counts_csv = "1,2,4,8";
  CLI::App app{"vctk_bench_vdp: benchmark VDP on synthetic data"};
  app.add_option("--seed", cfg.seed, "data generator seed");
  app.add_option("--warmup", cfg.warmup, "discarded fits per thread count")
      ->check(CLI::NonNegativeNumber);
  app.add_option("--n", cfg.n, "number of samples")->check(CLI::PositiveNumber);
  app.add_option("--d", cfg.d, "feature dimension")->check(CLI::PositiveNumber);
  app.add_option("--k", cfg.k_true, "true synthetic clusters")
      ->check(CLI::PositiveNumber);
  app.add_option("--reps", cfg.reps, "repeated runs per thread count")
      ->check(CLI::PositiveNumber);
  app.add_option("--max-clusters", cfg.max_clusters, "max VDP clusters")
      ->check(CLI::PositiveNumber);
  app.add_option("--max-iters", cfg.max_iters, "max VBEM iterations")
      ->check(CLI::PositiveNumber);
  app.add_option("--split-refine-iters", cfg.split_refine_iters,
                 "split refine iterations")
      ->check(CLI::PositiveNumber);
  app.add_option("--threads", thread_counts_csv,
                 "thread counts CSV, e.g. 1,2,4,8");
  app.add_option("--csv", cfg.csv_path, "output CSV path");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return ArgParseResult{app.exit(e), true};
  }

  try {
    cfg.thread_counts = parse_threads(thread_counts_csv);
  } catch (const std::exception &e) {
    spdlog::error("invalid --threads value '{}': {}", thread_counts_csv,
                  e.what());
    return ArgParseResult{1, true};
  }

  return ArgParseResult{};
}

/// @brief Generate a fixed mixture with round-robin component labels.
Eigen::MatrixXd make_synthetic(const BenchConfig &cfg) {
  std::mt19937 rng(cfg.seed);
  std::normal_distribution<double> z(0.0, 1.0);
  std::normal_distribution<double> mu_dist(0.0, 10.0);
  std::uniform_real_distribution<double> scale_dist(0.35, 1.5);

  std::vector<Eigen::VectorXd> means;
  means.reserve(static_cast<std::size_t>(cfg.k_true));
  for (int k = 0; k < cfg.k_true; ++k) {
    Eigen::VectorXd mu(cfg.d);
    for (int j = 0; j < cfg.d; ++j) {
      mu(j) = mu_dist(rng);
    }
    means.push_back(mu);
  }

  std::vector<Eigen::VectorXd> scales;
  scales.reserve(static_cast<std::size_t>(cfg.k_true));
  for (int k = 0; k < cfg.k_true; ++k) {
    Eigen::VectorXd s(cfg.d);
    for (int j = 0; j < cfg.d; ++j) {
      s(j) = scale_dist(rng);
    }
    scales.push_back(s);
  }

  Eigen::MatrixXd X(cfg.n, cfg.d);
  for (int i = 0; i < cfg.n; ++i) {
    const int c = i % cfg.k_true;
    for (int j = 0; j < cfg.d; ++j) {
      X(i, j) = means[static_cast<std::size_t>(c)](j) +
                scales[static_cast<std::size_t>(c)](j) * z(rng);
    }
  }

  return X;
}

/// @brief Time the full fit and measure assignment and density quality
/// afterward.
BenchResult run_once(const Eigen::MatrixXd &X, const BenchConfig &cfg,
                     const int threads, const int run_idx) {
  vctk::FitOptions opts;
  opts.max_components = cfg.max_clusters;
  opts.max_iterations = cfg.max_iters;
  opts.split_refine_iters = cfg.split_refine_iters;
  opts.n_threads = threads;
  const auto t0 = Clock::now();
  auto fit = vctk::fit_vdp(X, opts);
  const auto t1 = Clock::now();
  if (!fit)
    throw std::runtime_error(fit.error().message);
  const auto score = fit->model.score(X);
  if (!score)
    throw std::runtime_error(score.error().message);
  BenchResult r;
  r.score = *score;
  r.row_error =
      (fit->responsibilities.rowwise().sum().array() - 1.).abs().maxCoeff();
  if (!std::isfinite(r.row_error) || r.row_error > 1.e-10)
    throw std::runtime_error("Invalid responsibilities");
  r.diagnostics = std::move(fit->diagnostics);
  r.n = static_cast<int>(X.rows());
  r.d = static_cast<int>(X.cols());
  r.k_true = cfg.k_true;
  r.threads = threads;
  r.run_idx = run_idx;
  r.clusters_found = static_cast<int>(fit->model.size());
  r.free_energy = r.diagnostics.objective;
  r.elapsed_ms = Ms(t1 - t0).count();
  return r;
}

/// @brief Retain complete numerical precision and both requested and observed
/// parallelism.
void write_csv(const BenchConfig &cfg, const std::vector<BenchResult> &rows) {
  const auto &csv_path = cfg.csv_path;
  const std::filesystem::path p(csv_path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }

  std::ofstream out(csv_path);
  if (!out) {
    throw std::runtime_error(
        fmt::format("failed to open benchmark CSV for writing: {}", csv_path));
  }

  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << "n,d,k_true,threads,run_idx,clusters_found,free_energy,elapsed_ms,"
         "peak_threads,iterations,accepted,rejected,pruned,converged,max_row_"
         "error,training_log_density,seed,max_components,max_iterations,refine_"
         "iters,warmup\n";
  for (const auto &r : rows) {
    out << r.n << ',' << r.d << ',' << r.k_true << ',' << r.threads << ','
        << r.run_idx << ',' << r.clusters_found << ',' << r.free_energy << ','
        << r.elapsed_ms << ',' << r.diagnostics.peak_threads << ','
        << r.diagnostics.iterations << ',' << r.diagnostics.accepted_splits
        << ',' << r.diagnostics.rejected_splits << ','
        << r.diagnostics.pruned_components << ',' << r.diagnostics.converged
        << ',' << r.row_error << ',' << r.score << ',' << cfg.seed << ','
        << cfg.max_clusters << ',' << cfg.max_iters << ','
        << cfg.split_refine_iters << ',' << cfg.warmup << '\n';
  }
}

/// @brief Return the sample median, averaging the central pair for even sizes.
double median_ms(std::vector<double> v) {
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  const std::size_t mid = v.size() / 2;
  if (v.size() % 2 == 0) {
    return 0.5 * (v[mid - 1] + v[mid]);
  }
  return v[mid];
}

/// @brief Report median elapsed time for each worker limit.
void print_summary(const std::vector<BenchResult> &rows,
                   const std::vector<int> &thread_counts) {
  spdlog::info("Summary (median elapsed ms)");
  for (int t : thread_counts) {
    std::vector<double> times;
    for (const auto &r : rows) {
      if (r.threads == t) {
        times.push_back(r.elapsed_ms);
      }
    }
    if (!times.empty()) {
      spdlog::info("  threads={} median_ms={}", t, median_ms(times));
    }
  }
}

} // namespace

/// @brief Warm up the solver and interleave measurements across worker limits.
int main(int argc, char **argv) {
  BenchConfig cfg;
  try {
    const ArgParseResult parse_result = parse_args(argc, argv, cfg);
    if (parse_result.should_exit) {
      return parse_result.exit_code;
    }
    const Eigen::MatrixXd X = make_synthetic(cfg);

    spdlog::info("Benchmarking VDP on synthetic data");
    spdlog::info("N={} D={} K_true={} reps={}", cfg.n, cfg.d, cfg.k_true,
                 cfg.reps);
    std::string thread_list;
    for (const int t : cfg.thread_counts) {
      if (!thread_list.empty()) {
        thread_list += ",";
      }
      thread_list += std::to_string(t);
    }
    spdlog::info("Threads: {}", thread_list);

    std::vector<BenchResult> rows;
    rows.reserve(static_cast<std::size_t>(cfg.reps * cfg.thread_counts.size()));

    for (int t : cfg.thread_counts)
      for (int i = 0; i < cfg.warmup; ++i)
        (void)run_once(X, cfg, t, -1);
    for (int r = 0; r < cfg.reps; ++r) {
      for (int t : cfg.thread_counts) {
        const BenchResult row = run_once(X, cfg, t, r);
        rows.push_back(row);

        spdlog::info("  run threads={} rep={}/{} elapsed_ms={} clusters={}", t,
                     (r + 1), cfg.reps, row.elapsed_ms, row.clusters_found);
      }
    }

    write_csv(cfg, rows);
    print_summary(rows, cfg.thread_counts);

    spdlog::info("Wrote benchmark CSV: {}", cfg.csv_path);
    return 0;
  } catch (const std::exception &e) {
    spdlog::error("Error: {}", e.what());
    return 1;
  }
}
