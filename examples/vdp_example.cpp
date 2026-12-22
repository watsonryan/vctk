/**
 * @file vdp_example.cpp
 * @brief Fit two synthetic batches and export assignments and centers for
 * plotting.
 * @author Watson
 */
#include <Eigen/Core>

#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <vector>

#include <merge.hpp>
#include <vctk/vctk.hpp>

namespace {

/// @brief Create a reproducible calibration batch from three Gaussian groups.
Eigen::MatrixXd make_data() {
  constexpr int n_per_cluster = 100;
  constexpr int d = 2;
  constexpr int n_clusters = 3;
  const int n = n_per_cluster * n_clusters;

  Eigen::MatrixXd X(n, d);

  std::mt19937 rng(42);
  std::normal_distribution<double> z(0.0, 1.0);

  const std::vector<Eigen::Vector2d> means = {
      Eigen::Vector2d(-2.2, -1.5),
      Eigen::Vector2d(2.0, 1.8),
      Eigen::Vector2d(-0.2, 3.0),
  };

  const std::vector<Eigen::Matrix2d> chol = {
      (Eigen::Matrix2d() << 0.70, 0.15, 0.00, 0.45).finished(),
      (Eigen::Matrix2d() << 0.55, -0.05, 0.00, 0.60).finished(),
      (Eigen::Matrix2d() << 0.50, 0.20, 0.00, 0.40).finished(),
  };

  int row = 0;
  for (int k = 0; k < n_clusters; ++k) {
    for (int i = 0; i < n_per_cluster; ++i) {
      Eigen::Vector2d u(z(rng), z(rng));
      const Eigen::Vector2d sample = means[k] + chol[k] * u;
      X.row(row++) = sample.transpose();
    }
  }

  return X;
}

/// @brief Draw a second batch with a small shift in every center.
Eigen::MatrixXd make_data_batch2() {
  constexpr int n_per_cluster = 100;
  constexpr int d = 2;
  constexpr int n_clusters = 3;
  const int n = n_per_cluster * n_clusters;

  Eigen::MatrixXd X(n, d);

  std::mt19937 rng(7);
  std::normal_distribution<double> z(0.0, 1.0);

  // Slightly shifted means to emulate a streaming/incremental update.
  const std::vector<Eigen::Vector2d> means = {
      Eigen::Vector2d(-2.0, -1.2),
      Eigen::Vector2d(2.2, 2.0),
      Eigen::Vector2d(0.1, 3.2),
  };

  const std::vector<Eigen::Matrix2d> chol = {
      (Eigen::Matrix2d() << 0.75, 0.12, 0.00, 0.45).finished(),
      (Eigen::Matrix2d() << 0.50, -0.08, 0.00, 0.65).finished(),
      (Eigen::Matrix2d() << 0.48, 0.18, 0.00, 0.42).finished(),
  };

  int row = 0;
  for (int k = 0; k < n_clusters; ++k) {
    for (int i = 0; i < n_per_cluster; ++i) {
      Eigen::Vector2d u(z(rng), z(rng));
      const Eigen::Vector2d sample = means[k] + chol[k] * u;
      X.row(row++) = sample.transpose();
    }
  }

  return X;
}

/// @brief Export the winning component and its probability for each point.
void write_points_csv(const std::filesystem::path &path,
                      const Eigen::MatrixXd &X, const Eigen::MatrixXd &qZ) {
  std::ofstream out(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  if (!out)
    throw std::runtime_error(fmt::format(
        "failed to open points CSV for writing: {}", path.string()));

  out << "x,y,cluster,max_prob\n";
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    Eigen::Index k = 0;
    const double p = qZ.row(i).maxCoeff(&k);
    out << X(i, 0) << ',' << X(i, 1) << ',' << k << ',' << p << '\n';
  }
}

/// @brief Export posterior means and normalized assignment masses.
void write_centers_csv(const std::filesystem::path &path,
                       const vctk::GaussianMixture &model) {
  std::ofstream out(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  if (!out)
    throw std::runtime_error(fmt::format(
        "failed to open centers CSV for writing: {}", path.string()));

  out << "cluster,mean_x,mean_y,weight\n";
  for (Eigen::Index k = 0; k < model.size(); ++k) {
    out << k << ',' << model.means()(k, 0) << ',' << model.means()(k, 1) << ','
        << model.weights()(k) << '\n';
  }
}

/// @brief Export the merged centers and their normalized weights.
void write_merged_centers_csv(
    const std::filesystem::path &path,
    const std::vector<vctk::merge::MixtureComponent> &gmm) {
  std::ofstream out(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  if (!out)
    throw std::runtime_error(fmt::format(
        "failed to open merged centers CSV for writing: {}", path.string()));

  out << "cluster,mean_x,mean_y,weight\n";
  for (std::size_t k = 0; k < gmm.size(); ++k) {
    out << k << ',' << gmm[k].mean(0) << ',' << gmm[k].mean(1) << ','
        << gmm[k].weight << '\n';
  }
}

} // namespace

/// @brief Fit two batches, merge the results and write the plot inputs.
int main() {
  try {
    const Eigen::MatrixXd X1 = make_data();
    const Eigen::MatrixXd X2 = make_data_batch2();

    vctk::FitOptions opts;
    opts.max_components = 10;
    opts.max_iterations = 100;
    opts.split_refine_iters = 20;

    const auto first = vctk::fit_vdp(X1, opts);
    if (!first)
      throw std::runtime_error(first.error().message);
    const auto prior = vctk::merge::mergeMixtureModel(X1, {}, *first, 0.05, 32);
    const auto second = vctk::fit_vdp(X2, opts);
    if (!second)
      throw std::runtime_error(second.error().message);
    const auto merged =
        vctk::merge::mergeMixtureModel(X2, prior, *second, 0.05, 32);

    const std::filesystem::path out_dir = "build/examples";
    std::filesystem::create_directories(out_dir);

    const auto points_csv = out_dir / "vdp_points.csv";
    const auto centers_csv = out_dir / "vdp_centers.csv";
    const auto merged_centers_csv = out_dir / "vdp_merged_centers.csv";

    write_points_csv(points_csv, X2, second->responsibilities);
    write_centers_csv(centers_csv, second->model);
    write_merged_centers_csv(merged_centers_csv, merged);

    spdlog::info("VDP + Merge complete");
    spdlog::info("Batch1: N={} D={} clusters={} F={}", X1.rows(), X1.cols(),
                 first->model.size(), first->diagnostics.objective);
    spdlog::info("Batch2: N={} D={} clusters={} F={}", X2.rows(), X2.cols(),
                 second->model.size(), second->diagnostics.objective);
    spdlog::info("Merged global components: {}", merged.size());
    spdlog::info("Wrote: {}", points_csv.string());
    spdlog::info("Wrote: {}", centers_csv.string());
    spdlog::info("Wrote: {}", merged_centers_csv.string());

    return 0;
  } catch (const std::exception &e) {
    spdlog::error("Error: {}", e.what());
    return 1;
  }
}
