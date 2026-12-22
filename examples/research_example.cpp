/**
 * @file research_example.cpp
 * @brief Fit two features, evaluate held-out data and predict the second
 * feature.
 * @author Watson
 */
#include <vctk/vctk.hpp>

#include <array>
#include <iostream>
#include <sstream>

/// @brief Report the first failed operation without accessing an empty result.
int fail(const vctk::Error &error) {
  std::cerr << error.message << '\n';
  return 1;
}

/// @brief Run an experiment with known measurement uncertainty on the training
/// set.
int main() {
  Eigen::MatrixXd training(80, 2);
  for (Eigen::Index i = 0; i < training.rows(); ++i) {
    const double u = (i < 40 ? -3. : 3.) + .1 * (i % 8 - 4);
    training.row(i) << u, .5 * u + .1 * (i % 5 - 2);
  }
  Eigen::MatrixXd held_out(2, 2);
  held_out << -3.1, -1.4, 3.1, 1.6;
  const std::vector<Eigen::MatrixXd> within(
      training.rows(), .01 * Eigen::MatrixXd::Identity(2, 2));

  vctk::FitOptions options;
  options.max_components = 4;
  options.execution = vctk::Execution::serial;
  auto fit = vctk::fit_vdp(training, options, {.covariances = within});
  if (!fit)
    return fail(fit.error());
  if (!fit->diagnostics.converged) {
    std::cerr << "Iteration limit reached\n";
    return 1;
  }

  // Persist only the density. Store fit diagnostics with the experiment.
  std::stringstream archive;
  if (auto written = fit->model.save(archive); !written)
    return fail(written.error());
  auto model = vctk::GaussianMixture::load(archive);
  if (!model)
    return fail(model.error());
  auto score = model->score(held_out);
  if (!score)
    return fail(score.error());

  constexpr std::array<Eigen::Index, 1> observed{0};
  auto conditional =
      model->conditional(observed, Eigen::VectorXd::Constant(1, 3.));
  if (!conditional)
    return fail(conditional.error());
  std::cout << "Components = " << model->size()
            << "\nMean held-out log density = " << *score
            << "\nE[Y | X = 3] = " << conditional->moments().mean(0)
            << "\nVar[Y | X = 3] = " << conditional->moments().covariance(0, 0)
            << '\n';
}
