/**
 * @file module.cpp
 * @brief Bind full and diagonal Gaussian mixtures to Python and NumPy.
 * @author Watson
 */
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vctk/vctk.hpp>

#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using vctk::FitDiagnostics;
using vctk::FitOptions;
using vctk::FitProgress;
using vctk::GaussianFit;
using vctk::GaussianMixture;
using vctk::PosteriorPolicy;
using vctk::PosteriorSnapshot;
using Observations = Eigen::Ref<const Eigen::MatrixXd>;
using ReleaseGil = py::call_guard<py::gil_scoped_release>;

/// Translate the library's value errors at the language boundary.
template <class T> T unwrap(vctk::Result<T> result) {
  if (result)
    return std::move(*result);
  if (result.error().code == vctk::ErrorCode::InvalidArgument)
    throw std::invalid_argument(result.error().message);
  throw std::runtime_error(result.error().message);
}

/// Copy the separate component matrices into one contiguous K by D by D array.
py::array_t<double> covariances(const std::vector<Eigen::MatrixXd> &matrices,
                                Eigen::Index d) {
  const auto count = static_cast<Eigen::Index>(matrices.size());
  py::array_t<double> batch({count, d, d});
  using Matrix =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  for (Eigen::Index k = 0; k < count; ++k) {
    Eigen::Map<Matrix> slice(batch.mutable_data(k), d, d);
    slice = matrices[static_cast<std::size_t>(k)];
  }
  return batch;
}

/// Expose prepared mixtures and the same versioned text format as the native
/// API.
void bind_mixture(py::module_ &module) {
  py::class_<GaussianMixture>(
      module, "GaussianMixture",
      "An immutable Gaussian mixture with full or diagonal covariances.")
      .def(py::init([](Eigen::VectorXd weights, Eigen::MatrixXd means,
                       std::vector<Eigen::MatrixXd> covariances) {
             return unwrap(GaussianMixture::create(
                 std::move(weights), std::move(means), std::move(covariances)));
           }),
           py::arg("weights"), py::arg("means"), py::arg("covariances"))
      .def_static(
          "create_diagonal",
          [](Eigen::VectorXd weights, Eigen::MatrixXd means,
             Eigen::MatrixXd variances) {
            return unwrap(GaussianMixture::create_diagonal(
                std::move(weights), std::move(means), std::move(variances)));
          },
          py::arg("weights"), py::arg("means"), py::arg("variances"),
          "Create a compact mixture from K weights and K by D means and "
          "variances.")
      .def("__len__", &GaussianMixture::size)
      .def_property_readonly("dimension", &GaussianMixture::dimension)
      .def_property_readonly("is_diagonal", &GaussianMixture::is_diagonal)
      .def_property_readonly(
          "diagonal_variances", &GaussianMixture::diagonal_variances,
          py::return_value_policy::copy,
          "K by D variances for diagonal models. Empty for full models.")
      .def_property_readonly("weights", &GaussianMixture::weights,
                             py::return_value_policy::copy)
      .def_property_readonly("means", &GaussianMixture::means,
                             py::return_value_policy::copy)
      .def_property_readonly("covariances",
                             [](const GaussianMixture &m) {
                               return covariances(m.covariances(),
                                                  m.dimension());
                             })
      .def_property_readonly("mean", &GaussianMixture::mean,
                             py::return_value_policy::copy)
      .def_property_readonly(
          "covariance",
          [](const GaussianMixture &m) { return m.moments().covariance; })
      .def(
          "predict",
          [](const GaussianMixture &m, Observations x) {
            return unwrap(m.predict(x));
          },
          py::arg("samples"), "Return a zero-based component index per row.",
          ReleaseGil{})
      .def(
          "responsibilities",
          [](const GaussianMixture &m, Observations x) {
            return unwrap(m.responsibilities(x));
          },
          py::arg("samples"), "Return component probabilities for each sample.",
          ReleaseGil{})
      .def(
          "expected_responsibilities",
          [](const GaussianMixture &m, Observations x,
             const std::vector<Eigen::MatrixXd> &cov) {
            return unwrap(m.expected_responsibilities(x, cov));
          },
          py::arg("samples"), py::arg("covariances"),
          "Normalize expected log scores given within-observation covariances.",
          ReleaseGil{})
      .def(
          "log_density",
          [](const GaussianMixture &m, Observations x) {
            return unwrap(m.log_density(x));
          },
          py::arg("samples"), "Return one log density per sample.",
          ReleaseGil{})
      .def(
          "score",
          [](const GaussianMixture &m, Observations x) {
            return unwrap(m.score(x));
          },
          py::arg("samples"),
          "Return mean log density in nats per observation.", ReleaseGil{})
      .def(
          "conditional",
          [](const GaussianMixture &m,
             const std::vector<Eigen::Index> &observed,
             const Eigen::VectorXd &values) {
            return unwrap(m.conditional(observed, values));
          },
          py::arg("observed"), py::arg("values"),
          "Condition on zero-based feature indices and their observed values.",
          ReleaseGil{})
      .def(
          "dumps",
          [](const GaussianMixture &m) {
            std::ostringstream output;
            if (const auto saved = m.save(output); !saved)
              throw std::runtime_error(saved.error().message);
            return std::move(output).str();
          },
          "Serialize the model as versioned VCTK text.")
      .def_static(
          "loads",
          [](const std::string &text) {
            std::istringstream input(text);
            return unwrap(GaussianMixture::load(input));
          },
          py::arg("text"),
          "Read a model written by dumps() or the C++ library.");
}

/// @brief Borrow the callable for a synchronous fit and give Python an owning
/// copy of the event. Translate Python exceptions before releasing the GIL.
template <class Event>
std::function<void(const Event &)>
observer(const std::optional<py::function> &callback) {
  if (!callback)
    return {};
  return [&callback](const Event &event) {
    py::gil_scoped_acquire acquire;
    try {
      (*callback)(py::cast(event, py::return_value_policy::copy));
    } catch (const py::error_already_set &error) {
      throw std::runtime_error(error.what());
    }
  };
}

/// @brief Each fit takes its own copy while holding the GIL. The callbacks
/// stay alive until the GIL is restored, even if Python changes its options.
struct PythonFitOptions : FitOptions {
  std::optional<py::function> progress;
  std::optional<py::function> posterior;
  std::optional<py::function> error;

  void connect_callbacks() {
    progress_callback = observer<FitProgress>(progress);
    posterior_callback = observer<PosteriorSnapshot>(posterior);
    error_callback = observer<vctk::ErrorContext>(error);
  }
};

/// @brief Expose the three owning callback payloads.
void bind_observers(py::module_ &module) {
  py::class_<FitProgress>(module, "FitProgress")
      .def_readonly("outer_iteration", &FitProgress::outer_iteration)
      .def_readonly("clusters", &FitProgress::clusters)
      .def_readonly("free_energy", &FitProgress::free_energy)
      .def_readonly("pruned", &FitProgress::pruned)
      .def_readonly("split", &FitProgress::split);

  py::class_<PosteriorSnapshot>(module, "PosteriorSnapshot")
      .def_readonly("responsibilities", &PosteriorSnapshot::responsibilities)
      .def_readonly("parameter_responsibilities",
                    &PosteriorSnapshot::parameter_responsibilities)
      .def_readonly("effective_counts", &PosteriorSnapshot::effective_counts)
      .def_property_readonly(
          "means",
          [](const PosteriorSnapshot &s) {
            Eigen::MatrixXd means(s.means.size(), s.means.front().size());
            for (Eigen::Index k = 0; k < means.rows(); ++k)
              means.row(k) = s.means[static_cast<std::size_t>(k)].transpose();
            return means;
          })
      .def_property_readonly("covariances",
                             [](const PosteriorSnapshot &s) {
                               return covariances(s.covariances,
                                                  s.covariances.front().rows());
                             })
      .def_readonly("objective", &PosteriorSnapshot::objective);

  using vctk::ErrorContext;
  py::class_<ErrorContext>(module, "ErrorContext")
      .def_readonly("algorithm", &ErrorContext::algorithm)
      .def_readonly("phase", &ErrorContext::phase)
      .def_readonly("outer_iteration", &ErrorContext::outer_iteration)
      .def_readonly("clusters", &ErrorContext::clusters)
      .def_readonly("free_energy", &ErrorContext::free_energy)
      .def_readonly("message", &ErrorContext::message);
}

/// Borrow the inputs while fitting. The converted arrays remain alive through
/// the call.
GaussianFit fit_vdp(Observations samples, PythonFitOptions options,
                    const std::vector<double> &weights,
                    const std::vector<Eigen::MatrixXd> &covariances,
                    const std::optional<Eigen::MatrixXd> &initial) {
  options.connect_callbacks();
  py::gil_scoped_release release;
  return unwrap(vctk::fit_vdp(samples, options,
                              {.weights = weights,
                               .covariances = covariances,
                               .initial = initial ? &*initial : nullptr}));
}

/// Keep frequency weights and initial assignments alive for the diagonal fit.
GaussianFit fit_dgmm(Observations samples, PythonFitOptions options,
                     const std::vector<double> &weights,
                     const std::optional<Eigen::MatrixXd> &initial) {
  options.connect_callbacks();
  py::gil_scoped_release release;
  return unwrap(vctk::fit_dgmm(
      samples, options,
      {.weights = weights, .initial = initial ? &*initial : nullptr}));
}

} // namespace

/// Initialize the optional extension without adding Python to the native
/// library.
PYBIND11_MODULE(vctk, module) {
  module.doc() = "Variational clustering and Gaussian mixture inference.";
  module.attr("__version__") = VCTK_VERSION;
  bind_mixture(module);
  bind_observers(module);

  py::enum_<vctk::Execution>(module, "Execution")
      .value("automatic", vctk::Execution::automatic)
      .value("serial", vctk::Execution::serial);

  py::enum_<PosteriorPolicy>(module, "PosteriorPolicy")
      .value("consistent", PosteriorPolicy::consistent)
      .value("terminal", PosteriorPolicy::terminal);

  py::class_<PythonFitOptions>(module, "FitOptions",
                               "Numerical controls for fit_vdp and fit_dgmm.")
      .def(py::init<>())
      .def_readwrite("max_components", &FitOptions::max_components)
      .def_readwrite("max_iterations", &FitOptions::max_iterations)
      .def_readwrite("tolerance", &FitOptions::tolerance)
      .def_readwrite("execution", &FitOptions::execution)
      .def_readwrite("n_threads", &FitOptions::n_threads)
      .def_readwrite("prior_width", &FitOptions::prior_width)
      .def_readwrite("record_history", &FitOptions::record_history)
      .def_readwrite("split_refine_iters", &FitOptions::split_refine_iters)
      .def_readwrite("split_evaluate_iters", &FitOptions::split_evaluate_iters)
      .def_readwrite("pruning_cutoff", &FitOptions::pruning_cutoff)
      .def_readwrite("min_split_improvement",
                     &FitOptions::min_split_improvement)
      .def_readwrite("min_split_cluster_obs",
                     &FitOptions::min_split_cluster_obs)
      .def_readwrite("min_split_partition_obs",
                     &FitOptions::min_split_partition_obs)
      .def_readwrite("fenergy_delta", &FitOptions::fenergy_delta)
      .def_readwrite("absolute_tolerance", &FitOptions::absolute_tolerance)
      .def_readwrite("sparse", &FitOptions::sparse)
      .def_readwrite("zero_cutoff", &FitOptions::zero_cutoff)
      .def_readwrite("verbose", &FitOptions::verbose)
      .def_readwrite("posterior_policy", &FitOptions::posterior_policy)
      .def_readwrite("progress_callback", &PythonFitOptions::progress)
      .def_readwrite("posterior_callback", &PythonFitOptions::posterior)
      .def_readwrite("error_callback", &PythonFitOptions::error);

  py::class_<vctk::Iteration>(module, "Iteration")
      .def_readonly("pass_index", &vctk::Iteration::pass)
      .def_readonly("components", &vctk::Iteration::components)
      .def_readonly("objective", &vctk::Iteration::objective);

  py::class_<FitDiagnostics>(module, "FitDiagnostics",
                             "Training objective and work counters.")
      .def_readonly("objective", &FitDiagnostics::objective)
      .def_readonly("posterior_policy", &FitDiagnostics::posterior_policy)
      .def_readonly("converged", &FitDiagnostics::converged)
      .def_readonly("iterations", &FitDiagnostics::iterations)
      .def_readonly("accepted_splits", &FitDiagnostics::accepted_splits)
      .def_readonly("rejected_splits", &FitDiagnostics::rejected_splits)
      .def_readonly("pruned_components", &FitDiagnostics::pruned_components)
      .def_readonly("peak_threads", &FitDiagnostics::peak_threads)
      .def_readonly("effective_counts", &FitDiagnostics::effective_counts)
      .def_readonly("parameter_counts", &FitDiagnostics::parameter_counts)
      .def_readonly("expected_log_weights",
                    &FitDiagnostics::expected_log_weights)
      .def_readonly("history", &FitDiagnostics::history);

  py::class_<GaussianFit>(module, "FitResult",
                          "A fitted model and its training assignments.")
      .def_readonly("model", &GaussianFit::model)
      .def_readonly("responsibilities", &GaussianFit::responsibilities)
      .def_readonly("diagnostics", &GaussianFit::diagnostics)
      .def_property_readonly("objective", [](const GaussianFit &fit) {
        return fit.diagnostics.objective;
      });

  module.def("fit_vdp", &fit_vdp, py::arg("samples"),
             py::arg("options") = PythonFitOptions{}, py::kw_only(),
             py::arg("weights") = std::vector<double>{},
             py::arg("covariances") = std::vector<Eigen::MatrixXd>{},
             py::arg("initial") = py::none(),
             "Fit an N by D matrix. Optionally supply N frequencies, N by D by "
             "D conditional "
             "covariances or an N by K initial responsibility matrix.");
  module.def("fit_dgmm", &fit_dgmm, py::arg("samples"),
             py::arg("options") = PythonFitOptions{}, py::kw_only(),
             py::arg("weights") = std::vector<double>{},
             py::arg("initial") = py::none(),
             "Fit a diagonal Gaussian mixture to N by D point observations. "
             "Optionally supply N frequencies or N by K initial assignments.");
}
