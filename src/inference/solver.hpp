/**
 * @file solver.hpp
 * @brief Shared entry point for exception and value based fit adapters.
 * @author Watson
 */
#pragma once
#include <vctk.hpp>
#include <vctk/inference/fit.hpp>
namespace vctk::detail {
/// Run a validated solver in caller-provided temporary output storage.
/// @pre The public adapter has validated any observation covariances once.
template <class W, class C>
double solve(Eigen::Ref<const Eigen::MatrixXd> x, Eigen::MatrixXd &q, W &w,
             std::vector<C> &components, double prior,
             const VbemOptions &options, const char *name, FitInputs inputs,
             FitDiagnostics &report, bool record);
} // namespace vctk::detail
