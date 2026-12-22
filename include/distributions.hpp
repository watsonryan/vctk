/**
 * @file distributions.hpp
 * @brief Variational mixture weights and conjugate component distributions.
 * @author Watson
 */
#pragma once

#include <Eigen/Core>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

/// @brief Conjugate posteriors for component parameters and mixture weights.
namespace distributions {

inline constexpr double BETAPRIOR = 1.0; ///< Prior precision multiplier for a Gaussian mean.
inline constexpr double NUPRIOR = 1.0; ///< Prior degrees of freedom for diagonal precisions.
inline constexpr double ALPHA1PRIOR = 1.0; ///< First beta shape and default Dirichlet pseudocount.
inline constexpr double ALPHA2PRIOR = 1.0; ///< Second beta shape for the unused stick fraction.
inline constexpr double APRIOR = 1.0; ///< Prior gamma shape for an exponential rate.

using ArrayXb =
    Eigen::Array<bool, Eigen::Dynamic, 1>; ///< Split membership by row.
using Index = Eigen::Index; ///< Eigen index for rows and components.

namespace detail {
/// @brief Check the observation and covariance contract before fitting.
/// @param X Nonempty finite N×D observation matrix.
/// @param covariance N finite, exactly symmetric D×D matrices.
/// @throws std::invalid_argument For invalid data or any negative computed
/// eigenvalue. No clipping or numerical tolerance is applied.
void validate_sample_covariance(Eigen::Ref<const Eigen::MatrixXd> X,
                                const std::vector<Eigen::MatrixXd> &covariance);
} // namespace detail

/// @brief Common posterior interface for mixture weights.
class WeightDist {
public:
  /// @brief Copy the effective counts.
  WeightDist(const WeightDist &) = default;
  /// @brief Replace the effective counts by copy.
  WeightDist &operator=(const WeightDist &) = default;
  /// @brief Move the effective counts.
  WeightDist(WeightDist &&) = default;
  /// @brief Replace the effective counts by move.
  WeightDist &operator=(WeightDist &&) = default;
  virtual ~WeightDist() = default;

  /// @brief Update from finite nonnegative effective counts, one per component.
  virtual void update(const Eigen::ArrayXd &Nk) = 0;

  /// @brief Expected log mixture weights, indexed by component.
  [[nodiscard]] virtual const Eigen::ArrayXd &Elogweight() const noexcept = 0;

  /// @brief Effective counts from the most recent update.
  [[nodiscard]] const Eigen::ArrayXd &getNk() const noexcept { return Nk_; }

  /// @brief KL divergence from the posterior to the weight prior.
  [[nodiscard]] virtual double fenergy() const = 0;

protected:
  /// @brief Initialize one component with zero effective mass.
  WeightDist() : Nk_(Eigen::ArrayXd::Zero(1)) {}

  Eigen::ArrayXd Nk_; ///< Effective masses in component order.
};

// ═════════════════════════════════════════════════════════════════════════════
// 2. Stick‑Breaking / Dirichlet‑family weight distributions
// ═════════════════════════════════════════════════════════════════════════════
/// @brief Beta-distributed sticks in descending count order.
class StickBreak : public WeightDist {
public:
  /// @brief Use unit beta parameters for each stick.
  StickBreak();
  /// @brief Use a positive first beta parameter for each stick.
  explicit StickBreak(double concentration);

  void update(const Eigen::ArrayXd &Nk) override;
  [[nodiscard]] const Eigen::ArrayXd &Elogweight() const noexcept override {
    return E_logpi_;
  }
  [[nodiscard]] double fenergy() const override;

protected:
  // prior
  double alpha1_p_{ALPHA1PRIOR}; ///< Prior beta shape for allocated mass.
  double alpha2_p_{ALPHA2PRIOR}; ///< Prior beta shape for remaining mass.
  double F_p_{0.0}; ///< Log beta function at the prior shapes.

  // posterior
  Eigen::ArrayXd alpha1_; ///< Posterior allocated-mass shapes.
  Eigen::ArrayXd alpha2_; ///< Posterior remaining-mass shapes.
  Eigen::ArrayXd E_logv_; ///< Expected log stick fraction.
  Eigen::ArrayXd E_lognv_; ///< Expected log residual fraction.
  Eigen::ArrayXd E_logpi_; ///< Expected log mixture probabilities.

  std::vector<std::pair<int, double>> ordvec_; ///< Component indices and masses in stick order.

  /// @brief Cache the contribution of the common beta prior.
  void prior_fcalc() noexcept;
  /// @brief Compute the KL term for stick k excluding the common prior constant.
  [[nodiscard]] double stick_energy(Index k) const;
};

/// @brief Truncated stick-breaking posterior with a final remainder.
class GDirichlet final : public StickBreak {
public:
  using StickBreak::StickBreak; // inherit ctors
  void update(const Eigen::ArrayXd &Nk) override;
  double fenergy() const override;
};

/// @brief Symmetric Dirichlet prior over the active labels.
class Dirichlet final : public WeightDist {
public:
  /// @brief Use one pseudocount per component.
  Dirichlet();
  /// @brief Use alpha positive pseudocounts per component.
  explicit Dirichlet(double alpha);

  void update(const Eigen::ArrayXd &Nk) override;
  [[nodiscard]] const Eigen::ArrayXd &Elogweight() const noexcept override {
    return E_logpi_;
  }
  [[nodiscard]] double fenergy() const override;

private:
  // prior
  double alpha_p_{ALPHA1PRIOR};

  // posterior
  Eigen::ArrayXd alpha_;
  Eigen::ArrayXd E_logpi_; ///< Expected log mixture probabilities.
};

// ═════════════════════════════════════════════════════════════════════════════
// 3. Cluster‑parameter base class
// ═════════════════════════════════════════════════════════════════════════════
/// @brief Conjugate posterior with additive observation statistics.
class ClusterDist {
public:
  /// @brief Copy the component dimensions, scale and mass.
  ClusterDist(const ClusterDist &) = default;
  /// @brief Replace the component dimensions, scale and mass by copy.
  ClusterDist &operator=(const ClusterDist &) = default;
  /// @brief Move the component dimensions, scale and mass.
  ClusterDist(ClusterDist &&) = default;
  /// @brief Replace the component dimensions, scale and mass by move.
  ClusterDist &operator=(ClusterDist &&) = default;
  virtual ~ClusterDist() = default;

  /// @brief Accumulate a batch of observations with nonnegative
  /// responsibilities.
  virtual void addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
                      Eigen::Ref<const Eigen::MatrixXd> X) = 0;
  /// @brief Compute the posterior from all accumulated batches.
  virtual void update() = 0;
  /// @brief Restore the prior and discard accumulated observations.
  virtual void clearobs() = 0;

  /// @brief Expected log likelihood for each observation.
  [[nodiscard]] virtual Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const = 0;
  /// @brief KL divergence from the component posterior to its prior.
  [[nodiscard]] virtual double fenergy() const = 0;

  /// @brief Partition observations for a trial cluster split.
  [[nodiscard]] virtual ArrayXb
  splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const = 0;

  /// @brief Effective observation count used by the current posterior.
  [[nodiscard]] double getN() const noexcept { return N_; }
  /// @brief Prior scale provided when constructing this component.
  [[nodiscard]] double getprior() const noexcept { return prior_; }

protected:
  /// @brief Set the prior scale and feature count with no observed mass.
  ClusterDist(double prior, std::size_t D) : D_(D), prior_(prior) {}

  std::size_t D_; ///< Number of observed features.
  double prior_; ///< Caller-supplied prior scale.
  double N_{0.0}; ///< Accumulated responsibility mass.
};

// ═════════════════════════════════════════════════════════════════════════════
// 4. Concrete cluster distributions
// ═════════════════════════════════════════════════════════════════════════════
/// @brief Full Gaussian component with a normal-Wishart posterior.
class GaussWish final : public ClusterDist {
public:
  /// @brief Initialize a D-dimensional isotropic prior with variance scale
  /// clustwidth.
  GaussWish(double clustwidth, std::size_t D);

  void addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
              Eigen::Ref<const Eigen::MatrixXd> X) override;
  void update() override;
  void clearobs() override;
  [[nodiscard]] Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const override;
  [[nodiscard]] ArrayXb
  splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const override;
  [[nodiscard]] double fenergy() const override;

  /// @brief Posterior mean of the Gaussian location.
  [[nodiscard]] const Eigen::RowVectorXd &getmean() const noexcept {
    return m_;
  }
  /// @brief Validate and accumulate a batch of uncertain observations.
  /// @param qZk One nonnegative responsibility per row.
  /// @param X Nonempty finite matrix of observation means.
  /// @param covariance One symmetric positive-semidefinite matrix per row.
  /// @throws std::invalid_argument For invalid data, before changing
  /// statistics.
  void addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
              Eigen::Ref<const Eigen::MatrixXd> X,
              const std::vector<Eigen::MatrixXd> &covariance);
  /// @brief Validate uncertain observations and integrate the expected
  /// quadratic.
  /// @param X Nonempty finite matrix of observation means.
  /// @param covariance One symmetric positive-semidefinite matrix per row.
  /// @throws std::invalid_argument For invalid observations or covariance.
  [[nodiscard]] Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> X,
           const std::vector<Eigen::MatrixXd> &covariance) const;

  /// @brief Accumulate a previously validated batch without repeating spectral
  /// checks.
  /// @pre X and covariances are already validated. A typed empty span denotes
  /// point data. Bare braces instead select the checked vector overload.
  template <class T, std::size_t Extent>
    requires std::convertible_to<std::span<T, Extent>,
                                 std::span<const Eigen::MatrixXd>>
  void addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
              Eigen::Ref<const Eigen::MatrixXd> X,
              std::span<T, Extent> covariances) {
    addobs_validated(qZk, X, covariances);
  }
  /// @brief Score a previously validated batch without repeating spectral
  /// checks.
  /// @pre X and covariances are already validated. A typed empty span denotes
  /// point data.
  template <class T, std::size_t Extent>
    requires std::convertible_to<std::span<T, Extent>,
                                 std::span<const Eigen::MatrixXd>>
  [[nodiscard]] Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> X,
           std::span<T, Extent> covariances) const {
    return eloglike_validated(X, covariances);
  }

  /// @brief Inverse of the posterior mean precision, W^{-1}/nu.
  [[nodiscard]] Eigen::MatrixXd inverse_expected_precision() const {
    return iW_ / nu_;
  }
  /// @brief Compatibility accessor for inverse_expected_precision().
  [[nodiscard]] Eigen::MatrixXd getcov() const {
    return inverse_expected_precision();
  }
  /// @brief Posterior mean of the covariance, W^{-1}/(nu - D - 1).
  /// @throws std::domain_error If nu <= D + 1.
  [[nodiscard]] Eigen::MatrixXd expected_covariance() const;
  /// @brief Covariance of a future observation, integrating over the unknown
  /// mean.
  /// @throws std::domain_error If nu <= D + 1.
  [[nodiscard]] Eigen::MatrixXd predictive_covariance() const;

private:
  void addobs_validated(Eigen::Ref<const Eigen::VectorXd> qZk,
                        Eigen::Ref<const Eigen::MatrixXd> X,
                        std::span<const Eigen::MatrixXd> covariances);
  [[nodiscard]] Eigen::VectorXd
  eloglike_validated(Eigen::Ref<const Eigen::MatrixXd> X,
                     std::span<const Eigen::MatrixXd> covariances) const;

  // priors
  double nu_p_;
  double beta_p_;
  Eigen::RowVectorXd m_p_;
  Eigen::MatrixXd iW_p_;
  double logdW_p_{0.0};
  double psi_p_{};
  double F_p_{0.0}; ///< Log beta function at the prior shapes.

  // posteriors
  double nu_;
  double beta_;
  Eigen::RowVectorXd m_;
  Eigen::MatrixXd iW_;
  Eigen::MatrixXd
      lower_; ///< Cached lower Cholesky factor of the inverse scale.
  double logdW_{0.0};
  double psi_{};
  double log_gamma_{};

  // sufficient stats
  double N_s_{0.0};
  Eigen::RowVectorXd sample_mean_;
  Eigen::MatrixXd scatter_;
};

/// @brief Independent normal-gamma posteriors for each feature.
class NormGamma final : public ClusterDist {
public:
  /// @brief Initialize independent normal-gamma priors with variance scale
  /// clustwidth.
  NormGamma(double clustwidth, std::size_t D);

  void addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
              Eigen::Ref<const Eigen::MatrixXd> X) override;
  void update() override;
  void clearobs() override;
  [[nodiscard]] Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const override;
  [[nodiscard]] ArrayXb
  splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const override;
  [[nodiscard]] double fenergy() const override;

  /// @brief Posterior mean of the Gaussian location.
  [[nodiscard]] const Eigen::RowVectorXd &getmean() const noexcept {
    return m_;
  }
  /// @brief Diagonal of the inverse posterior mean precision, rate/shape.
  [[nodiscard]] Eigen::RowVectorXd inverse_expected_precision() const {
    return L_ / nu_;
  }
  /// @brief Compatibility accessor for inverse_expected_precision().
  [[nodiscard]] Eigen::RowVectorXd getcov() const {
    return inverse_expected_precision();
  }
  /// @brief Posterior mean variances, rate/(shape - 1).
  /// @throws std::domain_error If the posterior shape is at most one.
  [[nodiscard]] Eigen::RowVectorXd expected_covariance() const;
  /// @brief Predictive variances after integrating over the unknown mean.
  /// @throws std::domain_error If the posterior shape is at most one.
  [[nodiscard]] Eigen::RowVectorXd predictive_covariance() const;

private:
  // priors
  double nu_p_;
  double beta_p_;
  Eigen::RowVectorXd m_p_;
  Eigen::RowVectorXd L_p_;
  double logL_p_{0.0};

  // posteriors
  double nu_;
  double beta_;
  Eigen::RowVectorXd m_;
  Eigen::RowVectorXd L_;
  double logL_{0.0};

  // sufficient stats
  double N_s_{0.0};
  Eigen::RowVectorXd sample_mean_;
  Eigen::RowVectorXd scatter_;
};

/// @brief Independent exponential likelihoods with gamma rate priors.
class ExpGamma final : public ClusterDist {
public:
  /// @brief Initialize independent gamma priors with rate parameter obsmag.
  ExpGamma(double obsmag, std::size_t D);

  void addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
              Eigen::Ref<const Eigen::MatrixXd> X) override;
  void update() override;
  void clearobs() override;
  [[nodiscard]] Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const override;
  [[nodiscard]] ArrayXb
  splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const override;
  /// @brief Partition observations above the frequency-weighted mean projection.
  /// @param X Selected nonnegative observations, one per row.
  /// @param frequencies Positive row frequencies, or empty for equal weights.
  [[nodiscard]] ArrayXb splitobs(Eigen::Ref<const Eigen::MatrixXd> X,
                                 std::span<const double> frequencies) const;
  [[nodiscard]] double fenergy() const override;

  /// @brief Posterior mean of each exponential rate.
  [[nodiscard]] Eigen::RowVectorXd getrate() const { return a_ * ib_; }

private:
  // priors
  double a_p_;
  double b_p_;

  // posteriors
  double a_;
  Eigen::RowVectorXd ib_;
  double logb_{0.0};

  // sufficient stats
  double N_s_{0.0};
  Eigen::RowVectorXd x_s_;
};

} // namespace distributions
