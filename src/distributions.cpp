/**
 * @file distributions.cpp
 * @brief Variational mixture weights and conjugate component distributions.
 * @author Watson
 */
#include "distributions.hpp"
#include "probutils.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace distributions {
namespace {

using probutils::digamma;
using probutils::eigpower;

/// @brief Cache the multivariate gamma and digamma sums at a posterior update.
[[nodiscard]] std::pair<double, double> wishart_sums(double nu, Index dims) {
  double psi = 0.;
  double log_gamma = 0.;
  for (Index j = 0; j < dims; ++j) {
    const double shape = .5 * (nu - static_cast<double>(j));
    psi += digamma(shape);
    log_gamma += std::lgamma(shape);
  }
  return {psi, log_gamma};
}

constexpr auto obsdesc = [](const std::pair<int, double> &a,
                            const std::pair<int, double> &b) noexcept {
  return a.second == b.second ? a.first < b.first : a.second > b.second;
};

void throw_if_non_finite(double value, const char *name) {
  if (!std::isfinite(value))
    throw std::runtime_error(std::string(name) + " is non-finite");
}

template <typename Derived>
void throw_if_non_finite_mat(const Eigen::MatrixBase<Derived> &m,
                             const char *name) {
  if (!m.allFinite())
    throw std::runtime_error(std::string(name) + " contains non-finite values");
}

/// @brief Bound temporary storage to a tile of observations per active worker.
constexpr Index kTileRows = 512;

void check_shapes(Eigen::Ref<const Eigen::MatrixXd> X,
                  std::span<const Eigen::MatrixXd> covariances) {
  if (covariances.empty())
    return;
  if (covariances.size() != static_cast<std::size_t>(X.rows()))
    throw std::invalid_argument(
        "GaussWish: one covariance required per observation");
  for (const auto &c : covariances) {
    if (c.rows() != X.cols() || c.cols() != X.cols())
      throw std::invalid_argument("GaussWish: covariance dimension mismatch");
  }
}

/// @brief Center on a high-weight sample before reducing large-offset
/// observations.
Eigen::RowVectorXd batch_mean(Eigen::Ref<const Eigen::VectorXd> weights,
                              Eigen::Ref<const Eigen::MatrixXd> X,
                              double mass) {
  Index anchor;
  weights.maxCoeff(&anchor);
  Eigen::RowVectorXd mean = X.row(anchor);
  for (Index j = 0; j < X.cols(); ++j)
    mean(j) += ((X.col(j).array() - mean(j)) * weights.array()).sum() / mass;
  return mean;
}

double batch_mass(Eigen::Ref<const Eigen::VectorXd> weights) {
  const double mass = weights.sum();
  if (!std::isfinite(mass) || (weights.array() < 0.).any())
    throw std::invalid_argument("Invalid observation weights");
  return mass;
}

} // namespace

// ═════════════════════════════════════════════════════════════════════════════
//  Stick‑Breaking weight distribution
// ═════════════════════════════════════════════════════════════════════════════
StickBreak::StickBreak() { prior_fcalc(); }

StickBreak::StickBreak(double concentration) {
  if (!std::isfinite(concentration) || concentration <= 0.0)
    throw std::invalid_argument("StickBreak: concentration must be > 0");

  alpha1_p_ = concentration;
  alpha1_ = Eigen::ArrayXd::Constant(1, concentration);
  prior_fcalc();
}

void StickBreak::prior_fcalc() noexcept {
  F_p_ = std::lgamma(alpha1_p_) + std::lgamma(alpha2_p_) -
         std::lgamma(alpha1_p_ + alpha2_p_);
}

void StickBreak::update(const Eigen::ArrayXd &Nk) { update_sticks(Nk, false); }

void StickBreak::update_sticks(const Eigen::ArrayXd &Nk, bool historical) {
  const Index K = Nk.size();

  if (!Nk.allFinite() || (Nk < 0.).any())
    throw std::invalid_argument(
        "StickBreak: counts must be finite and nonnegative");
  Nk_ = Nk;
  alpha1_.resize(K);
  alpha1_ = alpha1_p_ + Nk;
  alpha2_.resize(K);
  E_logv_.resize(K);
  E_lognv_.resize(K);
  E_logpi_.resize(K);
  ordvec_.assign(K, {-1, -1});

  for (Index k = 0; k < K; ++k) {
    ordvec_[k] = {static_cast<int>(k), Nk(k)};
  }
  std::ranges::sort(ordvec_, obsdesc);

  if (historical) {
    const double total = Nk.sum();
    double prefix = 0.;
    for (const auto &[idx, count] : ordvec_) {
      prefix += count;
      alpha2_(idx) = alpha2_p_ + (total - prefix);
    }
  } else {
    // Sum the tail directly to preserve small components at large sample
    // masses.
    double tail = 0.;
    for (const auto &[idx, count] : ordvec_ | std::views::reverse) {
      alpha2_(idx) = alpha2_p_ + tail;
      tail += count;
    }
  }
  double cumE_lognv = 0.0;
  for (const auto &[idx, count] : ordvec_) {
    const double psi_sum = digamma(alpha1_(idx) + alpha2_(idx));
    E_logv_(idx) = digamma(alpha1_(idx)) - psi_sum;
    E_lognv_(idx) = digamma(alpha2_(idx)) - psi_sum;

    E_logpi_(idx) = E_logv_(idx) + cumE_lognv;
    cumE_lognv += E_lognv_(idx);
  }
}

double StickBreak::stick_energy(Index k) const {
  return std::lgamma(alpha1_(k) + alpha2_(k)) - std::lgamma(alpha1_(k)) -
         std::lgamma(alpha2_(k)) + (alpha1_(k) - alpha1_p_) * E_logv_(k) +
         (alpha2_(k) - alpha2_p_) * E_lognv_(k);
}

double StickBreak::fenergy() const {
  double sum = E_logpi_.size() * F_p_;
  for (Index k = 0; k < E_logpi_.size(); ++k)
    sum += stick_energy(k);
  return sum;
}

// ── Generalised Dirichlet (truncated stick) ──────────────────────────────────
void GDirichlet::update(const Eigen::ArrayXd &Nk) {
  StickBreak::update(Nk);
  if (ordvec_.empty())
    throw std::invalid_argument("GDirichlet::update: Nk must be non-empty");

  // The final stick absorbs the remainder even when several counts tie.
  const int smallest = ordvec_.back().first;

  E_logpi_(smallest) -= E_logv_(smallest);
  E_logv_(smallest) = 0.0;
  E_lognv_(smallest) = 0.0; // undefined; set 0 for numerical stability
}

double GDirichlet::fenergy() const {
  double sum = 0.;
  for (std::size_t i = 1; i < ordvec_.size(); ++i)
    sum += F_p_ + stick_energy(ordvec_[i - 1].first);
  return sum;
}

// ── Dirichlet weight distribution ────────────────────────────────────────────
Dirichlet::Dirichlet() = default;

Dirichlet::Dirichlet(double alpha) {
  if (!std::isfinite(alpha) || alpha <= 0.0)
    throw std::invalid_argument("Dirichlet: alpha must be > 0");
  alpha_p_ = alpha;
  alpha_ = Eigen::ArrayXd::Constant(1, alpha);
}

void Dirichlet::update(const Eigen::ArrayXd &Nk) {
  const Index K = Nk.size();
  if (!Nk.allFinite() || (Nk < 0.).any())
    throw std::invalid_argument(
        "Dirichlet: counts must be finite and nonnegative");
  Nk_ = Nk;
  alpha_.resize(K);
  alpha_ = alpha_p_ + Nk;
  E_logpi_.resize(K);
  E_logpi_ = alpha_.unaryExpr([](double x) { return digamma(x); }) -
             digamma(alpha_.sum());
}

double Dirichlet::fenergy() const {
  const Index K = E_logpi_.size();
  if (K == 0)
    return 0.;
  double sum = std::lgamma(alpha_.sum()) - std::lgamma(K * alpha_p_) +
               K * std::lgamma(alpha_p_);
  for (Index k = 0; k < K; ++k)
    sum += (alpha_(k) - alpha_p_) * E_logpi_(k) - std::lgamma(alpha_(k));
  return sum;
}

// ═════════════════════════════════════════════════════════════════════════════
//  Gaussian‑Wishart cluster
// ═════════════════════════════════════════════════════════════════════════════
GaussWish::GaussWish(double clustwidth, std::size_t D)
    : ClusterDist(clustwidth, D), nu_p_(static_cast<double>(D)),
      beta_p_(BETAPRIOR), m_p_(Eigen::RowVectorXd::Zero(D)) {
  if (D == 0)
    throw std::invalid_argument("GaussWish: D must be > 0");
  if (!std::isfinite(clustwidth) || clustwidth <= 0.0)
    throw std::invalid_argument("GaussWish: clustwidth must be > 0");

  iW_p_ = nu_p_ * prior_ * Eigen::MatrixXd::Identity(D, D);
  logdW_p_ = -nu_p_ * std::log(nu_p_ * prior_);
  throw_if_non_finite(logdW_p_, "GaussWish prior log determinant");
  std::tie(psi_p_, F_p_) = wishart_sums(nu_p_, D);
  clearobs();
}

void detail::validate_sample_covariance(
    Eigen::Ref<const Eigen::MatrixXd> X,
    const std::vector<Eigen::MatrixXd> &covariance) {
  if (X.rows() == 0 || X.cols() == 0 || !X.allFinite())
    throw std::invalid_argument(
        "uncertain observations must be nonempty and finite");
  if (covariance.size() != static_cast<std::size_t>(X.rows()))
    throw std::invalid_argument("uncertainty row count mismatch");
  for (const auto &c : covariance) {
    if (c.rows() != X.cols() || c.cols() != X.cols() || !c.allFinite())
      throw std::invalid_argument("invalid uncertainty shape or values");
    if ((c.array() != c.transpose().array()).any())
      throw std::invalid_argument("uncertainty must be symmetric");
    // Preserve the original full eigensolve and exact sign test. Changing
    // the decomposition can change the decision near a zero eigenvalue.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(c);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite() ||
        eig.eigenvalues().minCoeff() < 0.0)
      throw std::invalid_argument("uncertainty must be positive semidefinite");
  }
}

void GaussWish::addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
                       Eigen::Ref<const Eigen::MatrixXd> X) {
  addobs_validated(qZk, X, {});
}

void GaussWish::addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
                       Eigen::Ref<const Eigen::MatrixXd> X,
                       const std::vector<Eigen::MatrixXd> &covariance) {
  detail::validate_sample_covariance(X, covariance);
  if (qZk.rows() != X.rows() || !qZk.allFinite() || (qZk.array() < 0).any())
    throw std::invalid_argument("invalid uncertainty responsibilities");
  addobs_validated(qZk, X, covariance);
}

void GaussWish::addobs_validated(Eigen::Ref<const Eigen::VectorXd> qZk,
                                 Eigen::Ref<const Eigen::MatrixXd> X,
                                 std::span<const Eigen::MatrixXd> covariances) {
  if (X.cols() != static_cast<Index>(D_) || qZk.rows() != X.rows())
    throw std::invalid_argument("GaussWish::addobs: dimension mismatch");
  check_shapes(X, covariances);
  const double mass = batch_mass(qZk);
  if (mass == 0.)
    return;
  const auto mean = batch_mean(qZk, X, mass);
  Eigen::MatrixXd tile(std::min(kTileRows, X.rows()), X.cols());
  Eigen::VectorXd sqrt_weight(tile.rows());
  for (Index i = 0; i < X.rows(); i += kTileRows) {
    const Index count = std::min(kTileRows, X.rows() - i);
    auto centered = tile.topRows(count);
    sqrt_weight.head(count) = qZk.segment(i, count).array().sqrt();
    centered = (X.middleRows(i, count).rowwise() - mean).array().colwise() *
               sqrt_weight.head(count).array();
    scatter_.selfadjointView<Eigen::Lower>().rankUpdate(centered.transpose());
  }
  for (std::size_t i = 0; i < covariances.size(); ++i)
    scatter_.noalias() += qZk(static_cast<Index>(i)) * covariances[i];

  // Parallel-axis correction for batches accumulated with distinct centers.
  if (N_s_ == 0.) {
    sample_mean_ = mean;
  } else {
    const Eigen::RowVectorXd delta = mean - sample_mean_;
    const double fraction = mass / (mass + N_s_);
    scatter_.selfadjointView<Eigen::Lower>().rankUpdate(delta.transpose(),
                                                        N_s_ * fraction);
    sample_mean_ += fraction * delta;
  }
  N_s_ += mass;
}

void GaussWish::update() {
  N_ = N_s_;
  nu_ = nu_p_ + N_;
  beta_ = beta_p_ + N_;
  m_ = (beta_p_ / beta_) * m_p_ + (N_ / beta_) * sample_mean_;
  const Eigen::RowVectorXd diff = sample_mean_ - m_p_;
  iW_ = scatter_.selfadjointView<Eigen::Lower>();
  iW_ += iW_p_;
  iW_.noalias() += (beta_p_ * N_ / beta_) * diff.transpose() * diff;
  lower_ = iW_;
  Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> factor(lower_);
  if (factor.info() != Eigen::Success)
    throw std::runtime_error(
        "GaussWish: inverse scale is not positive definite");
  logdW_ = -2. * lower_.diagonal().array().log().sum();
  std::tie(psi_, log_gamma_) = wishart_sums(nu_, D_);

  throw_if_non_finite(N_, "GaussWish::N_");
  throw_if_non_finite(nu_, "GaussWish::nu_");
  throw_if_non_finite(beta_, "GaussWish::beta_");
  throw_if_non_finite(logdW_, "GaussWish::logdW_");
  throw_if_non_finite_mat(m_, "GaussWish::m_");
  throw_if_non_finite_mat(iW_, "GaussWish::iW_");
}

void GaussWish::clearobs() {
  nu_ = nu_p_;
  beta_ = beta_p_;
  m_ = m_p_;
  iW_ = iW_p_;
  logdW_ = logdW_p_;
  psi_ = psi_p_;
  log_gamma_ = F_p_;

  lower_ = iW_p_.diagonal().cwiseSqrt().asDiagonal();
  N_ = N_s_ = 0.;
  sample_mean_.setZero(D_);
  scatter_.setZero(D_, D_);
}

Eigen::MatrixXd GaussWish::expected_covariance() const {
  const double dof = nu_ - static_cast<double>(D_) - 1.;
  if (dof <= 0.)
    throw std::domain_error(
        "GaussWish: expected covariance requires nu > D + 1");
  return iW_ / dof;
}

Eigen::MatrixXd GaussWish::predictive_covariance() const {
  return (1. + 1. / beta_) * expected_covariance();
}

Eigen::VectorXd GaussWish::Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const {
  return eloglike_validated(X, {});
}

Eigen::VectorXd
GaussWish::Eloglike(Eigen::Ref<const Eigen::MatrixXd> X,
                    const std::vector<Eigen::MatrixXd> &covariance) const {
  detail::validate_sample_covariance(X, covariance);
  return eloglike_validated(X, covariance);
}

Eigen::VectorXd GaussWish::eloglike_validated(
    Eigen::Ref<const Eigen::MatrixXd> X,
    std::span<const Eigen::MatrixXd> covariances) const {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("GaussWish::Eloglike: dimension mismatch");
  check_shapes(X, covariances);

  const double const_term =
      0.5 * (psi_ + logdW_ - D_ * (1.0 / beta_ + std::log(std::numbers::pi)));
  Eigen::VectorXd result = probutils::mahaldist_from_cholesky(X, m_, lower_);
  result.array() = const_term - .5 * nu_ * result.array();
  if (!covariances.empty()) {
    const auto lower = lower_.triangularView<Eigen::Lower>();
    // One precision matrix per component gives O(D²) trace work per row.
    const Eigen::MatrixXd whitening =
        lower.solve(Eigen::MatrixXd::Identity(D_, D_));
    const Eigen::MatrixXd precision = nu_ * whitening.transpose() * whitening;
    if (precision.allFinite()) {
      for (Index i = 0; i < X.rows(); ++i)
        result(i) -=
            .5 * precision.cwiseProduct(covariances[static_cast<std::size_t>(i)])
                     .sum();
    } else {
      // At tiny scales the precision may overflow even though its product
      // with the observation covariance is finite. Solve before scaling.
      Eigen::MatrixXd product(D_, D_);
      for (Index i = 0; i < X.rows(); ++i) {
        product = covariances[static_cast<std::size_t>(i)];
        lower.solveInPlace(product);
        lower.transpose().solveInPlace(product);
        result(i) -= .5 * nu_ * product.trace();
      }
    }
  }
  return result;
}

ArrayXb GaussWish::splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const {
  return split_projections(X).array() >= 0;
}

Eigen::VectorXd
GaussWish::split_projections(Eigen::Ref<const Eigen::MatrixXd> X) const {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("GaussWish::splitobs: dimension mismatch");

  Eigen::VectorXd eigvec;
  (void)eigpower(iW_, eigvec); // principal eigenvector
  return (X.rowwise() - m_) * eigvec;
}

double GaussWish::fenergy() const {
  if (N_ == 0.)
    return 0.;
  const auto lower = lower_.triangularView<Eigen::Lower>();
  // The prior inverse scale is isotropic, so the trace uses just one triangular
  // solve.
  const double trace =
      iW_p_(0, 0) *
      lower.solve(Eigen::MatrixXd::Identity(D_, D_)).squaredNorm();
  const double distance = lower.solve((m_ - m_p_).transpose()).squaredNorm();
  return F_p_ +
         (D_ * (beta_p_ / beta_ - 1.0 - nu_ - std::log(beta_p_ / beta_)) +
          nu_ * (trace + beta_p_ * distance) + nu_p_ * (logdW_p_ - logdW_) +
          N_ * psi_) *
             0.5 -
         log_gamma_;
}

// ═════════════════════════════════════════════════════════════════════════════
//  Normal‑Gamma cluster
// ═════════════════════════════════════════════════════════════════════════════
NormGamma::NormGamma(double clustwidth, std::size_t D)
    : ClusterDist(clustwidth, D), nu_p_(NUPRIOR), beta_p_(BETAPRIOR),
      m_p_(Eigen::RowVectorXd::Zero(D)) {
  if (D == 0)
    throw std::invalid_argument("NormGamma: D must be > 0");
  if (!std::isfinite(clustwidth) || clustwidth <= 0.0)
    throw std::invalid_argument("NormGamma: clustwidth must be > 0");

  L_p_ = nu_p_ * prior_ * Eigen::RowVectorXd::Ones(D);
  logL_p_ = L_p_.array().log().sum();
  clearobs();
}

void NormGamma::addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
                       Eigen::Ref<const Eigen::MatrixXd> X) {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("NormGamma::addobs: dimension mismatch");
  if (qZk.rows() != X.rows())
    throw std::invalid_argument("NormGamma::addobs: length mismatch");

  const double mass = batch_mass(qZk);
  if (mass == 0.)
    return;
  const auto mean = batch_mean(qZk, X, mass);
  for (Index j = 0; j < X.cols(); ++j)
    scatter_(j) += ((X.col(j).array() - mean(j)).square() * qZk.array()).sum();
  if (N_s_ == 0.) {
    sample_mean_ = mean;
  } else {
    const Eigen::RowVectorXd delta = mean - sample_mean_;
    const double fraction = mass / (mass + N_s_);
    scatter_.array() += N_s_ * fraction * delta.array().square();
    sample_mean_ += fraction * delta;
  }
  N_s_ += mass;
}

void NormGamma::update() {
  N_ = N_s_;
  beta_ = beta_p_ + N_;
  nu_ = nu_p_ + 0.5 * N_;
  m_ = (beta_p_ / beta_) * m_p_ + (N_ / beta_) * sample_mean_;
  L_ = L_p_ + 0.5 * scatter_ +
       (beta_p_ * N_ / (2 * beta_)) *
           (sample_mean_ - m_p_).array().square().matrix();

  if ((L_.array() <= 0).any())
    throw std::invalid_argument("NormGamma: variance collapsed to ≤ 0");

  logL_ = L_.array().log().sum();
  throw_if_non_finite(N_, "NormGamma::N_");
  throw_if_non_finite(nu_, "NormGamma::nu_");
  throw_if_non_finite(beta_, "NormGamma::beta_");
  throw_if_non_finite(logL_, "NormGamma::logL_");
  throw_if_non_finite_mat(m_, "NormGamma::m_");
  throw_if_non_finite_mat(L_, "NormGamma::L_");
}

void NormGamma::clearobs() {
  nu_ = nu_p_;
  beta_ = beta_p_;
  m_ = m_p_;
  L_ = L_p_;
  logL_ = logL_p_;

  N_ = N_s_ = 0.;
  sample_mean_.setZero(D_);
  scatter_.setZero(D_);
}

Eigen::RowVectorXd NormGamma::expected_covariance() const {
  if (nu_ <= 1.)
    throw std::domain_error(
        "NormGamma: expected covariance requires shape > 1");
  return L_ / (nu_ - 1.);
}

Eigen::RowVectorXd NormGamma::predictive_covariance() const {
  return (1. + 1. / beta_) * expected_covariance();
}

Eigen::VectorXd NormGamma::Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("NormGamma::Eloglike: dimension mismatch");
  const double log2pi = std::log(2.0 * std::numbers::pi);
  const double base = .5 * (D_ * (digamma(nu_) - log2pi - 1.0 / beta_) - logL_);
  Eigen::VectorXd result = Eigen::VectorXd::Constant(X.rows(), base);
  for (Index j = 0; j < X.cols(); ++j)
    result.array() -= (.5 * nu_ / L_(j)) * (X.col(j).array() - m_(j)).square();
  return result;
}

ArrayXb NormGamma::splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("NormGamma::splitobs: dimension mismatch");

  Index idx;
  L_.maxCoeff(&idx);
  return (X.col(idx).array() - m_(idx)) >= 0;
}

double NormGamma::fenergy() const {
  Eigen::VectorXd invL = L_.cwiseInverse().transpose();
  return D_ * (std::lgamma(nu_p_) - std::lgamma(nu_) + N_ * digamma(nu_) * 0.5 -
               nu_) +
         0.5 * D_ *
             (std::log(beta_) - std::log(beta_p_) - 1.0 + beta_p_ / beta_) +
         (beta_p_ * nu_ * 0.5) * (m_ - m_p_).array().square().matrix() * invL +
         nu_p_ * (logL_ - logL_p_) + nu_ * L_p_ * invL;
}

// ═════════════════════════════════════════════════════════════════════════════
//  Exponential‑Gamma cluster
// ═════════════════════════════════════════════════════════════════════════════
ExpGamma::ExpGamma(double obsmag, std::size_t D)
    : ClusterDist(obsmag, D), a_p_(APRIOR), b_p_(obsmag) {
  if (D == 0)
    throw std::invalid_argument("ExpGamma: D must be > 0");
  if (!std::isfinite(obsmag) || obsmag <= 0.0)
    throw std::invalid_argument("ExpGamma: obsmag must be > 0");
  clearobs();
}

void ExpGamma::addobs(Eigen::Ref<const Eigen::VectorXd> qZk,
                      Eigen::Ref<const Eigen::MatrixXd> X) {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("ExpGamma::addobs: dimension mismatch");
  if (qZk.rows() != X.rows())
    throw std::invalid_argument("ExpGamma::addobs: length mismatch");

  N_s_ += qZk.sum();
  x_s_ += qZk.transpose() * X;
}

void ExpGamma::update() {
  N_ = N_s_;
  a_ = a_p_ + N_;
  ib_ = (b_p_ + x_s_.array()).inverse().matrix();
  logb_ = -ib_.array().log().sum();
  throw_if_non_finite(N_, "ExpGamma::N_");
  throw_if_non_finite(a_, "ExpGamma::a_");
  throw_if_non_finite(logb_, "ExpGamma::logb_");
  throw_if_non_finite_mat(ib_, "ExpGamma::ib_");
  // Both factors may be finite even when their product overflows.
  const auto rates = a_ * ib_.array();
  if (!rates.isFinite().all() || (rates <= 0.).any())
    throw std::runtime_error("Exponential rates must be positive and finite");
}

void ExpGamma::clearobs() {
  a_ = a_p_;
  ib_ = Eigen::RowVectorXd::Constant(D_, 1.0 / b_p_);
  logb_ = D_ * std::log(b_p_);

  N_ = N_s_ = 0.0;
  x_s_ = Eigen::RowVectorXd::Zero(D_);
}

Eigen::VectorXd ExpGamma::Eloglike(Eigen::Ref<const Eigen::MatrixXd> X) const {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("ExpGamma::Eloglike: dimension mismatch");

  return D_ * digamma(a_) - logb_ - (a_ * X * ib_.transpose()).array();
}

ArrayXb ExpGamma::splitobs(Eigen::Ref<const Eigen::MatrixXd> X) const {
  return splitobs(X, {});
}

ArrayXb ExpGamma::splitobs(Eigen::Ref<const Eigen::MatrixXd> X,
                          std::span<const double> frequencies) const {
  if (X.cols() != static_cast<Index>(D_))
    throw std::invalid_argument("ExpGamma::splitobs: dimension mismatch");
  if (X.rows() == 0)
    throw std::invalid_argument("ExpGamma::splitobs: empty batch");
  const Eigen::ArrayXd proj = X * (a_ * ib_).transpose();
  if (frequencies.empty())
    return proj > proj.mean();
  if (frequencies.size() != static_cast<std::size_t>(X.rows()))
    throw std::invalid_argument("ExpGamma::splitobs: frequency length mismatch");
  const Eigen::Map<const Eigen::ArrayXd> weights(frequencies.data(), X.rows());
  const double total = weights.sum();
  if (!std::isfinite(total) || (weights <= 0.).any())
    throw std::invalid_argument("ExpGamma::splitobs: invalid frequencies");
  return proj > ((weights / total) * proj).sum();
}

double ExpGamma::fenergy() const {
  return D_ * ((a_ - a_p_) * digamma(a_) - a_ - a_p_ * std::log(b_p_) -
               std::lgamma(a_) + std::lgamma(a_p_)) +
         b_p_ * a_ * ib_.sum() + a_p_ * logb_;
}

} // namespace distributions
