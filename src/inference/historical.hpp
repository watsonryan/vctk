/**
 * @file historical.hpp
 * @brief Private policies for replaying serial VDP fits on exact observations.
 * @author Watson
 */
#pragma once
#include <distributions.hpp>

namespace vctk::detail {
/// @brief Compute remaining mass by subtracting each prefix from the total.
struct HistoricalSticks final : distributions::StickBreak {
  void update(const Eigen::ArrayXd &counts) override {
    update_sticks(counts, true);
  }
};

/// @brief Raw-moment Gaussian posterior used only by the archived VDP policy.
/// The common solver supplies one complete batch per M step.
class HistoricalGaussian {
public:
  HistoricalGaussian(double width, Eigen::Index dimensions);
  void clearobs();
  void addobs(Eigen::Ref<const Eigen::VectorXd> q,
              Eigen::Ref<const Eigen::MatrixXd> x);
  void update();
  [[nodiscard]] Eigen::VectorXd
  Eloglike(Eigen::Ref<const Eigen::MatrixXd> x) const;
  [[nodiscard]] distributions::ArrayXb
  splitobs(Eigen::Ref<const Eigen::MatrixXd> x) const;
  [[nodiscard]] double fenergy() const;
  [[nodiscard]] double getN() const { return count_; }
  [[nodiscard]] const Eigen::RowVectorXd &getmean() const { return mean_; }
  [[nodiscard]] Eigen::MatrixXd inverse_expected_precision() const {
    return scale_ / nu_;
  }
  [[nodiscard]] Eigen::MatrixXd getcov() const {
    return inverse_expected_precision();
  }

private:
  Eigen::MatrixXd prior_, scale_;
  Eigen::RowVectorXd mean_;
  double count_{}, nu_{}, beta_{}, log_det_{}, psi_{};
};
} // namespace vctk::detail
