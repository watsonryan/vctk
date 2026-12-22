/**
 * @file comutils.hpp
 * @brief Indexing and ordering for variational cluster splits.
 * @author Watson
 */
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <concepts>
#include <initializer_list>
#include <ranges>
#include <span>
#include <vector>

/// @brief Observation selection and ordering for proposed cluster splits.
namespace comutils {

/// @brief Boolean mask with one entry per observation.
using ArrayXb = Eigen::Array<bool, Eigen::Dynamic, 1>;

/**
 * @brief  Information required for greedy cluster‑split ordering.
 *
 * Apply the following ordering rules.
 * 1. Prefer clusters with *fewer* previous failed splits (`tally`).
 * 2. If tied, prefer clusters that contribute *more* free energy (`Fk`).
 */
struct GreedOrder {
  int k{0};       ///< Cluster index
  int tally{0};   ///< Number of failed splits
  double Fk{0.0}; ///< Approximate free‑energy contribution

  /// @brief Compare split priority, resolving equal tallies by energy.
  [[nodiscard]] constexpr bool
  operator<(const GreedOrder &other) const noexcept {
    return (tally == other.tally) ? (Fk > other.Fk) : (tally < other.tally);
  }
};

/// @brief Compare split priorities using the historical free function.
[[nodiscard]] inline constexpr bool greedcomp(const GreedOrder &lhs,
                                              const GreedOrder &rhs) noexcept {
  return lhs < rhs;
}

/** Locate indices of `true` and `false` entries in the order encountered. */
void arrfind(const ArrayXb &expression, Eigen::ArrayXi &indtrue,
             Eigen::ArrayXi &indfalse);

/** Partition observations `X` by logical mask `Xpart`.
 *
 * @return  *M × 1* array mapping the rows in `Xk` back to their positions in
 *          the original `X`.
 */
[[nodiscard]] Eigen::ArrayXi partobs(Eigen::Ref<const Eigen::MatrixXd> X,
                                     const ArrayXb &Xpart, Eigen::MatrixXd &Xk);

/// @brief Copy rows from an explicit covariance batch in the order of partobs.
/// @throws std::out_of_range If any requested row is missing.
[[nodiscard]] std::vector<Eigen::MatrixXd>
subset_covariances(const std::vector<Eigen::MatrixXd> &covariances,
                   const Eigen::ArrayXi &map);

/// @brief Treat a braced list, including {}, as an explicit covariance batch.
/// @throws std::out_of_range If any requested row is missing.
[[nodiscard]] std::vector<Eigen::MatrixXd>
subset_covariances(std::initializer_list<Eigen::MatrixXd> covariances,
                   const Eigen::ArrayXi &map);

/// @brief Select an optional covariance batch for a split proposal.
/// @param covariances One matrix per original row, or an empty span for points.
/// @param map Source row numbers returned by partobs.
/// @throws std::out_of_range If a nonempty batch lacks a requested row.
[[nodiscard]] std::vector<Eigen::MatrixXd>
subset_covariances(std::span<const Eigen::MatrixXd> covariances,
                   const Eigen::ArrayXi &map);

/** @brief Augment assignment matrix `qZ` with a new split column.
 *
 * @throws std::invalid_argument  on shape mismatch.
 * @throws std::out_of_range      on invalid cluster/map indices.
 * @return *(N × (K + 1))* assignment probability matrix.
 */
[[nodiscard]] Eigen::MatrixXd auglabels(Eigen::Index k,
                                        const Eigen::ArrayXi &map,
                                        const ArrayXb &Zsplit,
                                        const Eigen::MatrixXd &qZ);

/**
 * @brief Checks if any cluster in the given range is empty or contains only one
 * element.
 *
 * This function iterates over the provided range of clusters and returns true
 * if at least one cluster has a size less than or equal to 1, as determined by
 * the `getN()` member function of the cluster.
 *
 * @tparam Range A type that models `std::ranges::input_range` whose value type
 * provides a `getN()` method returning a value convertible to `std::size_t`.
 * @param clusters The range of cluster objects to check.
 * @return true if any cluster in the range is empty or contains only one
 * element; false otherwise.
 */
template <std::ranges::input_range Range>
  requires requires(const std::ranges::range_value_t<Range> &c) {
    { c.getN() } -> std::convertible_to<std::size_t>;
  }
[[nodiscard]] constexpr bool anyempty(const Range &clusters) {
  return std::ranges::any_of(clusters,
                             [](const auto &c) { return c.getN() <= 1; });
}

} // namespace comutils
