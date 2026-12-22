/**
 * @file comutils.cpp
 * @brief Indexing and ordering for variational cluster splits.
 * @author Watson
 */
#include "comutils.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace comutils {

using Eigen::ArrayXi;
using Eigen::MatrixXd;
using Index = Eigen::Index;

/// @brief Keep the integer row maps representable on 64-bit Eigen builds.
static void check_size(Index size) {
  if (size > std::numeric_limits<int>::max())
    throw std::length_error("row map exceeds integer index range");
}

void arrfind(const ArrayXb &expression, ArrayXi &indtrue, ArrayXi &indfalse) {
  check_size(expression.size());
  const auto count = expression.count();
  indtrue.resize(count);
  indfalse.resize(expression.size() - count);
  Index yes = 0, no = 0;
  for (int i = 0; i < expression.size(); ++i) {
    if (expression(i))
      indtrue(yes++) = i;
    else
      indfalse(no++) = i;
  }
}

[[nodiscard]] ArrayXi partobs(Eigen::Ref<const MatrixXd> X,
                              const ArrayXb &Xpart, MatrixXd &Xk) {
  if (Xpart.size() != X.rows())
    throw std::invalid_argument("partobs: Xpart size must equal X.rows()");

  check_size(X.rows());
  ArrayXi pidx(Xpart.count());
  Index cursor = 0;
  for (int i = 0; i < Xpart.size(); ++i)
    if (Xpart(i))
      pidx(cursor++) = i;

  // Column-major gather also permits in-place partitioning into Xk.
  MatrixXd selected(pidx.size(), X.cols());
  for (Index col = 0; col < X.cols(); ++col)
    for (Index row = 0; row < pidx.size(); ++row)
      selected(row, col) = X(pidx(row), col);
  Xk = std::move(selected);
  return pidx;
}

static std::vector<MatrixXd> select_rows(std::span<const MatrixXd> covariances,
                                         const ArrayXi &map) {
  std::vector<MatrixXd> selected;
  selected.reserve(static_cast<std::size_t>(map.size()));
  for (const int row : map) {
    if (row < 0 || static_cast<std::size_t>(row) >= covariances.size())
      throw std::out_of_range("subset_covariances: invalid observation index");
    selected.push_back(covariances[static_cast<std::size_t>(row)]);
  }
  return selected;
}

std::vector<MatrixXd>
subset_covariances(const std::vector<MatrixXd> &covariances,
                   const ArrayXi &map) {
  return select_rows(covariances, map);
}

std::vector<MatrixXd>
subset_covariances(std::initializer_list<MatrixXd> covariances,
                   const ArrayXi &map) {
  return select_rows(covariances, map);
}

std::vector<MatrixXd> subset_covariances(std::span<const MatrixXd> covariances,
                                         const ArrayXi &map) {
  if (covariances.empty())
    return {};
  return select_rows(covariances, map);
}

[[nodiscard]] MatrixXd auglabels(const Index k, const ArrayXi &map,
                                 const ArrayXb &Zsplit, const MatrixXd &qZ) {
  if (Zsplit.size() != map.size())
    throw std::invalid_argument("map and Zsplit must be the same size");

  const Index K = qZ.cols();
  if (K <= 0)
    throw std::invalid_argument("qZ must have at least one column");
  if (k < 0 || k >= K)
    throw std::out_of_range("k must index an existing qZ column");

  MatrixXd qZaug(qZ.rows(), K + 1);
  qZaug.leftCols(K) = qZ;
  qZaug.col(K).setZero();

  for (Index i = 0; i < map.size(); ++i) {
    const Index row = map(i);
    if (row < 0 || row >= qZaug.rows())
      throw std::out_of_range("map contains row index outside qZ");
    if (Zsplit(i)) {
      qZaug(row, K) = qZ(row, k);
      qZaug(row, k) = 0.0;
    }
  }

  return qZaug;
}

} // namespace comutils
