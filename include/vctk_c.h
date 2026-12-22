/**
 * @file vctk_c.h
 * @brief C interface to stick-breaking Gaussian clustering with caller-owned
 * storage.
 * @author Watson
 */
#ifndef VCTK_C_H
#define VCTK_C_H

#ifdef __cplusplus
extern "C" {
#endif

/// @brief Return status of a C fit.
typedef enum vctk_status_code {
  VCTK_STATUS_OK = 0,               ///< Successful fit.
  VCTK_STATUS_INVALID_ARGUMENT = 1, ///< Invalid data or solver settings.
  VCTK_STATUS_RUNTIME_ERROR = 2,    ///< Numerical failure.
  VCTK_STATUS_UNKNOWN_ERROR = 3,    ///< Unexpected exception.
  VCTK_STATUS_BAD_PARAMETER = 4 ///< Missing pointer or insufficient capacity.
} vctk_status_code;

/// @brief C fit controls. Initialize with vctk_default_options().
typedef struct vctk_vbem_options_c {
  int max_vbem_iters;           ///< Positive limit or -1.
  int split_refine_iters;       ///< Local refinement budget.
  int max_clusters;             ///< Component limit or -1.
  int n_threads;                ///< Worker limit or zero for automatic.
  int min_split_cluster_obs;    ///< Minimum mass to split.
  int min_split_partition_obs;  ///< Minimum distinct rows per side.
  double converge;              ///< Relative convergence tolerance.
  double fenergy_delta;         ///< Relative increase allowance.
  double zero_cutoff;           ///< Sparse activation threshold.
  double prune_zero_cutoff;     ///< Component retention threshold.
  double min_split_improvement; ///< Relative gain required for a split.
  int deterministic;            ///< Nonzero forces serial execution.
  int sparse;                   ///< Nonzero enables sparse updates.
} vctk_vbem_options_c;

/// @brief Return initialized options matching the C++ terminal fit.
vctk_vbem_options_c vctk_default_options(void);

/// @brief Fit n by d finite row-major points and report zero-based labels.
/// @param x_row_major Pointer to n*d input doubles.
/// @param n Positive number of observations.
/// @param d Positive number of features.
/// @param opts Initialized settings.
/// @param labels_out Output buffer for n labels on success.
/// @param labels_len Buffer capacity in integers.
/// @param n_clusters_out Retained component count on success.
/// @param free_energy_out Free energy before terminal pruning.
/// @param error_message_out Optional NUL-terminated message on failure.
/// @param error_message_capacity Message capacity in bytes including
/// terminator.
/// @return A vctk_status_code. Exceptions are translated inside the boundary.
int vctk_learn_vdp_labels(const double *x_row_major, int n, int d,
                          const vctk_vbem_options_c *opts, int *labels_out,
                          int labels_len, int *n_clusters_out,
                          double *free_energy_out, char *error_message_out,
                          int error_message_capacity);

#ifdef __cplusplus
}
#endif

#endif // VCTK_C_H
