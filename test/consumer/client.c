/**
 * @file client.c
 * @brief Fit a single component through the installed C interface.
 * @author Watson
 */
#include <vctk_c.h>

#include <math.h>
#include <stdio.h>

/// Check status, objective and zero-based labels from a C99 translation unit.
int main(void) {
  const double points[] = {-1.0, 0.0, 1.0};
  const vctk_vbem_options_c options = {.max_vbem_iters = 10,
                                       .split_refine_iters = 2,
                                       .max_clusters = 1,
                                       .n_threads = 1,
                                       .converge = 1e-5,
                                       .fenergy_delta = 1e-6,
                                       .zero_cutoff = 0.1,
                                       .prune_zero_cutoff = 0.1,
                                       .deterministic = 1};
  int labels[3] = {-1, -1, -1};
  int count = 0;
  double objective = NAN;
  char message[256] = {0};
  const int status =
      vctk_learn_vdp_labels(points, 3, 1, &options, labels, 3, &count,
                            &objective, message, sizeof message);
  if (status != VCTK_STATUS_OK) {
    fprintf(stderr, "VCTK fit failed (%d): %s\n", status, message);
    return 1;
  }
  return count != 1 || !isfinite(objective) || labels[0] || labels[1] ||
         labels[2];
}
