/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rv_sparse.h"

static int failures = 0;

static void check_case(const char *name, rvsp_backend_t backend, int32_t m,
                       int32_t k, int32_t n, int32_t *arp, int32_t *aci,
                       double *av, int32_t annz, int32_t *brp, int32_t *bci,
                       double *bv, int32_t bnnz, int expect_nnz,
                       int expect_nan) {
  rvsp_csr_matrix_t A = {0}, B = {0}, C = {0};
  rvsp_status_t st =
      rvsp_csr_create(&A, m, k, annz, arp, aci, av, RVSP_DTYPE_FP64);
  if (st != RVSP_SUCCESS) {
    printf("FAIL %s: rvsp_csr_create(A) returned %d\n", name, (int)st);
    failures++;
    return;
  }
  st = rvsp_csr_create(&B, k, n, bnnz, brp, bci, bv, RVSP_DTYPE_FP64);
  if (st != RVSP_SUCCESS) {
    printf("FAIL %s: rvsp_csr_create(B) returned %d\n", name, (int)st);
    failures++;
    rvsp_csr_destroy(&A);
    return;
  }

  rvsp_spgemm_options_t opts = {backend, RVSP_DTYPE_FP64, RVSP_DTYPE_FP64};
  st = rvsp_spgemm_csr(&A, &B, &C, &opts);
  if (st != RVSP_SUCCESS) {
    printf("FAIL %s: rvsp_spgemm_csr returned %d\n", name, (int)st);
    failures++;
    rvsp_csr_destroy(&A);
    rvsp_csr_destroy(&B);
    return;
  }

  int ok = 1;
  if (C.nnz != expect_nnz) {
    ok = 0;
  }
  if (expect_nan) {
    if (C.nnz <= 0 || !isnan(((double *)C.values)[0])) {
      ok = 0;
    }
  }

  printf("%s %s: nnz=%d expect_nnz=%d first=%s\n", ok ? "PASS" : "FAIL", name,
         C.nnz, expect_nnz,
         (C.nnz > 0) ? ((isnan(((double *)C.values)[0])) ? "nan" : "not-nan")
                     : "none");
  if (!ok) {
    failures++;
  }

  rvsp_csr_destroy(&A);
  rvsp_csr_destroy(&B);
  rvsp_csr_destroy(&C);
}

int main(void) {
  int32_t arp1[2] = {0, 1}, aci1[1] = {0};
  double av1[1] = {0.0};

  int32_t brp1[2] = {0, 1}, bci1[1] = {0};
  double bv_inf[1] = {INFINITY}, bv_nan[1] = {NAN};

  int32_t arp2[2] = {0, 2}, aci2[2] = {0, 1};
  double av2[2] = {0.0, 1.0};

  int32_t brp2[3] = {0, 1, 2}, bci2[2] = {0, 0};
  double bv2[2] = {INFINITY, 5.0};

  check_case("0*Inf scalar", RVSP_BACKEND_SCALAR, 1, 1, 1, arp1, aci1, av1, 1,
             brp1, bci1, bv_inf, 1, 1, 1);
  check_case("0*Inf rvv", RVSP_BACKEND_RVV_INTRINSICS, 1, 1, 1, arp1, aci1, av1,
             1, brp1, bci1, bv_inf, 1, 1, 1);
  check_case("0*NaN scalar", RVSP_BACKEND_SCALAR, 1, 1, 1, arp1, aci1, av1, 1,
             brp1, bci1, bv_nan, 1, 1, 1);
  check_case("0*NaN rvv", RVSP_BACKEND_RVV_INTRINSICS, 1, 1, 1, arp1, aci1, av1,
             1, brp1, bci1, bv_nan, 1, 1, 1);
  check_case("0*Inf+5 scalar", RVSP_BACKEND_SCALAR, 1, 2, 1, arp2, aci2, av2, 2,
             brp2, bci2, bv2, 2, 1, 1);
  check_case("0*Inf+5 rvv", RVSP_BACKEND_RVV_INTRINSICS, 1, 2, 1, arp2, aci2,
             av2, 2, brp2, bci2, bv2, 2, 1, 1);

  /* b_nnz >= 256: exercises the RVV indexed-fast path, not the scalar
   * fallback in accumulate_f64_row_rvv_or_scalar. One row of B with
   * 256 entries, all column 0, the first value Inf. */
  {
    int32_t bnnz = 256;
    int32_t *brp = malloc(2 * sizeof(int32_t));
    int32_t *bci = malloc((size_t)bnnz * sizeof(int32_t));
    double *bv = malloc((size_t)bnnz * sizeof(double));
    if (brp == NULL || bci == NULL || bv == NULL) {
      printf("FAIL b_nnz=256: allocation\n");
      failures++;
    } else {
      brp[0] = 0;
      brp[1] = bnnz;
      for (int32_t i = 0; i < bnnz; i++) {
        bci[i] = 0;
        bv[i] = 0.0;
      }
      bv[0] = INFINITY;
      check_case("0*Inf b_nnz=256 scalar", RVSP_BACKEND_SCALAR, 1, 1, 1, arp1,
                 aci1, av1, 1, brp, bci, bv, bnnz, 1, 1);
      check_case("0*Inf b_nnz=256 rvv", RVSP_BACKEND_RVV_INTRINSICS, 1, 1, 1,
                 arp1, aci1, av1, 1, brp, bci, bv, bnnz, 1, 1);
    }
    free(brp);
    free(bci);
    free(bv);
  }

  if (failures != 0) {
    printf("test_spgemm_csr_f64_special_values: FAIL (%d failures)\n",
           failures);
    return EXIT_FAILURE;
  }
  printf("test_spgemm_csr_f64_special_values: PASS\n");
  return EXIT_SUCCESS;
}
