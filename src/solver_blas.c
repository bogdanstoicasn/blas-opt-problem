/*
 * Tema 2 ASC
 * 2024 Spring
 */
#include "utils.h"
#include <cblas.h>
#include <stdlib.h>
#include <string.h>

/*
 * Highly optimized matrix solver implementation
 * Uses: BLAS library for matrix operations
*/
double* my_solver(int N, double *A, double *B, double *x) {
    // Alocare memorie
    double *C = (double*) malloc(N * N * sizeof(double));
    double *Ct = (double*) malloc(N * N * sizeof(double));
    double *D = (double*) malloc(N * N * sizeof(double));
    double *x_curr = (double*) malloc(N * sizeof(double));
    double *y = (double*) malloc(N * sizeof(double));
    double *temp = (double*) malloc(N * sizeof(double));

    if (!C || !Ct || !D || !x_curr || !y || !temp) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }

    // copy x in x_curr
    memcpy(x_curr, x, N * sizeof(double));

    // C = B * Aᵗ
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, N, N, 1.0, B, N, A, N, 0.0, C, N);

    // Ct = A * Bᵗ
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, N, N, 1.0, A, N, B, N, 0.0, Ct, N);

    // D = Ct * A
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, N, N, 1.0, Ct, N, A, N, 0.0, D, N);

    // computationally expensive part
    for (int i = 0; i < N; ++i) {
        // y = Ct * x
        cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N,
                    1.0, Ct, N, x_curr, 1, 0.0, y, 1);

        // x = C * y
        cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N,
                    1.0, C, N, y, 1, 0.0, temp, 1);

        memcpy(x_curr, temp, N * sizeof(double));
    }

    // y = D * x
    cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N,
                1.0, D, N, x_curr, 1, 0.0, y, 1);

    // free memory
    free(C);
    free(Ct);
    free(D);
    free(x_curr);
    free(temp);

    return y;
}


