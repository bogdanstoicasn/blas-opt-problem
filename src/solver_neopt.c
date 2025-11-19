/*
 * Tema 2 ASC
 * 2025 Spring
 */
#include "utils.h"
#include <string.h>

/*
 * Add your unoptimized implementation here
 */
double* my_solver(int N, double *A, double *B, double *x) {
    int i, j, k;

    // memory allocation
    double *At = (double*) malloc(N * N * sizeof(double));
    double *C = (double*) malloc(N * N * sizeof(double));
    double *Ct = (double*) malloc(N * N * sizeof(double));
    double *D = (double*) malloc(N * N * sizeof(double));
    double *x_curr = (double*) malloc(N * sizeof(double));
    double *y = (double*) malloc(N * sizeof(double));
    double *temp = (double*) malloc(N * sizeof(double));

    if (!At || !C || !Ct || !D || !x_curr || !y || !temp) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }

    // copy x în x_curr
    memcpy(x_curr, x, N * sizeof(double));

    // transpose A
    for (i = 0; i < N; ++i)
        for (j = 0; j < N; ++j)
            At[j * N + i] = A[i * N + j];

    // C = B * At
    for (i = 0; i < N; ++i)
        for (j = 0; j < N; ++j) {
            C[i * N + j] = 0;
            for (k = 0; k < N; ++k)
                C[i * N + j] += B[i * N + k] * At[k * N + j];
        }

    // transpose C
    for (i = 0; i < N; ++i)
        for (j = 0; j < N; ++j)
            Ct[j * N + i] = C[i * N + j];

    // D = Ct * A
    for (i = 0; i < N; ++i)
        for (j = 0; j < N; ++j) {
            D[i * N + j] = 0;
            for (k = 0; k < N; ++k)
                D[i * N + j] += Ct[i * N + k] * A[k * N + j];
        }

    // the main loop, here we do the computationally expensive part
    for (int iter = 0; iter < N; ++iter) {
        // y = Ct * x
        for (i = 0; i < N; ++i) {
            y[i] = 0;
            for (j = 0; j < N; ++j)
                y[i] += Ct[i * N + j] * x_curr[j];
        }

        // x = C * y
        for (i = 0; i < N; ++i) {
            temp[i] = 0;
            for (j = 0; j < N; ++j)
                temp[i] += C[i * N + j] * y[j];
        }

        // copy temp în x_curr
        memcpy(x_curr, temp, N * sizeof(double));
    }

    // y = D * x
    for (i = 0; i < N; ++i) {
        y[i] = 0;
        for (j = 0; j < N; ++j)
            y[i] += D[i * N + j] * x_curr[j];
    }

    // free memory
    free(At);
    free(C);
    free(Ct);
    free(D);
    free(x_curr);
    free(temp);

    return y;
}
