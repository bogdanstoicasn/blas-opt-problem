/*
 * Tema 2 ASC
 * 2025 Spring
 */
#include "utils.h"
#include <string.h>

#define CHUNK_SIZE 8

/**
 * Uses: register variables, blocking for cache locality, pointer optimization
 * and some unrolling and prefetching
 */
double* my_solver(int N, double *A, double *B, double *x) {
    // block size for cache optimization
    const int BLOCK_SIZE = 32; // based on xeon cache line size
    
    // dimnension of the matrices and vectors
    register int dim = N;
    
    // alloc memory for matrices and vectors
    double *C = (double*)malloc(dim * dim * sizeof(double));
    double *D = (double*)malloc(dim * dim * sizeof(double));
    double *y = (double*)malloc(dim * sizeof(double));
    double *temp_x = (double*)malloc(dim * sizeof(double));

    if (!C || !D || !y || !temp_x) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }

    // C = B * A^T using blocking for cache optimization
    {
        register double *C_ptr = C;
        register double *C_end = C + dim * dim;
        while (C_ptr < C_end) {
            *C_ptr++ = 0.0;
        }
    }
    
    // block-based matrix multiplication for C = B * A^T
    for (register int bi = 0; bi < dim; bi += BLOCK_SIZE) {
        for (register int bj = 0; bj < dim; bj += BLOCK_SIZE) {
            for (register int bk = 0; bk < dim; bk += BLOCK_SIZE) {
                // 1 block
                register int i_end = (bi + BLOCK_SIZE < dim) ? bi + BLOCK_SIZE : dim;
                register int j_end = (bj + BLOCK_SIZE < dim) ? bj + BLOCK_SIZE : dim;
                register int k_end = (bk + BLOCK_SIZE < dim) ? bk + BLOCK_SIZE : dim;
                
                for (register int i = bi; i < i_end; i++) {
                    for (register int j = bj; j < j_end; j++) {
                        register double sum = C[i * dim + j];
                        
                        // block with register optimization
                        register double *B_ptr = B + i * dim + bk;
                        register double *A_ptr = A + j * dim + bk;
                        
                        for (register int k = bk; k < k_end; k++) {
                            sum += (*B_ptr++) * (*A_ptr++);
                        }
                        
                        C[i * dim + j] = sum;
                    }
                }
            }
        }
    }
    
    // D = C^T * A
    {
        register double *D_ptr = D;
        register double *D_end = D + dim * dim;
        while (D_ptr < D_end) {
            *D_ptr++ = 0.0;
        }
    }
    
    // block-based matrix multiplication for D = C^T * A
    for (register int bi = 0; bi < dim; bi += BLOCK_SIZE) {
        for (register int bj = 0; bj < dim; bj += BLOCK_SIZE) {
            for (register int bk = 0; bk < dim; bk += BLOCK_SIZE) {
                // 1 block
                register int i_end = (bi + BLOCK_SIZE < dim) ? bi + BLOCK_SIZE : dim;
                register int j_end = (bj + BLOCK_SIZE < dim) ? bj + BLOCK_SIZE : dim;
                register int k_end = (bk + BLOCK_SIZE < dim) ? bk + BLOCK_SIZE : dim;
                
                for (register int i = bi; i < i_end; i++) {
                    for (register int j = bj; j < j_end; j++) {
                        register double sum = D[i * dim + j];
                        
                        for (register int k = bk; k < k_end; k++) {
                            // C^T[i][k] = C[k][i]
                            sum += C[k * dim + i] * A[k * dim + j];
                        }
                        
                        D[i * dim + j] = sum;
                    }
                }
            }
        }
    }
    
    // main iteration loop with cache optimizations
    for (register int iter = 0; iter < N; iter++) {
        // y = C^T * x with register optimizations
        for (register int i = 0; i < dim; i++) {
            register double sum = 0.0;
            register const double *x_ptr = x;
            
            // elements in chunks for better cache use
            for (register int j = 0; j < dim; j += CHUNK_SIZE) {
                register int chunk_end = (j + CHUNK_SIZE < dim) ? j + CHUNK_SIZE : dim;
                
                // 1 chunk
                for (register int k = j; k < chunk_end; k++) {
                    // C^T[i][jj] = C[jj][i]
                    sum += C[k * dim + i] * x_ptr[k];
                }
            }
            
            y[i] = sum;
        }
        
        // x = C * y with register optimizations
        for (register int i = 0; i < dim; i++) {
            register double sum = 0.0;
            register const double *C_row = C + i * dim;
            register const double *y_ptr = y;
            
            // chunks for better cache use
            for (register int j = 0; j < dim; j += CHUNK_SIZE) {
                register int chunk_end = (j + CHUNK_SIZE < dim) ? j + CHUNK_SIZE : dim;
                
                // 1 chunk
                for (register int k = j; k < chunk_end; k++) {
                    sum += C_row[k] * y_ptr[k];
                }
            }
            
            temp_x[i] = sum;
        }
        
        // copy go brrr (register for speed) and chunks
        {
            register double *dst = x;
            register double *src = temp_x;
            register double *end = x + dim;
            
            // Copy in chunks of CHUNK_SIZE doubles
            while (dst + CHUNK_SIZE <= end) {
                register double v0 = src[0];
                register double v1 = src[1];
                register double v2 = src[2];
                register double v3 = src[3];
                register double v4 = src[4];
                register double v5 = src[5];
                register double v6 = src[6];
                register double v7 = src[7];
                
                dst[0] = v0;
                dst[1] = v1;
                dst[2] = v2;
                dst[3] = v3;
                dst[4] = v4;
                dst[5] = v5;
                dst[6] = v6;
                dst[7] = v7;
                
                dst += CHUNK_SIZE;
                src += CHUNK_SIZE;
            }
            
            // remaining elements
            while (dst < end) {
                *dst++ = *src++;
            }
        }
    }
    
    // y = D * x with register optimizations
    for (register int i = 0; i < dim; i++) {
        register double sum = 0.0;
        register const double *D_row = D + i * dim;
        register const double *x_ptr = x;
        
        // chunks for better cache use
        for (register int j = 0; j < dim; j += CHUNK_SIZE) {
            register int chunk_end = (j + CHUNK_SIZE < dim) ? j + CHUNK_SIZE : dim;
            
            // 1 chunk
            for (register int k = j; k < chunk_end; k++) {
                sum += D_row[k] * x_ptr[k];
            }
        }
        
        y[i] = sum;
    }
    
    // free memory
    free(C);
    free(D);
    free(temp_x);
    
    return y;
}
