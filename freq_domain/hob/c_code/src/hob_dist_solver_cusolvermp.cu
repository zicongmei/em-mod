#ifdef EM_ENABLE_MPI

#include "hob_dist_solver.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <mpi.h>
#include <nccl.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if EM_USE_FLOAT
#define HOB_MPI_REAL    MPI_FLOAT
#define HOB_NCCL_REAL   ncclFloat32
#define HOB_CUDA_CTYPE  CUDA_C_32F
#define HOB_CUBLAS_CPLX cuComplex
#define HOB_CUBLAS_TRSM cublasCtrsm
#define HOB_CUBLAS_GEMM cublasCgemm
#else
#define HOB_MPI_REAL    MPI_DOUBLE
#define HOB_NCCL_REAL   ncclFloat64
#define HOB_CUDA_CTYPE  CUDA_C_64F
#define HOB_CUBLAS_CPLX cuDoubleComplex
#define HOB_CUBLAS_TRSM cublasZtrsm
#define HOB_CUBLAS_GEMM cublasZgemm
#endif

struct hob_dist_ctx {
    hob_dist_layout_t lay;
    MPI_Comm comm;
    int device_id;
    cudaStream_t stream;
    ncclComm_t nccl_comm;
    cusolverMpHandle_t mp_handle;
    cusolverMpGrid_t grid;
    cusolverMpMatrixDescriptor_t descA;
    cusolverMpMatrixDescriptor_t descB;

    em_cplx_t *d_Z;
    em_cplx_t *d_B;
    int64_t *d_ipiv;
    int *d_info;

    void *d_work;
    size_t d_ws_bytes;
    void *h_work;
    size_t h_ws_bytes;

    size_t d_ws_getrf;
    size_t h_ws_getrf;
    size_t d_ws_getrs;
    size_t h_ws_getrs;

    size_t *row_glob;
    em_cplx_t *h_b_loc;
    em_cplx_t *h_vec_tmp;
};

static size_t hob_calc_numroc(size_t n, size_t nb, int iproc, int nprocs) {
    size_t nblocks = n / nb;
    size_t rem = n % nb;
    size_t loc = (nblocks / (size_t)nprocs) * nb;
    size_t extra = nblocks % (size_t)nprocs;
    if ((size_t)iproc < extra) {
        loc += nb;
    } else if ((size_t)iproc == extra) {
        loc += rem;
    }
    return loc;
}

extern "C" {

int hob_dist_get_rank_size(int *rank, int *nranks) {
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited) {
        if (rank) *rank = 0;
        if (nranks) *nranks = 1;
        return HOB_OK;
    }
    if (rank) MPI_Comm_rank(MPI_COMM_WORLD, rank);
    if (nranks) MPI_Comm_size(MPI_COMM_WORLD, nranks);
    return HOB_OK;
}

void hob_dist_choose_layout(size_t N, int rank, int nranks,
                            hob_dist_layout_t *layout) {
    memset(layout, 0, sizeof(*layout));
    layout->rank = rank;
    layout->nranks = (nranks > 0) ? nranks : 1;
    layout->N = N;

    int pr = (int)floor(sqrt((double)layout->nranks));
    if (pr < 1) pr = 1;
    while (pr > 1 && (layout->nranks % pr) != 0) {
        --pr;
    }
    int pc = layout->nranks / pr;
    layout->nprow = pr;
    layout->npcol = pc;
    layout->myrow = rank % pr;
    layout->mycol = rank / pr;

    size_t nb = 512;
    if (N < 512) {
        nb = 16;
    } else if (N < 4096) {
        nb = 128;
    } else if (N < 16384) {
        nb = 256;
    }
    layout->mb = nb;
    layout->nb = nb;

    layout->loc_m = hob_calc_numroc(N, nb, layout->myrow, pr);
    layout->loc_n = hob_calc_numroc(N, nb, layout->mycol, pc);
    layout->lld = (layout->loc_m > 0) ? layout->loc_m : 1;
}

void hob_dist_destroy(hob_dist_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->d_work) cudaFree(ctx->d_work);
    if (ctx->d_info) cudaFree(ctx->d_info);
    if (ctx->d_ipiv) cudaFree(ctx->d_ipiv);
    if (ctx->d_B) cudaFree(ctx->d_B);
    if (ctx->d_Z) cudaFree(ctx->d_Z);

    free(ctx->h_work);
    free(ctx->row_glob);
    free(ctx->h_b_loc);
    free(ctx->h_vec_tmp);

    if (ctx->descB) cusolverMpDestroyMatrixDesc(ctx->descB);
    if (ctx->descA) cusolverMpDestroyMatrixDesc(ctx->descA);
    if (ctx->grid) cusolverMpDestroyGrid(ctx->grid);
    if (ctx->mp_handle) cusolverMpDestroy(ctx->mp_handle);
    if (ctx->nccl_comm) ncclCommDestroy(ctx->nccl_comm);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    if (ctx->comm != MPI_COMM_NULL && ctx->comm != MPI_COMM_WORLD) {
        MPI_Comm_free(&ctx->comm);
    }
    free(ctx);
}

int hob_dist_create(const hob_dist_layout_t *layout, int verbose,
                    hob_dist_ctx_t **out_ctx) {
    if (!layout || !out_ctx || layout->N == 0) return HOB_ERR_INVALID_ARG;
    *out_ctx = NULL;

    hob_dist_ctx_t *ctx = (hob_dist_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return HOB_ERR_ALLOC;
    ctx->lay = *layout;
    ctx->comm = MPI_COMM_NULL;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &ctx->comm) != MPI_SUCCESS) {
        free(ctx);
        return HOB_ERR_SOLVER;
    }

    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(ctx->comm, MPI_COMM_TYPE_SHARED, ctx->lay.rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "[hob rank %d] Error: no CUDA device available\n",
                ctx->lay.rank);
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }
    ctx->device_id = local_rank % dev_count;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess ||
        cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    ncclUniqueId nid;
    if (ctx->lay.rank == 0) {
        if (ncclGetUniqueId(&nid) != ncclSuccess) {
            hob_dist_destroy(ctx);
            return HOB_ERR_SOLVER;
        }
    }
    MPI_Bcast(&nid, (int)sizeof(nid), MPI_BYTE, 0, ctx->comm);
    ncclResult_t nrc =
        ncclCommInitRank(&ctx->nccl_comm, ctx->lay.nranks, nid, ctx->lay.rank);
    if (nrc != ncclSuccess) {
        fprintf(stderr, "[hob rank %d] Error: ncclCommInitRank failed (%s)\n",
                ctx->lay.rank, ncclGetErrorString(nrc));
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    if (cusolverMpCreate(&ctx->mp_handle, ctx->device_id, ctx->stream) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateDeviceGrid(ctx->mp_handle, &ctx->grid, ctx->nccl_comm,
                                   ctx->lay.nprow, ctx->lay.npcol,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
            CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "[hob rank %d] Error: cusolverMp init failed\n",
                ctx->lay.rank);
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    int64_t mp_m = cusolverMpNUMROC((int64_t)ctx->lay.N, (int64_t)ctx->lay.mb,
                                    (uint32_t)ctx->lay.myrow, 0,
                                    (uint32_t)ctx->lay.nprow);
    int64_t mp_n = cusolverMpNUMROC((int64_t)ctx->lay.N, (int64_t)ctx->lay.nb,
                                    (uint32_t)ctx->lay.mycol, 0,
                                    (uint32_t)ctx->lay.npcol);
    if ((size_t)mp_m != ctx->lay.loc_m || (size_t)mp_n != ctx->lay.loc_n) {
        fprintf(stderr, "[hob rank %d] Error: NUMROC mismatch\n", ctx->lay.rank);
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    if (cusolverMpCreateMatrixDesc(
            &ctx->descA, ctx->grid, HOB_CUDA_CTYPE,
            (int64_t)ctx->lay.N, (int64_t)ctx->lay.N,
            (int64_t)ctx->lay.mb, (int64_t)ctx->lay.nb,
            0, 0, (int64_t)ctx->lay.lld) != CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateMatrixDesc(
            &ctx->descB, ctx->grid, HOB_CUDA_CTYPE,
            (int64_t)ctx->lay.N, 1,
            (int64_t)ctx->lay.mb, (int64_t)ctx->lay.nb,
            0, 0, (int64_t)ctx->lay.lld) != CUSOLVER_STATUS_SUCCESS) {
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    size_t lm = ctx->lay.loc_m;
    size_t loc_elems = ctx->lay.lld * ctx->lay.loc_n;
    size_t z_bytes = (loc_elems > 0 ? loc_elems : 1) * sizeof(em_cplx_t);
    size_t b_elems = (lm > 0) ? lm : 1;
    size_t ipiv_r = lm + ctx->lay.mb;
    size_t ipiv_c = ctx->lay.loc_n + ctx->lay.nb;
    size_t ipiv_elems = (ipiv_r > ipiv_c) ? ipiv_r : ipiv_c;
    if (ipiv_elems < 1) ipiv_elems = 1;

    ctx->row_glob = (size_t *)malloc(b_elems * sizeof(size_t));
    ctx->h_b_loc = (em_cplx_t *)malloc(b_elems * sizeof(em_cplx_t));
    ctx->h_vec_tmp = (em_cplx_t *)malloc(ctx->lay.N * sizeof(em_cplx_t));
    if (!ctx->row_glob || !ctx->h_b_loc || !ctx->h_vec_tmp) {
        hob_dist_destroy(ctx);
        return HOB_ERR_ALLOC;
    }
    for (size_t lr = 0; lr < lm; ++lr) {
        size_t lblk = lr / ctx->lay.mb;
        size_t off = lr % ctx->lay.mb;
        size_t gblk = lblk * (size_t)ctx->lay.nprow + (size_t)ctx->lay.myrow;
        ctx->row_glob[lr] = gblk * ctx->lay.mb + off;
    }

    if (cudaMalloc(&ctx->d_Z, z_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_B, b_elems * sizeof(em_cplx_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_ipiv, ipiv_elems * sizeof(int64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_info, sizeof(int)) != cudaSuccess) {
        fprintf(stderr,
                "[hob rank %d] Error: cudaMalloc(d_Z=%.1f MiB) failed\n",
                ctx->lay.rank, (double)z_bytes / (1024.0 * 1024.0));
        hob_dist_destroy(ctx);
        return HOB_ERR_ALLOC;
    }

    cusolverStatus_t st1 = cusolverMpGetrf_bufferSize(
        ctx->mp_handle, (int64_t)ctx->lay.N, (int64_t)ctx->lay.N,
        ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, HOB_CUDA_CTYPE,
        &ctx->d_ws_getrf, &ctx->h_ws_getrf);
    cusolverStatus_t st2 = cusolverMpGetrs_bufferSize(
        ctx->mp_handle, CUBLAS_OP_N, (int64_t)ctx->lay.N, 1,
        ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, ctx->d_B, 1, 1, ctx->descB,
        HOB_CUDA_CTYPE, &ctx->d_ws_getrs, &ctx->h_ws_getrs);
    if (st1 != CUSOLVER_STATUS_SUCCESS || st2 != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr,
                "[hob rank %d] Error: cusolverMp bufferSize failed (%d, %d)\n",
                ctx->lay.rank, (int)st1, (int)st2);
        hob_dist_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    ctx->d_ws_bytes =
        (ctx->d_ws_getrf > ctx->d_ws_getrs) ? ctx->d_ws_getrf : ctx->d_ws_getrs;
    ctx->h_ws_bytes =
        (ctx->h_ws_getrf > ctx->h_ws_getrs) ? ctx->h_ws_getrf : ctx->h_ws_getrs;
    if (ctx->d_ws_bytes > 0 &&
        cudaMalloc(&ctx->d_work, ctx->d_ws_bytes) != cudaSuccess) {
        fprintf(stderr,
                "[hob rank %d] Error: cudaMalloc(work=%.1f MiB) failed\n",
                ctx->lay.rank, (double)ctx->d_ws_bytes / (1024.0 * 1024.0));
        hob_dist_destroy(ctx);
        return HOB_ERR_ALLOC;
    }
    if (ctx->h_ws_bytes > 0) {
        ctx->h_work = malloc(ctx->h_ws_bytes);
        if (!ctx->h_work) {
            hob_dist_destroy(ctx);
            return HOB_ERR_ALLOC;
        }
    }

    if (verbose) {
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t used_vram = total_vram - free_vram;
        double used_pct = (total_vram > 0) ? (100.0 * (double)used_vram / (double)total_vram) : 0.0;
        printf("[em-hob-mpi rank %d/%d] grid=%dx%d, block=%zu, local_tile=%zux%zu "
               "(Z=%.1f MiB, work=%.1f MiB), vram_used=%.1f/%.1f MiB (%.1f%%)\n",
               ctx->lay.rank, ctx->lay.nranks, ctx->lay.nprow, ctx->lay.npcol,
               ctx->lay.nb, ctx->lay.loc_m, ctx->lay.loc_n,
               (double)z_bytes / (1024.0 * 1024.0),
               (double)ctx->d_ws_bytes / (1024.0 * 1024.0),
               (double)used_vram / (1024.0 * 1024.0),
               (double)total_vram / (1024.0 * 1024.0), used_pct);
        fflush(stdout);
    }

    *out_ctx = ctx;
    return HOB_OK;
}

em_cplx_t *hob_dist_device_z(hob_dist_ctx_t *ctx) {
    return ctx ? ctx->d_Z : NULL;
}

int hob_dist_solve_device(hob_dist_ctx_t *ctx,
                          const em_cplx_t *h_V_all,
                          em_cplx_t *h_I_out) {
    if (!ctx || !h_V_all || !h_I_out) return HOB_ERR_INVALID_ARG;

    size_t lm = ctx->lay.loc_m;
    size_t N = ctx->lay.N;

    if (ctx->lay.mycol == 0 && lm > 0) {
        for (size_t lr = 0; lr < lm; ++lr) {
            ctx->h_b_loc[lr] = h_V_all[ctx->row_glob[lr]];
        }
        if (cudaMemcpyAsync(ctx->d_B, ctx->h_b_loc, lm * sizeof(em_cplx_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
    }

    int h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    cusolverStatus_t st = cusolverMpGetrf(
        ctx->mp_handle, (int64_t)N, (int64_t)N, ctx->d_Z, 1, 1, ctx->descA,
        ctx->d_ipiv, HOB_CUDA_CTYPE, ctx->d_work, ctx->d_ws_getrf,
        ctx->h_work, ctx->h_ws_getrf, ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        fprintf(stderr,
                "[hob rank %d] Error: cusolverMpGetrf failed (st=%d, info=%d)\n",
                ctx->lay.rank, (int)st, h_info);
        return HOB_ERR_SOLVER;
    }

    h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    st = cusolverMpGetrs(
        ctx->mp_handle, CUBLAS_OP_N, (int64_t)N, 1, ctx->d_Z, 1, 1, ctx->descA,
        ctx->d_ipiv, ctx->d_B, 1, 1, ctx->descB, HOB_CUDA_CTYPE,
        ctx->d_work, ctx->d_ws_getrs, ctx->h_work, ctx->h_ws_getrs,
        ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        fprintf(stderr,
                "[hob rank %d] Error: cusolverMpGetrs failed (st=%d, info=%d)\n",
                ctx->lay.rank, (int)st, h_info);
        return HOB_ERR_SOLVER;
    }

    memset(ctx->h_vec_tmp, 0, N * sizeof(em_cplx_t));
    if (ctx->lay.mycol == 0 && lm > 0) {
        if (cudaMemcpy(ctx->h_b_loc, ctx->d_B, lm * sizeof(em_cplx_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
        for (size_t lr = 0; lr < lm; ++lr) {
            ctx->h_vec_tmp[ctx->row_glob[lr]] = ctx->h_b_loc[lr];
        }
    }
    if (MPI_Allreduce(ctx->h_vec_tmp, h_I_out, (int)(2 * N), HOB_MPI_REAL,
                      MPI_SUM, ctx->comm) != MPI_SUCCESS) {
        return HOB_ERR_SOLVER;
    }

    return HOB_OK;
}

int hob_dist_solve(hob_dist_ctx_t *ctx,
                   const em_cplx_t *h_Z_loc,
                   const em_cplx_t *h_V_all,
                   em_cplx_t *h_I_out) {
    if (!ctx || !h_Z_loc || !h_V_all || !h_I_out) return HOB_ERR_INVALID_ARG;

    size_t loc_elems = ctx->lay.lld * ctx->lay.loc_n;
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(ctx->d_Z, h_Z_loc, loc_elems * sizeof(em_cplx_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
    }
    return hob_dist_solve_device(ctx, h_V_all, h_I_out);
}

int hob_dist_barrier(void) {
    return (MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS) ? HOB_OK : HOB_ERR_SOLVER;
}

int hob_dist_allreduce_min_int(int local_val, int *global_min) {
    if (!global_min) return HOB_ERR_INVALID_ARG;
    return (MPI_Allreduce(&local_val, global_min, 1, MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD) == MPI_SUCCESS)
               ? HOB_OK
               : HOB_ERR_SOLVER;
}

const char *hob_dist_backend_name(const hob_dist_ctx_t *ctx) {
    (void)ctx;
    return "cuda+mpi+cusolverMp";
}

/* ============================================================================
 * Multi-VM GPU Out-of-Core Left-Looking Slab LU (1 x nranks grid)
 * ============================================================================ */

__global__ static void kernel_ooc_laswp(em_cplx_t *A, size_t N, size_t loc_cols,
                                        size_t col_offset, size_t n_pivs,
                                        const int64_t *ipiv) {
    size_t col = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (col >= loc_cols) return;
    em_cplx_t *col_ptr = A + col * N;
    for (size_t c = 0; c < n_pivs; ++c) {
        size_t r1 = col_offset + c;
        size_t r2 = col_offset + (size_t)(ipiv[c] - 1);
        if (r1 != r2) {
            em_cplx_t tmp = col_ptr[r1];
            col_ptr[r1] = col_ptr[r2];
            col_ptr[r2] = tmp;
        }
    }
}

struct hob_dist_ooc_ctx {
    size_t N;
    size_t max_slab_cols;
    size_t max_loc_cols;
    size_t nb;
    int rank;
    int nranks;
    int device_id;
    MPI_Comm comm;
    cudaStream_t stream;
    ncclComm_t nccl_comm;
    cublasHandle_t cublas_handle;
    cusolverMpHandle_t mp_handle;
    cusolverMpGrid_t grid;

    em_cplx_t *d_slab;  /* N x max_loc_cols */
    em_cplx_t *d_panel; /* N x nb (broadcast/update staging) */
    int64_t *d_ipiv;    /* N + nb */
    int *d_info;

    void *d_work;
    size_t d_ws_cap;
    void *h_work;
    size_t h_ws_cap;
};

size_t hob_dist_ooc_numroc(size_t n, size_t nb, int rank, int nranks) {
    return hob_calc_numroc(n, nb, rank, nranks);
}

void hob_dist_ooc_destroy(hob_dist_ooc_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->d_work) cudaFree(ctx->d_work);
    if (ctx->d_info) cudaFree(ctx->d_info);
    if (ctx->d_ipiv) cudaFree(ctx->d_ipiv);
    if (ctx->d_panel) cudaFree(ctx->d_panel);
    if (ctx->d_slab) cudaFree(ctx->d_slab);
    free(ctx->h_work);

    if (ctx->grid) cusolverMpDestroyGrid(ctx->grid);
    if (ctx->mp_handle) cusolverMpDestroy(ctx->mp_handle);
    if (ctx->cublas_handle) cublasDestroy(ctx->cublas_handle);
    if (ctx->nccl_comm) ncclCommDestroy(ctx->nccl_comm);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    if (ctx->comm != MPI_COMM_NULL && ctx->comm != MPI_COMM_WORLD) {
        MPI_Comm_free(&ctx->comm);
    }
    free(ctx);
}

int hob_dist_ooc_create(size_t N, size_t max_slab_cols, size_t nb, int verbose,
                        hob_dist_ooc_ctx_t **out_ctx) {
    if (!out_ctx || N == 0 || max_slab_cols == 0 || nb == 0) {
        return HOB_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;

    hob_dist_ooc_ctx_t *ctx = (hob_dist_ooc_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return HOB_ERR_ALLOC;
    ctx->N = N;
    ctx->max_slab_cols = max_slab_cols;
    ctx->nb = nb;
    ctx->comm = MPI_COMM_NULL;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &ctx->comm) != MPI_SUCCESS) {
        free(ctx);
        return HOB_ERR_SOLVER;
    }
    MPI_Comm_rank(ctx->comm, &ctx->rank);
    MPI_Comm_size(ctx->comm, &ctx->nranks);
    ctx->max_loc_cols = hob_calc_numroc(max_slab_cols, nb, ctx->rank, ctx->nranks);

    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(ctx->comm, MPI_COMM_TYPE_SHARED, ctx->rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }
    ctx->device_id = local_rank % dev_count;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess ||
        cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    ncclUniqueId nid;
    if (ctx->rank == 0 && ncclGetUniqueId(&nid) != ncclSuccess) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }
    MPI_Bcast(&nid, (int)sizeof(nid), MPI_BYTE, 0, ctx->comm);
    if (ncclCommInitRank(&ctx->nccl_comm, ctx->nranks, nid, ctx->rank) !=
        ncclSuccess) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    if (cublasCreate(&ctx->cublas_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(ctx->cublas_handle, ctx->stream) != CUBLAS_STATUS_SUCCESS ||
        cusolverMpCreate(&ctx->mp_handle, ctx->device_id, ctx->stream) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateDeviceGrid(ctx->mp_handle, &ctx->grid, ctx->nccl_comm,
                                   1, ctx->nranks,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
            CUSOLVER_STATUS_SUCCESS) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }

    size_t slab_elems = N * (ctx->max_loc_cols > 0 ? ctx->max_loc_cols : 1);
    size_t panel_elems = N * nb;
    size_t ipiv_elems = N + nb;
    size_t slab_bytes = slab_elems * sizeof(em_cplx_t);
    size_t panel_bytes = panel_elems * sizeof(em_cplx_t);

    if (cudaMalloc(&ctx->d_slab, slab_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_panel, panel_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_ipiv, ipiv_elems * sizeof(int64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_info, sizeof(int)) != cudaSuccess) {
        fprintf(stderr,
                "[hob-ooc rank %d] Error: cudaMalloc failed (slab=%.1f MiB, panel=%.1f MiB)\n",
                ctx->rank, (double)slab_bytes / (1024.0 * 1024.0),
                (double)panel_bytes / (1024.0 * 1024.0));
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_ALLOC;
    }

    /* Pre-query worst-case rectangular Getrf workspace for N x max_slab_cols */
    cusolverMpMatrixDescriptor_t desc0 = NULL;
    if (cusolverMpCreateMatrixDesc(
            &desc0, ctx->grid, HOB_CUDA_CTYPE,
            (int64_t)N, (int64_t)max_slab_cols,
            (int64_t)nb, (int64_t)nb, 0, 0, (int64_t)N) != CUSOLVER_STATUS_SUCCESS) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }
    size_t d_ws = 0, h_ws = 0;
    cusolverStatus_t st = cusolverMpGetrf_bufferSize(
        ctx->mp_handle, (int64_t)N, (int64_t)max_slab_cols,
        ctx->d_slab, 1, 1, desc0, ctx->d_ipiv, HOB_CUDA_CTYPE, &d_ws, &h_ws);
    cusolverMpDestroyMatrixDesc(desc0);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        hob_dist_ooc_destroy(ctx);
        return HOB_ERR_SOLVER;
    }
    if (d_ws > 0) {
        if (cudaMalloc(&ctx->d_work, d_ws) != cudaSuccess) {
            hob_dist_ooc_destroy(ctx);
            return HOB_ERR_ALLOC;
        }
        ctx->d_ws_cap = d_ws;
    }
    if (h_ws > 0) {
        ctx->h_work = malloc(h_ws);
        if (!ctx->h_work) {
            hob_dist_ooc_destroy(ctx);
            return HOB_ERR_ALLOC;
        }
        ctx->h_ws_cap = h_ws;
    }

    if (verbose) {
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t used_vram = total_vram - free_vram;
        double used_pct = (total_vram > 0)
                              ? (100.0 * (double)used_vram / (double)total_vram)
                              : 0.0;
        printf("[em-hob-ooc rank %d/%d] grid=1x%d, nb=%zu, slab_max=%zux%zu "
               "(d_slab=%.1f MiB, d_panel=%.1f MiB, work=%.1f MiB), "
               "vram_used=%.1f/%.1f MiB (%.1f%%)\n",
               ctx->rank, ctx->nranks, ctx->nranks, nb, N, ctx->max_loc_cols,
               (double)slab_bytes / (1024.0 * 1024.0),
               (double)panel_bytes / (1024.0 * 1024.0),
               (double)ctx->d_ws_cap / (1024.0 * 1024.0),
               (double)used_vram / (1024.0 * 1024.0),
               (double)total_vram / (1024.0 * 1024.0), used_pct);
        fflush(stdout);
    }

    *out_ctx = ctx;
    return HOB_OK;
}

em_cplx_t *hob_dist_ooc_device_slab(hob_dist_ooc_ctx_t *ctx) {
    return ctx ? ctx->d_slab : NULL;
}

int hob_dist_ooc_upload_slab(hob_dist_ooc_ctx_t *ctx,
                             const em_cplx_t *h_slab_loc,
                             size_t loc_cols) {
    if (!ctx || !h_slab_loc) return HOB_ERR_INVALID_ARG;
    if (loc_cols == 0) return HOB_OK;
    if (cudaMemcpyAsync(ctx->d_slab, h_slab_loc,
                        ctx->N * loc_cols * sizeof(em_cplx_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return HOB_ERR_SOLVER;
    }
    return HOB_OK;
}

int hob_dist_ooc_apply_pivots(hob_dist_ooc_ctx_t *ctx,
                              size_t loc_cols,
                              size_t col_offset,
                              size_t n_pivs,
                              const int64_t *h_ipiv_1based) {
    if (!ctx || !h_ipiv_1based) return HOB_ERR_INVALID_ARG;
    if (loc_cols == 0 || n_pivs == 0) return HOB_OK;
    if (cudaMemcpyAsync(ctx->d_ipiv, h_ipiv_1based, n_pivs * sizeof(int64_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return HOB_ERR_SOLVER;
    }
    int threads = 256;
    int blocks = (int)((loc_cols + (size_t)threads - 1) / (size_t)threads);
    kernel_ooc_laswp<<<blocks, threads, 0, ctx->stream>>>(
        ctx->d_slab, ctx->N, loc_cols, col_offset, n_pivs, ctx->d_ipiv);
    return (cudaGetLastError() == cudaSuccess) ? HOB_OK : HOB_ERR_SOLVER;
}

int hob_dist_ooc_update_panel(hob_dist_ooc_ctx_t *ctx,
                              size_t loc_cols,
                              size_t g_col0,
                              size_t w,
                              int owner_rank,
                              const em_cplx_t *h_panel_owner) {
    if (!ctx || w == 0 || g_col0 + w > ctx->N) return HOB_ERR_INVALID_ARG;
    size_t rows = ctx->N - g_col0;

    if (ctx->rank == owner_rank) {
        if (!h_panel_owner) return HOB_ERR_INVALID_ARG;
        if (cudaMemcpyAsync(ctx->d_panel, h_panel_owner,
                            rows * w * sizeof(em_cplx_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
    }

    if (ncclBroadcast(ctx->d_panel, ctx->d_panel, rows * w * 2, HOB_NCCL_REAL,
                      owner_rank, ctx->nccl_comm, ctx->stream) != ncclSuccess) {
        return HOB_ERR_SOLVER;
    }

    if (loc_cols > 0) {
        HOB_CUBLAS_CPLX one = {EM_R(1.0), EM_R(0.0)};
        HOB_CUBLAS_CPLX neg_one = {EM_R(-1.0), EM_R(0.0)};

        /* 1. U_block = L_diag^{-1} * A_k[g_col0 : g_col0+w, :] (unit lower) */
        cublasStatus_t cst = HOB_CUBLAS_TRSM(
            ctx->cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
            CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
            (int)w, (int)loc_cols, &one,
            (const HOB_CUBLAS_CPLX *)ctx->d_panel, (int)rows,
            (HOB_CUBLAS_CPLX *)(ctx->d_slab + g_col0), (int)ctx->N);
        if (cst != CUBLAS_STATUS_SUCCESS) return HOB_ERR_SOLVER;

        /* 2. A_k[g_col0+w : N, :] -= L_below * U_block */
        size_t rem_rows = rows - w;
        if (rem_rows > 0) {
            cst = HOB_CUBLAS_GEMM(
                ctx->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                (int)rem_rows, (int)loc_cols, (int)w,
                &neg_one,
                (const HOB_CUBLAS_CPLX *)(ctx->d_panel + w), (int)rows,
                (const HOB_CUBLAS_CPLX *)(ctx->d_slab + g_col0), (int)ctx->N,
                &one,
                (HOB_CUBLAS_CPLX *)(ctx->d_slab + g_col0 + w), (int)ctx->N);
            if (cst != CUBLAS_STATUS_SUCCESS) return HOB_ERR_SOLVER;
        }
    }

    return HOB_OK;
}

int hob_dist_ooc_factor_panel(hob_dist_ooc_ctx_t *ctx,
                              size_t col_offset,
                              size_t slab_cols,
                              size_t loc_cols,
                              int64_t *h_ipiv_out) {
    if (!ctx || !h_ipiv_out || col_offset + slab_cols > ctx->N) {
        return HOB_ERR_INVALID_ARG;
    }
    (void)loc_cols;
    size_t M_k = ctx->N - col_offset;

    cusolverMpMatrixDescriptor_t descP = NULL;
    if (cusolverMpCreateMatrixDesc(
            &descP, ctx->grid, HOB_CUDA_CTYPE,
            (int64_t)M_k, (int64_t)slab_cols,
            (int64_t)ctx->nb, (int64_t)ctx->nb,
            0, 0, (int64_t)ctx->N) != CUSOLVER_STATUS_SUCCESS) {
        return HOB_ERR_SOLVER;
    }

    size_t d_ws = 0, h_ws = 0;
    cusolverStatus_t st = cusolverMpGetrf_bufferSize(
        ctx->mp_handle, (int64_t)M_k, (int64_t)slab_cols,
        ctx->d_slab + col_offset, 1, 1, descP, ctx->d_ipiv, HOB_CUDA_CTYPE,
        &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        cusolverMpDestroyMatrixDesc(descP);
        return HOB_ERR_SOLVER;
    }

    if (d_ws > ctx->d_ws_cap) {
        if (ctx->d_work) cudaFree(ctx->d_work);
        ctx->d_work = NULL;
        ctx->d_ws_cap = 0;
        if (cudaMalloc(&ctx->d_work, d_ws) != cudaSuccess) {
            cusolverMpDestroyMatrixDesc(descP);
            return HOB_ERR_ALLOC;
        }
        ctx->d_ws_cap = d_ws;
    }
    if (h_ws > ctx->h_ws_cap) {
        void *nw = realloc(ctx->h_work, h_ws);
        if (!nw) {
            cusolverMpDestroyMatrixDesc(descP);
            return HOB_ERR_ALLOC;
        }
        ctx->h_work = nw;
        ctx->h_ws_cap = h_ws;
    }

    int h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    st = cusolverMpGetrf(
        ctx->mp_handle, (int64_t)M_k, (int64_t)slab_cols,
        ctx->d_slab + col_offset, 1, 1, descP, ctx->d_ipiv, HOB_CUDA_CTYPE,
        ctx->d_work, d_ws, ctx->h_work, h_ws, ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);
    cusolverMpDestroyMatrixDesc(descP);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        fprintf(stderr,
                "[hob-ooc rank %d] Error: cusolverMpGetrf(M=%zu, B=%zu) failed (st=%d, info=%d)\n",
                ctx->rank, M_k, slab_cols, (int)st, h_info);
        return HOB_ERR_SOLVER;
    }

    /*
     * In cuSOLVERMp, d_ipiv is distributed 1D block-cyclic by columns (LOCc,
     * block size nb) across process row 0. Gather local pivot slices into the
     * global slab pivot vector h_ipiv_out[0..slab_cols-1] on every rank.
     */
    size_t my_loc_cols = hob_calc_numroc(slab_cols, ctx->nb, ctx->rank, ctx->nranks);
    int64_t *h_loc = NULL;
    int64_t *h_tmp = (int64_t *)calloc(slab_cols, sizeof(int64_t));
    if (!h_tmp) return HOB_ERR_ALLOC;

    int copy_ok = 1;
    if (my_loc_cols > 0) {
        h_loc = (int64_t *)malloc(my_loc_cols * sizeof(int64_t));
        if (!h_loc) {
            copy_ok = 0;
        } else if (cudaMemcpy(h_loc, ctx->d_ipiv, my_loc_cols * sizeof(int64_t),
                              cudaMemcpyDeviceToHost) != cudaSuccess) {
            copy_ok = 0;
        } else {
            for (size_t lc = 0; lc < my_loc_cols; ++lc) {
                size_t lb = lc / ctx->nb;
                size_t off = lc % ctx->nb;
                size_t gc = (lb * (size_t)ctx->nranks + (size_t)ctx->rank) * ctx->nb + off;
                if (gc < slab_cols) {
                    h_tmp[gc] = h_loc[lc];
                }
            }
        }
        free(h_loc);
    }

    int all_copy_ok = 0;
    MPI_Allreduce(&copy_ok, &all_copy_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_copy_ok) {
        free(h_tmp);
        return HOB_ERR_SOLVER;
    }

    int mrc = MPI_Allreduce(h_tmp, h_ipiv_out, (int)slab_cols, MPI_INT64_T,
                            MPI_SUM, ctx->comm);
    free(h_tmp);
    return (mrc == MPI_SUCCESS) ? HOB_OK : HOB_ERR_SOLVER;
}

int hob_dist_ooc_download_slab(hob_dist_ooc_ctx_t *ctx,
                               em_cplx_t *h_slab_loc,
                               size_t loc_cols) {
    if (!ctx || !h_slab_loc) return HOB_ERR_INVALID_ARG;
    if (loc_cols == 0) return HOB_OK;
    if (cudaMemcpyAsync(h_slab_loc, ctx->d_slab,
                        ctx->N * loc_cols * sizeof(em_cplx_t),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return HOB_ERR_SOLVER;
    }
    return HOB_OK;
}

int hob_dist_ooc_bcast_vec(hob_dist_ooc_ctx_t *ctx,
                           em_cplx_t *vec,
                           size_t count,
                           int root_rank) {
    if (!ctx || !vec) return HOB_ERR_INVALID_ARG;
    if (count == 0) return HOB_OK;
    return (MPI_Bcast(vec, (int)(2 * count), HOB_MPI_REAL, root_rank,
                      ctx->comm) == MPI_SUCCESS)
               ? HOB_OK
               : HOB_ERR_SOLVER;
}

int hob_dist_ooc_sync_rc(hob_dist_ooc_ctx_t *ctx, int local_rc) {
    if (!ctx) return local_rc;
    int global_rc = local_rc;
    if (MPI_Allreduce(&local_rc, &global_rc, 1, MPI_INT, MPI_MIN, ctx->comm) !=
        MPI_SUCCESS) {
        return HOB_ERR_SOLVER;
    }
    return global_rc;
}

} /* extern "C" */

#endif /* EM_ENABLE_MPI */
