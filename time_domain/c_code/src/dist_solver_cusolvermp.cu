#ifdef EM_ENABLE_MPI

#include "dist_solver.h"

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
#define EM_MPI_REAL     MPI_FLOAT
#define EM_CUDA_DTYPE   CUDA_R_32F
#define EM_CUBLAS_GEMV  cublasSgemv
#else
#define EM_MPI_REAL     MPI_DOUBLE
#define EM_CUDA_DTYPE   CUDA_R_64F
#define EM_CUBLAS_GEMV  cublasDgemv
#endif

struct em_dist_ctx {
    em_dist_layout_t lay;
    MPI_Comm comm;
    int device_id;
    cudaStream_t stream;
    ncclComm_t nccl_comm;
    cusolverMpHandle_t mp_handle;
    cusolverMpGrid_t grid;
    cusolverMpMatrixDescriptor_t descA;
    cusolverMpMatrixDescriptor_t descB;
    cublasHandle_t cublas;

    int used_cholesky;

    /* Factorized local Z_loc (2D block-cyclic) and B_loc (N x 1) on GPU */
    em_real_t *d_Z;
    em_real_t *d_B;
    int64_t *d_ipiv;
    int *d_info;

    /* Persistent solve workspace (Potrs or Getrs, nrhs = 1) */
    void *d_work_solve;
    size_t d_ws_solve;
    void *h_work_solve;
    size_t h_ws_solve;

    /* Distributed alpha & beta (GPU VRAM when available, else host RAM) */
    int alpha_on_gpu;
    int beta_on_gpu;
    em_real_t *d_alpha;
    em_real_t *d_beta;
    em_real_t *h_alpha;
    em_real_t *h_beta;

    /* Staging buffers for matvec & solve */
    em_real_t *d_x_loc;
    em_real_t *d_y_loc;
    em_real_t *h_x_loc;
    em_real_t *h_y_loc;
    em_real_t *h_b_loc;
    em_real_t *h_vec_tmp;

    /* Precomputed global row/col index maps for fast pack/unpack */
    size_t *row_glob;
    size_t *col_glob;
};

static size_t calc_numroc(size_t n, size_t nb, int iproc, int nprocs) {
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

int em_dist_get_rank_size(int *rank, int *nranks) {
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited) {
        if (rank) *rank = 0;
        if (nranks) *nranks = 1;
        return EM_OK;
    }
    if (rank) MPI_Comm_rank(MPI_COMM_WORLD, rank);
    if (nranks) MPI_Comm_size(MPI_COMM_WORLD, nranks);
    return EM_OK;
}

void em_dist_choose_layout(size_t N, int rank, int nranks,
                           em_dist_layout_t *layout) {
    memset(layout, 0, sizeof(*layout));
    layout->rank = rank;
    layout->nranks = (nranks > 0) ? nranks : 1;
    layout->N = N;

    /* Pick process grid (nprow x npcol) as square as possible (col-major mapping) */
    int pr = (int)floor(sqrt((double)layout->nranks));
    if (pr < 1) pr = 1;
    while (pr > 1 && (layout->nranks % pr) != 0) {
        --pr;
    }
    int pc = layout->nranks / pr;
    layout->nprow = pr;
    layout->npcol = pc;
    /* CUSOLVERMP_GRID_MAPPING_COL_MAJOR: myrow = rank % nprow, mycol = rank / nprow */
    layout->myrow = rank % pr;
    layout->mycol = rank / pr;

    /* Choose block size so small test meshes still distribute across all ranks */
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

    layout->loc_m = calc_numroc(N, nb, layout->myrow, pr);
    layout->loc_n = calc_numroc(N, nb, layout->mycol, pc);
    layout->lld = (layout->loc_m > 0) ? layout->loc_m : 1;
}

void em_dist_destroy(em_dist_ctx_t *ctx) {
    if (!ctx) return;

    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_y_loc) cudaFree(ctx->d_y_loc);
    if (ctx->d_x_loc) cudaFree(ctx->d_x_loc);
    if (ctx->d_beta) cudaFree(ctx->d_beta);
    if (ctx->d_alpha) cudaFree(ctx->d_alpha);
    if (ctx->d_work_solve) cudaFree(ctx->d_work_solve);
    if (ctx->d_info) cudaFree(ctx->d_info);
    if (ctx->d_ipiv) cudaFree(ctx->d_ipiv);
    if (ctx->d_B) cudaFree(ctx->d_B);
    if (ctx->d_Z) cudaFree(ctx->d_Z);

    free(ctx->h_work_solve);
    free(ctx->h_beta);
    free(ctx->h_alpha);
    free(ctx->h_x_loc);
    free(ctx->h_y_loc);
    free(ctx->h_b_loc);
    free(ctx->h_vec_tmp);
    free(ctx->row_glob);
    free(ctx->col_glob);

    if (ctx->cublas) cublasDestroy(ctx->cublas);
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

int em_dist_create(const em_dist_layout_t *layout, em_dist_ctx_t **out_ctx) {
    if (!layout || !out_ctx || layout->N == 0) return EM_ERR_INVALID_ARG;
    *out_ctx = NULL;

    em_dist_ctx_t *ctx = (em_dist_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return EM_ERR_ALLOC;
    ctx->lay = *layout;
    ctx->comm = MPI_COMM_NULL;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &ctx->comm) != MPI_SUCCESS) {
        free(ctx);
        return EM_ERR_SOLVER;
    }

    /* Bind GPU using node-local rank so both multi-VM (1 GPU/VM) and
     * single-VM (multi-GPU) configurations pick the right device. */
    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(ctx->comm, MPI_COMM_TYPE_SHARED, ctx->lay.rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "[rank %d] Error: no CUDA device available\n",
                ctx->lay.rank);
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }
    ctx->device_id = local_rank % dev_count;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) {
        fprintf(stderr, "[rank %d] Error: cudaSetDevice(%d) failed\n",
                ctx->lay.rank, ctx->device_id);
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    /* Initialize NCCL communicator across all MPI ranks */
    ncclUniqueId nid;
    if (ctx->lay.rank == 0) {
        if (ncclGetUniqueId(&nid) != ncclSuccess) {
            fprintf(stderr, "[rank 0] Error: ncclGetUniqueId failed\n");
            em_dist_destroy(ctx);
            return EM_ERR_SOLVER;
        }
    }
    MPI_Bcast(&nid, (int)sizeof(nid), MPI_BYTE, 0, ctx->comm);
    ncclResult_t nrc =
        ncclCommInitRank(&ctx->nccl_comm, ctx->lay.nranks, nid, ctx->lay.rank);
    if (nrc != ncclSuccess) {
        fprintf(stderr, "[rank %d] Error: ncclCommInitRank failed (%s)\n",
                ctx->lay.rank, ncclGetErrorString(nrc));
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    /* Initialize cuSOLVERMp handle & 2D column-major process grid */
    if (cusolverMpCreate(&ctx->mp_handle, ctx->device_id, ctx->stream) !=
        CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "[rank %d] Error: cusolverMpCreate failed\n",
                ctx->lay.rank);
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }
    if (cusolverMpCreateDeviceGrid(ctx->mp_handle, &ctx->grid, ctx->nccl_comm,
                                   ctx->lay.nprow, ctx->lay.npcol,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
        CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "[rank %d] Error: cusolverMpCreateDeviceGrid failed\n",
                ctx->lay.rank);
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    /* Sanity check local dimensions against cusolverMpNUMROC */
    int64_t mp_m = cusolverMpNUMROC((int64_t)ctx->lay.N, (int64_t)ctx->lay.mb,
                                    (uint32_t)ctx->lay.myrow, 0,
                                    (uint32_t)ctx->lay.nprow);
    int64_t mp_n = cusolverMpNUMROC((int64_t)ctx->lay.N, (int64_t)ctx->lay.nb,
                                    (uint32_t)ctx->lay.mycol, 0,
                                    (uint32_t)ctx->lay.npcol);
    if ((size_t)mp_m != ctx->lay.loc_m || (size_t)mp_n != ctx->lay.loc_n) {
        fprintf(stderr,
                "[rank %d] Error: NUMROC mismatch (%lldx%lld vs %zux%zu)\n",
                ctx->lay.rank, (long long)mp_m, (long long)mp_n,
                ctx->lay.loc_m, ctx->lay.loc_n);
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    if (cusolverMpCreateMatrixDesc(
            &ctx->descA, ctx->grid, EM_CUDA_DTYPE,
            (int64_t)ctx->lay.N, (int64_t)ctx->lay.N,
            (int64_t)ctx->lay.mb, (int64_t)ctx->lay.nb,
            0, 0, (int64_t)ctx->lay.lld) != CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateMatrixDesc(
            &ctx->descB, ctx->grid, EM_CUDA_DTYPE,
            (int64_t)ctx->lay.N, 1,
            (int64_t)ctx->lay.mb, (int64_t)ctx->lay.nb,
            0, 0, (int64_t)ctx->lay.lld) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "[rank %d] Error: cusolverMpCreateMatrixDesc failed\n",
                ctx->lay.rank);
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(ctx->cublas, ctx->stream) != CUBLAS_STATUS_SUCCESS) {
        em_dist_destroy(ctx);
        return EM_ERR_SOLVER;
    }

    /* Precompute local -> global row/col index maps */
    size_t lm = ctx->lay.loc_m;
    size_t ln = ctx->lay.loc_n;
    ctx->row_glob = (size_t *)malloc((lm > 0 ? lm : 1) * sizeof(size_t));
    ctx->col_glob = (size_t *)malloc((ln > 0 ? ln : 1) * sizeof(size_t));
    ctx->h_x_loc = (em_real_t *)malloc((ln > 0 ? ln : 1) * sizeof(em_real_t));
    ctx->h_y_loc = (em_real_t *)malloc((lm > 0 ? lm : 1) * sizeof(em_real_t));
    ctx->h_b_loc = (em_real_t *)malloc((lm > 0 ? lm : 1) * sizeof(em_real_t));
    ctx->h_vec_tmp = (em_real_t *)malloc(ctx->lay.N * sizeof(em_real_t));
    if (!ctx->row_glob || !ctx->col_glob || !ctx->h_x_loc || !ctx->h_y_loc ||
        !ctx->h_b_loc || !ctx->h_vec_tmp) {
        em_dist_destroy(ctx);
        return EM_ERR_ALLOC;
    }

    for (size_t lr = 0; lr < lm; ++lr) {
        size_t lblk = lr / ctx->lay.mb;
        size_t off = lr % ctx->lay.mb;
        size_t gblk = lblk * (size_t)ctx->lay.nprow + (size_t)ctx->lay.myrow;
        ctx->row_glob[lr] = gblk * ctx->lay.mb + off;
    }
    for (size_t lc = 0; lc < ln; ++lc) {
        size_t lblk = lc / ctx->lay.nb;
        size_t off = lc % ctx->lay.nb;
        size_t gblk = lblk * (size_t)ctx->lay.npcol + (size_t)ctx->lay.mycol;
        ctx->col_glob[lc] = gblk * ctx->lay.nb + off;
    }

    /* Allocate device vector buffers and info */
    size_t b_elems = (lm > 0) ? lm : 1;
    size_t x_elems = (ln > 0) ? ln : 1;
    if (cudaMalloc(&ctx->d_B, b_elems * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_loc, x_elems * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_loc, b_elems * sizeof(em_real_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_info, sizeof(int)) != cudaSuccess) {
        em_dist_destroy(ctx);
        return EM_ERR_ALLOC;
    }

    *out_ctx = ctx;
    return EM_OK;
}

int em_dist_factorize_z(em_dist_ctx_t *ctx, const em_real_t *h_Z_loc) {
    if (!ctx || !h_Z_loc) return EM_ERR_INVALID_ARG;

    size_t loc_elems = ctx->lay.lld * ctx->lay.loc_n;
    size_t z_bytes = (loc_elems > 0 ? loc_elems : 1) * sizeof(em_real_t);
    if (cudaMalloc(&ctx->d_Z, z_bytes) != cudaSuccess) {
        fprintf(stderr,
                "[rank %d] Error: cudaMalloc(d_Z, %.2f MiB) failed\n",
                ctx->lay.rank, (double)z_bytes / (1024.0 * 1024.0));
        return EM_ERR_ALLOC;
    }
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(ctx->d_Z, h_Z_loc, loc_elems * sizeof(em_real_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }

    /* 1. Try distributed SPD Cholesky (cusolverMpPotrf) */
    size_t d_ws = 0, h_ws = 0;
    cusolverStatus_t st = cusolverMpPotrf_bufferSize(
        ctx->mp_handle, CUBLAS_FILL_MODE_LOWER, (int64_t)ctx->lay.N,
        ctx->d_Z, 1, 1, ctx->descA, EM_CUDA_DTYPE, &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "[rank %d] Error: cusolverMpPotrf_bufferSize=%d\n",
                ctx->lay.rank, (int)st);
        return EM_ERR_SOLVER;
    }

    void *d_work = NULL;
    void *h_work = NULL;
    if (d_ws > 0 && cudaMalloc(&d_work, d_ws) != cudaSuccess) {
        fprintf(stderr,
                "[rank %d] Error: cudaMalloc(potrf work, %.2f MiB) failed\n",
                ctx->lay.rank, (double)d_ws / (1024.0 * 1024.0));
        return EM_ERR_ALLOC;
    }
    if (h_ws > 0) {
        h_work = malloc(h_ws);
        if (!h_work) {
            if (d_work) cudaFree(d_work);
            return EM_ERR_ALLOC;
        }
    }

    int h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    st = cusolverMpPotrf(ctx->mp_handle, CUBLAS_FILL_MODE_LOWER,
                         (int64_t)ctx->lay.N, ctx->d_Z, 1, 1, ctx->descA,
                         EM_CUDA_DTYPE, d_work, d_ws, h_work, h_ws,
                         ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    /* Free factorization workspace immediately so VRAM is available for marching/alpha/beta */
    if (d_work) cudaFree(d_work);
    free(h_work);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);

    if (all_ok) {
        ctx->used_cholesky = 1;
        /* Pre-allocate Potrs solve workspace once (nrhs = 1) */
        st = cusolverMpPotrs_bufferSize(
            ctx->mp_handle, CUBLAS_FILL_MODE_LOWER, (int64_t)ctx->lay.N, 1,
            ctx->d_Z, 1, 1, ctx->descA, ctx->d_B, 1, 1, ctx->descB,
            EM_CUDA_DTYPE, &ctx->d_ws_solve, &ctx->h_ws_solve);
        if (st != CUSOLVER_STATUS_SUCCESS) {
            fprintf(stderr, "[rank %d] Error: cusolverMpPotrs_bufferSize=%d\n",
                    ctx->lay.rank, (int)st);
            return EM_ERR_SOLVER;
        }
        if (ctx->d_ws_solve > 0 &&
            cudaMalloc(&ctx->d_work_solve, ctx->d_ws_solve) != cudaSuccess) {
            return EM_ERR_ALLOC;
        }
        if (ctx->h_ws_solve > 0) {
            ctx->h_work_solve = malloc(ctx->h_ws_solve);
            if (!ctx->h_work_solve) return EM_ERR_ALLOC;
        }
        return EM_OK;
    }

    /* 2. Fallback to distributed LU (cusolverMpGetrf / cusolverMpGetrs) */
    ctx->used_cholesky = 0;
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(ctx->d_Z, h_Z_loc, loc_elems * sizeof(em_real_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }
    size_t ipiv_elems = ctx->lay.loc_m + ctx->lay.mb;
    if (ipiv_elems < 1) ipiv_elems = 1;
    if (cudaMalloc(&ctx->d_ipiv, ipiv_elems * sizeof(int64_t)) != cudaSuccess) {
        return EM_ERR_ALLOC;
    }

    d_ws = 0;
    h_ws = 0;
    st = cusolverMpGetrf_bufferSize(
        ctx->mp_handle, (int64_t)ctx->lay.N, (int64_t)ctx->lay.N,
        ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, EM_CUDA_DTYPE,
        &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) return EM_ERR_SOLVER;

    d_work = NULL;
    h_work = NULL;
    if (d_ws > 0 && cudaMalloc(&d_work, d_ws) != cudaSuccess) {
        return EM_ERR_ALLOC;
    }
    if (h_ws > 0) {
        h_work = malloc(h_ws);
        if (!h_work) {
            if (d_work) cudaFree(d_work);
            return EM_ERR_ALLOC;
        }
    }

    h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    st = cusolverMpGetrf(ctx->mp_handle, (int64_t)ctx->lay.N,
                         (int64_t)ctx->lay.N, ctx->d_Z, 1, 1, ctx->descA,
                         ctx->d_ipiv, EM_CUDA_DTYPE, d_work, d_ws, h_work,
                         h_ws, ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    if (d_work) cudaFree(d_work);
    free(h_work);

    local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        fprintf(stderr, "[rank %d] Error: cusolverMpGetrf failed (st=%d, info=%d)\n",
                ctx->lay.rank, (int)st, h_info);
        return EM_ERR_SOLVER;
    }

    st = cusolverMpGetrs_bufferSize(
        ctx->mp_handle, CUBLAS_OP_N, (int64_t)ctx->lay.N, 1,
        ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, ctx->d_B, 1, 1, ctx->descB,
        EM_CUDA_DTYPE, &ctx->d_ws_solve, &ctx->h_ws_solve);
    if (st != CUSOLVER_STATUS_SUCCESS) return EM_ERR_SOLVER;

    if (ctx->d_ws_solve > 0 &&
        cudaMalloc(&ctx->d_work_solve, ctx->d_ws_solve) != cudaSuccess) {
        return EM_ERR_ALLOC;
    }
    if (ctx->h_ws_solve > 0) {
        ctx->h_work_solve = malloc(ctx->h_ws_solve);
        if (!ctx->h_work_solve) return EM_ERR_ALLOC;
    }
    return EM_OK;
}

int em_dist_set_alpha_beta(em_dist_ctx_t *ctx,
                           const em_real_t *h_alpha_loc,
                           const em_real_t *h_beta_loc,
                           int verbose) {
    if (!ctx || !h_alpha_loc || !h_beta_loc) return EM_ERR_INVALID_ARG;

    size_t loc_elems = ctx->lay.lld * ctx->lay.loc_n;
    size_t m_bytes = (loc_elems > 0 ? loc_elems : 1) * sizeof(em_real_t);
    const size_t headroom = (size_t)512 * 1024 * 1024;

    /* Check VRAM headroom across all ranks so placement decision is consistent */
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);

    int can_alpha_gpu = (free_vram > m_bytes + headroom) ? 1 : 0;
    int all_alpha_gpu = 0;
    MPI_Allreduce(&can_alpha_gpu, &all_alpha_gpu, 1, MPI_INT, MPI_MIN, ctx->comm);

    if (all_alpha_gpu && cudaMalloc(&ctx->d_alpha, m_bytes) == cudaSuccess) {
        if (loc_elems > 0) {
            if (cudaMemcpy(ctx->d_alpha, h_alpha_loc, loc_elems * sizeof(em_real_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                return EM_ERR_SOLVER;
            }
        }
        ctx->alpha_on_gpu = 1;
    } else {
        if (ctx->d_alpha) {
            cudaFree(ctx->d_alpha);
            ctx->d_alpha = NULL;
        }
        ctx->h_alpha = (em_real_t *)malloc(m_bytes);
        if (!ctx->h_alpha) return EM_ERR_ALLOC;
        if (loc_elems > 0) {
            memcpy(ctx->h_alpha, h_alpha_loc, loc_elems * sizeof(em_real_t));
        }
        ctx->alpha_on_gpu = 0;
    }

    cudaMemGetInfo(&free_vram, &total_vram);
    int can_beta_gpu = (free_vram > m_bytes + headroom) ? 1 : 0;
    int all_beta_gpu = 0;
    MPI_Allreduce(&can_beta_gpu, &all_beta_gpu, 1, MPI_INT, MPI_MIN, ctx->comm);

    if (all_beta_gpu && cudaMalloc(&ctx->d_beta, m_bytes) == cudaSuccess) {
        if (loc_elems > 0) {
            if (cudaMemcpy(ctx->d_beta, h_beta_loc, loc_elems * sizeof(em_real_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                return EM_ERR_SOLVER;
            }
        }
        ctx->beta_on_gpu = 1;
    } else {
        if (ctx->d_beta) {
            cudaFree(ctx->d_beta);
            ctx->d_beta = NULL;
        }
        ctx->h_beta = (em_real_t *)malloc(m_bytes);
        if (!ctx->h_beta) return EM_ERR_ALLOC;
        if (loc_elems > 0) {
            memcpy(ctx->h_beta, h_beta_loc, loc_elems * sizeof(em_real_t));
        }
        ctx->beta_on_gpu = 0;
    }

    if (verbose && ctx->lay.rank == 0) {
        cudaMemGetInfo(&free_vram, &total_vram);
        printf("[em-mod-mpi] grid=%dx%d (nranks=%d), block=%zu, local_tile=%zux%zu "
               "(%.1f MiB/mat), alpha=%s, beta=%s, free_vram=%.1f/%.1f MiB\n",
               ctx->lay.nprow, ctx->lay.npcol, ctx->lay.nranks, ctx->lay.nb,
               ctx->lay.loc_m, ctx->lay.loc_n,
               (double)m_bytes / (1024.0 * 1024.0),
               ctx->alpha_on_gpu ? "gpu" : "host",
               ctx->beta_on_gpu ? "gpu" : "host",
               (double)free_vram / (1024.0 * 1024.0),
               (double)total_vram / (1024.0 * 1024.0));
        fflush(stdout);
    }

    return EM_OK;
}

static int dist_matvec_impl(em_dist_ctx_t *ctx, int on_gpu,
                            const em_real_t *d_M, const em_real_t *h_M,
                            const em_real_t *x_global, em_real_t *y_global) {
    size_t lm = ctx->lay.loc_m;
    size_t ln = ctx->lay.loc_n;
    size_t N = ctx->lay.N;

    for (size_t lc = 0; lc < ln; ++lc) {
        ctx->h_x_loc[lc] = x_global[ctx->col_glob[lc]];
    }

    if (lm > 0 && ln > 0) {
        if (on_gpu) {
            if (cudaMemcpyAsync(ctx->d_x_loc, ctx->h_x_loc,
                                ln * sizeof(em_real_t), cudaMemcpyHostToDevice,
                                ctx->stream) != cudaSuccess) {
                return EM_ERR_SOLVER;
            }
            em_real_t one = EM_R(1.0);
            em_real_t zero = EM_R(0.0);
            if (EM_CUBLAS_GEMV(ctx->cublas, CUBLAS_OP_N, (int)lm, (int)ln,
                               &one, d_M, (int)ctx->lay.lld, ctx->d_x_loc, 1,
                               &zero, ctx->d_y_loc, 1) != CUBLAS_STATUS_SUCCESS) {
                return EM_ERR_SOLVER;
            }
            if (cudaMemcpyAsync(ctx->h_y_loc, ctx->d_y_loc,
                                lm * sizeof(em_real_t), cudaMemcpyDeviceToHost,
                                ctx->stream) != cudaSuccess) {
                return EM_ERR_SOLVER;
            }
            cudaStreamSynchronize(ctx->stream);
        } else {
            /* Distributed host-RAM column-major GEMV fallback */
            size_t lld = ctx->lay.lld;
            #pragma omp parallel for schedule(static)
            for (size_t lr = 0; lr < lm; ++lr) {
                em_real_t sum = EM_R(0.0);
                for (size_t lc = 0; lc < ln; ++lc) {
                    sum += h_M[lc * lld + lr] * ctx->h_x_loc[lc];
                }
                ctx->h_y_loc[lr] = sum;
            }
        }
    } else {
        for (size_t lr = 0; lr < lm; ++lr) ctx->h_y_loc[lr] = EM_R(0.0);
    }

    /* Scatter owned rows into length-N buffer; a single Allreduce(SUM) both
     * reduces across npcol columns and gathers across nprow disjoint rows. */
    memset(ctx->h_vec_tmp, 0, N * sizeof(em_real_t));
    for (size_t lr = 0; lr < lm; ++lr) {
        ctx->h_vec_tmp[ctx->row_glob[lr]] = ctx->h_y_loc[lr];
    }
    if (MPI_Allreduce(ctx->h_vec_tmp, y_global, (int)N, EM_MPI_REAL, MPI_SUM,
                      ctx->comm) != MPI_SUCCESS) {
        return EM_ERR_SOLVER;
    }
    return EM_OK;
}

int em_dist_matvec_alpha(em_dist_ctx_t *ctx, const em_real_t *x_global,
                         em_real_t *y_global) {
    if (!ctx || !x_global || !y_global) return EM_ERR_INVALID_ARG;
    return dist_matvec_impl(ctx, ctx->alpha_on_gpu, ctx->d_alpha, ctx->h_alpha,
                            x_global, y_global);
}

int em_dist_matvec_beta(em_dist_ctx_t *ctx, const em_real_t *x_global,
                        em_real_t *y_global) {
    if (!ctx || !x_global || !y_global) return EM_ERR_INVALID_ARG;
    return dist_matvec_impl(ctx, ctx->beta_on_gpu, ctx->d_beta, ctx->h_beta,
                            x_global, y_global);
}

int em_dist_solve_z(em_dist_ctx_t *ctx, const em_real_t *gamma_global,
                    em_real_t *u_global) {
    if (!ctx || !gamma_global || !u_global) return EM_ERR_INVALID_ARG;

    size_t lm = ctx->lay.loc_m;
    size_t N = ctx->lay.N;

    /* For descB (N x 1, csrc = 0), only process column mycol == 0 holds entries */
    if (ctx->lay.mycol == 0 && lm > 0) {
        for (size_t lr = 0; lr < lm; ++lr) {
            ctx->h_b_loc[lr] = gamma_global[ctx->row_glob[lr]];
        }
        if (cudaMemcpyAsync(ctx->d_B, ctx->h_b_loc, lm * sizeof(em_real_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
    }

    int h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    cusolverStatus_t st;
    if (ctx->used_cholesky) {
        st = cusolverMpPotrs(
            ctx->mp_handle, CUBLAS_FILL_MODE_LOWER, (int64_t)N, 1,
            ctx->d_Z, 1, 1, ctx->descA, ctx->d_B, 1, 1, ctx->descB,
            EM_CUDA_DTYPE, ctx->d_work_solve, ctx->d_ws_solve,
            ctx->h_work_solve, ctx->h_ws_solve, ctx->d_info);
    } else {
        st = cusolverMpGetrs(
            ctx->mp_handle, CUBLAS_OP_N, (int64_t)N, 1,
            ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, ctx->d_B, 1, 1, ctx->descB,
            EM_CUDA_DTYPE, ctx->d_work_solve, ctx->d_ws_solve,
            ctx->h_work_solve, ctx->h_ws_solve, ctx->d_info);
    }
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        fprintf(stderr, "[rank %d] Error: cusolverMp solve failed (st=%d, info=%d)\n",
                ctx->lay.rank, (int)st, h_info);
        return EM_ERR_SOLVER;
    }

    /* Gather solved global u_i to all ranks */
    memset(ctx->h_vec_tmp, 0, N * sizeof(em_real_t));
    if (ctx->lay.mycol == 0 && lm > 0) {
        if (cudaMemcpy(ctx->h_b_loc, ctx->d_B, lm * sizeof(em_real_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return EM_ERR_SOLVER;
        }
        for (size_t lr = 0; lr < lm; ++lr) {
            ctx->h_vec_tmp[ctx->row_glob[lr]] = ctx->h_b_loc[lr];
        }
    }
    if (MPI_Allreduce(ctx->h_vec_tmp, u_global, (int)N, EM_MPI_REAL, MPI_SUM,
                      ctx->comm) != MPI_SUCCESS) {
        return EM_ERR_SOLVER;
    }
    return EM_OK;
}

int em_dist_allreduce_sum(em_real_t *buf, size_t count) {
    if (!buf || count == 0) return EM_OK;
    return (MPI_Allreduce(MPI_IN_PLACE, buf, (int)count, EM_MPI_REAL, MPI_SUM,
                          MPI_COMM_WORLD) == MPI_SUCCESS)
               ? EM_OK
               : EM_ERR_SOLVER;
}

int em_dist_allreduce_max_int(int local_val, int *global_max) {
    if (!global_max) return EM_ERR_INVALID_ARG;
    return (MPI_Allreduce(&local_val, global_max, 1, MPI_INT, MPI_MAX,
                          MPI_COMM_WORLD) == MPI_SUCCESS)
               ? EM_OK
               : EM_ERR_SOLVER;
}

int em_dist_barrier(void) {
    return (MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS) ? EM_OK : EM_ERR_SOLVER;
}

const char *em_dist_backend_name(const em_dist_ctx_t *ctx) {
    (void)ctx;
    return "cuda+mpi+cusolverMp";
}

} /* extern "C" */

#endif /* EM_ENABLE_MPI */
