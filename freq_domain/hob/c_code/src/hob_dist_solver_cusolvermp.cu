#ifdef EM_ENABLE_MPI

#include "hob_dist_solver.h"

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
#define HOB_MPI_REAL   MPI_FLOAT
#define HOB_CUDA_CTYPE CUDA_C_32F
#else
#define HOB_MPI_REAL   MPI_DOUBLE
#define HOB_CUDA_CTYPE CUDA_C_64F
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
    size_t ipiv_elems = lm + ctx->lay.mb;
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

int hob_dist_solve(hob_dist_ctx_t *ctx,
                   const em_cplx_t *h_Z_loc,
                   const em_cplx_t *h_V_all,
                   em_cplx_t *h_I_out) {
    if (!ctx || !h_Z_loc || !h_V_all || !h_I_out) return HOB_ERR_INVALID_ARG;

    size_t lm = ctx->lay.loc_m;
    size_t N = ctx->lay.N;
    size_t loc_elems = ctx->lay.lld * ctx->lay.loc_n;

    if (loc_elems > 0) {
        if (cudaMemcpyAsync(ctx->d_Z, h_Z_loc, loc_elems * sizeof(em_cplx_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return HOB_ERR_SOLVER;
        }
    }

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

int hob_dist_barrier(void) {
    return (MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS) ? HOB_OK : HOB_ERR_SOLVER;
}

const char *hob_dist_backend_name(const hob_dist_ctx_t *ctx) {
    (void)ctx;
    return "cuda+mpi+cusolverMp";
}

} /* extern "C" */

#endif /* EM_ENABLE_MPI */
