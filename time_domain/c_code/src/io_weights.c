#include "io_weights.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static const char *basis_type_str(em_basis_type_t t) {
    switch (t) {
    case EM_BASIS_RWG: return "RWG";
    case EM_BASIS_WIRE: return "WIRE";
    case EM_BASIS_JUNCTION: return "JUNCTION";
    default: return "UNKNOWN";
    }
}

int em_io_write_laguerre_weights_csv(const em_basis_set_t *b,
                                     const em_mod_solution_t *sol,
                                     const char *path) {
    if (!b || !sol || !sol->u || !path) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "w");
    if (!fp) return EM_ERR_IO;

    size_t N = sol->num_basis;
    int I = sol->max_degree;

    fprintf(fp,
            "# em-mod Laguerre basis weights (Hertz vector potential u_{n,i})\n"
            "# precision=%s num_basis=%zu num_rwg=%zu num_wire=%zu num_junc=%zu "
            "max_degree=%d scale_s=" EM_REAL_FMT "\n",
            EM_REAL_NAME, N, b->num_rwg, b->num_wire, b->num_junc, I,
            (double)sol->s);
    fprintf(fp, "basis_idx,type,elem_a,elem_b,pos_x,pos_y,pos_z");
    for (int i = 0; i <= I; ++i) {
        fprintf(fp, ",u_%d", i);
    }
    fprintf(fp, "\n");

    for (size_t n = 0; n < N; ++n) {
        em_basis_type_t bt = em_basis_type(b, n);
        int ea = -1, eb = -1;
        if (bt == EM_BASIS_RWG) {
            ea = b->rwg[n].tri_plus;
            eb = b->rwg[n].tri_minus;
        } else if (bt == EM_BASIS_WIRE) {
            const em_wire_basis_t *w = &b->wire[n - b->num_rwg];
            ea = w->seg_plus;
            eb = w->seg_minus;
        } else {
            const em_junc_basis_t *jb = &b->junc[n - b->num_rwg - b->num_wire];
            ea = jb->v_junc;
            eb = jb->seg_idx;
        }
        vec3_t pos = em_basis_position(b, n);
        fprintf(fp,
                "%zu,%s,%d,%d," EM_REAL_FMT_SHORT "," EM_REAL_FMT_SHORT
                "," EM_REAL_FMT_SHORT,
                n, basis_type_str(bt), ea, eb, (double)pos.x, (double)pos.y,
                (double)pos.z);
        for (int i = 0; i <= I; ++i) {
            fprintf(fp, "," EM_REAL_FMT, (double)sol->u[(size_t)i * N + n]);
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
    return EM_OK;
}

int em_io_write_laguerre_weights_bin(const em_basis_set_t *b,
                                     const em_mod_solution_t *sol,
                                     const char *path) {
    if (!b || !sol || !sol->u || !path) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "wb");
    if (!fp) return EM_ERR_IO;

    const char magic[4] = {'E', 'M', 'M', 'D'};
    uint32_t version = 1;
    uint32_t real_bytes = (uint32_t)sizeof(em_real_t);
    uint32_t reserved = 0;
    uint64_t hdr[5] = {
        (uint64_t)sol->num_basis,
        (uint64_t)b->num_rwg,
        (uint64_t)b->num_wire,
        (uint64_t)b->num_junc,
        (uint64_t)sol->max_degree
    };
    size_t count = (size_t)(sol->max_degree + 1) * sol->num_basis;

    int ok = (fwrite(magic, 1, 4, fp) == 4) &&
             (fwrite(&version, sizeof(uint32_t), 1, fp) == 1) &&
             (fwrite(&real_bytes, sizeof(uint32_t), 1, fp) == 1) &&
             (fwrite(&reserved, sizeof(uint32_t), 1, fp) == 1) &&
             (fwrite(hdr, sizeof(uint64_t), 5, fp) == 5) &&
             (fwrite(&sol->s, sizeof(em_real_t), 1, fp) == 1) &&
             (fwrite(sol->u, sizeof(em_real_t), count, fp) == count);
    fclose(fp);
    return ok ? EM_OK : EM_ERR_IO;
}

int em_io_write_time_weights_csv(const em_mod_solution_t *sol,
                                 em_real_t t_start, em_real_t t_end,
                                 size_t n_times, const char *path) {
    if (!sol || !sol->u || !path || n_times == 0 || t_end < t_start) {
        return EM_ERR_INVALID_ARG;
    }

    size_t N = sol->num_basis;
    em_real_t *times = (em_real_t *)malloc(n_times * sizeof(em_real_t));
    em_real_t *I_mat = (em_real_t *)malloc(n_times * N * sizeof(em_real_t));
    if (!times || !I_mat) {
        free(times);
        free(I_mat);
        return EM_ERR_ALLOC;
    }

    for (size_t k = 0; k < n_times; ++k) {
        times[k] = (n_times == 1)
                       ? t_start
                       : (t_start + (t_end - t_start) * (em_real_t)k /
                                        (em_real_t)(n_times - 1));
    }

    int rc = em_mod_reconstruct_weights(sol, times, n_times, I_mat, NULL);
    if (rc != EM_OK) {
        free(times);
        free(I_mat);
        return rc;
    }

    FILE *fp = fopen(path, "w");
    if (!fp) {
        free(times);
        free(I_mat);
        return EM_ERR_IO;
    }

    fprintf(fp, "# em-mod time-domain current basis weights I_n(t)\n");
    fprintf(fp,
            "# precision=%s num_basis=%zu n_times=%zu t_start=" EM_REAL_FMT
            " t_end=" EM_REAL_FMT "\n",
            EM_REAL_NAME, N, n_times, (double)t_start, (double)t_end);
    fprintf(fp, "time_sec");
    for (size_t n = 0; n < N; ++n) {
        fprintf(fp, ",I_%zu", n);
    }
    fprintf(fp, "\n");

    for (size_t k = 0; k < n_times; ++k) {
        fprintf(fp, EM_REAL_FMT, (double)times[k]);
        const em_real_t *row = I_mat + k * N;
        for (size_t n = 0; n < N; ++n) {
            fprintf(fp, "," EM_REAL_FMT, (double)row[n]);
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
    free(times);
    free(I_mat);
    return EM_OK;
}
