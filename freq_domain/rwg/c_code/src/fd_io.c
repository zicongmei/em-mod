#include "fd_io.h"

#include <stdio.h>

static const char *basis_type_str(em_basis_type_t t) {
    switch (t) {
    case EM_BASIS_RWG: return "RWG";
    case EM_BASIS_WIRE: return "WIRE";
    case EM_BASIS_JUNCTION: return "JUNCTION";
    default: return "UNKNOWN";
    }
}

int fd_io_write_freq_weights_csv(const em_basis_set_t *b,
                                 const fd_solution_t *sol,
                                 const char *path) {
    if (!b || !sol || !sol->I_sol || !sol->freqs_hz || !path) {
        return EM_ERR_INVALID_ARG;
    }

    FILE *fp = fopen(path, "w");
    if (!fp) return EM_ERR_IO;

    size_t N = sol->num_basis;
    size_t nf = sol->num_freqs;

    fprintf(fp, "# em-fd frequency-domain EFIE MoM complex basis currents I_n(f)\n");
    fprintf(fp,
            "# precision=%s num_basis=%zu num_rwg=%zu num_wire=%zu num_junc=%zu "
            "num_freqs=%zu backend=%s\n",
            sol->precision_used ? sol->precision_used : EM_REAL_NAME,
            N, b->num_rwg, b->num_wire, b->num_junc, nf,
            sol->backend_used ? sol->backend_used : "unknown");
    fprintf(fp, "# freqs_hz=");
    for (size_t fi = 0; fi < nf; ++fi) {
        fprintf(fp, "%s%.17g", (fi == 0 ? "" : ","), sol->freqs_hz[fi]);
    }
    fprintf(fp, "\n");

    fprintf(fp, "basis_idx,type,elem_a,elem_b,pos_x,pos_y,pos_z");
    for (size_t fi = 0; fi < nf; ++fi) {
        fprintf(fp, ",re_f%zu,im_f%zu", fi, fi);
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
        fprintf(fp, "%zu,%s,%d,%d," EM_REAL_FMT_SHORT "," EM_REAL_FMT_SHORT
                "," EM_REAL_FMT_SHORT,
                n, basis_type_str(bt), ea, eb,
                (double)pos.x, (double)pos.y, (double)pos.z);
        for (size_t fi = 0; fi < nf; ++fi) {
            em_cplx_t val = sol->I_sol[fi * N + n];
            fprintf(fp, "," EM_REAL_FMT "," EM_REAL_FMT,
                    (double)val.re, (double)val.im);
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
    return EM_OK;
}
