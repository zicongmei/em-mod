#include "hob_io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int hob_io_write_weights_csv(const hob_basis_set_t *b,
                             const hob_solution_t *sol,
                             const char *path) {
    if (!b || !sol || !sol->I_sol || !sol->freqs_hz || !path) {
        return HOB_ERR_INVALID_ARG;
    }
    FILE *fp = fopen(path, "w");
    if (!fp) return HOB_ERR_IO;

    size_t N = sol->num_basis;
    size_t nf = sol->num_freqs;

    fprintf(fp, "# em-hob Sarkar Higher-Order Basis frequency-domain currents\n");
    fprintf(fp,
            "# precision=%s num_basis=%zu num_quads=%zu num_edge=%zu "
            "num_interior=%zu max_order=%d num_freqs=%zu backend=%s\n",
            sol->precision_used ? sol->precision_used : EM_REAL_NAME,
            N, b->num_quads, b->num_edge_basis, b->num_interior_basis,
            b->max_order, nf,
            sol->backend_used ? sol->backend_used : "unknown");
    fprintf(fp, "# freqs_hz=");
    for (size_t fi = 0; fi < nf; ++fi) {
        fprintf(fp, "%s%.17g", (fi == 0 ? "" : ","), sol->freqs_hz[fi]);
    }
    fprintf(fp, "\n");

    fprintf(fp, "basis_idx,kind,quad_a,quad_b,i_long,j_trans,pos_x,pos_y,pos_z");
    for (size_t fi = 0; fi < nf; ++fi) {
        fprintf(fp, ",re_f%zu,im_f%zu", fi, fi);
    }
    fprintf(fp, "\n");

    for (size_t n = 0; n < N; ++n) {
        const hob_basis_meta_t *m = &b->meta[n];
        const char *kstr = (m->kind == HOB_BASIS_EDGE) ? "EDGE" : "INTERIOR";
        fprintf(fp, "%zu,%s,%d,%d,%u,%u," EM_REAL_FMT_SHORT "," EM_REAL_FMT_SHORT
                "," EM_REAL_FMT_SHORT,
                n, kstr, m->quad_a, m->quad_b,
                (unsigned)m->i_long, (unsigned)m->j_trans,
                (double)m->pos.x, (double)m->pos.y, (double)m->pos.z);
        for (size_t fi = 0; fi < nf; ++fi) {
            em_cplx_t val = sol->I_sol[fi * N + n];
            fprintf(fp, "," EM_REAL_FMT "," EM_REAL_FMT,
                    (double)val.re, (double)val.im);
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
    return HOB_OK;
}

int hob_io_write_current_msh(const hob_geom_t *g,
                             const hob_basis_set_t *b,
                             const hob_solution_t *sol,
                             const char *path) {
    if (!g || !b || !sol || !sol->I_sol || !path) return HOB_ERR_INVALID_ARG;
    size_t nq = g->num_quads;
    size_t nf = sol->num_freqs;

    em_cplx_t *J_all = (em_cplx_t *)malloc(nf * 3 * nq * sizeof(em_cplx_t));
    double *mags = (double *)malloc(nf * nq * sizeof(double));
    if (!J_all || !mags) {
        free(J_all);
        free(mags);
        return HOB_ERR_ALLOC;
    }

    double peak_global = 0.0;
    for (size_t fi = 0; fi < nf; ++fi) {
        int rc = hob_eval_centroid_currents(g, b, sol, fi, J_all + fi * 3 * nq);
        if (rc != HOB_OK) {
            free(J_all);
            free(mags);
            return rc;
        }
        for (size_t q = 0; q < nq; ++q) {
            const em_cplx_t *jq = J_all + fi * 3 * nq + 3 * q;
            double m = sqrt((double)(cplx_abs2(jq[0]) + cplx_abs2(jq[1]) +
                                     cplx_abs2(jq[2])));
            mags[fi * nq + q] = m;
            if (m > peak_global) peak_global = m;
        }
    }

    FILE *fp = fopen(path, "w");
    if (!fp) {
        free(J_all);
        free(mags);
        return HOB_ERR_IO;
    }

    fprintf(fp, "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n");
    fprintf(fp, "$Nodes\n%zu\n", g->num_verts);
    for (size_t i = 0; i < g->num_verts; ++i) {
        fprintf(fp, "%zu %.12g %.12g %.12g\n", i + 1,
                (double)g->verts[i].x, (double)g->verts[i].y,
                (double)g->verts[i].z);
    }
    fprintf(fp, "$EndNodes\n");
    fprintf(fp, "$Elements\n%zu\n", nq);
    for (size_t q = 0; q < nq; ++q) {
        fprintf(fp, "%zu 3 2 1 1 %d %d %d %d\n", q + 1,
                g->quads[q].v[0] + 1, g->quads[q].v[1] + 1,
                g->quads[q].v[2] + 1, g->quads[q].v[3] + 1);
    }
    fprintf(fp, "$EndElements\n");

    double floor_db = (peak_global > 0.0) ? (20.0 * log10(peak_global) - 60.0)
                                          : -60.0;
    double floor_amp = (peak_global > 0.0) ? (peak_global * 1e-3) : 0.0;

    for (size_t fi = 0; fi < nf; ++fi) {
        fprintf(fp, "$ElementData\n1\n\"|J_surface(f)| (dB A/m)\"\n"
                    "1\n%.15g\n3\n%zu\n1\n%zu\n",
                sol->freqs_hz[fi], fi, nq);
        for (size_t q = 0; q < nq; ++q) {
            double v = mags[fi * nq + q];
            double db = (v > floor_amp && v > 0.0) ? (20.0 * log10(v)) : floor_db;
            fprintf(fp, "%zu %.8g\n", q + 1, db);
        }
        fprintf(fp, "$EndElementData\n");
    }

    fclose(fp);
    free(J_all);
    free(mags);
    return HOB_OK;
}
