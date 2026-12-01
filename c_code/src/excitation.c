#include "excitation.h"
#include "laguerre.h"
#include "quadrature.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* -------------------- Waveforms -------------------- */

void em_waveform_init_gaussian(em_waveform_t *w, em_real_t amplitude,
                               em_real_t t0_sec, em_real_t sigma_sec) {
    memset(w, 0, sizeof(*w));
    w->type = EM_WAVE_GAUSSIAN;
    w->amplitude = amplitude;
    w->t0 = t0_sec;
    w->sigma = sigma_sec;
}

void em_waveform_init_gaussian_lm(em_waveform_t *w, em_real_t E0_scale,
                                  em_real_t t0_lm, em_real_t width_lm) {
    /*
     * Dissertation Eq. (3.34)-(3.35):
     *   g(t) = E0_scale * (4 / (sqrt(pi) * T)) * exp(-(4*(c*t - c*t0)/T)^2)
     * Mapping to A * exp(-0.5 * ((t - t0)/sigma)^2):
     *   1 / (2 * sigma^2) = (4 * c / T)^2  =>  sigma = T / (4 * sqrt(2) * c)
     */
    em_real_t t0_sec = t0_lm / EM_C0;
    em_real_t sigma_sec = width_lm / (EM_R(4.0) * EM_SQRT(EM_R(2.0)) * EM_C0);
    em_real_t amp = E0_scale * (EM_R(4.0) / (EM_SQRT(EM_PI) * width_lm));
    em_waveform_init_gaussian(w, amp, t0_sec, sigma_sec);
}

void em_waveform_init_gaussian_deriv(em_waveform_t *w, em_real_t amplitude,
                                     em_real_t t0_sec, em_real_t sigma_sec) {
    memset(w, 0, sizeof(*w));
    w->type = EM_WAVE_GAUSSIAN_DERIV;
    w->amplitude = amplitude;
    w->t0 = t0_sec;
    w->sigma = sigma_sec;
}

void em_waveform_init_mod_gaussian(em_waveform_t *w, em_real_t amplitude,
                                   em_real_t t0_sec, em_real_t sigma_sec,
                                   em_real_t f0_hz) {
    memset(w, 0, sizeof(*w));
    w->type = EM_WAVE_MOD_GAUSSIAN;
    w->amplitude = amplitude;
    w->t0 = t0_sec;
    w->sigma = sigma_sec;
    w->f0 = f0_hz;
}

void em_waveform_init_triangular(em_waveform_t *w, em_real_t amplitude,
                                 em_real_t t_start_sec, em_real_t t_peak_sec,
                                 em_real_t t_end_sec) {
    memset(w, 0, sizeof(*w));
    w->type = EM_WAVE_TRIANGULAR;
    w->amplitude = amplitude;
    w->t_start = t_start_sec;
    w->t0 = t_peak_sec;
    w->t_end = t_end_sec;
}

static int build_natural_cubic_spline(size_t n, const em_real_t *x,
                                      const em_real_t *y, em_real_t *m) {
    if (n < 2) return EM_ERR_INVALID_ARG;
    for (size_t i = 0; i < n; ++i) m[i] = EM_R(0.0);
    if (n == 2) return EM_OK;

    em_real_t *h = (em_real_t *)malloc((n - 1) * sizeof(em_real_t));
    em_real_t *alpha = (em_real_t *)malloc(n * sizeof(em_real_t));
    em_real_t *l = (em_real_t *)malloc(n * sizeof(em_real_t));
    em_real_t *mu = (em_real_t *)malloc(n * sizeof(em_real_t));
    em_real_t *z = (em_real_t *)malloc(n * sizeof(em_real_t));
    if (!h || !alpha || !l || !mu || !z) {
        free(h); free(alpha); free(l); free(mu); free(z);
        return EM_ERR_ALLOC;
    }

    for (size_t i = 0; i < n - 1; ++i) {
        h[i] = x[i + 1] - x[i];
        if (!(h[i] > EM_R(0.0))) {
            free(h); free(alpha); free(l); free(mu); free(z);
            return EM_ERR_PARSE;
        }
    }
    for (size_t i = 1; i < n - 1; ++i) {
        alpha[i] = (EM_R(3.0) / h[i]) * (y[i + 1] - y[i]) -
                   (EM_R(3.0) / h[i - 1]) * (y[i] - y[i - 1]);
    }
    l[0] = EM_R(1.0);
    mu[0] = EM_R(0.0);
    z[0] = EM_R(0.0);
    for (size_t i = 1; i < n - 1; ++i) {
        l[i] = EM_R(2.0) * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }
    l[n - 1] = EM_R(1.0);
    z[n - 1] = EM_R(0.0);
    m[n - 1] = EM_R(0.0);
    for (size_t j = n - 1; j-- > 0;) {
        m[j] = z[j] - mu[j] * m[j + 1];
    }
    /* Store true second derivatives M_i = 2 * c_i */
    for (size_t i = 0; i < n; ++i) {
        m[i] *= EM_R(2.0);
    }

    free(h); free(alpha); free(l); free(mu); free(z);
    return EM_OK;
}

int em_waveform_load_sampled(em_waveform_t *w, const char *path,
                             em_real_t amplitude_scale, em_real_t time_scale) {
    if (!w || !path || !(time_scale > EM_R(0.0))) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "r");
    if (!fp) return EM_ERR_IO;

    memset(w, 0, sizeof(*w));
    w->type = EM_WAVE_SAMPLED;
    w->amplitude = amplitude_scale;

    size_t cap = 64, n = 0;
    em_real_t *ts = (em_real_t *)malloc(cap * sizeof(em_real_t));
    em_real_t *ys = (em_real_t *)malloc(cap * sizeof(em_real_t));
    if (!ts || !ys) {
        free(ts); free(ys); fclose(fp);
        return EM_ERR_ALLOC;
    }

    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '\0' || *p == '#') continue;
        /* Replace commas with spaces to support CSV or whitespace files */
        for (char *q = p; *q; ++q) {
            if (*q == ',') *q = ' ';
        }
        double tv, yv;
        if (sscanf(p, "%lf %lf", &tv, &yv) != 2) {
            continue; /* Skip header line if present */
        }
        if (n == cap) {
            cap *= 2;
            em_real_t *nts = (em_real_t *)realloc(ts, cap * sizeof(em_real_t));
            em_real_t *nys = (em_real_t *)realloc(ys, cap * sizeof(em_real_t));
            if (!nts || !nys) {
                free(nts ? nts : ts);
                free(nys ? nys : ys);
                fclose(fp);
                return EM_ERR_ALLOC;
            }
            ts = nts;
            ys = nys;
        }
        ts[n] = EM_R(tv) * time_scale;
        ys[n] = EM_R(yv);
        ++n;
    }
    fclose(fp);

    if (n < 2) {
        free(ts); free(ys);
        return EM_ERR_PARSE;
    }

    em_real_t *m = (em_real_t *)malloc(n * sizeof(em_real_t));
    if (!m) {
        free(ts); free(ys);
        return EM_ERR_ALLOC;
    }
    int rc = build_natural_cubic_spline(n, ts, ys, m);
    if (rc != EM_OK) {
        free(ts); free(ys); free(m);
        return rc;
    }

    w->num_samples = n;
    w->sample_t = ts;
    w->sample_y = ys;
    w->spline_m = m;
    w->t_start = ts[0];
    w->t_end = ts[n - 1];
    w->t0 = EM_R(0.5) * (w->t_start + w->t_end);
    return EM_OK;
}

void em_waveform_free(em_waveform_t *w) {
    if (!w) return;
    free(w->sample_t);
    free(w->sample_y);
    free(w->spline_m);
    memset(w, 0, sizeof(*w));
}

static int waveform_clone(em_waveform_t *dst, const em_waveform_t *src) {
    *dst = *src;
    dst->sample_t = NULL;
    dst->sample_y = NULL;
    dst->spline_m = NULL;
    if (src->type == EM_WAVE_SAMPLED && src->num_samples > 0) {
        size_t n = src->num_samples;
        dst->sample_t = (em_real_t *)malloc(n * sizeof(em_real_t));
        dst->sample_y = (em_real_t *)malloc(n * sizeof(em_real_t));
        dst->spline_m = (em_real_t *)malloc(n * sizeof(em_real_t));
        if (!dst->sample_t || !dst->sample_y || !dst->spline_m) {
            em_waveform_free(dst);
            return EM_ERR_ALLOC;
        }
        memcpy(dst->sample_t, src->sample_t, n * sizeof(em_real_t));
        memcpy(dst->sample_y, src->sample_y, n * sizeof(em_real_t));
        memcpy(dst->spline_m, src->spline_m, n * sizeof(em_real_t));
    }
    return EM_OK;
}

em_real_t em_waveform_eval(const em_waveform_t *w, em_real_t t) {
    if (!w) return EM_R(0.0);
    switch (w->type) {
    case EM_WAVE_GAUSSIAN: {
        em_real_t u = (t - w->t0) / w->sigma;
        if (EM_FABS(u) > EM_R(10.0)) return EM_R(0.0);
        return w->amplitude * EM_EXP(EM_R(-0.5) * u * u);
    }
    case EM_WAVE_GAUSSIAN_DERIV: {
        em_real_t u = (t - w->t0) / w->sigma;
        if (EM_FABS(u) > EM_R(10.0)) return EM_R(0.0);
        /* Unit peak magnitude at u = +-1: -u * exp(0.5 * (1 - u^2)) */
        return w->amplitude * (-u) * EM_EXP(EM_R(0.5) * (EM_R(1.0) - u * u));
    }
    case EM_WAVE_MOD_GAUSSIAN: {
        em_real_t u = (t - w->t0) / w->sigma;
        if (EM_FABS(u) > EM_R(10.0)) return EM_R(0.0);
        return w->amplitude * EM_COS(EM_R(2.0) * EM_PI * w->f0 * (t - w->t0)) *
               EM_EXP(EM_R(-0.5) * u * u);
    }
    case EM_WAVE_TRIANGULAR: {
        if (t <= w->t_start || t >= w->t_end) return EM_R(0.0);
        if (t <= w->t0) {
            em_real_t d = w->t0 - w->t_start;
            return (d > EM_R(0.0)) ? w->amplitude * ((t - w->t_start) / d)
                                   : EM_R(0.0);
        }
        em_real_t d = w->t_end - w->t0;
        return (d > EM_R(0.0)) ? w->amplitude * ((w->t_end - t) / d)
                               : EM_R(0.0);
    }
    case EM_WAVE_SAMPLED: {
        if (w->num_samples < 2 || t < w->t_start || t > w->t_end) {
            return EM_R(0.0);
        }
        size_t lo = 0, hi = w->num_samples - 1;
        while (hi - lo > 1) {
            size_t mid = (lo + hi) >> 1;
            if (w->sample_t[mid] <= t) lo = mid;
            else hi = mid;
        }
        em_real_t h = w->sample_t[hi] - w->sample_t[lo];
        em_real_t a = (w->sample_t[hi] - t) / h;
        em_real_t b = (t - w->sample_t[lo]) / h;
        em_real_t val = a * w->sample_y[lo] + b * w->sample_y[hi] +
                        ((a * a * a - a) * w->spline_m[lo] +
                         (b * b * b - b) * w->spline_m[hi]) *
                            (h * h) / EM_R(6.0);
        return w->amplitude * val;
    }
    default:
        return EM_R(0.0);
    }
}

void em_waveform_support(const em_waveform_t *w, em_real_t *t_min,
                         em_real_t *t_max) {
    em_real_t a = EM_R(0.0), b = EM_R(0.0);
    switch (w->type) {
    case EM_WAVE_GAUSSIAN:
    case EM_WAVE_GAUSSIAN_DERIV:
    case EM_WAVE_MOD_GAUSSIAN:
        a = w->t0 - EM_R(8.0) * w->sigma;
        b = w->t0 + EM_R(8.0) * w->sigma;
        break;
    case EM_WAVE_TRIANGULAR:
    case EM_WAVE_SAMPLED:
        a = w->t_start;
        b = w->t_end;
        break;
    }
    if (t_min) *t_min = a;
    if (t_max) *t_max = b;
}

static em_real_t eval_wave_cb(em_real_t t, const void *ctx) {
    return em_waveform_eval((const em_waveform_t *)ctx, t);
}

em_real_t em_waveform_optimal_s(const em_waveform_t *w) {
    em_real_t tmin = EM_R(0.0), tmax = EM_R(0.0);
    em_waveform_support(w, &tmin, &tmax);
    return em_laguerre_optimal_s(eval_wave_cb, NULL, w, tmin, tmax);
}

/* -------------------- Source Setup -------------------- */

void em_source_init_plane_wave(em_source_t *src, vec3_t k_dir, vec3_t E0,
                               vec3_t r_ref, const em_waveform_t *wave) {
    memset(src, 0, sizeof(*src));
    src->type = EM_SRC_PLANE_WAVE;
    src->k_hat = vec3_normalize(k_dir);
    src->E0 = E0;
    src->r_ref = r_ref;
    if (wave) {
        waveform_clone(&src->wave, wave);
    }
}

int em_source_init_wire_voltage(em_source_t *src, const em_wire_port_t *ports,
                                size_t num_ports, const em_waveform_t *wave) {
    if (!src || !ports || num_ports == 0 || !wave) return EM_ERR_INVALID_ARG;
    memset(src, 0, sizeof(*src));
    src->type = EM_SRC_WIRE_VOLTAGE;
    if (waveform_clone(&src->wave, wave) != EM_OK) {
        return EM_ERR_ALLOC;
    }
    src->ports = (em_wire_port_t *)malloc(num_ports * sizeof(em_wire_port_t));
    if (!src->ports) {
        em_waveform_free(&src->wave);
        return EM_ERR_ALLOC;
    }
    memcpy(src->ports, ports, num_ports * sizeof(em_wire_port_t));
    src->num_ports = num_ports;
    return EM_OK;
}

void em_source_free(em_source_t *src) {
    if (!src) return;
    em_waveform_free(&src->wave);
    free(src->ports);
    memset(src, 0, sizeof(*src));
}

/* -------------------- Omega_{m,i} Assembly -------------------- */

typedef struct {
    const em_waveform_t *wave;
    em_real_t delay;
} shifted_wave_ctx_t;

static em_real_t shifted_wave_cb(em_real_t t, const void *ctx) {
    const shifted_wave_ctx_t *sc = (const shifted_wave_ctx_t *)ctx;
    return em_waveform_eval(sc->wave, t - sc->delay);
}

int em_excitation_assemble_omega(const em_geom_t *g, const em_basis_set_t *b,
                                 const em_source_t *src, em_real_t s,
                                 int max_deg, int tri_quad_pts,
                                 int wire_quad_pts, em_real_t *Omega_out) {
    if (!g || !b || !src || !Omega_out || s <= EM_R(0.0) || max_deg < 0) {
        return EM_ERR_INVALID_ARG;
    }

    size_t N = b->num_total;
    size_t deg_count = (size_t)(max_deg + 1);
    memset(Omega_out, 0, deg_count * N * sizeof(em_real_t));

    em_real_t base_tmin = EM_R(0.0), base_tmax = EM_R(0.0);
    em_waveform_support(&src->wave, &base_tmin, &base_tmax);

    if (src->type == EM_SRC_WIRE_VOLTAGE) {
        em_real_t *v = (em_real_t *)malloc(deg_count * sizeof(em_real_t));
        if (!v) return EM_ERR_ALLOC;
        int rc = em_laguerre_transform(eval_wave_cb, &src->wave, s, max_deg,
                                       base_tmin, base_tmax, v);
        if (rc != EM_OK) {
            free(v);
            return rc;
        }
        for (size_t p = 0; p < src->num_ports; ++p) {
            int idx = src->ports[p].basis_idx;
            if (idx < (int)b->num_rwg || (size_t)idx >= b->num_total) {
                free(v);
                return EM_ERR_INVALID_ARG;
            }
            em_real_t wt = src->ports[p].weight;
            for (size_t i = 0; i < deg_count; ++i) {
                Omega_out[i * N + (size_t)idx] += wt * v[i];
            }
        }
        free(v);
        return EM_OK;
    }

    /* EM_SRC_PLANE_WAVE: illuminate RWG triangles, wire segments, and junctions. */
    em_tri_quad_t tq;
    em_line_quad_t lq;
    int rc = em_tri_quad_create(tri_quad_pts > 0 ? tri_quad_pts : 7, &tq);
    if (rc != EM_OK) return rc;
    rc = em_line_quad_create(wire_quad_pts > 0 ? wire_quad_pts : 10, &lq);
    if (rc != EM_OK) {
        em_tri_quad_free(&tq);
        return rc;
    }

    /* 1. RWG basis functions (grouped by triangle) */
    if (g->num_tris > 0 && b->num_rwg > 0) {
        int err_flag = 0;
        #pragma omp parallel
        {
            em_real_t *v_loc =
                (em_real_t *)malloc(deg_count * sizeof(em_real_t));
            if (!v_loc) {
                #pragma omp atomic write
                err_flag = 1;
            }
            #pragma omp for schedule(dynamic, 16)
            for (size_t t = 0; t < g->num_tris; ++t) {
                if (!v_loc) continue;
                const em_tri_inc_t *inc = &b->tri_inc[t];
                if (inc->count == 0) continue;

                vec3_t v0 = g->verts[g->tris[t][0]];
                vec3_t v1 = g->verts[g->tris[t][1]];
                vec3_t v2 = g->verts[g->tris[t][2]];
                em_real_t area = g->tri_areas[t];

                for (int q = 0; q < tq.n; ++q) {
                    vec3_t pos = em_tri_bary_point(v0, v1, v2, tq.l0[q],
                                                   tq.l1[q], tq.l2[q]);
                    em_real_t delay =
                        vec3_dot(vec3_sub(pos, src->r_ref), src->k_hat) / EM_C0;
                    shifted_wave_ctx_t sc = {&src->wave, delay};
                    em_laguerre_transform(shifted_wave_cb, &sc, s, max_deg,
                                          base_tmin + delay, base_tmax + delay,
                                          v_loc);
                    em_real_t aw = area * tq.w[q];
                    for (int k = 0; k < inc->count; ++k) {
                        int m = inc->basis_idx[k];
                        vec3_t fm =
                            em_rwg_eval(g, &b->rwg[m], inc->sign[k], pos);
                        em_real_t proj = aw * vec3_dot(fm, src->E0);
                        for (size_t i = 0; i < deg_count; ++i) {
                            #pragma omp atomic
                            Omega_out[i * N + (size_t)m] += proj * v_loc[i];
                        }
                    }
                }
            }
            free(v_loc);
        }
        if (err_flag) {
            em_tri_quad_free(&tq);
            em_line_quad_free(&lq);
            return EM_ERR_ALLOC;
        }
    }

    /* 2. Wire segments (covers WIRE bases AND wire half-segment of JUNCTION bases) */
    if (g->num_segs > 0 && (b->num_wire > 0 || b->num_junc > 0)) {
        em_real_t *v_loc = (em_real_t *)malloc(deg_count * sizeof(em_real_t));
        if (!v_loc) {
            em_tri_quad_free(&tq);
            em_line_quad_free(&lq);
            return EM_ERR_ALLOC;
        }
        for (size_t seg = 0; seg < g->num_segs; ++seg) {
            const em_seg_inc_t *inc = &b->seg_inc[seg];
            if (inc->count == 0) continue;

            vec3_t r0 = g->verts[g->segs[seg].v[0]];
            vec3_t dr = vec3_sub(g->verts[g->segs[seg].v[1]], r0);
            em_real_t L = g->segs[seg].length;

            for (int q = 0; q < lq.n; ++q) {
                vec3_t pos = vec3_axpy(lq.x[q], dr, r0);
                em_real_t delay =
                    vec3_dot(vec3_sub(pos, src->r_ref), src->k_hat) / EM_C0;
                shifted_wave_ctx_t sc = {&src->wave, delay};
                em_laguerre_transform(shifted_wave_cb, &sc, s, max_deg,
                                      base_tmin + delay, base_tmax + delay,
                                      v_loc);
                em_real_t lw = L * lq.w[q];
                for (int k = 0; k < inc->count; ++k) {
                    int m = inc->basis_idx[k];
                    vec3_t fm =
                        em_seg_basis_eval(g, b, m, inc->sign[k], pos);
                    em_real_t proj = lw * vec3_dot(fm, src->E0);
                    for (size_t i = 0; i < deg_count; ++i) {
                        Omega_out[i * N + (size_t)m] += proj * v_loc[i];
                    }
                }
            }
        }
        free(v_loc);
    }

    /*
     * 3. Surface attachment ring of JUNCTION bases
     *    Graded radial Duffy coordinates: s = u^2, ds = 2*u*du.
     */
    if (b->num_junc > 0) {
        em_real_t *v_loc = (em_real_t *)malloc(deg_count * sizeof(em_real_t));
        if (!v_loc) {
            em_tri_quad_free(&tq);
            em_line_quad_free(&lq);
            return EM_ERR_ALLOC;
        }
        for (size_t j = 0; j < b->num_junc; ++j) {
            const em_junc_basis_t *jb = &b->junc[j];
            size_t m = b->num_rwg + b->num_wire + j;
            vec3_t vj = jb->junc_pos;

            for (int kt = 0; kt < jb->num_tris; ++kt) {
                const em_junc_tri_t *jt = &jb->tris[kt];
                vec3_t d1 = vec3_sub(g->verts[jt->v_opp[0]], vj);
                vec3_t d2 = vec3_sub(g->verts[jt->v_opp[1]], vj);
                em_real_t scale = EM_R(-2.0) * jt->area / jb->theta_sum;

                for (int it = 0; it < lq.n; ++it) {
                    em_real_t tv = lq.x[it];
                    em_real_t wt = lq.w[it];
                    vec3_t qv = vec3_add(vec3_scale(d1, EM_R(1.0) - tv),
                                         vec3_scale(d2, tv));
                    em_real_t q2 = vec3_norm2(qv);
                    em_real_t q_dot_E0 = vec3_dot(qv, src->E0);

                    for (int is = 0; is < lq.n; ++is) {
                        em_real_t u = lq.x[is];
                        em_real_t sv = u * u;
                        em_real_t ws = EM_R(2.0) * u * lq.w[is];
                        vec3_t pos = vec3_axpy(sv, qv, vj);
                        em_real_t delay =
                            vec3_dot(vec3_sub(pos, src->r_ref), src->k_hat) /
                            EM_C0;
                        shifted_wave_ctx_t sc = {&src->wave, delay};
                        em_laguerre_transform(shifted_wave_cb, &sc, s, max_deg,
                                              base_tmin + delay,
                                              base_tmax + delay, v_loc);
                        /* f_surf * dS = scale * (1 - s^2) * q / |q|^2 (2u du) dt */
                        em_real_t proj = (ws * wt) * scale *
                                         (EM_R(1.0) - sv * sv) * q_dot_E0 / q2;
                        for (size_t i = 0; i < deg_count; ++i) {
                            Omega_out[i * N + m] += proj * v_loc[i];
                        }
                    }
                }
            }
        }
        free(v_loc);
    }

    em_tri_quad_free(&tq);
    em_line_quad_free(&lq);
    return EM_OK;
}
