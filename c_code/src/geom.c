#include "geom.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

void em_geom_init(em_geom_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
}

void em_geom_free(em_geom_t *g) {
    if (!g) return;
    free(g->verts);
    free(g->tris);
    free(g->segs);
    free(g->tri_centroids);
    free(g->tri_normals);
    free(g->tri_areas);
    free(g->tri_h);
    memset(g, 0, sizeof(*g));
}

int em_geom_add_vertex(em_geom_t *g, vec3_t p) {
    if (!g) return EM_ERR_INVALID_ARG;
    if (g->num_verts == g->cap_verts) {
        size_t ncap = (g->cap_verts == 0) ? 64 : g->cap_verts * 2;
        vec3_t *nv = (vec3_t *)realloc(g->verts, ncap * sizeof(vec3_t));
        if (!nv) return EM_ERR_ALLOC;
        g->verts = nv;
        g->cap_verts = ncap;
    }
    int idx = (int)g->num_verts;
    g->verts[g->num_verts++] = p;
    return idx;
}

int em_geom_add_triangle(em_geom_t *g, int v0, int v1, int v2) {
    if (!g || v0 == v1 || v1 == v2 || v0 == v2) return EM_ERR_INVALID_ARG;
    if (g->num_tris == g->cap_tris) {
        size_t ncap = (g->cap_tris == 0) ? 64 : g->cap_tris * 2;
        int (*nt)[3] = (int (*)[3])realloc(g->tris, ncap * sizeof(*nt));
        if (!nt) return EM_ERR_ALLOC;
        g->tris = nt;
        g->cap_tris = ncap;
    }
    int idx = (int)g->num_tris;
    g->tris[g->num_tris][0] = v0;
    g->tris[g->num_tris][1] = v1;
    g->tris[g->num_tris][2] = v2;
    g->num_tris++;
    return idx;
}

int em_geom_add_wire_seg(em_geom_t *g, int v0, int v1, em_real_t radius) {
    if (!g || v0 == v1 || radius <= EM_R(0.0)) return EM_ERR_INVALID_ARG;
    if (g->num_segs == g->cap_segs) {
        size_t ncap = (g->cap_segs == 0) ? 32 : g->cap_segs * 2;
        em_wire_seg_t *ns =
            (em_wire_seg_t *)realloc(g->segs, ncap * sizeof(em_wire_seg_t));
        if (!ns) return EM_ERR_ALLOC;
        g->segs = ns;
        g->cap_segs = ncap;
    }
    int idx = (int)g->num_segs;
    memset(&g->segs[idx], 0, sizeof(g->segs[idx]));
    g->segs[idx].v[0] = v0;
    g->segs[idx].v[1] = v1;
    g->segs[idx].radius = radius;
    g->num_segs++;
    return idx;
}

typedef struct {
    int64_t ix, iy, iz;
    int new_idx;
    int occupied;
} weld_entry_t;

static uint64_t hash_cell(int64_t ix, int64_t iy, int64_t iz) {
    uint64_t h = (uint64_t)ix * 73856093ULL ^ (uint64_t)iy * 19349663ULL ^
                 (uint64_t)iz * 83492791ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static int weld_vertices(em_geom_t *g, em_real_t tol) {
    if (g->num_verts == 0 || tol <= EM_R(0.0)) return EM_OK;

    size_t n = g->num_verts;
    int *remap = (int *)malloc(n * sizeof(int));
    vec3_t *new_verts = (vec3_t *)malloc(n * sizeof(vec3_t));
    if (!remap || !new_verts) {
        free(remap);
        free(new_verts);
        return EM_ERR_ALLOC;
    }

    size_t cap = 16;
    while (cap < n * 4) cap <<= 1;
    weld_entry_t *ht = (weld_entry_t *)calloc(cap, sizeof(weld_entry_t));
    if (!ht) {
        free(remap);
        free(new_verts);
        return EM_ERR_ALLOC;
    }

    double inv_cell = 1.0 / (double)tol;
    em_real_t tol2 = tol * tol;
    size_t new_count = 0;

    for (size_t i = 0; i < n; ++i) {
        vec3_t p = g->verts[i];
        int64_t cx = (int64_t)llround(floor((double)p.x * inv_cell));
        int64_t cy = (int64_t)llround(floor((double)p.y * inv_cell));
        int64_t cz = (int64_t)llround(floor((double)p.z * inv_cell));

        int found = -1;
        for (int dx = -1; dx <= 1 && found < 0; ++dx) {
            for (int dy = -1; dy <= 1 && found < 0; ++dy) {
                for (int dz = -1; dz <= 1 && found < 0; ++dz) {
                    int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                    size_t slot = (size_t)(hash_cell(qx, qy, qz) & (cap - 1));
                    while (ht[slot].occupied) {
                        if (ht[slot].ix == qx && ht[slot].iy == qy &&
                            ht[slot].iz == qz) {
                            int cand = ht[slot].new_idx;
                            if (vec3_dist2(p, new_verts[cand]) <= tol2) {
                                found = cand;
                                break;
                            }
                        }
                        slot = (slot + 1) & (cap - 1);
                    }
                }
            }
        }

        if (found >= 0) {
            remap[i] = found;
        } else {
            int nid = (int)new_count++;
            new_verts[nid] = p;
            remap[i] = nid;
            size_t slot = (size_t)(hash_cell(cx, cy, cz) & (cap - 1));
            while (ht[slot].occupied) slot = (slot + 1) & (cap - 1);
            ht[slot].ix = cx;
            ht[slot].iy = cy;
            ht[slot].iz = cz;
            ht[slot].new_idx = nid;
            ht[slot].occupied = 1;
        }
    }

    free(ht);

    size_t kept_tris = 0;
    for (size_t t = 0; t < g->num_tris; ++t) {
        int a = remap[g->tris[t][0]];
        int b = remap[g->tris[t][1]];
        int c = remap[g->tris[t][2]];
        if (a != b && b != c && a != c) {
            g->tris[kept_tris][0] = a;
            g->tris[kept_tris][1] = b;
            g->tris[kept_tris][2] = c;
            ++kept_tris;
        }
    }
    g->num_tris = kept_tris;

    size_t kept_segs = 0;
    for (size_t s = 0; s < g->num_segs; ++s) {
        int a = remap[g->segs[s].v[0]];
        int b = remap[g->segs[s].v[1]];
        if (a != b) {
            g->segs[kept_segs] = g->segs[s];
            g->segs[kept_segs].v[0] = a;
            g->segs[kept_segs].v[1] = b;
            ++kept_segs;
        }
    }
    g->num_segs = kept_segs;

    free(g->verts);
    g->verts = new_verts;
    g->num_verts = new_count;
    g->cap_verts = n;
    free(remap);
    return EM_OK;
}

int em_geom_finalize(em_geom_t *g, em_real_t weld_tol) {
    if (!g) return EM_ERR_INVALID_ARG;
    if (g->num_verts == 0 || (g->num_tris == 0 && g->num_segs == 0)) {
        return EM_ERR_GEOM;
    }

    for (size_t t = 0; t < g->num_tris; ++t) {
        for (int k = 0; k < 3; ++k) {
            if (g->tris[t][k] < 0 || (size_t)g->tris[t][k] >= g->num_verts) {
                return EM_ERR_GEOM;
            }
        }
    }
    for (size_t s = 0; s < g->num_segs; ++s) {
        for (int k = 0; k < 2; ++k) {
            if (g->segs[s].v[k] < 0 ||
                (size_t)g->segs[s].v[k] >= g->num_verts) {
                return EM_ERR_GEOM;
            }
        }
    }

#if EM_USE_FLOAT
    if (weld_tol > EM_R(0.0) && weld_tol < EM_R(1e-6)) {
        weld_tol = EM_R(1e-6);
    }
#endif
    if (weld_tol > EM_R(0.0)) {
        int rc = weld_vertices(g, weld_tol);
        if (rc != EM_OK) return rc;
    }

    free(g->tri_centroids);
    free(g->tri_normals);
    free(g->tri_areas);
    free(g->tri_h);
    g->tri_centroids = NULL;
    g->tri_normals = NULL;
    g->tri_areas = NULL;
    g->tri_h = NULL;

    if (g->num_tris > 0) {
        g->tri_centroids = (vec3_t *)malloc(g->num_tris * sizeof(vec3_t));
        g->tri_normals = (vec3_t *)malloc(g->num_tris * sizeof(vec3_t));
        g->tri_areas = (em_real_t *)malloc(g->num_tris * sizeof(em_real_t));
        g->tri_h = (em_real_t *)malloc(g->num_tris * sizeof(em_real_t));
        if (!g->tri_centroids || !g->tri_normals || !g->tri_areas ||
            !g->tri_h) {
            return EM_ERR_ALLOC;
        }

        for (size_t t = 0; t < g->num_tris; ++t) {
            vec3_t v0 = g->verts[g->tris[t][0]];
            vec3_t v1 = g->verts[g->tris[t][1]];
            vec3_t v2 = g->verts[g->tris[t][2]];
            vec3_t e01 = vec3_sub(v1, v0);
            vec3_t e02 = vec3_sub(v2, v0);
            vec3_t e12 = vec3_sub(v2, v1);
            vec3_t cr = vec3_cross(e01, e02);
            em_real_t norm_cr = vec3_norm(cr);
            if (!(norm_cr > EM_R(0.0))) return EM_ERR_GEOM;

            g->tri_areas[t] = EM_R(0.5) * norm_cr;
            g->tri_normals[t] = vec3_scale(cr, EM_R(1.0) / norm_cr);
            g->tri_centroids[t] =
                vec3_scale(vec3_add(vec3_add(v0, v1), v2), EM_R(1.0 / 3.0));

            em_real_t h0 = vec3_norm(e01);
            em_real_t h1 = vec3_norm(e02);
            em_real_t h2 = vec3_norm(e12);
            em_real_t hmax = h0 > h1 ? h0 : h1;
            if (h2 > hmax) hmax = h2;
            g->tri_h[t] = hmax;
        }
    }

    for (size_t s = 0; s < g->num_segs; ++s) {
        vec3_t r0 = g->verts[g->segs[s].v[0]];
        vec3_t r1 = g->verts[g->segs[s].v[1]];
        vec3_t dr = vec3_sub(r1, r0);
        em_real_t L = vec3_norm(dr);
        if (!(L > EM_R(0.0)) || !(g->segs[s].radius > EM_R(0.0))) {
            return EM_ERR_GEOM;
        }
        g->segs[s].length = L;
        g->segs[s].eff_length =
            EM_SQRT(L * L + g->segs[s].radius * g->segs[s].radius);
        g->segs[s].tangent = vec3_scale(dr, EM_R(1.0) / L);
        g->segs[s].midpoint = vec3_scale(vec3_add(r0, r1), EM_R(0.5));
    }

    g->bbox_min = g->verts[0];
    g->bbox_max = g->verts[0];
    for (size_t i = 1; i < g->num_verts; ++i) {
        vec3_t p = g->verts[i];
        if (p.x < g->bbox_min.x) g->bbox_min.x = p.x;
        if (p.y < g->bbox_min.y) g->bbox_min.y = p.y;
        if (p.z < g->bbox_min.z) g->bbox_min.z = p.z;
        if (p.x > g->bbox_max.x) g->bbox_max.x = p.x;
        if (p.y > g->bbox_max.y) g->bbox_max.y = p.y;
        if (p.z > g->bbox_max.z) g->bbox_max.z = p.z;
    }

    return EM_OK;
}

static int parse_obj_index(const char *tok, size_t num_verts, int *out_idx) {
    char *end = NULL;
    long v = strtol(tok, &end, 10);
    if (end == tok || v == 0) return EM_ERR_PARSE;
    long idx = (v > 0) ? (v - 1) : ((long)num_verts + v);
    if (idx < 0 || (size_t)idx >= num_verts) return EM_ERR_PARSE;
    *out_idx = (int)idx;
    return EM_OK;
}

int em_geom_load_obj(const char *path, em_real_t default_wire_radius,
                     em_real_t weld_tol, em_geom_t *out) {
    if (!path || !out) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "r");
    if (!fp) return EM_ERR_IO;

    em_geom_init(out);
    em_real_t wire_radius =
        (default_wire_radius > EM_R(0.0)) ? default_wire_radius : EM_R(1e-3);
    char line[1024];

    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '\0') continue;

        if (*p == '#') {
            char key[64];
            double rval = 0.0;
            if (sscanf(p + 1, "%63s %lf", key, &rval) == 2 &&
                strcasecmp(key, "wire_radius") == 0 && rval > 0.0) {
                wire_radius = EM_R(rval);
            }
            continue;
        }

        if (p[0] == 'v' && isspace((unsigned char)p[1])) {
            double x, y, z;
            if (sscanf(p + 1, "%lf %lf %lf", &x, &y, &z) != 3) {
                fclose(fp);
                em_geom_free(out);
                return EM_ERR_PARSE;
            }
            if (em_geom_add_vertex(out, vec3_make(EM_R(x), EM_R(y), EM_R(z))) <
                0) {
                fclose(fp);
                em_geom_free(out);
                return EM_ERR_ALLOC;
            }
        } else if (p[0] == 'f' && isspace((unsigned char)p[1])) {
            int poly[64];
            int count = 0;
            char *q = p + 1;
            while (*q && count < 64) {
                while (*q && isspace((unsigned char)*q)) ++q;
                if (!*q || *q == '#') break;
                char *start = q;
                while (*q && !isspace((unsigned char)*q)) ++q;
                if (parse_obj_index(start, out->num_verts, &poly[count]) !=
                    EM_OK) {
                    fclose(fp);
                    em_geom_free(out);
                    return EM_ERR_PARSE;
                }
                ++count;
            }
            if (count < 3) {
                fclose(fp);
                em_geom_free(out);
                return EM_ERR_PARSE;
            }
            for (int k = 1; k + 1 < count; ++k) {
                if (em_geom_add_triangle(out, poly[0], poly[k], poly[k + 1]) <
                    0) {
                    fclose(fp);
                    em_geom_free(out);
                    return EM_ERR_GEOM;
                }
            }
        } else if (p[0] == 'l' && isspace((unsigned char)p[1])) {
            int poly[256];
            int count = 0;
            char *q = p + 1;
            while (*q && count < 256) {
                while (*q && isspace((unsigned char)*q)) ++q;
                if (!*q || *q == '#') break;
                char *start = q;
                while (*q && !isspace((unsigned char)*q)) ++q;
                if (parse_obj_index(start, out->num_verts, &poly[count]) !=
                    EM_OK) {
                    fclose(fp);
                    em_geom_free(out);
                    return EM_ERR_PARSE;
                }
                ++count;
            }
            for (int k = 0; k + 1 < count; ++k) {
                if (em_geom_add_wire_seg(out, poly[k], poly[k + 1],
                                         wire_radius) < 0) {
                    fclose(fp);
                    em_geom_free(out);
                    return EM_ERR_GEOM;
                }
            }
        }
    }

    fclose(fp);
    int rc = em_geom_finalize(out, weld_tol);
    if (rc != EM_OK) em_geom_free(out);
    return rc;
}

static int next_data_line(FILE *fp, char *buf, size_t sz) {
    while (fgets(buf, (int)sz, fp)) {
        char *p = buf;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p != '\0' && *p != '#') return 1;
    }
    return 0;
}

int em_geom_load_geo(const char *path, em_real_t default_wire_radius,
                     em_real_t weld_tol, em_geom_t *out) {
    if (!path || !out) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "r");
    if (!fp) return EM_ERR_IO;

    em_geom_init(out);
    char line[512];
    if (!next_data_line(fp, line, sizeof(line))) {
        fclose(fp);
        return EM_ERR_PARSE;
    }

    size_t nv = 0, nt = 0, ns = 0;
    double r_def =
        (default_wire_radius > EM_R(0.0)) ? (double)default_wire_radius : 1e-3;
    if (sscanf(line, "%zu %zu %zu %lf", &nv, &nt, &ns, &r_def) < 2) {
        fclose(fp);
        return EM_ERR_PARSE;
    }

    for (size_t i = 0; i < nv; ++i) {
        double x, y, z;
        if (!next_data_line(fp, line, sizeof(line)) ||
            sscanf(line, "%lf %lf %lf", &x, &y, &z) != 3) {
            fclose(fp);
            em_geom_free(out);
            return EM_ERR_PARSE;
        }
        if (em_geom_add_vertex(out, vec3_make(EM_R(x), EM_R(y), EM_R(z))) < 0) {
            fclose(fp);
            em_geom_free(out);
            return EM_ERR_ALLOC;
        }
    }

    for (size_t i = 0; i < nt; ++i) {
        int a, b, c;
        if (!next_data_line(fp, line, sizeof(line)) ||
            sscanf(line, "%d %d %d", &a, &b, &c) != 3) {
            fclose(fp);
            em_geom_free(out);
            return EM_ERR_PARSE;
        }
        if (em_geom_add_triangle(out, a, b, c) < 0) {
            fclose(fp);
            em_geom_free(out);
            return EM_ERR_GEOM;
        }
    }

    for (size_t i = 0; i < ns; ++i) {
        int a, b;
        double r = r_def;
        if (!next_data_line(fp, line, sizeof(line)) ||
            sscanf(line, "%d %d %lf", &a, &b, &r) < 2) {
            fclose(fp);
            em_geom_free(out);
            return EM_ERR_PARSE;
        }
        if (em_geom_add_wire_seg(out, a, b, EM_R(r)) < 0) {
            fclose(fp);
            em_geom_free(out);
            return EM_ERR_GEOM;
        }
    }

    fclose(fp);
    int rc = em_geom_finalize(out, weld_tol);
    if (rc != EM_OK) em_geom_free(out);
    return rc;
}

int em_geom_load(const char *path, em_real_t default_wire_radius,
                 em_real_t weld_tol, em_geom_t *out) {
    if (!path || !out) return EM_ERR_INVALID_ARG;
    const char *dot = strrchr(path, '.');
    if (dot && strcasecmp(dot, ".obj") == 0) {
        return em_geom_load_obj(path, default_wire_radius, weld_tol, out);
    }
    return em_geom_load_geo(path, default_wire_radius, weld_tol, out);
}

int em_geom_save_obj(const em_geom_t *g, const char *path) {
    if (!g || !path) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "w");
    if (!fp) return EM_ERR_IO;

    fprintf(fp, "# em-mod geometry (triangles + wires)\n");
    for (size_t i = 0; i < g->num_verts; ++i) {
        fprintf(fp, "v " EM_REAL_FMT " " EM_REAL_FMT " " EM_REAL_FMT "\n",
                (double)g->verts[i].x, (double)g->verts[i].y,
                (double)g->verts[i].z);
    }
    for (size_t t = 0; t < g->num_tris; ++t) {
        fprintf(fp, "f %d %d %d\n", g->tris[t][0] + 1, g->tris[t][1] + 1,
                g->tris[t][2] + 1);
    }
    em_real_t last_r = EM_R(-1.0);
    for (size_t s = 0; s < g->num_segs; ++s) {
        if (g->segs[s].radius != last_r) {
            fprintf(fp, "# wire_radius " EM_REAL_FMT "\n",
                    (double)g->segs[s].radius);
            last_r = g->segs[s].radius;
        }
        fprintf(fp, "l %d %d\n", g->segs[s].v[0] + 1, g->segs[s].v[1] + 1);
    }
    fclose(fp);
    return EM_OK;
}

int em_geom_make_plate(em_real_t width_x, em_real_t width_y, int nx, int ny,
                       em_real_t z0, em_geom_t *out) {
    if (!out || nx < 1 || ny < 1 || width_x <= EM_R(0.0) ||
        width_y <= EM_R(0.0)) {
        return EM_ERR_INVALID_ARG;
    }
    em_geom_init(out);
    for (int j = 0; j <= ny; ++j) {
        em_real_t y =
            EM_R(-0.5) * width_y + width_y * (em_real_t)j / (em_real_t)ny;
        for (int i = 0; i <= nx; ++i) {
            em_real_t x =
                EM_R(-0.5) * width_x + width_x * (em_real_t)i / (em_real_t)nx;
            if (em_geom_add_vertex(out, vec3_make(x, y, z0)) < 0) {
                em_geom_free(out);
                return EM_ERR_ALLOC;
            }
        }
    }
    int stride = nx + 1;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int v00 = j * stride + i;
            int v10 = v00 + 1;
            int v01 = v00 + stride;
            int v11 = v01 + 1;
            if (em_geom_add_triangle(out, v00, v10, v11) < 0 ||
                em_geom_add_triangle(out, v00, v11, v01) < 0) {
                em_geom_free(out);
                return EM_ERR_ALLOC;
            }
        }
    }
    return em_geom_finalize(out, EM_R(0.0));
}

int em_geom_make_bent_plates(em_real_t width, em_real_t length,
                             em_real_t angle_deg, int nx, int ny,
                             em_geom_t *out) {
    if (!out || nx < 1 || ny < 1 || width <= EM_R(0.0) ||
        length <= EM_R(0.0)) {
        return EM_ERR_INVALID_ARG;
    }
    em_geom_init(out);
    em_real_t rad = angle_deg * (EM_PI / EM_R(180.0));
    em_real_t ca = EM_COS(rad);
    em_real_t sa = EM_SIN(rad);

    for (int j = 0; j <= ny; ++j) {
        em_real_t s = length * (em_real_t)j / (em_real_t)ny;
        for (int i = 0; i <= nx; ++i) {
            em_real_t x = width * (em_real_t)i / (em_real_t)nx;
            em_geom_add_vertex(out, vec3_make(x, s, EM_R(0.0)));
        }
    }
    int base2 = (int)out->num_verts;
    for (int j = 1; j <= ny; ++j) {
        em_real_t s = length * (em_real_t)j / (em_real_t)ny;
        for (int i = 0; i <= nx; ++i) {
            em_real_t x = width * (em_real_t)i / (em_real_t)nx;
            em_geom_add_vertex(out, vec3_make(x, s * ca, s * sa));
        }
    }

    int stride = nx + 1;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int v00 = j * stride + i;
            int v10 = v00 + 1;
            int v01 = v00 + stride;
            int v11 = v01 + 1;
            em_geom_add_triangle(out, v00, v10, v11);
            em_geom_add_triangle(out, v00, v11, v01);
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int v00 = (j == 0) ? i : (base2 + (j - 1) * stride + i);
            int v10 = v00 + 1;
            int v01 = base2 + j * stride + i;
            int v11 = v01 + 1;
            em_geom_add_triangle(out, v00, v11, v10);
            em_geom_add_triangle(out, v00, v01, v11);
        }
    }
    return em_geom_finalize(out, EM_R(1e-12));
}

int em_geom_make_sphere(em_real_t radius, int subdivisions, em_geom_t *out) {
    if (!out || radius <= EM_R(0.0) || subdivisions < 0 || subdivisions > 5) {
        return EM_ERR_INVALID_ARG;
    }
    em_geom_init(out);

    const em_real_t phi = EM_R(0.5) * (EM_R(1.0) + EM_SQRT(EM_R(5.0)));
    const em_real_t raw[12][3] = {
        {EM_R(-1),  phi, EM_R(0)}, {EM_R(1),  phi, EM_R(0)},
        {EM_R(-1), -phi, EM_R(0)}, {EM_R(1), -phi, EM_R(0)},
        {EM_R(0), EM_R(-1),  phi}, {EM_R(0), EM_R(1),  phi},
        {EM_R(0), EM_R(-1), -phi}, {EM_R(0), EM_R(1), -phi},
        { phi, EM_R(0), EM_R(-1)}, { phi, EM_R(0), EM_R(1)},
        {-phi, EM_R(0), EM_R(-1)}, {-phi, EM_R(0), EM_R(1)}
    };
    const int faces[20][3] = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
        {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
        {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
    };

    for (int i = 0; i < 12; ++i) {
        vec3_t p = vec3_scale(
            vec3_normalize(vec3_make(raw[i][0], raw[i][1], raw[i][2])), radius);
        em_geom_add_vertex(out, p);
    }
    for (int f = 0; f < 20; ++f) {
        em_geom_add_triangle(out, faces[f][0], faces[f][1], faces[f][2]);
    }

    for (int sub = 0; sub < subdivisions; ++sub) {
        size_t old_nt = out->num_tris;
        int (*old_tris)[3] = out->tris;
        out->tris = NULL;
        out->num_tris = 0;
        out->cap_tris = 0;

        for (size_t t = 0; t < old_nt; ++t) {
            int i0 = old_tris[t][0], i1 = old_tris[t][1], i2 = old_tris[t][2];
            vec3_t v0 = out->verts[i0], v1 = out->verts[i1], v2 = out->verts[i2];
            vec3_t m01 = vec3_scale(vec3_normalize(vec3_add(v0, v1)), radius);
            vec3_t m12 = vec3_scale(vec3_normalize(vec3_add(v1, v2)), radius);
            vec3_t m20 = vec3_scale(vec3_normalize(vec3_add(v2, v0)), radius);
            int k01 = em_geom_add_vertex(out, m01);
            int k12 = em_geom_add_vertex(out, m12);
            int k20 = em_geom_add_vertex(out, m20);
            em_geom_add_triangle(out, i0, k01, k20);
            em_geom_add_triangle(out, i1, k12, k01);
            em_geom_add_triangle(out, i2, k20, k12);
            em_geom_add_triangle(out, k01, k12, k20);
        }
        free(old_tris);
        if (em_geom_finalize(out, EM_R(1e-5) * radius) != EM_OK) {
            em_geom_free(out);
            return EM_ERR_GEOM;
        }
    }

    return em_geom_finalize(out, EM_R(1e-5) * radius);
}

int em_geom_make_wire_dipole(em_real_t length, int num_segs, em_real_t radius,
                             int axis, vec3_t center, em_geom_t *out) {
    if (!out || length <= EM_R(0.0) || num_segs < 2 || radius <= EM_R(0.0) ||
        axis < 0 || axis > 2) {
        return EM_ERR_INVALID_ARG;
    }
    em_geom_init(out);
    for (int i = 0; i <= num_segs; ++i) {
        em_real_t s =
            EM_R(-0.5) * length + length * (em_real_t)i / (em_real_t)num_segs;
        vec3_t p = center;
        if (axis == 0) p.x += s;
        else if (axis == 1) p.y += s;
        else p.z += s;
        em_geom_add_vertex(out, p);
    }
    for (int i = 0; i < num_segs; ++i) {
        em_geom_add_wire_seg(out, i, i + 1, radius);
    }
    return em_geom_finalize(out, EM_R(0.0));
}

int em_geom_make_wire_helix(em_real_t radius_helix, em_real_t height,
                            em_real_t turns, int num_segs,
                            em_real_t wire_radius, em_geom_t *out) {
    if (!out || radius_helix <= EM_R(0.0) || height <= EM_R(0.0) ||
        num_segs < 4 || wire_radius <= EM_R(0.0)) {
        return EM_ERR_INVALID_ARG;
    }
    em_geom_init(out);
    for (int i = 0; i <= num_segs; ++i) {
        em_real_t u = (em_real_t)i / (em_real_t)num_segs;
        em_real_t ang = EM_R(2.0) * EM_PI * turns * u;
        vec3_t p = vec3_make(radius_helix * EM_COS(ang),
                             radius_helix * EM_SIN(ang), height * u);
        em_geom_add_vertex(out, p);
    }
    for (int i = 0; i < num_segs; ++i) {
        em_geom_add_wire_seg(out, i, i + 1, wire_radius);
    }
    return em_geom_finalize(out, EM_R(0.0));
}

int em_geom_make_monopole_on_plate(em_real_t plate_w, int nx, int ny,
                                   em_real_t mono_len, int n_wire_segs,
                                   em_real_t wire_radius, em_geom_t *out) {
    if (nx < 2) nx = 2;
    if (ny < 2) ny = 2;
    if (nx % 2 != 0) ++nx;
    if (ny % 2 != 0) ++ny;
    if (n_wire_segs < 1 || mono_len <= EM_R(0.0) || wire_radius <= EM_R(0.0)) {
        return EM_ERR_INVALID_ARG;
    }

    int rc = em_geom_make_plate(plate_w, plate_w, nx, ny, EM_R(0.0), out);
    if (rc != EM_OK) return rc;

    int v_base = (ny / 2) * (nx + 1) + (nx / 2);
    int prev = v_base;
    for (int k = 1; k <= n_wire_segs; ++k) {
        em_real_t z = mono_len * (em_real_t)k / (em_real_t)n_wire_segs;
        int cur = em_geom_add_vertex(out, vec3_make(EM_R(0.0), EM_R(0.0), z));
        if (cur < 0) {
            em_geom_free(out);
            return EM_ERR_ALLOC;
        }
        if (em_geom_add_wire_seg(out, prev, cur, wire_radius) < 0) {
            em_geom_free(out);
            return EM_ERR_ALLOC;
        }
        prev = cur;
    }
    return em_geom_finalize(out, EM_R(1e-12));
}
