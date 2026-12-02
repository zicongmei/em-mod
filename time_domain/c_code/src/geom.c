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

typedef struct {
    int dim;
    int tag;
    double wire_radius;
    int is_explicit_wire;
} msh_phys_t;

typedef struct {
    int entity_tag;
    int phys_tag;
} msh_curve_ent_t;

typedef struct {
    long long node_tag;
    int vert_idx;
} msh_node_map_t;

typedef struct {
    int v0, v1;
    int phys_tag;
} msh_cand_line_t;

typedef struct {
    int a, b;
} msh_edge_t;

static int cmp_node_map(const void *pa, const void *pb) {
    long long a = ((const msh_node_map_t *)pa)->node_tag;
    long long b = ((const msh_node_map_t *)pb)->node_tag;
    return (a > b) - (a < b);
}

static int lookup_node_tag(const msh_node_map_t *map, size_t n,
                           long long tag) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (map[mid].node_tag == tag) return map[mid].vert_idx;
        if (map[mid].node_tag < tag) lo = mid + 1;
        else hi = mid;
    }
    return -1;
}

static int cmp_msh_edge(const void *pa, const void *pb) {
    const msh_edge_t *ea = (const msh_edge_t *)pa;
    const msh_edge_t *eb = (const msh_edge_t *)pb;
    if (ea->a != eb->a) return (ea->a > eb->a) - (ea->a < eb->a);
    return (ea->b > eb->b) - (ea->b < eb->b);
}

static int edge_in_tris(const msh_edge_t *edges, size_t n_edges, int u, int v) {
    msh_edge_t key;
    key.a = (u < v) ? u : v;
    key.b = (u < v) ? v : u;
    size_t lo = 0, hi = n_edges;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int c = cmp_msh_edge(&edges[mid], &key);
        if (c == 0) return 1;
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

static int ci_contains(const char *haystack, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char *p = haystack; *p; ++p) {
        size_t k = 0;
        while (k < nlen && p[k] &&
               tolower((unsigned char)p[k]) ==
                   tolower((unsigned char)needle[k])) {
            ++k;
        }
        if (k == nlen) return 1;
    }
    return 0;
}

static void parse_phys_wire_meta(const char *name, double *out_radius,
                                 int *out_explicit_wire) {
    *out_radius = 0.0;
    *out_explicit_wire = 0;
    if (!name) return;

    if (ci_contains(name, "wire") || ci_contains(name, "dipole") ||
        ci_contains(name, "monopole") || ci_contains(name, "helix") ||
        ci_contains(name, "rod") || ci_contains(name, "antenna") ||
        ci_contains(name, "radius=") || ci_contains(name, "r=")) {
        *out_explicit_wire = 1;
    }

    /* Extract wire radius from tokens like radius=0.002 or r=0.002 */
    for (const char *p = name; *p; ++p) {
        const char *num = NULL;
        if (strncasecmp(p, "radius=", 7) == 0) {
            num = p + 7;
        } else if ((tolower((unsigned char)p[0]) == 'r' && p[1] == '=') &&
                   (p == name || !isalnum((unsigned char)p[-1]))) {
            num = p + 2;
        }
        if (num) {
            char *end = NULL;
            double v = strtod(num, &end);
            if (end != num && v > 0.0) {
                *out_radius = v;
                *out_explicit_wire = 1;
                break;
            }
        }
    }
}

static int msh_skip_section(FILE *fp, const char *end_tag) {
    char line[1024];
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (strncmp(p, end_tag, strlen(end_tag)) == 0) return EM_OK;
    }
    return EM_ERR_PARSE;
}

static int msh_read_nonempty(FILE *fp, char *buf, size_t sz) {
    while (fgets(buf, (int)sz, fp)) {
        char *p = buf;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p != '\0') return 1;
    }
    return 0;
}

int em_geom_load_msh(const char *path, em_real_t default_wire_radius,
                     em_real_t weld_tol, em_geom_t *out) {
    if (!path || !out) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "r");
    if (!fp) return EM_ERR_IO;

    em_geom_init(out);
    double r_def =
        (default_wire_radius > EM_R(0.0)) ? (double)default_wire_radius : 1e-3;

    int version_major = 0;
    msh_phys_t *phys = NULL;
    size_t n_phys = 0;
    msh_curve_ent_t *curves = NULL;
    size_t n_curves = 0;
    msh_node_map_t *node_map = NULL;
    size_t n_node_map = 0;
    msh_cand_line_t *cand_lines = NULL;
    size_t n_cand_lines = 0, cap_cand_lines = 0;
    int rc = EM_OK;
    char line[2048];

    while (msh_read_nonempty(fp, line, sizeof(line))) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;

        if (strncmp(p, "$MeshFormat", 11) == 0) {
            double ver = 0.0;
            int file_type = 0, data_size = 0;
            if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                sscanf(line, "%lf %d %d", &ver, &file_type, &data_size) < 2) {
                rc = EM_ERR_PARSE;
                break;
            }
            if (file_type != 0) {
                fprintf(stderr,
                        "Error: Binary Gmsh .msh files are not supported; "
                        "export ASCII .msh (Mesh.Binary = 0).\n");
                rc = EM_ERR_PARSE;
                break;
            }
            version_major = (int)ver;
            if (version_major != 2 && version_major != 4) {
                fprintf(stderr,
                        "Error: Unsupported Gmsh .msh version %.2f "
                        "(supported: 2.2 and 4.1 ASCII).\n",
                        ver);
                rc = EM_ERR_PARSE;
                break;
            }
            if (msh_skip_section(fp, "$EndMeshFormat") != EM_OK) {
                rc = EM_ERR_PARSE;
                break;
            }
        } else if (strncmp(p, "$PhysicalNames", 14) == 0) {
            size_t count = 0;
            if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                sscanf(line, "%zu", &count) != 1) {
                rc = EM_ERR_PARSE;
                break;
            }
            free(phys);
            phys = (msh_phys_t *)calloc(count > 0 ? count : 1, sizeof(msh_phys_t));
            if (!phys) {
                rc = EM_ERR_ALLOC;
                break;
            }
            n_phys = count;
            for (size_t i = 0; i < count; ++i) {
                if (!msh_read_nonempty(fp, line, sizeof(line))) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                int dim = 0, tag = 0;
                if (sscanf(line, "%d %d", &dim, &tag) != 2) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                char name_buf[256] = {0};
                const char *q1 = strchr(line, '"');
                if (q1) {
                    const char *q2 = strchr(q1 + 1, '"');
                    if (q2) {
                        size_t len = (size_t)(q2 - (q1 + 1));
                        if (len >= sizeof(name_buf)) len = sizeof(name_buf) - 1;
                        memcpy(name_buf, q1 + 1, len);
                        name_buf[len] = '\0';
                    }
                }
                phys[i].dim = dim;
                phys[i].tag = tag;
                if (dim == 1) {
                    parse_phys_wire_meta(name_buf, &phys[i].wire_radius,
                                         &phys[i].is_explicit_wire);
                }
            }
            if (rc != EM_OK ||
                msh_skip_section(fp, "$EndPhysicalNames") != EM_OK) {
                if (rc == EM_OK) rc = EM_ERR_PARSE;
                break;
            }
        } else if (strncmp(p, "$Entities", 9) == 0) {
            size_t n_pts = 0, n_crv = 0, n_srf = 0, n_vol = 0;
            if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                sscanf(line, "%zu %zu %zu %zu", &n_pts, &n_crv, &n_srf,
                       &n_vol) != 4) {
                rc = EM_ERR_PARSE;
                break;
            }
            for (size_t i = 0; i < n_pts; ++i) {
                if (!msh_read_nonempty(fp, line, sizeof(line))) {
                    rc = EM_ERR_PARSE;
                    break;
                }
            }
            if (rc != EM_OK) break;

            free(curves);
            curves = (msh_curve_ent_t *)calloc(n_crv > 0 ? n_crv : 1,
                                               sizeof(msh_curve_ent_t));
            if (!curves) {
                rc = EM_ERR_ALLOC;
                break;
            }
            n_curves = n_crv;
            for (size_t i = 0; i < n_crv; ++i) {
                if (!msh_read_nonempty(fp, line, sizeof(line))) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                int etag = 0, n_ptags = 0, first_ptag = 0;
                double b0, b1, b2, b3, b4, b5;
                int matched = sscanf(line, "%d %lf %lf %lf %lf %lf %lf %d %d",
                                     &etag, &b0, &b1, &b2, &b3, &b4, &b5,
                                     &n_ptags, &first_ptag);
                if (matched < 8) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                curves[i].entity_tag = etag;
                curves[i].phys_tag = (n_ptags > 0 && matched >= 9) ? first_ptag : 0;
            }
            if (rc != EM_OK) break;

            for (size_t i = 0; i < n_srf + n_vol; ++i) {
                if (!msh_read_nonempty(fp, line, sizeof(line))) {
                    rc = EM_ERR_PARSE;
                    break;
                }
            }
            if (rc != EM_OK || msh_skip_section(fp, "$EndEntities") != EM_OK) {
                if (rc == EM_OK) rc = EM_ERR_PARSE;
                break;
            }
        } else if (strncmp(p, "$Nodes", 6) == 0) {
            if (version_major == 2) {
                size_t num_nodes = 0;
                if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                    sscanf(line, "%zu", &num_nodes) != 1) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                free(node_map);
                node_map = (msh_node_map_t *)malloc(
                    (num_nodes > 0 ? num_nodes : 1) * sizeof(msh_node_map_t));
                if (!node_map) {
                    rc = EM_ERR_ALLOC;
                    break;
                }
                n_node_map = num_nodes;
                for (size_t i = 0; i < num_nodes; ++i) {
                    long long ntag = 0;
                    double x = 0.0, y = 0.0, z = 0.0;
                    if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                        sscanf(line, "%lld %lf %lf %lf", &ntag, &x, &y, &z) !=
                            4) {
                        rc = EM_ERR_PARSE;
                        break;
                    }
                    int vid = em_geom_add_vertex(
                        out, vec3_make(EM_R(x), EM_R(y), EM_R(z)));
                    if (vid < 0) {
                        rc = EM_ERR_ALLOC;
                        break;
                    }
                    node_map[i].node_tag = ntag;
                    node_map[i].vert_idx = vid;
                }
            } else if (version_major == 4) {
                size_t n_blocks = 0, num_nodes = 0;
                long long min_tag = 0, max_tag = 0;
                if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                    sscanf(line, "%zu %zu %lld %lld", &n_blocks, &num_nodes,
                           &min_tag, &max_tag) < 2) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                free(node_map);
                node_map = (msh_node_map_t *)malloc(
                    (num_nodes > 0 ? num_nodes : 1) * sizeof(msh_node_map_t));
                if (!node_map) {
                    rc = EM_ERR_ALLOC;
                    break;
                }
                n_node_map = 0;
                for (size_t b = 0; b < n_blocks && rc == EM_OK; ++b) {
                    int edim = 0, etag = 0, param = 0;
                    size_t nb = 0;
                    if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                        sscanf(line, "%d %d %d %zu", &edim, &etag, &param,
                               &nb) != 4) {
                        rc = EM_ERR_PARSE;
                        break;
                    }
                    if (n_node_map + nb > num_nodes) {
                        rc = EM_ERR_PARSE;
                        break;
                    }
                    long long *btags = (long long *)malloc(
                        (nb > 0 ? nb : 1) * sizeof(long long));
                    if (!btags) {
                        rc = EM_ERR_ALLOC;
                        break;
                    }
                    for (size_t i = 0; i < nb; ++i) {
                        if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                            sscanf(line, "%lld", &btags[i]) != 1) {
                            rc = EM_ERR_PARSE;
                            break;
                        }
                    }
                    for (size_t i = 0; i < nb && rc == EM_OK; ++i) {
                        double x = 0.0, y = 0.0, z = 0.0;
                        if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                            sscanf(line, "%lf %lf %lf", &x, &y, &z) != 3) {
                            rc = EM_ERR_PARSE;
                            break;
                        }
                        int vid = em_geom_add_vertex(
                            out, vec3_make(EM_R(x), EM_R(y), EM_R(z)));
                        if (vid < 0) {
                            rc = EM_ERR_ALLOC;
                            break;
                        }
                        node_map[n_node_map].node_tag = btags[i];
                        node_map[n_node_map].vert_idx = vid;
                        ++n_node_map;
                    }
                    free(btags);
                }
            } else {
                rc = EM_ERR_PARSE;
                break;
            }
            if (rc != EM_OK || msh_skip_section(fp, "$EndNodes") != EM_OK) {
                if (rc == EM_OK) rc = EM_ERR_PARSE;
                break;
            }
            qsort(node_map, n_node_map, sizeof(msh_node_map_t), cmp_node_map);
        } else if (strncmp(p, "$Elements", 9) == 0) {
            if (!node_map || n_node_map == 0) {
                rc = EM_ERR_PARSE;
                break;
            }
            if (version_major == 2) {
                size_t num_elems = 0;
                if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                    sscanf(line, "%zu", &num_elems) != 1) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                for (size_t i = 0; i < num_elems && rc == EM_OK; ++i) {
                    if (!msh_read_nonempty(fp, line, sizeof(line))) {
                        rc = EM_ERR_PARSE;
                        break;
                    }
                    char *tok = line;
                    char *end = NULL;
                    (void)strtoll(tok, &end, 10); /* elemTag */
                    if (end == tok) { rc = EM_ERR_PARSE; break; }
                    tok = end;
                    long elem_type = strtol(tok, &end, 10);
                    if (end == tok) { rc = EM_ERR_PARSE; break; }
                    tok = end;
                    long ntags = strtol(tok, &end, 10);
                    if (end == tok || ntags < 0) { rc = EM_ERR_PARSE; break; }
                    tok = end;
                    int ptag = 0;
                    for (long t = 0; t < ntags; ++t) {
                        long tv = strtol(tok, &end, 10);
                        if (end == tok) { rc = EM_ERR_PARSE; break; }
                        if (t == 0) ptag = (int)tv;
                        tok = end;
                    }
                    if (rc != EM_OK) break;

                    if (elem_type == 2) {
                        long long n0 = strtoll(tok, &end, 10); tok = end;
                        long long n1 = strtoll(tok, &end, 10); tok = end;
                        long long n2 = strtoll(tok, &end, 10);
                        int v0 = lookup_node_tag(node_map, n_node_map, n0);
                        int v1 = lookup_node_tag(node_map, n_node_map, n1);
                        int v2 = lookup_node_tag(node_map, n_node_map, n2);
                        if (v0 < 0 || v1 < 0 || v2 < 0) { rc = EM_ERR_PARSE; break; }
                        if (em_geom_add_triangle(out, v0, v1, v2) < 0) {
                            rc = EM_ERR_GEOM;
                            break;
                        }
                    } else if (elem_type == 3) {
                        long long n0 = strtoll(tok, &end, 10); tok = end;
                        long long n1 = strtoll(tok, &end, 10); tok = end;
                        long long n2 = strtoll(tok, &end, 10); tok = end;
                        long long n3 = strtoll(tok, &end, 10);
                        int v0 = lookup_node_tag(node_map, n_node_map, n0);
                        int v1 = lookup_node_tag(node_map, n_node_map, n1);
                        int v2 = lookup_node_tag(node_map, n_node_map, n2);
                        int v3 = lookup_node_tag(node_map, n_node_map, n3);
                        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
                            rc = EM_ERR_PARSE;
                            break;
                        }
                        if (em_geom_add_triangle(out, v0, v1, v2) < 0 ||
                            em_geom_add_triangle(out, v0, v2, v3) < 0) {
                            rc = EM_ERR_GEOM;
                            break;
                        }
                    } else if (elem_type == 1) {
                        long long n0 = strtoll(tok, &end, 10); tok = end;
                        long long n1 = strtoll(tok, &end, 10);
                        int v0 = lookup_node_tag(node_map, n_node_map, n0);
                        int v1 = lookup_node_tag(node_map, n_node_map, n1);
                        if (v0 < 0 || v1 < 0) { rc = EM_ERR_PARSE; break; }
                        if (n_cand_lines == cap_cand_lines) {
                            size_t nc = (cap_cand_lines == 0) ? 32 : cap_cand_lines * 2;
                            msh_cand_line_t *nl = (msh_cand_line_t *)realloc(
                                cand_lines, nc * sizeof(msh_cand_line_t));
                            if (!nl) { rc = EM_ERR_ALLOC; break; }
                            cand_lines = nl;
                            cap_cand_lines = nc;
                        }
                        cand_lines[n_cand_lines].v0 = v0;
                        cand_lines[n_cand_lines].v1 = v1;
                        cand_lines[n_cand_lines].phys_tag = ptag;
                        ++n_cand_lines;
                    }
                }
            } else if (version_major == 4) {
                size_t n_blocks = 0, num_elems = 0;
                long long min_e = 0, max_e = 0;
                if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                    sscanf(line, "%zu %zu %lld %lld", &n_blocks, &num_elems,
                           &min_e, &max_e) < 2) {
                    rc = EM_ERR_PARSE;
                    break;
                }
                for (size_t b = 0; b < n_blocks && rc == EM_OK; ++b) {
                    int edim = 0, etag = 0, etype = 0;
                    size_t nb = 0;
                    if (!msh_read_nonempty(fp, line, sizeof(line)) ||
                        sscanf(line, "%d %d %d %zu", &edim, &etag, &etype,
                               &nb) != 4) {
                        rc = EM_ERR_PARSE;
                        break;
                    }
                    int block_ptag = 0;
                    if (edim == 1) {
                        for (size_t c = 0; c < n_curves; ++c) {
                            if (curves[c].entity_tag == etag) {
                                block_ptag = curves[c].phys_tag;
                                break;
                            }
                        }
                    }
                    for (size_t i = 0; i < nb && rc == EM_OK; ++i) {
                        if (!msh_read_nonempty(fp, line, sizeof(line))) {
                            rc = EM_ERR_PARSE;
                            break;
                        }
                        if (etype == 2) {
                            long long dummy = 0, n0 = 0, n1 = 0, n2 = 0;
                            if (sscanf(line, "%lld %lld %lld %lld", &dummy, &n0,
                                       &n1, &n2) != 4) {
                                rc = EM_ERR_PARSE;
                                break;
                            }
                            int v0 = lookup_node_tag(node_map, n_node_map, n0);
                            int v1 = lookup_node_tag(node_map, n_node_map, n1);
                            int v2 = lookup_node_tag(node_map, n_node_map, n2);
                            if (v0 < 0 || v1 < 0 || v2 < 0) {
                                rc = EM_ERR_PARSE;
                                break;
                            }
                            if (em_geom_add_triangle(out, v0, v1, v2) < 0) {
                                rc = EM_ERR_GEOM;
                                break;
                            }
                        } else if (etype == 3) {
                            long long dummy = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                            if (sscanf(line, "%lld %lld %lld %lld %lld", &dummy,
                                       &n0, &n1, &n2, &n3) != 5) {
                                rc = EM_ERR_PARSE;
                                break;
                            }
                            int v0 = lookup_node_tag(node_map, n_node_map, n0);
                            int v1 = lookup_node_tag(node_map, n_node_map, n1);
                            int v2 = lookup_node_tag(node_map, n_node_map, n2);
                            int v3 = lookup_node_tag(node_map, n_node_map, n3);
                            if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
                                rc = EM_ERR_PARSE;
                                break;
                            }
                            if (em_geom_add_triangle(out, v0, v1, v2) < 0 ||
                                em_geom_add_triangle(out, v0, v2, v3) < 0) {
                                rc = EM_ERR_GEOM;
                                break;
                            }
                        } else if (etype == 1) {
                            long long dummy = 0, n0 = 0, n1 = 0;
                            if (sscanf(line, "%lld %lld %lld", &dummy, &n0,
                                       &n1) != 3) {
                                rc = EM_ERR_PARSE;
                                break;
                            }
                            int v0 = lookup_node_tag(node_map, n_node_map, n0);
                            int v1 = lookup_node_tag(node_map, n_node_map, n1);
                            if (v0 < 0 || v1 < 0) {
                                rc = EM_ERR_PARSE;
                                break;
                            }
                            if (n_cand_lines == cap_cand_lines) {
                                size_t nc = (cap_cand_lines == 0)
                                                ? 32
                                                : cap_cand_lines * 2;
                                msh_cand_line_t *nl =
                                    (msh_cand_line_t *)realloc(
                                        cand_lines,
                                        nc * sizeof(msh_cand_line_t));
                                if (!nl) { rc = EM_ERR_ALLOC; break; }
                                cand_lines = nl;
                                cap_cand_lines = nc;
                            }
                            cand_lines[n_cand_lines].v0 = v0;
                            cand_lines[n_cand_lines].v1 = v1;
                            cand_lines[n_cand_lines].phys_tag = block_ptag;
                            ++n_cand_lines;
                        }
                    }
                }
            }
            if (rc != EM_OK || msh_skip_section(fp, "$EndElements") != EM_OK) {
                if (rc == EM_OK) rc = EM_ERR_PARSE;
                break;
            }
        } else if (p[0] == '$') {
            /* Skip any auxiliary/post-processing section ($NodeData, $ElementData, etc.) */
            char end_tag[128];
            char sec_name[112];
            if (sscanf(p + 1, "%111s", sec_name) == 1) {
                snprintf(end_tag, sizeof(end_tag), "$End%s", sec_name);
                if (msh_skip_section(fp, end_tag) != EM_OK) {
                    rc = EM_ERR_PARSE;
                    break;
                }
            }
        }
    }

    fclose(fp);

    if (rc == EM_OK && version_major == 0) {
        fprintf(stderr,
                "Error: '%s' is not a valid Gmsh .msh file "
                "(missing $MeshFormat section).\n",
                path);
        rc = EM_ERR_PARSE;
    }

    /* Filter candidate 1D line elements: skip surface boundary curves that coincide
     * with triangle edges unless tagged by an explicit wire Physical Group. */
    if (rc == EM_OK && n_cand_lines > 0) {
        msh_edge_t *tri_edges = NULL;
        size_t n_tri_edges = out->num_tris * 3;
        if (n_tri_edges > 0) {
            tri_edges = (msh_edge_t *)malloc(n_tri_edges * sizeof(msh_edge_t));
            if (!tri_edges) {
                rc = EM_ERR_ALLOC;
            } else {
                for (size_t t = 0; t < out->num_tris; ++t) {
                    for (int k = 0; k < 3; ++k) {
                        int a = out->tris[t][k];
                        int b = out->tris[t][(k + 1) % 3];
                        tri_edges[3 * t + (size_t)k].a = (a < b) ? a : b;
                        tri_edges[3 * t + (size_t)k].b = (a < b) ? b : a;
                    }
                }
                qsort(tri_edges, n_tri_edges, sizeof(msh_edge_t), cmp_msh_edge);
            }
        }

        for (size_t i = 0; i < n_cand_lines && rc == EM_OK; ++i) {
            int ptag = cand_lines[i].phys_tag;
            double seg_r = r_def;
            int explicit_wire = 0;
            for (size_t k = 0; k < n_phys; ++k) {
                if (phys[k].dim == 1 && phys[k].tag == ptag) {
                    if (phys[k].wire_radius > 0.0) seg_r = phys[k].wire_radius;
                    explicit_wire = phys[k].is_explicit_wire;
                    break;
                }
            }
            if (!explicit_wire && n_tri_edges > 0 &&
                edge_in_tris(tri_edges, n_tri_edges, cand_lines[i].v0,
                             cand_lines[i].v1)) {
                continue;
            }
            if (em_geom_add_wire_seg(out, cand_lines[i].v0, cand_lines[i].v1,
                                     EM_R(seg_r)) < 0) {
                rc = EM_ERR_GEOM;
                break;
            }
        }
        free(tri_edges);
    }

    free(phys);
    free(curves);
    free(node_map);
    free(cand_lines);

    if (rc == EM_OK) {
        rc = em_geom_finalize(out, weld_tol);
    }
    if (rc != EM_OK) em_geom_free(out);
    return rc;
}

int em_geom_save_msh(const em_geom_t *g, const char *path) {
    if (!g || !path) return EM_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "w");
    if (!fp) return EM_ERR_IO;

    fprintf(fp, "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n");

    /* Collect distinct wire radii into 1D physical groups + 1 surface group if tris > 0 */
    double wire_radii[64];
    int n_wire_groups = 0;
    for (size_t s = 0; s < g->num_segs; ++s) {
        double r = (double)g->segs[s].radius;
        int found = 0;
        for (int k = 0; k < n_wire_groups; ++k) {
            if (fabs(wire_radii[k] - r) <= 1e-12 * (r + 1.0)) {
                found = 1;
                break;
            }
        }
        if (!found && n_wire_groups < 64) {
            wire_radii[n_wire_groups++] = r;
        }
    }

    int has_surf = (g->num_tris > 0) ? 1 : 0;
    int surf_ptag = n_wire_groups + 1;
    fprintf(fp, "$PhysicalNames\n%d\n", n_wire_groups + has_surf);
    for (int k = 0; k < n_wire_groups; ++k) {
        fprintf(fp, "1 %d \"wire_r=%.15g\"\n", k + 1, wire_radii[k]);
    }
    if (has_surf) {
        fprintf(fp, "2 %d \"PEC_surface\"\n", surf_ptag);
    }
    fprintf(fp, "$EndPhysicalNames\n");

    fprintf(fp, "$Nodes\n%zu\n", g->num_verts);
    for (size_t i = 0; i < g->num_verts; ++i) {
        fprintf(fp, "%zu %.15g %.15g %.15g\n", i + 1, (double)g->verts[i].x,
                (double)g->verts[i].y, (double)g->verts[i].z);
    }
    fprintf(fp, "$EndNodes\n");

    fprintf(fp, "$Elements\n%zu\n", g->num_tris + g->num_segs);
    size_t eid = 1;
    for (size_t t = 0; t < g->num_tris; ++t) {
        fprintf(fp, "%zu 2 2 %d 1 %d %d %d\n", eid++, surf_ptag,
                g->tris[t][0] + 1, g->tris[t][1] + 1, g->tris[t][2] + 1);
    }
    for (size_t s = 0; s < g->num_segs; ++s) {
        double r = (double)g->segs[s].radius;
        int ptag = 1;
        for (int k = 0; k < n_wire_groups; ++k) {
            if (fabs(wire_radii[k] - r) <= 1e-12 * (r + 1.0)) {
                ptag = k + 1;
                break;
            }
        }
        fprintf(fp, "%zu 1 2 %d %d %d %d\n", eid++, ptag, ptag,
                g->segs[s].v[0] + 1, g->segs[s].v[1] + 1);
    }
    fprintf(fp, "$EndElements\n");

    fclose(fp);
    return EM_OK;
}

int em_geom_load(const char *path, em_real_t default_wire_radius,
                 em_real_t weld_tol, em_geom_t *out) {
    return em_geom_load_msh(path, default_wire_radius, weld_tol, out);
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
