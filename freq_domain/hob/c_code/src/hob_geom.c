#include "hob_geom.h"
#include "hob_quad.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int tag;
    double x, y, z;
} raw_node_t;

typedef struct {
    int v[4];
} raw_quad_t;

static int cmp_raw_node(const void *a, const void *b) {
    int ta = ((const raw_node_t *)a)->tag;
    int tb = ((const raw_node_t *)b)->tag;
    return (ta > tb) - (ta < tb);
}

static int find_node_index(const raw_node_t *nodes, size_t n, int tag) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (nodes[mid].tag < tag) lo = mid + 1;
        else if (nodes[mid].tag > tag) hi = mid;
        else return (int)mid;
    }
    return -1;
}

static char *trim_ws(char *s) {
    while (*s && isspace((unsigned char)*s)) ++s;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
    return s;
}

typedef struct {
    size_t idx;
    double x, y, z;
} weld_item_t;

static int cmp_weld_x(const void *a, const void *b) {
    const weld_item_t *ia = (const weld_item_t *)a;
    const weld_item_t *ib = (const weld_item_t *)b;
    if (ia->x != ib->x) return (ia->x < ib->x) ? -1 : 1;
    if (ia->y != ib->y) return (ia->y < ib->y) ? -1 : 1;
    if (ia->z != ib->z) return (ia->z < ib->z) ? -1 : 1;
    return (ia->idx > ib->idx) - (ia->idx < ib->idx);
}

int hob_geom_build(size_t num_verts, const vec3_t *verts,
                   size_t num_quads, const int (*quad_verts)[4],
                   em_real_t weld_tol, hob_geom_t *out) {
    if (!verts || !quad_verts || !out || num_verts == 0 || num_quads == 0) {
        return HOB_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    /* Optional vertex welding */
    int *vmap = (int *)malloc(num_verts * sizeof(int));
    vec3_t *new_verts = (vec3_t *)malloc(num_verts * sizeof(vec3_t));
    if (!vmap || !new_verts) {
        free(vmap);
        free(new_verts);
        return HOB_ERR_ALLOC;
    }

    size_t n_unique = 0;
    if (weld_tol > EM_R(0.0)) {
        weld_item_t *items = (weld_item_t *)malloc(num_verts * sizeof(weld_item_t));
        if (!items) {
            free(vmap);
            free(new_verts);
            return HOB_ERR_ALLOC;
        }
        for (size_t i = 0; i < num_verts; ++i) {
            items[i].idx = i;
            items[i].x = (double)verts[i].x;
            items[i].y = (double)verts[i].y;
            items[i].z = (double)verts[i].z;
            vmap[i] = -1;
        }
        qsort(items, num_verts, sizeof(weld_item_t), cmp_weld_x);
        double tol = (double)weld_tol;
        double tol2 = tol * tol;
        for (size_t i = 0; i < num_verts; ++i) {
            if (vmap[items[i].idx] >= 0) continue;
            int id = (int)n_unique;
            new_verts[n_unique++] = verts[items[i].idx];
            vmap[items[i].idx] = id;
            for (size_t j = i + 1; j < num_verts; ++j) {
                if (items[j].x - items[i].x > tol) break;
                if (vmap[items[j].idx] >= 0) continue;
                double dx = items[j].x - items[i].x;
                double dy = items[j].y - items[i].y;
                double dz = items[j].z - items[i].z;
                if (dx * dx + dy * dy + dz * dz <= tol2) {
                    vmap[items[j].idx] = id;
                }
            }
        }
        free(items);
    } else {
        for (size_t i = 0; i < num_verts; ++i) {
            new_verts[i] = verts[i];
            vmap[i] = (int)i;
        }
        n_unique = num_verts;
    }

    hob_quad_patch_t *quads =
        (hob_quad_patch_t *)calloc(num_quads, sizeof(hob_quad_patch_t));
    if (!quads) {
        free(vmap);
        free(new_verts);
        return HOB_ERR_ALLOC;
    }

    hob_gl1d_t gl2;
    if (hob_gl1d_create(2, &gl2) != HOB_OK) {
        free(vmap);
        free(new_verts);
        free(quads);
        return HOB_ERR_ALLOC;
    }

    size_t valid_q = 0;
    double tot_area = 0.0;
    double sum_edge = 0.0;
    double max_edge = 0.0;

    for (size_t i = 0; i < num_quads; ++i) {
        int qv[4];
        int ok = 1;
        for (int k = 0; k < 4; ++k) {
            int raw = quad_verts[i][k];
            if (raw < 0 || (size_t)raw >= num_verts) {
                ok = 0;
                break;
            }
            qv[k] = vmap[raw];
        }
        if (!ok) continue;
        /* Skip degenerate quads with duplicate vertices */
        if (qv[0] == qv[1] || qv[0] == qv[2] || qv[0] == qv[3] ||
            qv[1] == qv[2] || qv[1] == qv[3] || qv[2] == qv[3]) {
            continue;
        }

        hob_quad_patch_t *qp = &quads[valid_q];
        for (int k = 0; k < 4; ++k) qp->v[k] = qv[k];

        vec3_t r0 = new_verts[qv[0]]; /* (-1, -1) */
        vec3_t r1 = new_verts[qv[1]]; /* (+1, -1) */
        vec3_t r2 = new_verts[qv[2]]; /* (+1, +1) */
        vec3_t r3 = new_verts[qv[3]]; /* (-1, +1) */

        qp->rc = vec3_scale(
            vec3_add(vec3_add(r0, r1), vec3_add(r2, r3)), EM_R(0.25));
        qp->rp = vec3_scale(
            vec3_sub(vec3_add(r1, r2), vec3_add(r0, r3)), EM_R(0.25));
        qp->rs = vec3_scale(
            vec3_sub(vec3_add(r2, r3), vec3_add(r0, r1)), EM_R(0.25));
        qp->rps = vec3_scale(
            vec3_sub(vec3_add(r0, r2), vec3_add(r1, r3)), EM_R(0.25));
        qp->centroid = qp->rc;

        /* Exact area via 2x2 Gauss-Legendre integration of |a_p x a_s| */
        double area = 0.0;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                vec3_t ap = hob_patch_ap(qp, gl2.x[b]);
                vec3_t as = hob_patch_as(qp, gl2.x[a]);
                area += (double)(gl2.w[a] * gl2.w[b] *
                                 vec3_norm(vec3_cross(ap, as)));
            }
        }
        if (!(area > 1e-18)) continue;
        qp->area = EM_R(area);
        tot_area += area;

        qp->edge_len[0] = vec3_dist(r0, r1);
        qp->edge_len[1] = vec3_dist(r1, r2);
        qp->edge_len[2] = vec3_dist(r2, r3);
        qp->edge_len[3] = vec3_dist(r3, r0);
        em_real_t d02 = vec3_dist(r0, r2);
        em_real_t d13 = vec3_dist(r1, r3);
        em_real_t hm = (d02 > d13) ? d02 : d13;
        for (int e = 0; e < 4; ++e) {
            double el = (double)qp->edge_len[e];
            sum_edge += el;
            if (el > max_edge) max_edge = el;
            if (qp->edge_len[e] > hm) hm = qp->edge_len[e];
        }
        qp->h_max = hm;
        ++valid_q;
    }

    hob_gl1d_free(&gl2);
    free(vmap);

    if (valid_q == 0) {
        free(new_verts);
        free(quads);
        return HOB_ERR_GEOM;
    }

    out->num_verts = n_unique;
    out->verts = new_verts;
    out->num_quads = valid_q;
    out->quads = quads;
    out->total_area = EM_R(tot_area);
    out->max_edge = EM_R(max_edge);
    out->avg_edge = EM_R(sum_edge / (4.0 * (double)valid_q));
    return HOB_OK;
}

int hob_geom_load(const char *msh_path, em_real_t weld_tol, hob_geom_t *out) {
    if (!msh_path || !out) return HOB_ERR_INVALID_ARG;
    FILE *fp = fopen(msh_path, "r");
    if (!fp) return HOB_ERR_IO;

    raw_node_t *nodes = NULL;
    size_t num_nodes = 0, cap_nodes = 0;
    raw_quad_t *quads = NULL;
    size_t num_quads = 0, cap_quads = 0;
    size_t skipped_tris = 0;

    double msh_ver = 0.0;
    char line[1024];

    while (fgets(line, sizeof(line), fp)) {
        char *s = trim_ws(line);
        if (strcmp(s, "$MeshFormat") == 0) {
            if (fgets(line, sizeof(line), fp)) {
                int ftype = 0, dsize = 0;
                if (sscanf(line, "%lf %d %d", &msh_ver, &ftype, &dsize) < 1 ||
                    ftype != 0) {
                    fprintf(stderr, "Error: only ASCII Gmsh .msh supported\n");
                    fclose(fp);
                    free(nodes);
                    free(quads);
                    return HOB_ERR_PARSE;
                }
            }
        } else if (strcmp(s, "$Nodes") == 0) {
            if (msh_ver >= 4.0) {
                size_t num_blocks = 0, total_n = 0;
                long min_t = 0, max_t = 0;
                if (!fgets(line, sizeof(line), fp) ||
                    sscanf(line, "%zu %zu %ld %ld", &num_blocks, &total_n,
                           &min_t, &max_t) < 2) {
                    fclose(fp);
                    free(nodes);
                    free(quads);
                    return HOB_ERR_PARSE;
                }
                cap_nodes = total_n > 0 ? total_n : 1;
                nodes = (raw_node_t *)malloc(cap_nodes * sizeof(raw_node_t));
                if (!nodes) {
                    fclose(fp);
                    free(quads);
                    return HOB_ERR_ALLOC;
                }
                for (size_t b = 0; b < num_blocks; ++b) {
                    int edim = 0, etag = 0, param = 0;
                    size_t nb = 0;
                    if (!fgets(line, sizeof(line), fp) ||
                        sscanf(line, "%d %d %d %zu", &edim, &etag, &param,
                               &nb) != 4) {
                        fclose(fp);
                        free(nodes);
                        free(quads);
                        return HOB_ERR_PARSE;
                    }
                    int *tags = (int *)malloc((nb > 0 ? nb : 1) * sizeof(int));
                    if (!tags) {
                        fclose(fp);
                        free(nodes);
                        free(quads);
                        return HOB_ERR_ALLOC;
                    }
                    for (size_t k = 0; k < nb; ++k) {
                        if (fscanf(fp, "%d", &tags[k]) != 1) {
                            free(tags);
                            fclose(fp);
                            free(nodes);
                            free(quads);
                            return HOB_ERR_PARSE;
                        }
                    }
                    for (size_t k = 0; k < nb; ++k) {
                        double x = 0, y = 0, z = 0;
                        if (fscanf(fp, "%lf %lf %lf", &x, &y, &z) != 3) {
                            free(tags);
                            fclose(fp);
                            free(nodes);
                            free(quads);
                            return HOB_ERR_PARSE;
                        }
                        if (num_nodes == cap_nodes) {
                            cap_nodes = cap_nodes ? cap_nodes * 2 : 64;
                            raw_node_t *tmp = (raw_node_t *)realloc(
                                nodes, cap_nodes * sizeof(raw_node_t));
                            if (!tmp) {
                                free(tags);
                                fclose(fp);
                                free(nodes);
                                free(quads);
                                return HOB_ERR_ALLOC;
                            }
                            nodes = tmp;
                        }
                        nodes[num_nodes].tag = tags[k];
                        nodes[num_nodes].x = x;
                        nodes[num_nodes].y = y;
                        nodes[num_nodes].z = z;
                        ++num_nodes;
                    }
                    free(tags);
                    /* Consume trailing newline before next fgets */
                    if (fgets(line, sizeof(line), fp) == NULL) break;
                }
            } else {
                size_t total_n = 0;
                if (!fgets(line, sizeof(line), fp) ||
                    sscanf(line, "%zu", &total_n) != 1) {
                    fclose(fp);
                    free(nodes);
                    free(quads);
                    return HOB_ERR_PARSE;
                }
                cap_nodes = total_n > 0 ? total_n : 1;
                nodes = (raw_node_t *)malloc(cap_nodes * sizeof(raw_node_t));
                if (!nodes) {
                    fclose(fp);
                    free(quads);
                    return HOB_ERR_ALLOC;
                }
                for (size_t k = 0; k < total_n; ++k) {
                    int tag = 0;
                    double x = 0, y = 0, z = 0;
                    if (!fgets(line, sizeof(line), fp) ||
                        sscanf(line, "%d %lf %lf %lf", &tag, &x, &y, &z) != 4) {
                        fclose(fp);
                        free(nodes);
                        free(quads);
                        return HOB_ERR_PARSE;
                    }
                    nodes[num_nodes].tag = tag;
                    nodes[num_nodes].x = x;
                    nodes[num_nodes].y = y;
                    nodes[num_nodes].z = z;
                    ++num_nodes;
                }
            }
            qsort(nodes, num_nodes, sizeof(raw_node_t), cmp_raw_node);
        } else if (strcmp(s, "$Elements") == 0) {
            if (msh_ver >= 4.0) {
                size_t num_blocks = 0, total_e = 0;
                long min_t = 0, max_t = 0;
                if (!fgets(line, sizeof(line), fp) ||
                    sscanf(line, "%zu %zu %ld %ld", &num_blocks, &total_e,
                           &min_t, &max_t) < 2) {
                    fclose(fp);
                    free(nodes);
                    free(quads);
                    return HOB_ERR_PARSE;
                }
                for (size_t b = 0; b < num_blocks; ++b) {
                    int edim = 0, etag = 0, etype = 0;
                    size_t ne = 0;
                    if (!fgets(line, sizeof(line), fp) ||
                        sscanf(line, "%d %d %d %zu", &edim, &etag, &etype,
                               &ne) != 4) {
                        fclose(fp);
                        free(nodes);
                        free(quads);
                        return HOB_ERR_PARSE;
                    }
                    for (size_t k = 0; k < ne; ++k) {
                        if (!fgets(line, sizeof(line), fp)) break;
                        if (etype == 3) {
                            int et = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                            if (sscanf(line, "%d %d %d %d %d", &et, &n0, &n1,
                                       &n2, &n3) == 5) {
                                int i0 = find_node_index(nodes, num_nodes, n0);
                                int i1 = find_node_index(nodes, num_nodes, n1);
                                int i2 = find_node_index(nodes, num_nodes, n2);
                                int i3 = find_node_index(nodes, num_nodes, n3);
                                if (i0 >= 0 && i1 >= 0 && i2 >= 0 && i3 >= 0) {
                                    if (num_quads == cap_quads) {
                                        cap_quads =
                                            cap_quads ? cap_quads * 2 : 128;
                                        raw_quad_t *tmp = (raw_quad_t *)realloc(
                                            quads,
                                            cap_quads * sizeof(raw_quad_t));
                                        if (!tmp) {
                                            fclose(fp);
                                            free(nodes);
                                            free(quads);
                                            return HOB_ERR_ALLOC;
                                        }
                                        quads = tmp;
                                    }
                                    quads[num_quads].v[0] = i0;
                                    quads[num_quads].v[1] = i1;
                                    quads[num_quads].v[2] = i2;
                                    quads[num_quads].v[3] = i3;
                                    ++num_quads;
                                }
                            }
                        } else if (etype == 2) {
                            ++skipped_tris;
                        }
                    }
                }
            } else {
                size_t total_e = 0;
                if (!fgets(line, sizeof(line), fp) ||
                    sscanf(line, "%zu", &total_e) != 1) {
                    fclose(fp);
                    free(nodes);
                    free(quads);
                    return HOB_ERR_PARSE;
                }
                for (size_t k = 0; k < total_e; ++k) {
                    if (!fgets(line, sizeof(line), fp)) break;
                    int et = 0, etype = 0, ntags = 0;
                    const char *p = line;
                    int consumed = 0;
                    if (sscanf(p, "%d %d %d%n", &et, &etype, &ntags,
                               &consumed) != 3) {
                        continue;
                    }
                    p += consumed;
                    for (int t = 0; t < ntags; ++t) {
                        int dummy = 0;
                        if (sscanf(p, "%d%n", &dummy, &consumed) != 1) break;
                        p += consumed;
                    }
                    if (etype == 3) {
                        int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                        if (sscanf(p, "%d %d %d %d", &n0, &n1, &n2, &n3) == 4) {
                            int i0 = find_node_index(nodes, num_nodes, n0);
                            int i1 = find_node_index(nodes, num_nodes, n1);
                            int i2 = find_node_index(nodes, num_nodes, n2);
                            int i3 = find_node_index(nodes, num_nodes, n3);
                            if (i0 >= 0 && i1 >= 0 && i2 >= 0 && i3 >= 0) {
                                if (num_quads == cap_quads) {
                                    cap_quads = cap_quads ? cap_quads * 2 : 128;
                                    raw_quad_t *tmp = (raw_quad_t *)realloc(
                                        quads, cap_quads * sizeof(raw_quad_t));
                                    if (!tmp) {
                                        fclose(fp);
                                        free(nodes);
                                        free(quads);
                                        return HOB_ERR_ALLOC;
                                    }
                                    quads = tmp;
                                }
                                quads[num_quads].v[0] = i0;
                                quads[num_quads].v[1] = i1;
                                quads[num_quads].v[2] = i2;
                                quads[num_quads].v[3] = i3;
                                ++num_quads;
                            }
                        }
                    } else if (etype == 2) {
                        ++skipped_tris;
                    }
                }
            }
        }
    }
    fclose(fp);

    if (num_quads == 0) {
        fprintf(stderr,
                "Error: '%s' contains 0 quadrilateral elements (elemType=3, "
                "skipped %zu triangles). HOB solver requires an all-quad mesh.\n",
                msh_path, skipped_tris);
        free(nodes);
        free(quads);
        return HOB_ERR_GEOM;
    }
    if (skipped_tris > 0) {
        fprintf(stderr,
                "Warning: '%s' contains %zu triangle elements (ignored; "
                "recombine/subdivide in Gmsh for a 100%% quad mesh).\n",
                msh_path, skipped_tris);
    }

    vec3_t *verts = (vec3_t *)malloc(num_nodes * sizeof(vec3_t));
    int (*qverts)[4] = (int (*)[4])malloc(num_quads * sizeof(*qverts));
    if (!verts || !qverts) {
        free(verts);
        free(qverts);
        free(nodes);
        free(quads);
        return HOB_ERR_ALLOC;
    }
    for (size_t i = 0; i < num_nodes; ++i) {
        verts[i] = vec3_make(EM_R(nodes[i].x), EM_R(nodes[i].y),
                             EM_R(nodes[i].z));
    }
    for (size_t i = 0; i < num_quads; ++i) {
        for (int k = 0; k < 4; ++k) qverts[i][k] = quads[i].v[k];
    }

    int rc = hob_geom_build(num_nodes, verts, num_quads,
                            (const int (*)[4])qverts, weld_tol, out);
    free(verts);
    free(qverts);
    free(nodes);
    free(quads);
    return rc;
}

void hob_geom_free(hob_geom_t *g) {
    if (!g) return;
    free(g->verts);
    free(g->quads);
    memset(g, 0, sizeof(*g));
}
