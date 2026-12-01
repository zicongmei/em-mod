#ifndef EM_GEOM_H
#define EM_GEOM_H

#include "em_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int v[2];
    em_real_t radius;
    em_real_t length;
    em_real_t eff_length;
    vec3_t tangent;
    vec3_t midpoint;
} em_wire_seg_t;

typedef struct {
    size_t num_verts;
    size_t cap_verts;
    size_t num_tris;
    size_t cap_tris;
    size_t num_segs;
    size_t cap_segs;

    vec3_t *verts;
    int (*tris)[3];
    em_wire_seg_t *segs;

    vec3_t *tri_centroids;
    vec3_t *tri_normals;
    em_real_t *tri_areas;
    em_real_t *tri_h;

    vec3_t bbox_min;
    vec3_t bbox_max;
} em_geom_t;

void em_geom_init(em_geom_t *g);
void em_geom_free(em_geom_t *g);

int em_geom_add_vertex(em_geom_t *g, vec3_t p);
int em_geom_add_triangle(em_geom_t *g, int v0, int v1, int v2);
int em_geom_add_wire_seg(em_geom_t *g, int v0, int v1, em_real_t radius);

int em_geom_finalize(em_geom_t *g, em_real_t weld_tol);

int em_geom_load_obj(const char *path, em_real_t default_wire_radius,
                     em_real_t weld_tol, em_geom_t *out);
int em_geom_load_geo(const char *path, em_real_t default_wire_radius,
                     em_real_t weld_tol, em_geom_t *out);
int em_geom_load(const char *path, em_real_t default_wire_radius,
                 em_real_t weld_tol, em_geom_t *out);

int em_geom_save_obj(const em_geom_t *g, const char *path);

int em_geom_make_plate(em_real_t width_x, em_real_t width_y, int nx, int ny,
                       em_real_t z0, em_geom_t *out);
int em_geom_make_bent_plates(em_real_t width, em_real_t length,
                             em_real_t angle_deg, int nx, int ny,
                             em_geom_t *out);
int em_geom_make_sphere(em_real_t radius, int subdivisions, em_geom_t *out);
int em_geom_make_wire_dipole(em_real_t length, int num_segs, em_real_t radius,
                             int axis, vec3_t center, em_geom_t *out);
int em_geom_make_wire_helix(em_real_t radius_helix, em_real_t height,
                            em_real_t turns, int num_segs,
                            em_real_t wire_radius, em_geom_t *out);
int em_geom_make_monopole_on_plate(em_real_t plate_w, int nx, int ny,
                                   em_real_t mono_len, int n_wire_segs,
                                   em_real_t wire_radius, em_geom_t *out);

#ifdef __cplusplus
}
#endif

#endif /* EM_GEOM_H */
