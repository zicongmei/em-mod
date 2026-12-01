#include "basis.h"
#include "quadrature.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

#if EM_USE_FLOAT
#define TOL_GEOM  1.0e-5
#define TOL_KCL   1.0e-5
#define WELD_TOL  EM_R(1.0e-6)
#else
#define TOL_GEOM  1.0e-13
#define TOL_KCL   1.0e-12
#define WELD_TOL  EM_R(1.0e-9)
#endif

static void test_sphere_and_plate_rwg(void) {
    /* 1. Closed icosphere: every edge shared by 2 triangles => N_rwg = 3/2 * N_t */
    em_geom_t sphere;
    assert(em_geom_make_sphere(EM_R(1.0), 1, &sphere) == EM_OK);
    assert(sphere.num_tris == 80);
    em_basis_set_t bs;
    assert(em_basis_build(&sphere, &bs) == EM_OK);
    assert(bs.num_rwg == 120);
    assert(bs.num_wire == 0 && bs.num_junc == 0);
    em_basis_free(&bs);
    em_geom_free(&sphere);

    /* 2. Open plate: verify edge continuity & exact charge neutrality */
    em_geom_t plate;
    assert(em_geom_make_plate(EM_R(1.0), EM_R(1.0), 3, 3, EM_R(0.0), &plate) ==
           EM_OK);
    assert(plate.num_tris == 18);
    assert(em_basis_build(&plate, &bs) == EM_OK);
    /* 18 triangles * 3 = 54 half-edges; 12 boundary edges => (54-12)/2 = 21 interior edges */
    assert(bs.num_rwg == 21);

    for (size_t n = 0; n < bs.num_rwg; ++n) {
        const em_rwg_basis_t *r = &bs.rwg[n];
        /* Charge neutrality: div_+ * A_+ + div_- * A_- = l_n - l_n = 0 */
        double q_tot = (double)r->div_plus * (double)plate.tri_areas[r->tri_plus] +
                       (double)r->div_minus * (double)plate.tri_areas[r->tri_minus];
        assert(fabs(q_tot) < TOL_GEOM);

        /* Normal component across shared edge midpoint == 1.0 on both sides */
        vec3_t edge_dir = vec3_normalize(
            vec3_sub(plate.verts[r->v_edge[1]], plate.verts[r->v_edge[0]]));
        vec3_t fp = em_rwg_eval(&plate, r, +1, r->edge_mid);
        vec3_t fm = em_rwg_eval(&plate, r, -1, r->edge_mid);
        vec3_t fp_n = vec3_sub(fp, vec3_scale(edge_dir, vec3_dot(fp, edge_dir)));
        vec3_t fm_n = vec3_sub(fm, vec3_scale(edge_dir, vec3_dot(fm, edge_dir)));
        assert(fabs((double)vec3_norm(fp_n) - 1.0) < TOL_GEOM);
        assert(fabs((double)vec3_norm(fm_n) - 1.0) < TOL_GEOM);
        assert(fabs((double)vec3_dot(fp_n, fm_n) - 1.0) < TOL_GEOM);
    }
    em_basis_free(&bs);
    em_geom_free(&plate);

    /* 3. Non-manifold 3-plate T-junction: K=3 triangles share central edge => 2 RWGs */
    em_geom_t tj;
    em_geom_init(&tj);
    int v0 = em_geom_add_vertex(&tj, vec3_make(EM_R(0.0), EM_R(0.0), EM_R(0.0)));
    int v1 = em_geom_add_vertex(&tj, vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0)));
    int va = em_geom_add_vertex(&tj, vec3_make(EM_R(0.5), EM_R(1.0), EM_R(0.0)));
    int vb = em_geom_add_vertex(&tj, vec3_make(EM_R(0.5), EM_R(-1.0), EM_R(0.0)));
    int vc = em_geom_add_vertex(&tj, vec3_make(EM_R(0.5), EM_R(0.0), EM_R(1.0)));
    em_geom_add_triangle(&tj, v0, v1, va);
    em_geom_add_triangle(&tj, v1, v0, vb);
    em_geom_add_triangle(&tj, v0, v1, vc);
    assert(em_geom_finalize(&tj, EM_R(0.0)) == EM_OK);
    assert(em_basis_build(&tj, &bs) == EM_OK);
    assert(bs.num_rwg == 2);
    em_basis_free(&bs);
    em_geom_free(&tj);

    printf("  [PASS] RWG topology, normal continuity, neutrality & T-junctions\n");
}

static void test_wire_and_junction_basis(void) {
    /* 1. Pure thin-wire dipole */
    em_geom_t dip;
    assert(em_geom_make_wire_dipole(EM_R(1.0), 10, EM_R(1e-3), 2, vec3_zero(),
                                    &dip) == EM_OK);
    em_basis_set_t bs;
    assert(em_basis_build(&dip, &bs) == EM_OK);
    assert(bs.num_rwg == 0 && bs.num_wire == 9 && bs.num_junc == 0);
    for (size_t i = 0; i < bs.num_wire; ++i) {
        const em_wire_basis_t *w = &bs.wire[i];
        double q_tot = (double)w->div_plus * (double)w->len_plus +
                       (double)w->div_minus * (double)w->len_minus;
        assert(fabs(q_tot) < TOL_GEOM);
        vec3_t fp = em_seg_basis_eval(&dip, &bs, (int)i, +1, w->node_pos);
        vec3_t fm = em_seg_basis_eval(&dip, &bs, (int)i, -1, w->node_pos);
        assert(fabs((double)vec3_norm(fp) - 1.0) < TOL_GEOM);
        assert(fabs((double)vec3_norm(fm) - 1.0) < TOL_GEOM);
        assert((double)vec3_dist(fp, fm) < TOL_GEOM);
    }
    em_basis_free(&bs);
    em_geom_free(&dip);

    /* 2. Monopole connected to PEC ground plane -> automatic junction basis */
    em_geom_t mono;
    assert(em_geom_make_monopole_on_plate(EM_R(1.0), 4, 4, EM_R(0.5), 4,
                                          EM_R(1e-3), &mono) == EM_OK);
    assert(em_basis_build(&mono, &bs) == EM_OK);
    assert(bs.num_rwg > 0);
    assert(bs.num_wire == 3);
    assert(bs.num_junc == 1);

    /* Verify exact KCL charge conservation under graded radial Duffy (s = u^2) */
    const em_junc_basis_t *jb = &bs.junc[0];
    assert(fabs((double)jb->theta_sum - 2.0 * (double)EM_PI) < TOL_KCL);
    em_line_quad_t gl;
    assert(em_line_quad_create(20, &gl) == EM_OK);
    double div_surf_integral = 0.0;
    for (int kt = 0; kt < jb->num_tris; ++kt) {
        const em_junc_tri_t *jt = &jb->tris[kt];
        vec3_t d1 = vec3_sub(mono.verts[jt->v_opp[0]], jb->junc_pos);
        vec3_t d2 = vec3_sub(mono.verts[jt->v_opp[1]], jb->junc_pos);
        double c_div = 4.0 * (double)jt->area / (double)jb->theta_sum;
        for (int it = 0; it < gl.n; ++it) {
            em_real_t tv = gl.x[it];
            vec3_t qv = vec3_add(vec3_scale(d1, EM_R(1.0) - tv),
                                 vec3_scale(d2, tv));
            double inv_q2 = 1.0 / (double)vec3_norm2(qv);
            for (int is = 0; is < gl.n; ++is) {
                double u = (double)gl.x[is];
                double sv = u * u;
                double ws = 2.0 * u * (double)gl.w[is];
                div_surf_integral += ws * (double)gl.w[it] * c_div * sv * inv_q2;
            }
        }
    }
    double div_wire_integral = (double)jb->wire_div * (double)jb->wire_len; /* = -1.0 */
    assert(fabs(div_surf_integral - 1.0) < TOL_KCL);
    assert(fabs(div_surf_integral + div_wire_integral) < TOL_KCL);

    /* Verify nearest wire port finder finds the junction at (0,0,0) */
    int port = em_basis_find_nearest_wire_port(&bs, vec3_zero());
    assert(port == (int)(bs.num_rwg + bs.num_wire));
    assert(em_basis_type(&bs, (size_t)port) == EM_BASIS_JUNCTION);

    /* Verify .obj save & reload round-trip preserves RWG + wire + junction topology */
    const char *tmp_obj = "/tmp/em_mod_test_mono.obj";
    assert(em_geom_save_obj(&mono, tmp_obj) == EM_OK);
    em_geom_t reloaded;
    em_basis_set_t bs2;
    assert(em_geom_load(tmp_obj, EM_R(1e-3), WELD_TOL, &reloaded) == EM_OK);
    assert(em_basis_build(&reloaded, &bs2) == EM_OK);
    assert(bs2.num_rwg == bs.num_rwg);
    assert(bs2.num_wire == bs.num_wire);
    assert(bs2.num_junc == bs.num_junc);
    remove(tmp_obj);

    em_line_quad_free(&gl);
    em_basis_free(&bs2);
    em_geom_free(&reloaded);
    em_basis_free(&bs);
    em_geom_free(&mono);

    printf("  [PASS] Thin-wire & wire-to-surface junction KCL neutrality & .obj round-trip\n");
}

int main(void) {
    printf("Running test_basis (precision=%s)...\n", EM_REAL_NAME);
    test_sphere_and_plate_rwg();
    test_wire_and_junction_basis();
    printf("All test_basis checks passed!\n");
    return 0;
}
