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

    /* Verify .msh v2.2 save & reload round-trip preserves topology & wire radius */
    const char *tmp_msh2 = "/tmp/em_mod_test_mono_v2.msh";
    assert(em_geom_save_msh(&mono, tmp_msh2) == EM_OK);
    em_geom_t rel_msh2;
    em_basis_set_t bs_msh2;
    assert(em_geom_load(tmp_msh2, EM_R(5e-4), WELD_TOL, &rel_msh2) == EM_OK);
    assert(em_basis_build(&rel_msh2, &bs_msh2) == EM_OK);
    assert(bs_msh2.num_rwg == bs.num_rwg);
    assert(bs_msh2.num_wire == bs.num_wire);
    assert(bs_msh2.num_junc == bs.num_junc);
    assert(fabs((double)rel_msh2.segs[0].radius - (double)mono.segs[0].radius) < 1e-7);
    remove(tmp_msh2);
    em_basis_free(&bs_msh2);
    em_geom_free(&rel_msh2);

    em_line_quad_free(&gl);
    em_basis_free(&bs);
    em_geom_free(&mono);

    printf("  [PASS] Thin-wire & wire-to-surface junction KCL neutrality & Gmsh .msh v2.2 round-trip\n");
}

static void test_gmsh_msh_v4_and_boundary_filter(void) {
    /* Gmsh 4.1 ASCII with non-contiguous node tags, an untagged surface boundary curve
     * (must be ignored), and a tagged 2-segment monopole wire with radius=0.003. */
    const char *tmp_msh4 = "/tmp/em_mod_test_v41.msh";
    FILE *fp = fopen(tmp_msh4, "w");
    assert(fp != NULL);
    fprintf(fp,
            "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
            "$PhysicalNames\n2\n"
            "1 10 \"monopole_r=0.003\"\n"
            "2 20 \"PEC_plate\"\n"
            "$EndPhysicalNames\n"
            "$Entities\n0 2 1 0\n"
            "1 0 0 0 1 0 0 0 0\n"
            "2 0 0 0 0 0 0.5 1 10 0\n"
            "1 0 0 0 1 1 0 1 20 0\n"
            "$EndEntities\n"
            "$Nodes\n2 6 10 60\n"
            "2 1 0 4\n10\n20\n30\n40\n"
            "0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n"
            "1 2 0 2\n50\n60\n"
            "0.0 0.0 0.25\n0.0 0.0 0.5\n"
            "$EndNodes\n"
            "$Elements\n3 5 1 5\n"
            "1 1 1 1\n1 10 20\n"
            "1 2 1 2\n2 10 50\n3 50 60\n"
            "2 1 2 2\n4 10 20 30\n5 10 30 40\n"
            "$EndElements\n");
    fclose(fp);

    em_geom_t g;
    em_basis_set_t bs;
    assert(em_geom_load(tmp_msh4, EM_R(1e-3), WELD_TOL, &g) == EM_OK);
    assert(g.num_tris == 2);
    assert(g.num_segs == 2); /* boundary curve 10-20 filtered out! */
    assert(fabs((double)g.segs[0].radius - 0.003) < 1e-6);
    assert(em_basis_build(&g, &bs) == EM_OK);
    assert(bs.num_rwg == 1);
    assert(bs.num_wire == 1);
    assert(bs.num_junc == 1);

    remove(tmp_msh4);
    em_basis_free(&bs);
    em_geom_free(&g);

    /* Verify non-Gmsh input (e.g., Wavefront .obj) is rejected cleanly */
    const char *tmp_non_msh = "/tmp/em_mod_test_not_msh.obj";
    fp = fopen(tmp_non_msh, "w");
    assert(fp != NULL);
    fprintf(fp, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    fclose(fp);
    em_geom_t bad;
    assert(em_geom_load(tmp_non_msh, EM_R(1e-3), WELD_TOL, &bad) == EM_ERR_PARSE);
    remove(tmp_non_msh);

    printf("  [PASS] Gmsh MSH 4.1 ASCII parser, wire radius tag, boundary filter, and non-Gmsh rejection\n");
}

int main(void) {
    printf("Running test_basis (precision=%s)...\n", EM_REAL_NAME);
    test_sphere_and_plate_rwg();
    test_wire_and_junction_basis();
    test_gmsh_msh_v4_and_boundary_filter();
    printf("All test_basis checks passed!\n");
    return 0;
}
