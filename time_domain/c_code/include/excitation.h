#ifndef EM_EXCITATION_H
#define EM_EXCITATION_H

#include "basis.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EM_WAVE_GAUSSIAN = 0,
    EM_WAVE_GAUSSIAN_DERIV = 1,
    EM_WAVE_MOD_GAUSSIAN = 2,
    EM_WAVE_TRIANGULAR = 3,
    EM_WAVE_SAMPLED = 4
} em_waveform_type_t;

typedef struct {
    em_waveform_type_t type;
    em_real_t amplitude;
    em_real_t t0;
    em_real_t sigma;
    em_real_t f0;
    em_real_t t_start;
    em_real_t t_end;

    size_t num_samples;
    em_real_t *sample_t;
    em_real_t *sample_y;
    em_real_t *spline_m;
} em_waveform_t;

typedef enum {
    EM_SRC_PLANE_WAVE = 0,
    EM_SRC_WIRE_VOLTAGE = 1
} em_source_type_t;

typedef struct {
    int basis_idx;
    em_real_t weight;
} em_wire_port_t;

typedef struct {
    em_source_type_t type;
    em_waveform_t wave;

    vec3_t k_hat;
    vec3_t E0;
    vec3_t r_ref;

    size_t num_ports;
    em_wire_port_t *ports;
} em_source_t;

void em_waveform_init_gaussian(em_waveform_t *w, em_real_t amplitude,
                               em_real_t t0_sec, em_real_t sigma_sec);
void em_waveform_init_gaussian_lm(em_waveform_t *w, em_real_t E0_scale,
                                  em_real_t t0_lm, em_real_t width_lm);
void em_waveform_init_gaussian_deriv(em_waveform_t *w, em_real_t amplitude,
                                     em_real_t t0_sec, em_real_t sigma_sec);
void em_waveform_init_mod_gaussian(em_waveform_t *w, em_real_t amplitude,
                                   em_real_t t0_sec, em_real_t sigma_sec,
                                   em_real_t f0_hz);
void em_waveform_init_triangular(em_waveform_t *w, em_real_t amplitude,
                                 em_real_t t_start_sec, em_real_t t_peak_sec,
                                 em_real_t t_end_sec);
int em_waveform_load_sampled(em_waveform_t *w, const char *path,
                             em_real_t amplitude_scale, em_real_t time_scale);
void em_waveform_free(em_waveform_t *w);

em_real_t em_waveform_eval(const em_waveform_t *w, em_real_t t);
void em_waveform_support(const em_waveform_t *w, em_real_t *t_min,
                         em_real_t *t_max);
em_real_t em_waveform_optimal_s(const em_waveform_t *w);

void em_source_init_plane_wave(em_source_t *src, vec3_t k_dir, vec3_t E0,
                               vec3_t r_ref, const em_waveform_t *wave);
int em_source_init_wire_voltage(em_source_t *src, const em_wire_port_t *ports,
                                size_t num_ports, const em_waveform_t *wave);
void em_source_free(em_source_t *src);

int em_excitation_assemble_omega(const em_geom_t *g, const em_basis_set_t *b,
                                 const em_source_t *src, em_real_t s,
                                 int max_deg, int tri_quad_pts,
                                 int wire_quad_pts, em_real_t *Omega_out);

#ifdef __cplusplus
}
#endif

#endif /* EM_EXCITATION_H */
