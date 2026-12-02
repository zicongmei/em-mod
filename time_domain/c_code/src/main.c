#include "basis.h"
#include "excitation.h"
#include "geom.h"
#include "io_weights.h"
#include "mod_solver.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#ifdef EM_ENABLE_MPI
#include <mpi.h>
#endif

typedef struct {
    char mesh_path[512];
    em_real_t wire_radius;
    em_real_t weld_tol;

    /* Source configuration */
    em_source_type_t src_type;
    vec3_t k_dir;
    vec3_t E0;
    vec3_t r_ref;

    int port_basis_idx;       /* >= 0 => explicit global basis index */
    int has_port_pos;         /* != 0 => find nearest wire/junction basis to port_pos */
    vec3_t port_pos;
    em_real_t port_weight;

    /* Waveform configuration */
    em_waveform_type_t wave_type;
    em_real_t amplitude;
    em_real_t t0;
    em_real_t sigma;
    em_real_t f0;
    em_real_t t_start_wave;
    em_real_t t_end_wave;
    char wave_file[512];
    em_real_t wave_time_scale;

    /* Solver configuration */
    em_mod_config_t mod_cfg;
    char ooc_dir[512];

    /* Output paths (basis weights only) */
    char out_laguerre_csv[512];
    char out_laguerre_bin[512];
    char out_time_csv[512];
    em_real_t out_t_start;
    em_real_t out_t_end;
    size_t out_n_times;
} app_config_t;

static void app_config_default(app_config_t *c) {
    memset(c, 0, sizeof(*c));
    c->wire_radius = EM_R(1e-3);
    c->weld_tol = EM_R(1e-9);

    c->src_type = EM_SRC_PLANE_WAVE;
    c->k_dir = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
    c->E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
    c->r_ref = vec3_zero();

    c->port_basis_idx = -1;
    c->has_port_pos = 0;
    c->port_pos = vec3_zero();
    c->port_weight = EM_R(1.0);

    c->wave_type = EM_WAVE_GAUSSIAN;
    c->amplitude = EM_R(1.0);
    c->t0 = EM_R(20e-9);
    c->sigma = EM_R(2e-9);
    c->f0 = EM_R(150e6);
    c->t_start_wave = EM_R(0.0);
    c->t_end_wave = EM_R(20e-9);
    c->wave_time_scale = EM_R(1.0);

    em_mod_config_default(&c->mod_cfg);
    c->mod_cfg.verbose = 1;
    snprintf(c->ooc_dir, sizeof(c->ooc_dir), "/tmp/em_mod_ooc");
    c->mod_cfg.ooc_dir = c->ooc_dir;

    snprintf(c->out_laguerre_csv, sizeof(c->out_laguerre_csv),
             "weights_laguerre.csv");
    c->out_t_start = EM_R(0.0);
    c->out_t_end = EM_R(50e-9);
    c->out_n_times = 0;
}

static char *trim(char *s) {
    while (*s && isspace((unsigned char)*s)) ++s;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

static int parse_vec3(const char *val, vec3_t *out) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", val);
    for (char *p = buf; *p; ++p) {
        if (*p == ',') *p = ' ';
    }
    double x = 0.0, y = 0.0, z = 0.0;
    if (sscanf(buf, "%lf %lf %lf", &x, &y, &z) != 3) return -1;
    out->x = EM_R(x);
    out->y = EM_R(y);
    out->z = EM_R(z);
    return 0;
}

static int apply_kv(app_config_t *c, const char *key, const char *val) {
    if (strcasecmp(key, "mesh") == 0) {
        snprintf(c->mesh_path, sizeof(c->mesh_path), "%s", val);
    } else if (strcasecmp(key, "wire_radius") == 0) {
        c->wire_radius = EM_R(atof(val));
    } else if (strcasecmp(key, "weld_tol") == 0) {
        c->weld_tol = EM_R(atof(val));
    } else if (strcasecmp(key, "source") == 0) {
        if (strcasecmp(val, "plane_wave") == 0) c->src_type = EM_SRC_PLANE_WAVE;
        else if (strcasecmp(val, "wire_voltage") == 0)
            c->src_type = EM_SRC_WIRE_VOLTAGE;
        else return -1;
    } else if (strcasecmp(key, "k_dir") == 0) {
        return parse_vec3(val, &c->k_dir);
    } else if (strcasecmp(key, "E0") == 0) {
        return parse_vec3(val, &c->E0);
    } else if (strcasecmp(key, "r_ref") == 0) {
        return parse_vec3(val, &c->r_ref);
    } else if (strcasecmp(key, "port_basis") == 0 ||
               strcasecmp(key, "port_index") == 0) {
        c->port_basis_idx = atoi(val);
    } else if (strcasecmp(key, "port_pos") == 0) {
        c->has_port_pos = 1;
        return parse_vec3(val, &c->port_pos);
    } else if (strcasecmp(key, "port_weight") == 0) {
        c->port_weight = EM_R(atof(val));
    } else if (strcasecmp(key, "waveform") == 0) {
        if (strcasecmp(val, "gaussian") == 0) c->wave_type = EM_WAVE_GAUSSIAN;
        else if (strcasecmp(val, "gaussian_deriv") == 0)
            c->wave_type = EM_WAVE_GAUSSIAN_DERIV;
        else if (strcasecmp(val, "mod_gaussian") == 0 ||
                 strcasecmp(val, "modulated_gaussian") == 0)
            c->wave_type = EM_WAVE_MOD_GAUSSIAN;
        else if (strcasecmp(val, "triangular") == 0)
            c->wave_type = EM_WAVE_TRIANGULAR;
        else if (strcasecmp(val, "sampled") == 0 ||
                 strcasecmp(val, "tabulated_spline") == 0 ||
                 strcasecmp(val, "tpulse") == 0)
            c->wave_type = EM_WAVE_SAMPLED;
        else return -1;
    } else if (strcasecmp(key, "amplitude") == 0) {
        c->amplitude = EM_R(atof(val));
    } else if (strcasecmp(key, "t0") == 0) {
        c->t0 = EM_R(atof(val));
    } else if (strcasecmp(key, "sigma") == 0) {
        c->sigma = EM_R(atof(val));
    } else if (strcasecmp(key, "f0") == 0 ||
               strcasecmp(key, "center_freq") == 0) {
        c->f0 = EM_R(atof(val));
    } else if (strcasecmp(key, "t_start_wave") == 0) {
        c->t_start_wave = EM_R(atof(val));
    } else if (strcasecmp(key, "t_end_wave") == 0) {
        c->t_end_wave = EM_R(atof(val));
    } else if (strcasecmp(key, "wave_file") == 0 ||
               strcasecmp(key, "pulse_file") == 0) {
        snprintf(c->wave_file, sizeof(c->wave_file), "%s", val);
    } else if (strcasecmp(key, "wave_time_scale") == 0) {
        c->wave_time_scale = EM_R(atof(val));
    } else if (strcasecmp(key, "max_degree") == 0 ||
               strcasecmp(key, "degree") == 0) {
        c->mod_cfg.max_degree = atoi(val);
    } else if (strcasecmp(key, "scale_s") == 0) {
        c->mod_cfg.s = EM_R(atof(val));
    } else if (strcasecmp(key, "quad_tri_near") == 0) {
        c->mod_cfg.quad_tri_near = atoi(val);
    } else if (strcasecmp(key, "quad_tri_mid") == 0) {
        c->mod_cfg.quad_tri_mid = atoi(val);
    } else if (strcasecmp(key, "quad_tri_far") == 0) {
        c->mod_cfg.quad_tri_far = atoi(val);
    } else if (strcasecmp(key, "quad_wire_near") == 0) {
        c->mod_cfg.quad_wire_near = atoi(val);
    } else if (strcasecmp(key, "quad_wire_far") == 0) {
        c->mod_cfg.quad_wire_far = atoi(val);
    } else if (strcasecmp(key, "quad_junc_duffy") == 0) {
        c->mod_cfg.quad_junc_duffy = atoi(val);
    } else if (strcasecmp(key, "solver") == 0) {
        if (em_ls_parse_backend(val, &c->mod_cfg.backend) != EM_LS_OK) {
            return -1;
        }
    } else if (strcasecmp(key, "storage") == 0 ||
               strcasecmp(key, "matrix_storage") == 0 ||
               strcasecmp(key, "mode") == 0) {
        if (strcasecmp(val, "in_core") == 0 || strcasecmp(val, "incore") == 0) {
            c->mod_cfg.storage = EM_MOD_STORAGE_IN_CORE;
        } else if (strcasecmp(val, "out_of_core") == 0 ||
                   strcasecmp(val, "outofcore") == 0 ||
                   strcasecmp(val, "ooc") == 0 ||
                   strcasecmp(val, "disk") == 0) {
            c->mod_cfg.storage = EM_MOD_STORAGE_OUT_OF_CORE;
        } else {
            return -1;
        }
    } else if (strcasecmp(key, "out_of_core") == 0 ||
               strcasecmp(key, "ooc") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0) {
            c->mod_cfg.storage = EM_MOD_STORAGE_OUT_OF_CORE;
        } else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                   strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
            c->mod_cfg.storage = EM_MOD_STORAGE_IN_CORE;
        } else {
            return -1;
        }
    } else if (strcasecmp(key, "ooc_dir") == 0) {
        snprintf(c->ooc_dir, sizeof(c->ooc_dir), "%s", val);
        c->mod_cfg.ooc_dir = c->ooc_dir;
    } else if (strcasecmp(key, "ooc_slab_cols") == 0) {
        c->mod_cfg.ooc_slab_cols = (size_t)strtoull(val, NULL, 10);
    } else if (strcasecmp(key, "ooc_max_mem_gib") == 0 ||
               strcasecmp(key, "ooc_max_vram_gib") == 0) {
        c->mod_cfg.ooc_max_mem_gib = atof(val);
    } else if (strcasecmp(key, "ooc_keep_files") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0) {
            c->mod_cfg.ooc_keep_files = 1;
        } else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                   strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
            c->mod_cfg.ooc_keep_files = 0;
        } else {
            return -1;
        }
    } else if (strcasecmp(key, "threads") == 0) {
        c->mod_cfg.num_threads = atoi(val);
    } else if (strcasecmp(key, "verbose") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0) {
            c->mod_cfg.verbose = 1;
        } else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                   strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
            c->mod_cfg.verbose = 0;
        } else {
            return -1;
        }
    } else if (strcasecmp(key, "out_laguerre_csv") == 0) {
        snprintf(c->out_laguerre_csv, sizeof(c->out_laguerre_csv), "%s", val);
    } else if (strcasecmp(key, "out_laguerre_bin") == 0) {
        snprintf(c->out_laguerre_bin, sizeof(c->out_laguerre_bin), "%s", val);
    } else if (strcasecmp(key, "out_time_csv") == 0) {
        snprintf(c->out_time_csv, sizeof(c->out_time_csv), "%s", val);
    } else if (strcasecmp(key, "out_t_start") == 0) {
        c->out_t_start = EM_R(atof(val));
    } else if (strcasecmp(key, "out_t_end") == 0) {
        c->out_t_end = EM_R(atof(val));
    } else if (strcasecmp(key, "out_n_times") == 0) {
        c->out_n_times = (size_t)strtoull(val, NULL, 10);
    } else {
        fprintf(stderr, "Warning: unknown config key '%s'\n", key);
    }
    return 0;
}

static int load_cfg_file(const char *path, app_config_t *c) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open config file '%s'\n", path);
        return -1;
    }
    char line[1024];
    int lineno = 0;
    while (fgets(line, sizeof(line), fp)) {
        ++lineno;
        char *comment = strchr(line, '#');
        if (comment) *comment = '\0';
        char *s = trim(line);
        if (*s == '\0') continue;
        char *eq = strchr(s, '=');
        if (!eq) {
            fprintf(stderr, "Error: malformed line %d in '%s'\n", lineno, path);
            fclose(fp);
            return -1;
        }
        *eq = '\0';
        char *key = trim(s);
        char *val = trim(eq + 1);
        if (apply_kv(c, key, val) != 0) {
            fprintf(stderr, "Error: invalid value '%s' for key '%s' (line %d)\n",
                    val, key, lineno);
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s <job.cfg>   (compiled precision: %s)\n"
            "       %s --config <job.cfg>\n"
            "All mesh (Gmsh .msh), excitation, solver, and output parameters "
            "must be specified in the config file.\n",
            prog, EM_REAL_NAME, prog);
}

static int run_app(int argc, char **argv, int mpi_rank) {
    const char *config_path = NULL;
    if (argc == 2) {
        if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
            if (mpi_rank == 0) print_usage(argv[0]);
            return 0;
        }
        if (argv[1][0] == '-') {
            if (mpi_rank == 0) {
                fprintf(stderr,
                        "Error: unknown option '%s'. Pass only a config file; "
                        "set all parameters inside the .cfg file.\n",
                        argv[1]);
                print_usage(argv[0]);
            }
            return 1;
        }
        config_path = argv[1];
    } else if (argc == 3 &&
               (strcmp(argv[1], "--config") == 0 || strcmp(argv[1], "-c") == 0)) {
        config_path = argv[2];
    } else {
        if (mpi_rank == 0) print_usage(argv[0]);
        return 1;
    }

    app_config_t cfg;
    app_config_default(&cfg);
    if (load_cfg_file(config_path, &cfg) != 0) {
        return 1;
    }

    if (cfg.mesh_path[0] == '\0') {
        fprintf(stderr,
                "Error: config file '%s' must specify 'mesh = <file.msh>'.\n",
                config_path);
        return 1;
    }

    /* 1. Load pre-existing mesh geometry */
    em_geom_t geom;
    int rc = em_geom_load(cfg.mesh_path, cfg.wire_radius, cfg.weld_tol, &geom);
    if (rc != EM_OK) {
        fprintf(stderr, "Error: failed to load mesh '%s' (rc=%d)\n",
                cfg.mesh_path, rc);
        return 1;
    }

    /* 2. Build unified RWG + thin-wire + wire-to-surface junction basis set */
    em_basis_set_t basis;
    rc = em_basis_build(&geom, &basis);
    if (rc != EM_OK) {
        fprintf(stderr, "Error: failed to build spatial basis (rc=%d)\n", rc);
        em_geom_free(&geom);
        return 1;
    }

    /* 3. Build temporal waveform and excitation source */
    em_waveform_t wave;
    switch (cfg.wave_type) {
    case EM_WAVE_GAUSSIAN:
        em_waveform_init_gaussian(&wave, cfg.amplitude, cfg.t0, cfg.sigma);
        break;
    case EM_WAVE_GAUSSIAN_DERIV:
        em_waveform_init_gaussian_deriv(&wave, cfg.amplitude, cfg.t0, cfg.sigma);
        break;
    case EM_WAVE_MOD_GAUSSIAN:
        em_waveform_init_mod_gaussian(&wave, cfg.amplitude, cfg.t0, cfg.sigma,
                                      cfg.f0);
        break;
    case EM_WAVE_TRIANGULAR:
        em_waveform_init_triangular(&wave, cfg.amplitude, cfg.t_start_wave,
                                    cfg.t0, cfg.t_end_wave);
        break;
    case EM_WAVE_SAMPLED:
        if (em_waveform_load_sampled(&wave, cfg.wave_file, cfg.amplitude,
                                     cfg.wave_time_scale) != EM_OK) {
            fprintf(stderr, "Error: failed to load sampled waveform '%s'\n",
                    cfg.wave_file);
            em_basis_free(&basis);
            em_geom_free(&geom);
            return 1;
        }
        break;
    }

    em_source_t src;
    if (cfg.src_type == EM_SRC_PLANE_WAVE) {
        em_source_init_plane_wave(&src, cfg.k_dir, cfg.E0, cfg.r_ref, &wave);
    } else {
        int port_idx = cfg.port_basis_idx;
        if (port_idx < 0 && cfg.has_port_pos) {
            port_idx = em_basis_find_nearest_wire_port(&basis, cfg.port_pos);
        }
        if (port_idx < (int)basis.num_rwg || (size_t)port_idx >= basis.num_total) {
            fprintf(stderr,
                    "Error: wire_voltage source requires a valid wire or junction basis "
                    "(got idx=%d, valid range [%zu, %zu))\n",
                    port_idx, basis.num_rwg, basis.num_total);
            em_waveform_free(&wave);
            em_basis_free(&basis);
            em_geom_free(&geom);
            return 1;
        }
        em_wire_port_t port = {port_idx, cfg.port_weight};
        rc = em_source_init_wire_voltage(&src, &port, 1, &wave);
        if (rc != EM_OK) {
            fprintf(stderr, "Error: failed to init wire voltage source\n");
            em_waveform_free(&wave);
            em_basis_free(&basis);
            em_geom_free(&geom);
            return 1;
        }
    }
    em_waveform_free(&wave);

    /* 4. Run Improved MOD TD-EFIE solver */
    em_mod_solution_t sol;
    rc = em_mod_solve(&geom, &basis, &src, &cfg.mod_cfg, &sol);
    if (rc != EM_OK) {
        fprintf(stderr, "Error: MOD solver failed (rc=%d)\n", rc);
        em_source_free(&src);
        em_basis_free(&basis);
        em_geom_free(&geom);
        return 1;
    }

    /* 5. Output basis function weights only (rank 0 in MPI mode) */
    if (mpi_rank == 0) {
        if (cfg.out_laguerre_csv[0] != '\0') {
            rc = em_io_write_laguerre_weights_csv(&basis, &sol,
                                                  cfg.out_laguerre_csv);
            if (rc != EM_OK) {
                fprintf(stderr, "Error: failed to write '%s'\n",
                        cfg.out_laguerre_csv);
            } else if (cfg.mod_cfg.verbose) {
                printf("[em-mod] wrote Laguerre weights -> %s\n",
                       cfg.out_laguerre_csv);
            }
        }
        if (cfg.out_laguerre_bin[0] != '\0') {
            rc = em_io_write_laguerre_weights_bin(&basis, &sol,
                                                  cfg.out_laguerre_bin);
            if (rc != EM_OK) {
                fprintf(stderr, "Error: failed to write '%s'\n",
                        cfg.out_laguerre_bin);
            } else if (cfg.mod_cfg.verbose) {
                printf("[em-mod] wrote binary Laguerre weights -> %s\n",
                       cfg.out_laguerre_bin);
            }
        }
        if (cfg.out_time_csv[0] != '\0' && cfg.out_n_times > 0) {
            rc = em_io_write_time_weights_csv(&sol, cfg.out_t_start, cfg.out_t_end,
                                              cfg.out_n_times, cfg.out_time_csv);
            if (rc != EM_OK) {
                fprintf(stderr, "Error: failed to write '%s'\n", cfg.out_time_csv);
            } else if (cfg.mod_cfg.verbose) {
                printf("[em-mod] wrote time-domain weights -> %s\n",
                       cfg.out_time_csv);
            }
        }
    }

    em_mod_solution_free(&sol);
    em_source_free(&src);
    em_basis_free(&basis);
    em_geom_free(&geom);
    return (rc == EM_OK) ? 0 : 1;
}

int main(int argc, char **argv) {
    int mpi_rank = 0;
#ifdef EM_ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
#endif
    int exit_code = run_app(argc, argv, mpi_rank);
#ifdef EM_ENABLE_MPI
    MPI_Finalize();
#endif
    return exit_code;
}
