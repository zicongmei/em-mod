#include "hob_basis.h"
#include "hob_geom.h"
#include "hob_io.h"
#include "hob_solver.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#ifdef EM_ENABLE_MPI
#include <mpi.h>
#endif

typedef struct {
    char mesh_path[512];
    em_real_t weld_tol;
    int order_p;
    int order_s;

    vec3_t k_dir;
    vec3_t E0;
    vec3_t r_ref;
    hob_wave_type_t wave_type;
    em_real_t amplitude;
    em_real_t t0;
    em_real_t sigma;

    double freq_start;
    double freq_end;
    double freq_step;
    size_t num_freqs;
    int has_freq_start;
    int has_freq_end;
    int has_freq_step;
    int has_num_freqs;
    double *freq_list;
    size_t freq_list_count;

    hob_config_t hob_cfg;
    char ooc_dir[512];
    char out_freq_csv[512];
    char out_current_msh[512];
} hob_app_config_t;

static void hob_app_config_default(hob_app_config_t *c) {
    memset(c, 0, sizeof(*c));
    c->weld_tol = EM_R(1e-9);
    c->order_p = 2;
    c->order_s = 2;

    c->k_dir = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
    c->E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
    c->r_ref = vec3_zero();
    c->wave_type = HOB_WAVE_UNIT;
    c->amplitude = EM_R(1.0);
    c->t0 = EM_R(0.0);
    c->sigma = EM_R(1e-9);

    hob_config_default(&c->hob_cfg);
    c->hob_cfg.verbose = 1;
    snprintf(c->ooc_dir, sizeof(c->ooc_dir), "/tmp/em_hob_ooc");
    c->hob_cfg.ooc_dir = c->ooc_dir;
    snprintf(c->out_freq_csv, sizeof(c->out_freq_csv), "weights_hob.csv");
}

static void hob_app_config_free(hob_app_config_t *c) {
    free(c->freq_list);
    c->freq_list = NULL;
    c->freq_list_count = 0;
}

static char *trim(char *s) {
    while (*s && isspace((unsigned char)*s)) ++s;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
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

static int parse_freq_list(const char *val, double **out_arr, size_t *out_n) {
    free(*out_arr);
    *out_arr = NULL;
    *out_n = 0;
    size_t cap = 16, cnt = 0;
    double *arr = (double *)malloc(cap * sizeof(double));
    if (!arr) return -1;
    const char *p = val;
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',' || *p == ';')) ++p;
        if (!*p) break;
        char *endp = NULL;
        double f = strtod(p, &endp);
        if (endp == p || !(f > 0.0)) {
            free(arr);
            return -1;
        }
        if (cnt == cap) {
            cap *= 2;
            double *tmp = (double *)realloc(arr, cap * sizeof(double));
            if (!tmp) {
                free(arr);
                return -1;
            }
            arr = tmp;
        }
        arr[cnt++] = f;
        p = endp;
    }
    if (cnt == 0) {
        free(arr);
        return -1;
    }
    *out_arr = arr;
    *out_n = cnt;
    return 0;
}

static int parse_backend(const char *val, hob_backend_t *out) {
    if (strcasecmp(val, "auto") == 0) *out = HOB_BACKEND_AUTO;
    else if (strcasecmp(val, "cpu") == 0) *out = HOB_BACKEND_CPU;
    else if (strcasecmp(val, "lapack") == 0) *out = HOB_BACKEND_LAPACK;
    else if (strcasecmp(val, "cuda") == 0 || strcasecmp(val, "cusolvermp") == 0)
        *out = HOB_BACKEND_CUDA;
    else return -1;
    return 0;
}

static int apply_kv(hob_app_config_t *c, const char *key, const char *val) {
    if (strcasecmp(key, "mesh") == 0) {
        snprintf(c->mesh_path, sizeof(c->mesh_path), "%s", val);
    } else if (strcasecmp(key, "weld_tol") == 0) {
        c->weld_tol = EM_R(atof(val));
    } else if (strcasecmp(key, "order") == 0 ||
               strcasecmp(key, "hob_order") == 0) {
        int o = atoi(val);
        if (o < 1 || o > HOB_MAX_ORDER) return -1;
        c->order_p = o;
        c->order_s = o;
    } else if (strcasecmp(key, "order_p") == 0) {
        c->order_p = atoi(val);
        if (c->order_p < 1 || c->order_p > HOB_MAX_ORDER) return -1;
    } else if (strcasecmp(key, "order_s") == 0) {
        c->order_s = atoi(val);
        if (c->order_s < 1 || c->order_s > HOB_MAX_ORDER) return -1;
    } else if (strcasecmp(key, "k_dir") == 0) {
        return parse_vec3(val, &c->k_dir);
    } else if (strcasecmp(key, "E0") == 0) {
        return parse_vec3(val, &c->E0);
    } else if (strcasecmp(key, "r_ref") == 0) {
        return parse_vec3(val, &c->r_ref);
    } else if (strcasecmp(key, "waveform") == 0) {
        if (strcasecmp(val, "unit") == 0 || strcasecmp(val, "harmonic") == 0 ||
            strcasecmp(val, "cw") == 0)
            c->wave_type = HOB_WAVE_UNIT;
        else if (strcasecmp(val, "gaussian") == 0)
            c->wave_type = HOB_WAVE_GAUSSIAN;
        else return -1;
    } else if (strcasecmp(key, "amplitude") == 0) {
        c->amplitude = EM_R(atof(val));
    } else if (strcasecmp(key, "t0") == 0) {
        c->t0 = EM_R(atof(val));
    } else if (strcasecmp(key, "sigma") == 0) {
        c->sigma = EM_R(atof(val));
    } else if (strcasecmp(key, "freq") == 0 || strcasecmp(key, "freq_hz") == 0) {
        double f = atof(val);
        if (!(f > 0.0)) return -1;
        c->freq_start = f;
        c->freq_end = f;
        c->num_freqs = 1;
        c->has_freq_start = c->has_freq_end = c->has_num_freqs = 1;
    } else if (strcasecmp(key, "freq_start") == 0 || strcasecmp(key, "f_start") == 0) {
        c->freq_start = atof(val);
        if (!(c->freq_start > 0.0)) return -1;
        c->has_freq_start = 1;
    } else if (strcasecmp(key, "freq_end") == 0 || strcasecmp(key, "f_end") == 0) {
        c->freq_end = atof(val);
        if (!(c->freq_end > 0.0)) return -1;
        c->has_freq_end = 1;
    } else if (strcasecmp(key, "freq_step") == 0 || strcasecmp(key, "f_step") == 0) {
        c->freq_step = atof(val);
        if (!(c->freq_step > 0.0)) return -1;
        c->has_freq_step = 1;
    } else if (strcasecmp(key, "num_freqs") == 0 || strcasecmp(key, "n_freqs") == 0) {
        c->num_freqs = (size_t)strtoull(val, NULL, 10);
        if (c->num_freqs == 0) return -1;
        c->has_num_freqs = 1;
    } else if (strcasecmp(key, "freq_list") == 0 || strcasecmp(key, "freqs") == 0) {
        return parse_freq_list(val, &c->freq_list, &c->freq_list_count);
    } else if (strcasecmp(key, "quad_self_outer") == 0) {
        c->hob_cfg.quad_self_outer = atoi(val);
    } else if (strcasecmp(key, "quad_self_duffy") == 0) {
        c->hob_cfg.quad_self_duffy = atoi(val);
    } else if (strcasecmp(key, "quad_touch") == 0) {
        c->hob_cfg.quad_touch = atoi(val);
    } else if (strcasecmp(key, "quad_near") == 0) {
        c->hob_cfg.quad_near = atoi(val);
    } else if (strcasecmp(key, "quad_far") == 0) {
        c->hob_cfg.quad_far = atoi(val);
    } else if (strcasecmp(key, "near_ratio") == 0) {
        c->hob_cfg.near_ratio = EM_R(atof(val));
    } else if (strcasecmp(key, "solver") == 0) {
        return parse_backend(val, &c->hob_cfg.backend);
    } else if (strcasecmp(key, "storage") == 0 ||
               strcasecmp(key, "matrix_storage") == 0 ||
               strcasecmp(key, "mode") == 0) {
        if (strcasecmp(val, "in_core") == 0 || strcasecmp(val, "incore") == 0)
            c->hob_cfg.storage = HOB_STORAGE_IN_CORE;
        else if (strcasecmp(val, "out_of_core") == 0 ||
                 strcasecmp(val, "outofcore") == 0 ||
                 strcasecmp(val, "ooc") == 0 ||
                 strcasecmp(val, "disk") == 0)
            c->hob_cfg.storage = HOB_STORAGE_OUT_OF_CORE;
        else return -1;
    } else if (strcasecmp(key, "out_of_core") == 0 ||
               strcasecmp(key, "ooc") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0)
            c->hob_cfg.storage = HOB_STORAGE_OUT_OF_CORE;
        else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                 strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0)
            c->hob_cfg.storage = HOB_STORAGE_IN_CORE;
        else return -1;
    } else if (strcasecmp(key, "ooc_dir") == 0) {
        snprintf(c->ooc_dir, sizeof(c->ooc_dir), "%s", val);
        c->hob_cfg.ooc_dir = c->ooc_dir;
    } else if (strcasecmp(key, "ooc_slab_cols") == 0) {
        c->hob_cfg.ooc_slab_cols = (size_t)strtoull(val, NULL, 10);
    } else if (strcasecmp(key, "ooc_max_mem_gib") == 0 ||
               strcasecmp(key, "ooc_max_vram_gib") == 0) {
        c->hob_cfg.ooc_max_mem_gib = atof(val);
    } else if (strcasecmp(key, "ooc_keep_files") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0)
            c->hob_cfg.ooc_keep_files = 1;
        else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                 strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0)
            c->hob_cfg.ooc_keep_files = 0;
        else return -1;
    } else if (strcasecmp(key, "threads") == 0) {
        c->hob_cfg.num_threads = atoi(val);
    } else if (strcasecmp(key, "verbose") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0)
            c->hob_cfg.verbose = 1;
        else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                 strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0)
            c->hob_cfg.verbose = 0;
        else return -1;
    } else if (strcasecmp(key, "out_freq_csv") == 0) {
        snprintf(c->out_freq_csv, sizeof(c->out_freq_csv), "%s", val);
    } else if (strcasecmp(key, "out_current_msh") == 0) {
        snprintf(c->out_current_msh, sizeof(c->out_current_msh), "%s", val);
    } else {
        fprintf(stderr, "Warning: unknown config key '%s'\n", key);
    }
    return 0;
}

static int load_cfg_file(const char *path, hob_app_config_t *c) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open config file '%s'\n", path);
        return -1;
    }
    char line[4096];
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

static int build_frequency_grid(const hob_app_config_t *c, double **out_freqs,
                                size_t *out_n) {
    *out_freqs = NULL;
    *out_n = 0;
    if (c->freq_list_count > 0) {
        double *arr = (double *)malloc(c->freq_list_count * sizeof(double));
        if (!arr) return -1;
        memcpy(arr, c->freq_list, c->freq_list_count * sizeof(double));
        *out_freqs = arr;
        *out_n = c->freq_list_count;
        return 0;
    }
    if (!c->has_freq_start) return -1;
    double f0 = c->freq_start;
    double f1 = c->has_freq_end ? c->freq_end : f0;
    if (f1 < f0) return -1;
    if (c->has_freq_step) {
        size_t n = (size_t)floor((f1 - f0) / c->freq_step + 1e-9) + 1;
        double *arr = (double *)malloc(n * sizeof(double));
        if (!arr) return -1;
        for (size_t i = 0; i < n; ++i) {
            double f = f0 + (double)i * c->freq_step;
            if (f > f1) f = f1;
            arr[i] = f;
        }
        *out_freqs = arr;
        *out_n = n;
        return 0;
    }
    size_t n = c->has_num_freqs ? c->num_freqs : 1;
    double *arr = (double *)malloc(n * sizeof(double));
    if (!arr) return -1;
    for (size_t i = 0; i < n; ++i) {
        arr[i] = (n == 1) ? f0 : (f0 + (f1 - f0) * (double)i / (double)(n - 1));
    }
    *out_freqs = arr;
    *out_n = n;
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s <sweep.cfg>   (Sarkar HOBs, compiled precision: %s)\n"
            "       %s --config <sweep.cfg>\n",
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
            if (mpi_rank == 0) print_usage(argv[0]);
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

    hob_app_config_t cfg;
    hob_app_config_default(&cfg);
    if (load_cfg_file(config_path, &cfg) != 0) {
        hob_app_config_free(&cfg);
        return 1;
    }
    if (cfg.mesh_path[0] == '\0') {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: config '%s' must specify 'mesh = <quad.msh>'.\n",
                    config_path);
        }
        hob_app_config_free(&cfg);
        return 1;
    }

    double *freqs = NULL;
    size_t num_freqs = 0;
    if (build_frequency_grid(&cfg, &freqs, &num_freqs) != 0) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: invalid frequency range in '%s'.\n",
                    config_path);
        }
        hob_app_config_free(&cfg);
        return 1;
    }
    cfg.hob_cfg.freqs_hz = freqs;
    cfg.hob_cfg.num_freqs = num_freqs;

    hob_geom_t geom;
    int rc = hob_geom_load(cfg.mesh_path, cfg.weld_tol, &geom);
    if (rc != HOB_OK) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: failed to load quad mesh '%s' (rc=%d)\n",
                    cfg.mesh_path, rc);
        }
        free(freqs);
        hob_app_config_free(&cfg);
        return 1;
    }

    hob_basis_set_t basis;
    rc = hob_basis_build(&geom, cfg.order_p, cfg.order_s, &basis);
    if (rc != HOB_OK) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: failed to build HOB basis (rc=%d)\n", rc);
        }
        hob_geom_free(&geom);
        free(freqs);
        hob_app_config_free(&cfg);
        return 1;
    }

    if (cfg.hob_cfg.verbose && mpi_rank == 0) {
        printf("[em-hob] mesh='%s': verts=%zu, quads=%zu, area=%.2f m^2, "
               "avg_edge=%.3f m, max_edge=%.3f m\n",
               cfg.mesh_path, geom.num_verts, geom.num_quads,
               (double)geom.total_area, (double)geom.avg_edge,
               (double)geom.max_edge);
        printf("[em-hob] HOB basis: order=(%d,%d), N=%zu (edge=%zu, interior=%zu), "
               "dense Z=%.2f GiB\n",
               cfg.order_p, cfg.order_s, basis.num_total, basis.num_edge_basis,
               basis.num_interior_basis,
               (double)basis.num_total * (double)basis.num_total *
                   (double)sizeof(em_cplx_t) / (1024.0 * 1024.0 * 1024.0));
        fflush(stdout);
    }

    hob_source_t src;
    memset(&src, 0, sizeof(src));
    src.k_hat = vec3_normalize(cfg.k_dir);
    src.E0 = cfg.E0;
    src.r_ref = cfg.r_ref;
    src.wave_type = cfg.wave_type;
    src.amplitude = cfg.amplitude;
    src.t0 = cfg.t0;
    src.sigma = cfg.sigma;

    hob_solution_t sol;
    rc = hob_mom_solve_sweep(&geom, &basis, &src, &cfg.hob_cfg, &sol);
    if (rc != HOB_OK) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: HOB EFIE solver failed (rc=%d)\n", rc);
        }
        hob_basis_free(&basis);
        hob_geom_free(&geom);
        free(freqs);
        hob_app_config_free(&cfg);
        return 1;
    }

    if (mpi_rank == 0) {
        if (cfg.out_freq_csv[0] != '\0') {
            rc = hob_io_write_weights_csv(&basis, &sol, cfg.out_freq_csv);
            if (rc != HOB_OK) {
                fprintf(stderr, "Error: failed to write '%s'\n", cfg.out_freq_csv);
            } else if (cfg.hob_cfg.verbose) {
                printf("[em-hob] wrote HOB weights -> %s\n", cfg.out_freq_csv);
            }
        }
        if (rc == HOB_OK && cfg.out_current_msh[0] != '\0') {
            rc = hob_io_write_current_msh(&geom, &basis, &sol,
                                          cfg.out_current_msh);
            if (rc != HOB_OK) {
                fprintf(stderr, "Error: failed to write '%s'\n",
                        cfg.out_current_msh);
            } else if (cfg.hob_cfg.verbose) {
                printf("[em-hob] wrote Gmsh current view -> %s\n",
                       cfg.out_current_msh);
            }
        }
    }

    hob_solution_free(&sol);
    hob_basis_free(&basis);
    hob_geom_free(&geom);
    free(freqs);
    hob_app_config_free(&cfg);
    return (rc == HOB_OK) ? 0 : 1;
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
