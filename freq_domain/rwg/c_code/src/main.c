#include "basis.h"
#include "fd_io.h"
#include "fd_solver.h"
#include "geom.h"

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
    em_real_t wire_radius;
    em_real_t weld_tol;

    /* Source configuration */
    fd_source_type_t src_type;
    vec3_t k_dir;
    vec3_t E0;
    vec3_t r_ref;

    int port_basis_idx;
    int has_port_pos;
    vec3_t port_pos;
    em_real_t port_weight;

    /* Waveform / spectrum configuration */
    fd_wave_type_t wave_type;
    em_real_t amplitude;
    em_real_t t0;
    em_real_t sigma;

    /* Frequency range configuration */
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

    /* Solver configuration */
    fd_config_t fd_cfg;

    /* Output path */
    char out_freq_csv[512];
} fd_app_config_t;

static void fd_app_config_default(fd_app_config_t *c) {
    memset(c, 0, sizeof(*c));
    c->wire_radius = EM_R(1e-3);
    c->weld_tol = EM_R(1e-9);

    c->src_type = FD_SRC_PLANE_WAVE;
    c->k_dir = vec3_make(EM_R(0.0), EM_R(0.0), EM_R(-1.0));
    c->E0 = vec3_make(EM_R(1.0), EM_R(0.0), EM_R(0.0));
    c->r_ref = vec3_zero();

    c->port_basis_idx = -1;
    c->has_port_pos = 0;
    c->port_pos = vec3_zero();
    c->port_weight = EM_R(1.0);

    c->wave_type = FD_WAVE_UNIT;
    c->amplitude = EM_R(1.0);
    c->t0 = EM_R(0.0);
    c->sigma = EM_R(1e-9);

    fd_config_default(&c->fd_cfg);
    c->fd_cfg.verbose = 1;

    snprintf(c->out_freq_csv, sizeof(c->out_freq_csv), "weights_freq.csv");
}

static void fd_app_config_free(fd_app_config_t *c) {
    free(c->freq_list);
    c->freq_list = NULL;
    c->freq_list_count = 0;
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

static int parse_freq_list(const char *val, double **out_arr, size_t *out_n) {
    free(*out_arr);
    *out_arr = NULL;
    *out_n = 0;

    size_t cap = 16;
    double *arr = (double *)malloc(cap * sizeof(double));
    if (!arr) return -1;
    size_t cnt = 0;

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

static int parse_backend(const char *val, fd_backend_t *out) {
    if (strcasecmp(val, "auto") == 0) *out = FD_BACKEND_AUTO;
    else if (strcasecmp(val, "cpu") == 0) *out = FD_BACKEND_CPU;
    else if (strcasecmp(val, "lapack") == 0) *out = FD_BACKEND_LAPACK;
    else if (strcasecmp(val, "cuda") == 0 || strcasecmp(val, "cusolvermp") == 0)
        *out = FD_BACKEND_CUDA;
    else return -1;
    return 0;
}

static int apply_kv(fd_app_config_t *c, const char *key, const char *val) {
    if (strcasecmp(key, "mesh") == 0) {
        snprintf(c->mesh_path, sizeof(c->mesh_path), "%s", val);
    } else if (strcasecmp(key, "wire_radius") == 0) {
        c->wire_radius = EM_R(atof(val));
    } else if (strcasecmp(key, "weld_tol") == 0) {
        c->weld_tol = EM_R(atof(val));
    } else if (strcasecmp(key, "source") == 0) {
        if (strcasecmp(val, "plane_wave") == 0) c->src_type = FD_SRC_PLANE_WAVE;
        else if (strcasecmp(val, "wire_voltage") == 0)
            c->src_type = FD_SRC_WIRE_VOLTAGE;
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
        if (strcasecmp(val, "unit") == 0 || strcasecmp(val, "harmonic") == 0 ||
            strcasecmp(val, "cw") == 0)
            c->wave_type = FD_WAVE_UNIT;
        else if (strcasecmp(val, "gaussian") == 0)
            c->wave_type = FD_WAVE_GAUSSIAN;
        else return -1;
    } else if (strcasecmp(key, "amplitude") == 0) {
        c->amplitude = EM_R(atof(val));
    } else if (strcasecmp(key, "t0") == 0) {
        c->t0 = EM_R(atof(val));
    } else if (strcasecmp(key, "sigma") == 0) {
        c->sigma = EM_R(atof(val));
    } else if (strcasecmp(key, "freq") == 0 ||
               strcasecmp(key, "freq_hz") == 0) {
        double f = atof(val);
        if (!(f > 0.0)) return -1;
        c->freq_start = f;
        c->freq_end = f;
        c->num_freqs = 1;
        c->has_freq_start = 1;
        c->has_freq_end = 1;
        c->has_num_freqs = 1;
    } else if (strcasecmp(key, "freq_start") == 0 ||
               strcasecmp(key, "f_start") == 0) {
        c->freq_start = atof(val);
        if (!(c->freq_start > 0.0)) return -1;
        c->has_freq_start = 1;
    } else if (strcasecmp(key, "freq_end") == 0 ||
               strcasecmp(key, "f_end") == 0) {
        c->freq_end = atof(val);
        if (!(c->freq_end > 0.0)) return -1;
        c->has_freq_end = 1;
    } else if (strcasecmp(key, "freq_step") == 0 ||
               strcasecmp(key, "f_step") == 0) {
        c->freq_step = atof(val);
        if (!(c->freq_step > 0.0)) return -1;
        c->has_freq_step = 1;
    } else if (strcasecmp(key, "num_freqs") == 0 ||
               strcasecmp(key, "n_freqs") == 0) {
        c->num_freqs = (size_t)strtoull(val, NULL, 10);
        if (c->num_freqs == 0) return -1;
        c->has_num_freqs = 1;
    } else if (strcasecmp(key, "freq_list") == 0 ||
               strcasecmp(key, "freqs") == 0) {
        return parse_freq_list(val, &c->freq_list, &c->freq_list_count);
    } else if (strcasecmp(key, "quad_tri_near") == 0) {
        c->fd_cfg.quad_tri_near = atoi(val);
    } else if (strcasecmp(key, "quad_tri_mid") == 0) {
        c->fd_cfg.quad_tri_mid = atoi(val);
    } else if (strcasecmp(key, "quad_tri_far") == 0) {
        c->fd_cfg.quad_tri_far = atoi(val);
    } else if (strcasecmp(key, "near_ratio") == 0) {
        c->fd_cfg.near_ratio = EM_R(atof(val));
    } else if (strcasecmp(key, "mid_ratio") == 0) {
        c->fd_cfg.mid_ratio = EM_R(atof(val));
    } else if (strcasecmp(key, "quad_wire_near") == 0) {
        c->fd_cfg.quad_wire_near = atoi(val);
    } else if (strcasecmp(key, "quad_wire_far") == 0) {
        c->fd_cfg.quad_wire_far = atoi(val);
    } else if (strcasecmp(key, "quad_junc_duffy") == 0) {
        c->fd_cfg.quad_junc_duffy = atoi(val);
    } else if (strcasecmp(key, "solver") == 0) {
        return parse_backend(val, &c->fd_cfg.backend);
    } else if (strcasecmp(key, "threads") == 0) {
        c->fd_cfg.num_threads = atoi(val);
    } else if (strcasecmp(key, "verbose") == 0) {
        if (strcasecmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
            strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0) {
            c->fd_cfg.verbose = 1;
        } else if (strcasecmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
                   strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
            c->fd_cfg.verbose = 0;
        } else {
            return -1;
        }
    } else if (strcasecmp(key, "out_freq_csv") == 0) {
        snprintf(c->out_freq_csv, sizeof(c->out_freq_csv), "%s", val);
    } else {
        fprintf(stderr, "Warning: unknown config key '%s'\n", key);
    }
    return 0;
}

static int load_cfg_file(const char *path, fd_app_config_t *c) {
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

static int build_frequency_grid(const fd_app_config_t *c, double **out_freqs,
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
        double span = f1 - f0;
        size_t n = (size_t)floor(span / c->freq_step + 1e-9) + 1;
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
        arr[i] = (n == 1)
                     ? f0
                     : (f0 + (f1 - f0) * (double)i / (double)(n - 1));
    }
    *out_freqs = arr;
    *out_n = n;
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s <sweep.cfg>   (compiled precision: %s)\n"
            "       %s --config <sweep.cfg>\n"
            "Specify mesh, excitation, and frequency range "
            "(freq_start/freq_end/num_freqs, freq_step, or freq_list) "
            "inside the .cfg file.\n",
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
                fprintf(stderr, "Error: unknown option '%s'.\n", argv[1]);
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

    fd_app_config_t cfg;
    fd_app_config_default(&cfg);
    if (load_cfg_file(config_path, &cfg) != 0) {
        fd_app_config_free(&cfg);
        return 1;
    }

    if (cfg.mesh_path[0] == '\0') {
        if (mpi_rank == 0) {
            fprintf(stderr,
                    "Error: config file '%s' must specify 'mesh = <file.msh>'.\n",
                    config_path);
        }
        fd_app_config_free(&cfg);
        return 1;
    }

    double *freqs = NULL;
    size_t num_freqs = 0;
    if (build_frequency_grid(&cfg, &freqs, &num_freqs) != 0) {
        if (mpi_rank == 0) {
            fprintf(stderr,
                    "Error: config file '%s' must specify a valid frequency "
                    "range (freq_start/freq_end/num_freqs, freq_step, or "
                    "freq_list).\n",
                    config_path);
        }
        fd_app_config_free(&cfg);
        return 1;
    }
    cfg.fd_cfg.freqs_hz = freqs;
    cfg.fd_cfg.num_freqs = num_freqs;

    em_geom_t geom;
    int rc = em_geom_load(cfg.mesh_path, cfg.wire_radius, cfg.weld_tol, &geom);
    if (rc != EM_OK) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: failed to load mesh '%s' (rc=%d)\n",
                    cfg.mesh_path, rc);
        }
        free(freqs);
        fd_app_config_free(&cfg);
        return 1;
    }

    em_basis_set_t basis;
    rc = em_basis_build(&geom, &basis);
    if (rc != EM_OK) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: failed to build spatial basis (rc=%d)\n",
                    rc);
        }
        em_geom_free(&geom);
        free(freqs);
        fd_app_config_free(&cfg);
        return 1;
    }

    fd_source_t src;
    memset(&src, 0, sizeof(src));
    src.type = cfg.src_type;
    src.k_hat = vec3_normalize(cfg.k_dir);
    src.E0 = cfg.E0;
    src.r_ref = cfg.r_ref;
    src.port_basis_idx = cfg.port_basis_idx;
    src.port_weight = cfg.port_weight;
    src.wave_type = cfg.wave_type;
    src.amplitude = cfg.amplitude;
    src.t0 = cfg.t0;
    src.sigma = cfg.sigma;

    if (src.type == FD_SRC_WIRE_VOLTAGE) {
        if (src.port_basis_idx < 0 && cfg.has_port_pos) {
            src.port_basis_idx =
                em_basis_find_nearest_wire_port(&basis, cfg.port_pos);
        }
        if (src.port_basis_idx < (int)basis.num_rwg ||
            (size_t)src.port_basis_idx >= basis.num_total) {
            if (mpi_rank == 0) {
                fprintf(stderr,
                        "Error: wire_voltage source requires a valid wire or "
                        "junction basis (got idx=%d, valid range [%zu, %zu))\n",
                        src.port_basis_idx, basis.num_rwg, basis.num_total);
            }
            em_basis_free(&basis);
            em_geom_free(&geom);
            free(freqs);
            fd_app_config_free(&cfg);
            return 1;
        }
    }

    fd_solution_t sol;
    rc = fd_mom_solve_sweep(&geom, &basis, &src, &cfg.fd_cfg, &sol);
    if (rc != EM_OK) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: FD-EFIE solver failed (rc=%d)\n", rc);
        }
        em_basis_free(&basis);
        em_geom_free(&geom);
        free(freqs);
        fd_app_config_free(&cfg);
        return 1;
    }

    if (mpi_rank == 0 && cfg.out_freq_csv[0] != '\0') {
        rc = fd_io_write_freq_weights_csv(&basis, &sol, cfg.out_freq_csv);
        if (rc != EM_OK) {
            fprintf(stderr, "Error: failed to write '%s'\n", cfg.out_freq_csv);
        } else if (cfg.fd_cfg.verbose) {
            printf("[em-fd] wrote frequency weights -> %s\n", cfg.out_freq_csv);
        }
    }

    fd_solution_free(&sol);
    em_basis_free(&basis);
    em_geom_free(&geom);
    free(freqs);
    fd_app_config_free(&cfg);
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
