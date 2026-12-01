#ifndef EM_IO_WEIGHTS_H
#define EM_IO_WEIGHTS_H

#include "basis.h"
#include "mod_solver.h"

#ifdef __cplusplus
extern "C" {
#endif

int em_io_write_laguerre_weights_csv(const em_basis_set_t *b,
                                     const em_mod_solution_t *sol,
                                     const char *path);

/*
 * Binary format:
 *   char magic[4] = "EMMD"
 *   uint32_t version = 1
 *   uint32_t real_bytes = sizeof(em_real_t) (4 for float, 8 for double)
 *   uint32_t reserved = 0
 *   uint64_t num_basis, num_rwg, num_wire, num_junc, max_degree
 *   em_real_t s
 *   em_real_t u[(max_degree + 1) * num_basis]
 */
int em_io_write_laguerre_weights_bin(const em_basis_set_t *b,
                                     const em_mod_solution_t *sol,
                                     const char *path);

int em_io_write_time_weights_csv(const em_mod_solution_t *sol,
                                 em_real_t t_start, em_real_t t_end,
                                 size_t n_times, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* EM_IO_WEIGHTS_H */
