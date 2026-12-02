#ifndef HOB_IO_H
#define HOB_IO_H

#include "hob_basis.h"
#include "hob_geom.h"
#include "hob_solver.h"

#ifdef __cplusplus
extern "C" {
#endif

int hob_io_write_weights_csv(const hob_basis_set_t *b,
                             const hob_solution_t *sol,
                             const char *path);

int hob_io_write_current_msh(const hob_geom_t *g,
                             const hob_basis_set_t *b,
                             const hob_solution_t *sol,
                             const char *path);

#ifdef __cplusplus
}
#endif

#endif /* HOB_IO_H */
