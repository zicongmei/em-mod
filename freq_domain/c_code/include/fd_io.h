#ifndef FD_IO_H
#define FD_IO_H

#include "basis.h"
#include "fd_solver.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Write frequency-sweep complex basis current weights I_n(f) to CSV. */
int fd_io_write_freq_weights_csv(const em_basis_set_t *b,
                                 const fd_solution_t *sol,
                                 const char *path);

#ifdef __cplusplus
}
#endif

#endif /* FD_IO_H */
