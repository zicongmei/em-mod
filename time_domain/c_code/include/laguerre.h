#ifndef EM_LAGUERRE_H
#define EM_LAGUERRE_H

#include "em_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef em_real_t (*em_waveform_fn_t)(em_real_t t, const void *ctx);

void em_laguerre_phi_all(em_real_t x, int max_deg, em_real_t *phi);

void em_laguerre_greens_all(em_real_t R, em_real_t s, int max_lag, em_real_t *G);

int em_laguerre_transform(em_waveform_fn_t fn, const void *ctx,
                          em_real_t s, int max_deg,
                          em_real_t t_min, em_real_t t_max,
                          em_real_t *coeffs);

em_real_t em_laguerre_optimal_s(em_waveform_fn_t fn, em_waveform_fn_t dfn,
                                const void *ctx, em_real_t t_min,
                                em_real_t t_max);

#ifdef __cplusplus
}
#endif

#endif /* EM_LAGUERRE_H */
