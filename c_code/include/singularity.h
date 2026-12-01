#ifndef EM_SINGULARITY_H
#define EM_SINGULARITY_H

#include "em_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void em_wilton_tri_integrals(vec3_t r_obs,
                             vec3_t v0, vec3_t v1, vec3_t v2,
                             vec3_t n_hat,
                             em_real_t *out_Ib,
                             vec3_t *out_Ia);

void em_wire_line_integrals(vec3_t r_obs,
                            vec3_t r0, vec3_t t_hat,
                            em_real_t length, em_real_t radius,
                            em_real_t *out_I0,
                            em_real_t *out_I1);

em_real_t em_yukawa_smooth(em_real_t R, em_real_t kappa);

#ifdef __cplusplus
}
#endif

#endif /* EM_SINGULARITY_H */
