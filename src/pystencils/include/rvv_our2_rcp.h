// The reciprocals of rvv.our2's rcp option (pystencils/backends/riscv_our2_instruction_sets.py): a scalar divided by
// a vector, s / x, is printed as s * rvv_our2_rcp_f32(x) (or _f64). vfrec7 estimates 1/x to 7 bits; each Newton step
// r + r (1 - x r), fused, doubles the bits: two steps for float (about 28 bits), three for double (about 56). The
// divider of monte3's vector unit is not pipelined (12 cycles per float division, 20 per double), the estimate and
// the fused operations are (two per cycle): docs/notes12 of walberla-rvv-support, I09. About 1 ulp from the
// division. For x = 0 the division gives infinity, this NaN; either turns into NaN once it meets a zero.
#pragma once
#include "rvv_our2.h"

#ifdef __riscv_v_fixed_vlen
static inline rvv_our2_f32 rvv_our2_rcp_f32(rvv_our2_f32 x) {
   const size_t vl = __riscv_v_fixed_vlen / 32;
   const vfloat32m1_t one = __riscv_vfmv_v_f_f32m1(1.0f, vl);
   vfloat32m1_t r = __riscv_vfrec7_v_f32m1(x, vl);
   for (int i = 0; i < 2; ++i) r = __riscv_vfmacc_vv_f32m1(r, r, __riscv_vfnmsac_vv_f32m1(one, x, r, vl), vl);
   return (rvv_our2_f32) r;
}

static inline rvv_our2_f64 rvv_our2_rcp_f64(rvv_our2_f64 x) {
   const size_t vl = __riscv_v_fixed_vlen / 64;
   const vfloat64m1_t one = __riscv_vfmv_v_f_f64m1(1.0, vl);
   vfloat64m1_t r = __riscv_vfrec7_v_f64m1(x, vl);
   for (int i = 0; i < 3; ++i) r = __riscv_vfmacc_vv_f64m1(r, r, __riscv_vfnmsac_vv_f64m1(one, x, r, vl), vl);
   return (rvv_our2_f64) r;
}
#endif
