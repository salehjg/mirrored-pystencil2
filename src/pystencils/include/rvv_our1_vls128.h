// Included by kernels of the rvv.our1-vls128 instruction set (pystencils/backends/riscv_our1_instruction_sets.py).
// They pass the full lane count of VLEN 128 to every intrinsic, so they are only correct on hardware with
// VLEN >= 128. The compiler cannot check the hardware, but it can check that it was told so.
#pragma once

#if !defined(__riscv_v_min_vlen) || __riscv_v_min_vlen < 128
#error "rvv.our1-vls128 kernels need -march=rv64gcv_zvl128b (or a larger zvl)"
#endif
