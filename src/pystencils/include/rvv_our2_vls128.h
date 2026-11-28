// Included by kernels of the rvv.our2-vls128 instruction set (pystencils/backends/riscv_our2_instruction_sets.py):
// 128-bit vector types, 4 float32 or 2 float64 lanes in every intrinsic. Correct only where VLEN is exactly 128,
// which the compiler is told by -march=rv64gcv_zvl128b -mrvv-vector-bits=zvl.
#pragma once
#include "rvv_our2.h"

#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen != 128
#error "rvv.our2-vls128 kernels need VLEN 128: -march=rv64gcv_zvl128b -mrvv-vector-bits=zvl"
#endif
