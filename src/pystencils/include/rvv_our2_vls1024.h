// Included by kernels of the rvv.our2-vls1024 instruction set (pystencils/backends/riscv_our2_instruction_sets.py):
// 1024-bit vector types, 32 float32 or 16 float64 lanes in every intrinsic. Correct only where VLEN is exactly 1024,
// which the compiler is told by -march=rv64gcv_zvl1024b -mrvv-vector-bits=zvl.
#pragma once
#include "rvv_our2.h"

#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen != 1024
#error "rvv.our2-vls1024 kernels need VLEN 1024: -march=rv64gcv_zvl1024b -mrvv-vector-bits=zvl"
#endif
