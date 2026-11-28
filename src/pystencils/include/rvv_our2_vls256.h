// Included by kernels of the rvv.our2-vls256 instruction set (pystencils/backends/riscv_our2_instruction_sets.py):
// 256-bit vector types, 8 float32 or 4 float64 lanes in every intrinsic. Correct only where VLEN is exactly 256,
// which the compiler is told by -march=rv64gcv_zvl256b -mrvv-vector-bits=zvl.
#pragma once
#include "rvv_our2.h"

#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen != 256
#error "rvv.our2-vls256 kernels need VLEN 256: -march=rv64gcv_zvl256b -mrvv-vector-bits=zvl"
#endif
