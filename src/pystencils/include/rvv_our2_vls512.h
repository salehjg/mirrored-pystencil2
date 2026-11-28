// Included by kernels of the rvv.our2-vls512 instruction set (pystencils/backends/riscv_our2_instruction_sets.py):
// 512-bit vector types, 16 float32 or 8 float64 lanes in every intrinsic. Correct only where VLEN is exactly 512,
// which the compiler is told by -march=rv64gcv_zvl512b -mrvv-vector-bits=zvl.
#pragma once
#include "rvv_our2.h"

#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen != 512
#error "rvv.our2-vls512 kernels need VLEN 512: -march=rv64gcv_zvl512b -mrvv-vector-bits=zvl"
#endif
