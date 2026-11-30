// Fixed-size vector types of the rvv.our2 instruction set (pystencils/backends/riscv_our2_instruction_sets.py).
// They are the RVV types with riscv_rvv_vector_bits, so + - * / are plain C operators that the compiler can fuse,
// fold and schedule. The attribute exists only with -mrvv-vector-bits=zvl, which tells the compiler that VLEN is
// exactly the zvl of -march: the code is then correct only on hardware with exactly that VLEN.
//
// Without the flag the types are incomplete structs whose name says what is missing: a file that only includes
// this header (e.g. through a generated class header, like an app's main.cpp) still compiles, a kernel that uses
// the types does not. So the flag can be given to the generated kernels alone.
#pragma once
#include <riscv_vector.h>

#ifdef __riscv_v_fixed_vlen
typedef vfloat32m1_t rvv_our2_f32 __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
typedef vfloat64m1_t rvv_our2_f64 __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
typedef vint32m1_t rvv_our2_i32 __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
// LMUL 2 (option m2): register groups of two, twice the lanes
typedef vfloat32m2_t rvv_our2_f32m2 __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen * 2)));
typedef vfloat64m2_t rvv_our2_f64m2 __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen * 2)));
typedef vint32m2_t rvv_our2_i32m2 __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen * 2)));
#else
typedef struct rvv_our2_needs_flag_mrvv_vector_bits_zvl rvv_our2_f32;
typedef struct rvv_our2_needs_flag_mrvv_vector_bits_zvl rvv_our2_f64;
typedef struct rvv_our2_needs_flag_mrvv_vector_bits_zvl rvv_our2_i32;
typedef struct rvv_our2_needs_flag_mrvv_vector_bits_zvl rvv_our2_f32m2;
typedef struct rvv_our2_needs_flag_mrvv_vector_bits_zvl rvv_our2_f64m2;
typedef struct rvv_our2_needs_flag_mrvv_vector_bits_zvl rvv_our2_i32m2;
#endif
