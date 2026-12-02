// The numbers of rvv.our2's generated code that a build can change without a new code generation
// (pystencils/backends/riscv_our2_instruction_sets.py; docs/notes15 of walberla-rvv-support, A04): each one a macro
// whose default is the generated code's own value, set with -D on the kernel files. Included by every rvv.our2 kernel.
//
//   RVV_OUR2_PF_DISTANCE  the bytes ahead of every hint of rvv.our2's own forms (pfl, pfo). The generated code writes
//                         RVV_OUR2_PF(D): its instruction set's D unless this macro is set. With pfo a multiple of 32,
//                         32-2016 (checked in rvv_our2_prefetch.h). pfr's row test follows it.
//   RVV_OUR2_PF_INTENT    pfo's hints before loads: 1 = prefetch.r (default), 3 = prefetch.w.
//   RVV_OUR2_LINE_BYTES   pfg: the line of the gathered hints, one block of hints per line (default 64) ...
//   RVV_OUR2_GATE_PHASE   ... issued at this vector iteration of the line (default 0, its first).
//   RVV_OUR2_UNROLL       every vector loop gets "#pragma GCC unroll RVV_OUR2_UNROLL" (default: no pragma). GCC does
//                         not expand a macro in that pragma, hence _Pragma.
#pragma once

#ifdef RVV_OUR2_PF_DISTANCE
#define RVV_OUR2_PF(d) (RVV_OUR2_PF_DISTANCE)
#else
#define RVV_OUR2_PF(d) (d)
#endif

#ifndef RVV_OUR2_PF_INTENT
#define RVV_OUR2_PF_INTENT 1
#endif
#if RVV_OUR2_PF_INTENT != 1 && RVV_OUR2_PF_INTENT != 3
#error "RVV_OUR2_PF_INTENT: 1 (prefetch.r) or 3 (prefetch.w)"
#endif

// A value given with -D is checked; the defaults are the generated code's own at every VLEN (at VLEN 1024 a vector
// is longer than the 64-byte line, and the gate is true at every iteration, as without the macros).
#ifdef RVV_OUR2_LINE_BYTES
#if RVV_OUR2_LINE_BYTES <= 0 || (RVV_OUR2_LINE_BYTES & (RVV_OUR2_LINE_BYTES - 1)) != 0
#error "RVV_OUR2_LINE_BYTES: a power of two"
#endif
#if defined(__riscv_v_fixed_vlen) && RVV_OUR2_LINE_BYTES * 8 < __riscv_v_fixed_vlen
#error "RVV_OUR2_LINE_BYTES: at least one vector"
#endif
#else
#define RVV_OUR2_LINE_BYTES 64
#endif
#ifdef RVV_OUR2_GATE_PHASE
#if RVV_OUR2_GATE_PHASE < 0 || \
    (defined(__riscv_v_fixed_vlen) && RVV_OUR2_GATE_PHASE * __riscv_v_fixed_vlen >= RVV_OUR2_LINE_BYTES * 8)
#error "RVV_OUR2_GATE_PHASE: from 0 to the line's vector iterations - 1"
#endif
#else
#define RVV_OUR2_GATE_PHASE 0
#endif

#define RVV_OUR2_PRAGMA(x) _Pragma(#x)
#define RVV_OUR2_PRAGMA_UNROLL(n) RVV_OUR2_PRAGMA(GCC unroll n)
#ifdef RVV_OUR2_UNROLL
#if RVV_OUR2_UNROLL < 1
#error "RVV_OUR2_UNROLL: at least 1"
#endif
#define RVV_OUR2_UNROLL_LOOP RVV_OUR2_PRAGMA_UNROLL(RVV_OUR2_UNROLL)
#else
#define RVV_OUR2_UNROLL_LOOP
#endif
