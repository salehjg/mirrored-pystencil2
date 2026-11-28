// Software prefetch for the rvv.our1-pf<N> instruction set (pystencils/backends/riscv_our1_instruction_sets.py):
// every vector load or store first prefetches the address N bytes ahead.
//
// These are Zicbop's prefetch.r / prefetch.w. They are encoded as RISC-V HINTs (ori x0, rs1, imm), so cores
// without Zicbop execute them as no-ops and no -march flag is needed. The SpacemiT X60 executes them although its
// ISA string does not list Zicbop (docs/notes3 of walberla-rvv-support).
#pragma once

inline void rvv_our1_prefetch_read(const void * p, long offset)
{
   __asm__ volatile("ori x0, %0, 1" : : "r"((const char *) p + offset));
}

inline void rvv_our1_prefetch_write(const void * p, long offset)
{
   __asm__ volatile("ori x0, %0, 3" : : "r"((const char *) p + offset));
}
