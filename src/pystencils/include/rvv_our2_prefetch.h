// The prefetch hints of rvv.our2's pfo option (pystencils/backends/riscv_our2_instruction_sets.py): Zicbop's
// prefetch.r D(p) and prefetch.w D(p), i.e. ori x0, p, imm with imm[4:0] = 1 (read) or 3 (write) and imm[11:5] = D / 32.
// The distance is in the instruction, so no add computes p + D first (rvv.our1's prefetch does). D is a multiple of 32,
// at most 2016 (parse_options checks it). Cores without Zicbop execute the hint as a no-op; monte3's peak nodes use the
// offset field (docs/notes12 of walberla-rvv-support, probe pfimm). A GNU statement expression, so that it fits the
// comma expression of the load and store templates.
#pragma once

#define rvv_our2_prefetch_read(p, D) ({ __asm__ volatile("ori x0, %0, %1" : : "r"(p), "i"((D) + 1)); })
#define rvv_our2_prefetch_write(p, D) ({ __asm__ volatile("ori x0, %0, %1" : : "r"(p), "i"((D) + 3)); })

// pfp: prefetch.r at p + off, off in bytes known only at run time: the add in the asm, so the compiler keeps p, an
// address the loop already has (a load's), instead of folding off into the address's array index and computing the
// whole address again for every hint.
#define rvv_our2_prefetch_read_at(p, off) \
   ({ const char * rvv_q_; __asm__ volatile("add %0, %1, %2\n\tori x0, %0, 1" : "=r"(rvv_q_) : "r"(p), "r"(off)); })
