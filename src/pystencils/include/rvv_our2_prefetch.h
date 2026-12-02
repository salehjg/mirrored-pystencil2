// The prefetch hints of rvv.our2's pfo option (pystencils/backends/riscv_our2_instruction_sets.py): Zicbop's
// prefetch.r D(p) and prefetch.w D(p), i.e. ori x0, p, imm with imm[4:0] = 1 (read) or 3 (write) and imm[11:5] = D / 32.
// The distance is in the instruction, so no add computes p + D first (rvv.our1's prefetch does). D is a multiple of 32,
// at most 2016 (parse_options checks the instruction set's D, the check below a -DRVV_OUR2_PF_DISTANCE: another value
// would assemble to another HINT, not a prefetch). Cores without Zicbop execute the hint as a no-op; monte3's peak
// nodes use the offset field (docs/notes12 of walberla-rvv-support, probe pfimm). A GNU statement expression, so that
// it fits the comma expression of the load and store templates. The read hint's intent is RVV_OUR2_PF_INTENT
// (rvv_our2_tune.h: 1 read by default, 3 write).
#pragma once
#include "rvv_our2_tune.h"

#if defined(RVV_OUR2_PF_DISTANCE) && \
    ((RVV_OUR2_PF_DISTANCE) % 32 != 0 || (RVV_OUR2_PF_DISTANCE) < 32 || (RVV_OUR2_PF_DISTANCE) > 2016)
#error "RVV_OUR2_PF_DISTANCE with pfo: a multiple of 32, from 32 to 2016 (the hint's offset field)"
#endif

#define rvv_our2_prefetch_read(p, D) ({ __asm__ volatile("ori x0, %0, %1" : : "r"(p), "i"((D) + RVV_OUR2_PF_INTENT)); })
#define rvv_our2_prefetch_write(p, D) ({ __asm__ volatile("ori x0, %0, %1" : : "r"(p), "i"((D) + 3)); })
