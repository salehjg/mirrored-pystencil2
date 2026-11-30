// The numbers of rvv.our2's kreg option (pystencils/backends/riscv_our2_instruction_sets.py): a number that a .vf
// instruction takes as its scalar is printed as rvv_our2_kreg(0.125) instead of 0.125. The empty asm makes the value
// opaque, so the compiler cannot load it from the constant pool again before each use, which GCC 14 does in large
// loops (auipc, addi, fld per use: 15 instructions per cell in a D3Q19 kernel, docs/notes12 of walberla-rvv-support,
// I03), and keeps it in a floating-point register. The asm is not volatile: the compiler computes each number once
// and moves it out of the loop. A GNU statement expression, of the number's own type without const.
#pragma once

#define rvv_our2_kreg(x) ({ __typeof__(+(x)) rvv_our2_kreg_ = (x); __asm__("" : "+f"(rvv_our2_kreg_)); rvv_our2_kreg_; })
