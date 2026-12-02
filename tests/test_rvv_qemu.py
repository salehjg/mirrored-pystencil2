"""RISC-V vector kernels (`rvv.lgcy`, pystencils' own `rvv`, and our `rvv.our1` and `rvv.our2`) run under QEMU
user-mode emulation, on any host.

Each kernel is generated for an RVV instruction set, cross-compiled with ``riscv64-linux-gnu-g++ -static`` and run
under ``qemu-riscv64 -cpu rv64,v=true,vlen=<N>``. Its outputs are compared with the same kernel generated without
vectorization and run through the JIT on the host. This checks what reading the generated code cannot: that every
lane is computed and written exactly once, at every vector length.

The fields have fixed shapes, so the kernels take only data pointers: the C++ program embeds the inputs as hex
literals and prints every array after the call.

Skipped without ``qemu-riscv64`` or the cross compiler.
"""

import shutil
import subprocess

import numpy as np
import pytest
import sympy as sp

import pystencils as ps
from pystencils.backends.cbackend import get_headers
from pystencils.include import get_pystencils_include_path

CXX = shutil.which("riscv64-linux-gnu-g++")
QEMU = shutil.which("qemu-riscv64")
pytestmark = pytest.mark.skipif(CXX is None or QEMU is None, reason="needs qemu-riscv64 and riscv64-linux-gnu-g++")

# Odd inner extent: the last vector of every row is a partial one. Longer than the widest fixed-width vector
# (32 float32 lanes at VLEN 1024): for a row that is known at compile time to be shorter than a fixed vector width,
# pystencils 1.4's vectorizer emits one full vector iteration and no remainder loop (rows of waLBerla's kernels
# have run-time lengths and get a remainder loop).
SHAPE = (5, 71)
SENTINEL = -7.0  # initial value of the output fields: cells a kernel must not write keep it


def kernels():
    """name -> (assignments, data type of the kernel's numbers)"""
    a, b = ps.fields(f"a, b: float64[{SHAPE[0]}, {SHAPE[1]}]")
    s, t, u = ps.fields(f"s, t, u: float32[{SHAPE[0]}, {SHAPE[1]}]")
    w, v = sp.symbols("w v")  # scalars computed in the kernel: their splats are a symbol's, not a number's
    return {
        "stencil64": ([ps.Assignment(b.center, 2 * a.center + a[1, 0] - a[0, -1] * a[-1, 0])], "float64"),
        "stencil32": ([ps.Assignment(t.center, sp.sqrt(sp.Abs(s.center)) + 3 * s[0, 1] - s[0, -1] / 5)], "float32"),
        "select64": ([ps.Assignment(b.center, sp.Piecewise((a.center, a.center > a[0, 1]), (a[0, 1], True)))],
                     "float64"),
        # loads of the updated cell only (rvv.our2's pfg gathers their hints), as separate statements
        "own32": ([ps.Assignment(w, s.center), ps.Assignment(v, s.center * s.center),
                   ps.Assignment(t.center, 2 * w + v / 3)], "float32"),
        # loads of the updated cell, two outputs, one ready before the rest is computed (rvv.our2's early)
        "early32": ([ps.Assignment(w, s.center * s.center), ps.Assignment(v, sp.sqrt(sp.Abs(w)) + 3 * w),
                     ps.Assignment(u.center, s.center + 1), ps.Assignment(t.center, 2 * v / (w + 1))], "float32"),
        # scalar operands with every sign (rvv.our2's vfs: .vf forms, fused, negations taken up)
        "signs64": ([ps.Assignment(w, 0.3),
                     ps.Assignment(b.center, a.center + 0.5 * a[1, 0] - (0.75 * a[0, -1] - a[0, 1]) * a[-1, 0]
                                   + (-a[1, 0] - w * a[0, 1]) * (2 - a.center) - a[0, -1] / 7
                                   + w / (w * a[-1, 0] ** 2 + 2))], "float64"),
        "signs32": ([ps.Assignment(v, 1.25),
                     ps.Assignment(t.center, -(0.25 * s[0, 1] - s.center) * s[0, -1] * (3 - s[1, 0] * v)
                                   + (s.center - v) / ((-s[-1, 0] - 1.5 * s[0, 1] * v) ** 2 + 1))], "float32"),
    }


def inputs():
    """Initial values of the arrays, by kernel parameter name."""
    rng = np.random.default_rng(7)
    return {
        "_data_a": rng.uniform(-2, 2, SHAPE),
        "_data_s": rng.uniform(-2, 2, SHAPE).astype(np.float32),
        "_data_b": np.full(SHAPE, SENTINEL),
        "_data_t": np.full(SHAPE, SENTINEL, dtype=np.float32),
        "_data_u": np.full(SHAPE, SENTINEL, dtype=np.float32),
    }


def create(name, instruction_set):
    assignments, dtype = kernels()[name]
    vec = None if instruction_set is None else {"instruction_set": instruction_set, "assume_inner_stride_one": True}
    config = ps.CreateKernelConfig(data_type=dtype, default_number_float=dtype, cpu_vectorize_info=vec,
                                   function_name=name)
    return ps.create_kernel(assignments, config=config)


def host_reference(name):
    """The arrays after running the kernel without vectorization on the host."""
    ast = create(name, None)
    arrays = {p.symbol.name: inputs()[p.symbol.name] for p in ast.get_parameters()}
    ast.compile()(**{n.removeprefix("_data_"): arr for n, arr in arrays.items()})
    return arrays


def program(instruction_set):
    """C++ program that runs every kernel once and prints all its arrays in hex."""
    headers, functions, main = set(), [], []
    for name in kernels():
        ast = create(name, instruction_set)
        headers |= get_headers(ast)
        functions.append(ps.get_code_str(ast))
        params = [p.symbol.name for p in ast.get_parameters()]
        for p in params:
            arr = inputs()[p]
            ctype = "double" if arr.dtype == np.float64 else "float"
            values = ", ".join(float(x).hex() for x in arr.ravel())
            main.append(f"static {ctype} {name}{p}[{arr.size}] = {{{values}}};")
        main.append(f"{name}({', '.join(name + p for p in params)});")
        for p in params:
            main.append(f'for (int i = 0; i < {inputs()[p].size}; ++i) '
                        f'printf("{name} {p} %d %a\\n", i, (double) {name}{p}[i]);')
    lines = ["#include <cstdint>", "#include <cstddef>", "#include <cstdio>", "#include <cmath>"]
    lines += [f"#include {h}" for h in sorted(headers)]
    lines += ["#define RESTRICT __restrict__", "#define FUNC_PREFIX static"]
    return "\n".join(lines + functions + ["int main()", "{"] + main + ["return 0;", "}"])


def run(source, march, vlen, exe):
    cmd = [CXX, "-std=c++17", "-O2", "-static", *march.split(), f"-I{get_pystencils_include_path()}",
           "-x", "c++", "-", "-o", str(exe)]
    built = subprocess.run(cmd, input=source, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([QEMU, "-cpu", f"rv64,v=true,vlen={vlen}", str(exe)],
                         capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    values = {}
    for line in ran.stdout.splitlines():
        name, param, idx, val = line.split()
        values.setdefault((name, param), {})[int(idx)] = float.fromhex(val)
    return values


#   (instruction set, compiler flags, VLEN of the emulated machine). Vector-length agnostic code must be right at
#   every VLEN; rvv.our1's vector-length specific code (vls<N>) on machines with VLEN >= N; rvv.our2 (always vls<N>,
#   fixed-size types, -mrvv-vector-bits=zvl) where VLEN is exactly N.
VLA = ["rvv.lgcy", "rvv.our1", "rvv.our1-vf", "rvv.our1-fma", "rvv.our1-vf-fma", "rvv.our1-pf128", "rvv.our1-m2",
       "rvv.our1-m4-vf-fma-pf128"]
CASES = [(isa, "-march=rv64gcv", vlen) for isa in VLA for vlen in (128, 256, 512)] + [
    ("rvv.our1-vls128", "-march=rv64gcv_zvl128b", 128),
    ("rvv.our1-vls128", "-march=rv64gcv_zvl128b", 256),
    ("rvv.our1-vls256", "-march=rv64gcv_zvl256b", 256),
    ("rvv.our1-vls256-m2-vf-fma-pf128", "-march=rv64gcv_zvl256b", 256),
] + [(f"rvv.our2-vls{n}{pf}", f"-march=rv64gcv_zvl{n}b -mrvv-vector-bits=zvl", n)
     for n in (128, 256, 512, 1024) for pf in ("", "-pf128")] + [
    (f"rvv.our2-vls{n}-pf{d}{o}", f"-march=rv64gcv_zvl{n}b -mrvv-vector-bits=zvl", n)
    for n in (128, 256) for d, o in ((128, "-pfl"), (128, "-pfo"), (64, "-pfl-pfo"), (2016, "-pfl-pfo"))] + [
    (f"rvv.our2-vls{n}{o}", f"-march=rv64gcv_zvl{n}b -mrvv-vector-bits=zvl", n)
    for n in (128, 256, 512, 1024) for o in ("-vfs", "-pf128-pfl-pfo-vfs-kreg")] + [
    (f"rvv.our2-vls{n}{o}", f"-march=rv64gcv_zvl{n}b -mrvv-vector-bits=zvl", n)
    for n in (128, 256) for o in ("-pf64-pfl-pfo-pfg", "-late", "-pf64-pfl-pfo-pfg-late-vfs-kreg", "-pf64-pfl-pfo-pfg-pfr",
                                  "-early", "-pf64-pfl-pfo-pfg-pfr-late-early-vfs-kreg")]


def same_as_host(got):
    for name in kernels():
        for param, expected in host_reference(name).items():
            actual = np.array([got[(name, param)][i] for i in range(expected.size)], dtype=expected.dtype)
            actual = actual.reshape(expected.shape)
            #   Same cells written (the sentinel survives elsewhere), same values up to rounding (FMA rounds once)
            rtol = 1e-12 if expected.dtype == np.float64 else 1e-5
            np.testing.assert_array_equal(actual == SENTINEL, expected == SENTINEL, err_msg=f"{name} {param}")
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-12, err_msg=f"{name} {param}")


@pytest.mark.parametrize("instruction_set, march, vlen", CASES)
def test_kernels_under_qemu(tmp_path, instruction_set, march, vlen):
    same_as_host(run(program(instruction_set), march, vlen, tmp_path / "kernels"))


def test_our1_without_options_is_lgcy():
    """The baseline of every rvv.our1 measurement: without options, rvv.our1 prints exactly pystencils' own code,
    and rvv.lgcy is only another name for pystencils' rvv."""
    for name in kernels():
        assert ps.get_code_str(create(name, "rvv.lgcy")) == ps.get_code_str(create(name, "rvv"))
        assert ps.get_code_str(create(name, "rvv.our1")) == ps.get_code_str(create(name, "rvv"))


def test_vls256_refuses_vlen128_flags(tmp_path):
    source = program("rvv.our1-vls256")
    cmd = [CXX, "-std=c++17", "-march=rv64gcv_zvl128b", f"-I{get_pystencils_include_path()}", "-x", "c++", "-",
           "-o", str(tmp_path / "x")]
    built = subprocess.run(cmd, input=source, capture_output=True, text=True)
    assert built.returncode != 0
    assert "need -march=rv64gcv_zvl256b" in built.stderr


def test_our2_arithmetic_is_c_operators():
    """rvv.our2 leaves + - * / to the compiler: no arithmetic intrinsic, the fixed-size types instead."""
    for name, (_, dtype) in kernels().items():
        code = ps.get_code_str(create(name, "rvv.our2-vls256"))
        assert not any(f"__riscv_vf{op}_" in code for op in ("add", "sub", "mul", "div", "macc", "rsub")), name
        assert ("rvv_our2_f64" if dtype == "float64" else "rvv_our2_f32") in code, name


def test_our2_prefetch_options():
    """pfl: hints before loads only; pfo: the distance in the hint's offset field (no rvv.our1 hint left)"""
    code = "".join(ps.get_code_str(create(name, "rvv.our2-vls256-pf128-pfl")) for name in kernels())
    assert "rvv_our1_prefetch_read" in code and "prefetch_write" not in code
    code = "".join(ps.get_code_str(create(name, "rvv.our2-vls256-pf128-pfo")) for name in kernels())
    assert "rvv_our2_prefetch_read(" in code and "rvv_our2_prefetch_write(" in code and "rvv_our1_prefetch" not in code


def test_our2_vfs_signs():
    """vfs: the .vf form for every sign of accumulator and product, a factor -1 taken up, never a -1 scalar"""
    from pystencils.backends.riscv_our2_instruction_sets import get_vector_instruction_set_riscv_our2
    ops = get_vector_instruction_set_riscv_our2("double", "rvv.our2-vls128-vfs")
    splat, minus = ops["makeVecConst"].format("0.5"), ops["makeVecConst"].format("-1.0")
    neg_acc = ops["*"].format(minus, "acc")
    product = ops["*"].format("x", splat)
    neg_product = ops["*"].format(minus, product)

    def form(code):
        return code.split("__riscv_")[1].split("(")[0]
    assert form(product) == "vfmul_vf_f64m1"
    assert form(ops["+"].format("acc", product)) == "vfmacc_vf_f64m1"    # acc + 0.5 x
    assert form(ops["-"].format("acc", product)) == "vfnmsac_vf_f64m1"   # acc - 0.5 x
    assert form(ops["-"].format(product, "acc")) == "vfmsac_vf_f64m1"    # 0.5 x - acc
    assert form(ops["-"].format(neg_acc, product)) == "vfnmacc_vf_f64m1"  # -acc - 0.5 x
    assert form(ops["+"].format(neg_acc, product)) == "vfmsac_vf_f64m1"   # -acc + 0.5 x
    assert form(ops["+"].format("acc", neg_product)) == "vfnmsac_vf_f64m1"  # acc + (-(0.5 x))
    assert form(ops["-"].format(neg_acc, neg_product)) == "vfmsac_vf_f64m1"  # -acc - (-(0.5 x))
    assert form(ops["-"].format(splat, "x")) == "vfrsub_vf_f64m1"         # 0.5 - x
    assert form(ops["+"].format(ops["*"].format(minus, "x"), splat)) == "vfrsub_vf_f64m1"  # -x + 0.5
    assert form(ops["+"].format("x", ops["*"].format(minus, splat))) == "vfadd_vf_f64m1"  # x + (-0.5)
    assert ", -0.5, " in ops["+"].format("x", ops["*"].format(minus, splat))
    assert form(ops["/"].format(splat, "x")) == "vfrdiv_vf_f64m1"        # 0.5 / x
    assert ops["*"].format(minus, neg_acc) == "acc"                      # -(-acc)
    code = "".join(ps.get_code_str(create(name, "rvv.our2-vls128-vfs")) for name in kernels())
    assert "-1.0" not in code and "vfmacc_vf" in code and "vfrsub_vf" in code
    kreg = "".join(ps.get_code_str(create(name, "rvv.our2-vls128-vfs-kreg")) for name in kernels())
    assert "rvv_our2_kreg(0.5)" in kreg and "rvv_our2_kreg(w)" not in kreg


def test_our2_pfg_late():
    """pfg: a loop that reads only its own cell has its hints in one block, run once per cache line, and loads
    without hints; a loop that reads neighbours keeps a hint per load. late: a load just before its first user."""
    iset = "rvv.our2-vls128-pf64-pfl-pfo-pfg-late"
    own = ps.get_code_str(create("own32", iset))
    # float32: RVV_OUR2_LINE_BYTES / 4 elements in a line, at its vector iteration RVV_OUR2_GATE_PHASE (4 lanes; the
    # inner loop's counter: ctr_1 in 2D)
    assert "if ((ctr_1 & (RVV_OUR2_LINE_BYTES / 4 - 1)) == RVV_OUR2_GATE_PHASE * 4)" in own
    assert own.count("rvv_our2_prefetch_read(") == 1 and "(rvv_our2_prefetch_read(" not in own
    nbr = ps.get_code_str(create("stencil64", iset))
    assert "RVV_OUR2_GATE_PHASE" not in nbr and "(rvv_our2_prefetch_read(" in nbr
    x, y, z = sp.symbols("x y z")
    a, b = ps.fields(f"a, b: float64[{SHAPE[0]}, {SHAPE[1]}]")
    asg = [ps.Assignment(x, a[0, 1]), ps.Assignment(y, a[0, -1]), ps.Assignment(z, 3 * x),
           ps.Assignment(b.center, z + y)]
    config = ps.CreateKernelConfig(cpu_vectorize_info={"instruction_set": "rvv.our2-vls128-late"})
    code = ps.get_code_str(ps.create_kernel(asg, config=config))
    start = code.index("+= 2)")  # the vector loop (2 float64 lanes), up to its store
    vector = code[start:code.index("__riscv_vse64", start)]
    assert vector.index("const rvv_our2_f64 z") < vector.index("const rvv_our2_f64 y")


def test_our2_pfr_early():
    """pfr: the gathered hints stay in the row; a hint that would go past it hints the next row (the outer counter
    + 1, the inner at its start, distance 0): its first line for a distance up to a line, beyond that the line the
    hint would have reached. early: a store just after the statements it needs, in own-cell loops only."""
    code = ps.get_code_str(create("own32", "rvv.our2-vls128-pf64-pfl-pfo-pfg-pfr"))
    assert "if (ctr_1 + RVV_OUR2_PF(64) / 4 < 68)" in code  # float32, 71 per row: the vector loop ends at 68
    assert "rvv_our2_prefetch_read(& _data_s[71*ctr_0 + ctr_1], RVV_OUR2_PF(64));" in code
    assert "#if RVV_OUR2_PF(64) <= RVV_OUR2_LINE_BYTES" in code
    assert "rvv_our2_prefetch_read(& _data_s[71*ctr_0 + 71], 0);" in code
    assert "rvv_our2_prefetch_read(& _data_s[71*ctr_0 + 71 + ctr_1 + RVV_OUR2_PF(64) / 4 - (68)], 0);" in code
    early = ps.get_code_str(create("early32", "rvv.our2-vls128-early"))
    vector = early[early.index("+= 4)"):]
    assert vector.index("__riscv_vse32_v_f32m1(&_data_u") < vector.index("const rvv_our2_f32 v")
    plain = ps.get_code_str(create("early32", "rvv.our2-vls128"))
    vector = plain[plain.index("+= 4)"):]
    assert vector.index("__riscv_vse32_v_f32m1(&_data_u") > vector.index("const rvv_our2_f32 v")
    nbr = ps.get_code_str(create("stencil32", "rvv.our2-vls128-early"))  # reads neighbours: unchanged
    assert nbr == ps.get_code_str(create("stencil32", "rvv.our2-vls128"))


def test_our2_macros(tmp_path):
    """rvv_our2_tune.h: the numbers as macros, every kernel includes it and has the unroll line before its vector
    loop. Other values compute the same results (they move hints and unroll), also a distance beyond one line with
    pfr; illegal values stop the compile with the header's message."""
    code = ps.get_code_str(create("stencil32", "rvv.our2-vls128"))
    assert "RVV_OUR2_UNROLL_LOOP\n" in code and '"rvv_our2_tune.h"' in get_headers(create("stencil32", "rvv.our2-vls128"))
    for n in (128, 256):
        iset = f"rvv.our2-vls{n}-pf64-pfl-pfo-pfg-pfr-late-early-vfs-kreg"
        march = f"-march=rv64gcv_zvl{n}b -mrvv-vector-bits=zvl"
        for defines in ("-DRVV_OUR2_PF_DISTANCE=128 -DRVV_OUR2_GATE_PHASE=1 -DRVV_OUR2_PF_INTENT=3 -DRVV_OUR2_UNROLL=2",
                        "-DRVV_OUR2_PF_DISTANCE=192 -DRVV_OUR2_LINE_BYTES=128 -DRVV_OUR2_UNROLL=4"):
            same_as_host(run(program(iset), f"{march} {defines}", n, tmp_path / "kernels"))
    source = program("rvv.our2-vls128-pf64-pfl-pfo-pfg-pfr")
    for define, message in (("RVV_OUR2_PF_DISTANCE=40", "a multiple of 32"), ("RVV_OUR2_PF_DISTANCE=2048", "a multiple of 32"),
                            ("RVV_OUR2_PF_INTENT=2", "1 (prefetch.r) or 3"), ("RVV_OUR2_LINE_BYTES=48", "a power of two"),
                            ("RVV_OUR2_LINE_BYTES=8", "at least one vector"), ("RVV_OUR2_GATE_PHASE=4", "line's vector iterations"),
                            ("RVV_OUR2_UNROLL=0", "at least 1")):
        cmd = [CXX, "-std=c++17", "-march=rv64gcv_zvl128b", "-mrvv-vector-bits=zvl", f"-D{define}",
               f"-I{get_pystencils_include_path()}", "-x", "c++", "-", "-S", "-o", str(tmp_path / "x.s")]
        built = subprocess.run(cmd, input=source, capture_output=True, text=True)
        assert built.returncode != 0 and message in built.stderr, define


def test_our2_names():
    from pystencils.backends.riscv_our2_instruction_sets import parse_options
    off = {"pfl": False, "pfo": False, "pfg": False, "pfr": False, "late": False, "early": False, "vfs": False,
           "kreg": False}
    assert parse_options("rvv.our2-vls128-pf64") == {"vlen": 128, "prefetch": 64, **off}
    assert parse_options("rvv.our2-vls128-pf64-pfl-pfo") == {"vlen": 128, "prefetch": 64, **off, "pfl": True,
                                                             "pfo": True}
    assert parse_options("rvv.our2-vls128-vfs-kreg") == {"vlen": 128, "prefetch": None, **off, "vfs": True,
                                                         "kreg": True}
    for wrong in ("rvv.our2-vls128-pfl", "rvv.our2-vls128-pfo", "rvv.our2-vls128-pf100-pfo",
                  "rvv.our2-vls128-pf2048-pfo", "rvv.our2-vls128-kreg", "rvv.our2-vls128-vfi",
                  "rvv.our2-vls128-pf64-pfg", "rvv.our2-vls128-pf64-pfl-pfg", "rvv.our2-vls128-m2",
                  "rvv.our2-vls128-pf64-pfl-pfo-pfr", "rvv.our2-vls128-pfr"):
        with pytest.raises(ValueError):
            parse_options(wrong)
    for wrong in ("rvv.our2", "rvv.our2-pf128", "rvv.our2-vls256-m2", "rvv.our2-vls256-vf", "rvv.our2-vls96"):
        with pytest.raises(ValueError):
            parse_options(wrong)


@pytest.mark.parametrize("flags, message", [
    ("-march=rv64gcv_zvl128b -mrvv-vector-bits=zvl", "need VLEN 256"),     # another fixed VLEN
    ("-march=rv64gcv_zvl256b", "rvv_our2_needs_flag_mrvv_vector_bits_zvl"),  # no fixed-size types
])
def test_our2_vls256_refuses_wrong_flags(tmp_path, flags, message):
    cmd = [CXX, "-std=c++17", *flags.split(), f"-I{get_pystencils_include_path()}", "-x", "c++", "-",
           "-o", str(tmp_path / "x")]
    built = subprocess.run(cmd, input=program("rvv.our2-vls256"), capture_output=True, text=True)
    assert built.returncode != 0
    assert message in built.stderr
