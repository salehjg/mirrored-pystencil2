"""``rvv.our2``: our experimental RVV backend 2, vector-length specific only, with fixed-size vector types.

Name: ``rvv.our2-vls<N>[-pf<D>][-vfi]`` with N = 128, 256, 512 or 1024 (required); LMUL is 1. Names
(simd_instruction_sets.py): ``<isa>.lgcy`` is pystencils' own, ``<isa>.our<N>`` ours.

Options (docs/notes12 of walberla-rvv-support: each one an iteration's candidate, a name never reused):

  ``pf<D>``  ``rvv.our1``'s prefetch: every vector load and store first prefetches the address D bytes ahead.
  ``vfi``    an operand that is the same in every lane (a splat of a number or a scalar symbol) goes to the ``.vf``
             intrinsic as a scalar (``vfadd_vf``, ``vfmul_vf``, ``vfrsub_vf``, ...), and such a product feeding
             ``+`` or ``-`` becomes ``vfmacc_vf``, ``vfnmsac_vf`` or ``vfmsac_vf``: ``rvv.our1``'s ``vf`` and
             ``fma`` for scalar operands only. Arithmetic between two vectors stays C operators, which the compiler
             fuses itself, and so does a factor -1 (two thirds of the splats of a D3Q27 cumulant kernel): a C
             negation, which the compiler folds into a subtraction or a negated fused form. For compilers that do
             not see a ``.vf`` operand in the splat (GCC 14: notes12 I00).

Vectors have the RVV types with ``riscv_rvv_vector_bits`` (``rvv_our2.h``), so ``+ - * /`` are plain C operators:
the compiler fuses, folds and schedules the arithmetic itself, which ``rvv.our1`` has to do by hand (its ``vf`` and
``fma`` options). Intrinsics remain where C has no operator: loads, stores, ``sqrt``, ``abs``, comparisons, select
and integer index vectors. They are ``rvv.our1``'s templates for ``vls<N>[-pf<D>]``, their results converted to the
fixed-size types (GCC converts between the two kinds of type implicitly in the other direction); ``pf<D>`` is
``rvv.our1``'s prefetch.

Compile with ``-march=rv64gcv_zvl<N>b -mrvv-vector-bits=zvl``: the compiler then takes VLEN to be exactly N, so the
code is correct only on hardware whose VLEN is N (``rvv.our1-vls<N>``: at least N). ``rvv_our2_vls<N>.h`` refuses
another fixed VLEN; without the flag the vector types are incomplete and a kernel does not compile (``rvv_our2.h``).

Like every fixed-width instruction set of pystencils 1.4 (``rvv.our1-vls<N>``, ``sve256``, ...): if a row's length is
known at code generation and shorter than one vector, the vectorizer emits one full vector iteration and no remainder
loop, which writes past the row. waLBerla's kernels have run-time row lengths and are not affected.
"""

from pystencils.backends.riscv_our1_instruction_sets import _Operator, _Splat, instruction_set_for

VLENS = (128, 256, 512, 1024)


def _minus_one(scalar):
    """whether a splat's printed scalar is the number -1"""
    try:
        return float(str(scalar).rstrip('f')) == -1.0
    except ValueError:  # a symbol
        return False


class _ScalarOperator(_Operator):
    """``vfi``'s operators: rvv.our1's .vf and fused forms for scalar operands, but a factor -1 as a C negation"""

    def format(self, a, b, **kwargs):
        if self.op == '*':
            for x, factor in ((a, b), (b, a)):
                if _minus_one(self.splats.get(factor)):
                    return f'(-({x}))'
        return super().format(a, b, **kwargs)


def parse_options(instruction_set):
    """``'rvv.our2-vls256-pf128'`` -> ``{'vlen': 256, 'prefetch': 128}``"""
    name, *tokens = instruction_set.split('-')
    if name != 'rvv.our2':
        raise ValueError(f"not an rvv.our2 instruction set: {instruction_set}")
    options = {'vlen': None, 'prefetch': None, 'vfi': False}
    for token in tokens:
        if token.startswith('vls') and token[3:].isdigit() and int(token[3:]) in VLENS:
            options['vlen'] = int(token[3:])
        elif token.startswith('pf') and token[2:].isdigit() and int(token[2:]) > 0:
            options['prefetch'] = int(token[2:])
        elif token == 'vfi':
            options['vfi'] = True
        else:
            raise ValueError(f"unknown option '{token}' in instruction set {instruction_set} (rvv.our2 takes "
                             f"vls<N>, N in {VLENS}, pf<bytes> and vfi)")
    if options['vlen'] is None:
        raise ValueError(f"{instruction_set}: rvv.our2 is vector-length specific, its name needs vls<N>")
    return options


def get_vector_instruction_set_riscv_our2(data_type='double', instruction_set='rvv.our2-vls256'):
    options = parse_options(instruction_set)
    vfi = options['vfi']
    result = instruction_set_for(data_type, dict(options, lmul=1, vf=vfi, fma=vfi))

    types = {'float': 'rvv_our2_f32', 'double': 'rvv_our2_f64', 'int': 'rvv_our2_i32'}
    vector, integer = types[data_type], types['int']
    # A splat as "scalar - zero vector": exact for every value (-0.0 too, unlike "zero vector + scalar"), and the
    # compiler sees a broadcast, so it can use the .vf forms (GCC 16 does; with GCC 14 it is the intrinsic's code).
    splat = f'(({{0}}) - ({vector}){{{{}}}})'
    if vfi:  # rvv.our1's .vf and fused templates with scalar operands, their results converted to the fixed type
        shared = result['+']  # the operators' tables (splats printed, products printed), shared with the splat
        cast = {kind: {key: f'(({vector})({template}))' for key, template in table.items()}
                for kind, table in shared.forms.items()}
        # a product of two vectors feeding + or -: C operators, which the compiler contracts itself
        cast['fma'].update({('vfmacc', 'vv'): '(({0}) + ({1}) * ({2}))', ('vfnmsac', 'vv'): '(({0}) - ({1}) * ({2}))',
                            ('vfmsac', 'vv'): '(({1}) * ({2}) - ({0}))'})
        result['makeVecConst'] = _Splat(splat, shared.splats)
        for op in '+-*/':
            result[op] = _ScalarOperator(f'({{0}}) {op} ({{1}})', op, cast, shared.splats, shared.products)
    else:
        result['makeVecConst'] = splat
        for op in '+-*/':
            result[op] = f'({{0}}) {op} ({{1}})'
    for key in ('loadU', 'loadS', 'sqrt', 'abs', 'blendv'):
        result[key] = f'(({vector})({result[key]}))'
    for key in ('makeVecConstInt', 'makeVecIndex', '+int'):
        result[key] = f'(({integer})({result[key]}))'
    result.update(types)
    result['headers'] = [h for h in result['headers'] if 'rvv_our1_vls' not in h]
    result['headers'].append(f'"rvv_our2_vls{options["vlen"]}.h"')
    return result
