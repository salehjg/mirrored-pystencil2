"""``rvv.our2``: our experimental RVV backend 2, vector-length specific only, with fixed-size vector types.

Name: ``rvv.our2-vls<N>[-pf<D>[-pfl][-pfo]]`` with N = 128, 256, 512 or 1024 (required); LMUL is 1. Names
(simd_instruction_sets.py): ``<isa>.lgcy`` is pystencils' own, ``<isa>.our<N>`` ours.

Options (docs/notes12 of walberla-rvv-support: each one an iteration's candidate, a name never reused):

  ``pf<D>``  ``rvv.our1``'s prefetch: every vector load and store first prefetches the address D bytes ahead.
  ``pfl``    with ``pf<D>``: hints before loads only, none before stores (in AA streaming every location a cell
             update stores to is one it loaded, so its line is already on its way: notes12 I00).
  ``pfo``    with ``pf<D>``: the distance in the hint's offset field (``rvv_our2_prefetch.h``), no add per hint;
             D a multiple of 32, at most 2016.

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

from pystencils.backends.riscv_our1_instruction_sets import instruction_set_for

VLENS = (128, 256, 512, 1024)


def parse_options(instruction_set):
    """``'rvv.our2-vls256-pf128'`` -> ``{'vlen': 256, 'prefetch': 128}``"""
    name, *tokens = instruction_set.split('-')
    if name != 'rvv.our2':
        raise ValueError(f"not an rvv.our2 instruction set: {instruction_set}")
    options = {'vlen': None, 'prefetch': None, 'pfl': False, 'pfo': False}
    for token in tokens:
        if token.startswith('vls') and token[3:].isdigit() and int(token[3:]) in VLENS:
            options['vlen'] = int(token[3:])
        elif token.startswith('pf') and token[2:].isdigit() and int(token[2:]) > 0:
            options['prefetch'] = int(token[2:])
        elif token in ('pfl', 'pfo'):
            options[token] = True
        else:
            raise ValueError(f"unknown option '{token}' in instruction set {instruction_set} (rvv.our2 takes "
                             f"vls<N>, N in {VLENS}, pf<bytes>, pfl and pfo)")
    if options['vlen'] is None:
        raise ValueError(f"{instruction_set}: rvv.our2 is vector-length specific, its name needs vls<N>")
    if (options['pfl'] or options['pfo']) and not options['prefetch']:
        raise ValueError(f"{instruction_set}: pfl and pfo change pf<bytes>, which is missing")
    if options['pfo'] and (options['prefetch'] % 32 or options['prefetch'] > 2016):
        raise ValueError(f"{instruction_set}: pfo puts the distance in the hint's offset field: a multiple of 32, "
                         f"at most 2016")
    return options


def get_vector_instruction_set_riscv_our2(data_type='double', instruction_set='rvv.our2-vls256'):
    options = parse_options(instruction_set)
    distance = options['prefetch']
    own_hints = options['pfl'] or options['pfo']  # else rvv.our1's prefetch (pf<D> alone)
    result = instruction_set_for(data_type, dict(options, lmul=1, vf=False, fma=False,
                                                 prefetch=None if own_hints else distance))
    if own_hints:
        hint = 'rvv_our2_prefetch' if options['pfo'] else 'rvv_our1_prefetch'
        for key in ('loadU', 'loadS'):
            result[key] = f'({hint}_read({{0}}, {distance}), {result[key]})'
        if not options['pfl']:
            for key in ('storeU', 'storeS', 'maskStoreU', 'maskStoreS'):
                result[key] = f'({hint}_write({{0}}, {distance}), {result[key]})'
        result['headers'].append(f'"{hint}.h"')

    types = {'float': 'rvv_our2_f32', 'double': 'rvv_our2_f64', 'int': 'rvv_our2_i32'}
    vector, integer = types[data_type], types['int']
    for op in '+-*/':
        result[op] = f'({{0}}) {op} ({{1}})'
    # A splat as "scalar - zero vector": exact for every value (-0.0 too, unlike "zero vector + scalar"), and the
    # compiler sees a broadcast, so it can use the .vf forms (GCC 16 does; with GCC 14 it is the intrinsic's code).
    result['makeVecConst'] = f'(({{0}}) - ({vector}){{{{}}}})'
    for key in ('loadU', 'loadS', 'sqrt', 'abs', 'blendv'):
        result[key] = f'(({vector})({result[key]}))'
    for key in ('makeVecConstInt', 'makeVecIndex', '+int'):
        result[key] = f'(({integer})({result[key]}))'
    result.update(types)
    result['headers'] = [h for h in result['headers'] if 'rvv_our1_vls' not in h]
    result['headers'].append(f'"rvv_our2_vls{options["vlen"]}.h"')
    return result
