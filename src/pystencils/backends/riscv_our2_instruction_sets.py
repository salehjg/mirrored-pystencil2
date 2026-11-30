"""``rvv.our2``: our experimental RVV backend 2, vector-length specific only, with fixed-size vector types.

Name: ``rvv.our2-vls<N>[-m2][-pf<D>[-pfl][-pfo]][-vfs[-kreg]]`` with N = 128, 256, 512 or 1024 (required); LMUL 1,
or 2 with ``m2``. Names
(simd_instruction_sets.py): ``<isa>.lgcy`` is pystencils' own, ``<isa>.our<N>`` ours.

Options (docs/notes12 of walberla-rvv-support: each one an iteration's candidate, a name never reused):

  ``pf<D>``  ``rvv.our1``'s prefetch: every vector load and store first prefetches the address D bytes ahead.
  ``pfl``    with ``pf<D>``: hints before loads only, none before stores (in AA streaming every location a cell
             update stores to is one it loaded, so its line is already on its way: notes12 I00).
  ``pfo``    with ``pf<D>``: the distance in the hint's offset field (``rvv_our2_prefetch.h``), no add per hint;
             D a multiple of 32, at most 2016.
  ``vfs``    an operand that is the same in every lane (a splat of a number or a scalar symbol, not -1) goes to the
             ``.vf`` intrinsics as a scalar (``vfadd_vf``, ``vfsub_vf``, ``vfrsub_vf``, ``vfmul_vf``, ``vfdiv_vf``,
             ``vfrdiv_vf``); such a product feeding ``+`` or ``-`` becomes the fused ``.vf`` form whose signs fit
             (``vfmacc``, ``vfnmsac``, ``vfmsac``, ``vfnmacc``); a factor -1 is a C negation that the next ``.vf``
             operation takes up as a sign. Arithmetic between two vectors stays C operators. For compilers that
             keep a splat in a vector register for the whole loop and never use a ``.vf`` form for it (GCC 14:
             notes12 I00, I03), which costs vector registers and spills.
  ``m2``     LMUL 2: every vector a group of two registers, twice the lanes per instruction (fixed-size types
             ``rvv_our2_f32m2`` etc., ``rvv_our2.h``); 16 vector values fit in the registers instead of 32.
  ``kreg``   with ``vfs``: a number given to a ``.vf`` intrinsic as ``rvv_our2_kreg(<number>)``
             (``rvv_our2_kreg.h``), opaque to the compiler, so that it stays in a floating-point register instead
             of being loaded from the constant pool before each use (GCC 14 in large loops).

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

from pystencils.backends.riscv_our1_instruction_sets import _Splat, _Template, instruction_set_for

VLENS = (128, 256, 512, 1024)


def _number(scalar):
    """the value of a printed number (``0.125``, ``-1.0f``), None for a symbol"""
    try:
        return float(str(scalar).rstrip('f'))
    except ValueError:
        return None


def _negated(scalar):
    value = _number(scalar)
    if value is None:
        return f'(-({scalar}))'
    text = str(scalar)
    return text[1:] if text.startswith('-') else f'-{text}'


class _ScalarOperand(_Template):
    """``+ - * /`` of ``vfs``: a scalar operand (a splat) goes to the .vf intrinsics,
    a scalar product feeding ``+``/``-`` becomes the fused .vf form whose signs fit (``vfmacc``, ``vfnmsac``,
    ``vfmsac``, ``vfnmacc``), a factor -1 is a C negation that the next fused form or .vf operation takes up. Tables
    shared by all four operators: ``splats`` (printed splat -> scalar), ``negations`` (printed -> negated vector),
    ``products`` (printed -> (scalar, vector, sign))."""

    def __new__(cls, op, t, kreg, tables):
        obj = super().__new__(cls, f'({{0}}) {op} ({{1}})')
        obj.op, obj.t, obj.kreg = op, t, kreg
        obj.splats, obj.negations, obj.products = tables
        return obj

    def scalar(self, printed):
        """the scalar of a splat that goes to a .vf form, else None (-1 never: it is a negation)"""
        scalar = self.splats.get(printed)
        return None if scalar is None or _number(scalar) == -1.0 else scalar

    def call(self, name, *args):
        """an intrinsic of the vector type; with kreg, a number as its scalar goes through rvv_our2_kreg (a symbol
        does not: wrapped, refined's many scalar symbols stay in the loop and split it into vsetvli regions)"""
        t = self.t
        if self.kreg and _number(args[1]) is not None:  # the scalar is the second argument of every call here
            args = (args[0], f'rvv_our2_kreg({args[1]})', *args[2:])
        return f'(({t["vector"]})(__riscv_{name}_{t["suffix"]}({", ".join(map(str, args))}, {t["vl"]})))'

    def format(self, a, b, **kwargs):
        return getattr(self, {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}[self.op])(a, b)

    def mul(self, a, b):
        for x, other in ((a, b), (b, a)):
            if _number(self.splats.get(other)) == -1.0:
                if x in self.negations:
                    return self.negations[x]
                if x in self.splats:  # -1 * splat of c: the splat of -c, which the next .vf form takes as scalar
                    negated = _negated(self.splats[x])
                    printed = f'(({negated}) - ({self.t["vector"]}){{}})'
                    self.splats[printed] = negated
                    return printed
                printed = f'(-({x}))'
                self.negations[printed] = x
                if x in self.products:
                    scalar, vector, sign = self.products[x]
                    self.products[printed] = (scalar, vector, -sign)
                return printed
        for x, other in ((a, b), (b, a)):
            scalar = self.scalar(other)
            if scalar is not None:
                sign = -1 if x in self.negations else 1
                vector = self.negations.get(x, x)
                printed = self.call('vfmul_vf', vector, scalar if sign > 0 else _negated(scalar))
                self.products[printed] = (scalar, vector, sign)
                return printed
        return f'({a}) * ({b})'

    def add(self, a, b):
        return self.sum(a, b, 1)

    def sub(self, a, b):
        return self.sum(a, b, -1)

    def sum(self, a, b, sign_b):
        """a + sign_b * b"""
        for acc, sign_acc, product, sign_p in ((a, 1, b, sign_b), (b, sign_b, a, 1)):
            if product in self.products and acc not in self.products or product in self.products and acc is a:
                scalar, vector, sign = self.products[product]
                sign_p *= sign
                if acc in self.negations:
                    acc, sign_acc = self.negations[acc], -sign_acc
                if sign_acc < 0:  # -acc + sign_p * scalar * vector
                    return self.call('vfmsac_vf' if sign_p > 0 else 'vfnmacc_vf', acc, scalar, vector)
                return self.call('vfmacc_vf' if sign_p > 0 else 'vfnmsac_vf', acc, scalar, vector)
        for x, sign_x, other, sign_other in ((a, 1, b, sign_b), (b, sign_b, a, 1)):
            scalar = self.scalar(other)
            if scalar is not None:
                if x in self.negations:
                    x, sign_x = self.negations[x], -sign_x
                if sign_x > 0:  # x + sign_other * scalar
                    return self.call('vfadd_vf' if sign_other > 0 else 'vfsub_vf', x, scalar)
                if sign_other > 0:  # scalar - x
                    return self.call('vfrsub_vf', x, scalar)
                break  # -x - scalar: C
        return f'({a}) {"+" if sign_b > 0 else "-"} ({b})'

    def div(self, a, b):
        if self.scalar(b) is not None:
            return self.call('vfdiv_vf', a, self.scalar(b))
        if self.scalar(a) is not None:
            return self.call('vfrdiv_vf', b, self.scalar(a))
        return f'({a}) / ({b})'


def parse_options(instruction_set):
    """``'rvv.our2-vls256-pf128'`` -> ``{'vlen': 256, 'prefetch': 128}``"""
    name, *tokens = instruction_set.split('-')
    if name != 'rvv.our2':
        raise ValueError(f"not an rvv.our2 instruction set: {instruction_set}")
    options = {'vlen': None, 'lmul': 1, 'prefetch': None, 'pfl': False, 'pfo': False, 'vfs': False, 'kreg': False}
    for token in tokens:
        if token.startswith('vls') and token[3:].isdigit() and int(token[3:]) in VLENS:
            options['vlen'] = int(token[3:])
        elif token.startswith('pf') and token[2:].isdigit() and int(token[2:]) > 0:
            options['prefetch'] = int(token[2:])
        elif token in ('pfl', 'pfo', 'vfs', 'kreg'):
            options[token] = True
        elif token == 'm2':
            options['lmul'] = 2
        else:
            raise ValueError(f"unknown option '{token}' in instruction set {instruction_set} (rvv.our2 takes "
                             f"vls<N>, N in {VLENS}, m2, pf<bytes>, pfl, pfo, vfs and kreg)")
    if options['vlen'] is None:
        raise ValueError(f"{instruction_set}: rvv.our2 is vector-length specific, its name needs vls<N>")
    if (options['pfl'] or options['pfo']) and not options['prefetch']:
        raise ValueError(f"{instruction_set}: pfl and pfo change pf<bytes>, which is missing")
    if options['pfo'] and (options['prefetch'] % 32 or options['prefetch'] > 2016):
        raise ValueError(f"{instruction_set}: pfo puts the distance in the hint's offset field: a multiple of 32, "
                         f"at most 2016")
    if options['kreg'] and not options['vfs']:
        raise ValueError(f"{instruction_set}: kreg changes the numbers of vfs, which is missing")
    return options


def get_vector_instruction_set_riscv_our2(data_type='double', instruction_set='rvv.our2-vls256'):
    options = parse_options(instruction_set)
    distance = options['prefetch']
    own_hints = options['pfl'] or options['pfo']  # else rvv.our1's prefetch (pf<D> alone)
    lmul = options['lmul']
    result = instruction_set_for(data_type, dict(options, vf=False, fma=False,
                                                 prefetch=None if own_hints else distance))
    if own_hints:
        hint = 'rvv_our2_prefetch' if options['pfo'] else 'rvv_our1_prefetch'
        for key in ('loadU', 'loadS'):
            result[key] = f'({hint}_read({{0}}, {distance}), {result[key]})'
        if not options['pfl']:
            for key in ('storeU', 'storeS', 'maskStoreU', 'maskStoreS'):
                result[key] = f'({hint}_write({{0}}, {distance}), {result[key]})'
        result['headers'].append(f'"{hint}.h"')

    m = '' if lmul == 1 else f'm{lmul}'
    types = {'float': f'rvv_our2_f32{m}', 'double': f'rvv_our2_f64{m}', 'int': f'rvv_our2_i32{m}'}
    vector, integer = types[data_type], types['int']
    for op in '+-*/':
        result[op] = f'({{0}}) {op} ({{1}})'
    # A splat as "scalar - zero vector": exact for every value (-0.0 too, unlike "zero vector + scalar"), and the
    # compiler sees a broadcast, so it can use the .vf forms (GCC 16 does; with GCC 14 it is the intrinsic's code).
    result['makeVecConst'] = f'(({{0}}) - ({vector}){{{{}}}})'
    if options['vfs']:
        bits = {'float': 32, 'double': 64}[data_type]
        t = {'vector': vector, 'suffix': f'f{bits}m{lmul}', 'vl': options['vlen'] * lmul // bits}
        tables = ({}, {}, {})  # splats, negations, products: shared by the splat and the four operators
        result['makeVecConst'] = _Splat(result['makeVecConst'], tables[0])
        for op in '+-*/':
            result[op] = _ScalarOperand(op, t, options['kreg'], tables)
        if options['kreg']:
            result['headers'].append('"rvv_our2_kreg.h"')
    for key in ('loadU', 'loadS', 'sqrt', 'abs', 'blendv'):
        result[key] = f'(({vector})({result[key]}))'
    for key in ('makeVecConstInt', 'makeVecIndex', '+int'):
        result[key] = f'(({integer})({result[key]}))'
    result.update(types)
    result['headers'] = [h for h in result['headers'] if 'rvv_our1_vls' not in h]
    result['headers'].append(f'"rvv_our2_vls{options["vlen"]}.h"')
    return result
