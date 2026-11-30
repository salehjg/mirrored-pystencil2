"""``rvv.our2``: our experimental RVV backend 2, vector-length specific only, with fixed-size vector types.

Name: ``rvv.our2-vls<N>[-pf<D>[-pfl][-pfo][-pfg]][-late][-vfs[-kreg][-rcp]]`` with N = 128, 256, 512 or 1024 (required);
LMUL is 1. Names
(simd_instruction_sets.py): ``<isa>.lgcy`` is pystencils' own, ``<isa>.our<N>`` ours.

Options (docs/notes12 of walberla-rvv-support: each one an iteration's candidate, a name never reused):

  ``pf<D>``  ``rvv.our1``'s prefetch: every vector load and store first prefetches the address D bytes ahead.
  ``pfl``    with ``pf<D>``: hints before loads only, none before stores (in AA streaming every location a cell
             update stores to is one it loaded, so its line is already on its way: notes12 I00).
  ``pfo``    with ``pf<D>``: the distance in the hint's offset field (``rvv_our2_prefetch.h``), no add per hint;
             D a multiple of 32, at most 2016.
  ``pfg``    with ``pf<D>-pfl-pfo``: in a vector loop whose loads all read the cell being updated (no neighbour
             offset: the AA even step), one hint per stream and 64-byte cache line instead of one per load: the hints
             taken off the loads and issued together at the top of the loop body when the loop counter is a multiple
             of a line's elements (notes12 I04: the per-load hints cost that loop up to a quarter of its time; in
             loops that read neighbours, gated hints lose, so they keep a hint per load).
  ``late``   in a vector loop that reads neighbours (the AA odd step, pull), each load statement moved down to just
             before the first statement that uses it; every load stays before the first store or other statement
             (AA updates in place). GCC 14 keeps the order of the loads, which the hints pin (notes12 I04).
  ``vfs``    an operand that is the same in every lane (a splat of a number or a scalar symbol, not -1) goes to the
             ``.vf`` intrinsics as a scalar (``vfadd_vf``, ``vfsub_vf``, ``vfrsub_vf``, ``vfmul_vf``, ``vfdiv_vf``,
             ``vfrdiv_vf``); such a product feeding ``+`` or ``-`` becomes the fused ``.vf`` form whose signs fit
             (``vfmacc``, ``vfnmsac``, ``vfmsac``, ``vfnmacc``); a factor -1 is a C negation that the next ``.vf``
             operation takes up as a sign. Arithmetic between two vectors stays C operators. For compilers that
             keep a splat in a vector register for the whole loop and never use a ``.vf`` form for it (GCC 14:
             notes12 I00, I03), which costs vector registers and spills.
  ``kreg``   with ``vfs``: a number given to a ``.vf`` intrinsic as ``rvv_our2_kreg(<number>)``
             (``rvv_our2_kreg.h``), opaque to the compiler, so that it stays in a floating-point register instead
             of being loaded from the constant pool before each use (GCC 14 in large loops).
  ``rcp``    with ``vfs``: a scalar divided by a vector (``s / x``, in LBM kernels mostly ``1 / x``) as ``s`` times
             ``rvv_our2_rcp_f32/f64(x)`` (``rvv_our2_rcp.h``): ``vfrec7`` (7 bits) and fused Newton steps, two for
             float, three for double, instead of ``vfrdiv``. The divider is not pipelined (monte3: 12 cycles per
             float division, 20 per double), the estimate and the steps are (notes12 I09); about 1 ulp from the
             division, and like it no number for ``x = 0`` that survives arithmetic (NaN where the division's infinity
             meets a zero anyway).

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

import sympy as sp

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
            if self.t['rcp']:  # s / b as s * (1 / b), 1 / b from the estimate and Newton steps
                reciprocal = f'rvv_our2_rcp_{self.t["suffix"][:3]}({b})'
                if _number(self.scalar(a)) == 1.0:
                    return reciprocal
                return self.call('vfmul_vf', reciprocal, self.scalar(a))
            return self.call('vfrdiv_vf', b, self.scalar(a))
        return f'({a}) / ({b})'


def parse_options(instruction_set):
    """``'rvv.our2-vls256-pf128'`` -> ``{'vlen': 256, 'prefetch': 128}``"""
    name, *tokens = instruction_set.split('-')
    if name != 'rvv.our2':
        raise ValueError(f"not an rvv.our2 instruction set: {instruction_set}")
    options = {'vlen': None, 'prefetch': None, 'pfl': False, 'pfo': False, 'pfg': False, 'late': False, 'vfs': False,
               'kreg': False, 'rcp': False}
    for token in tokens:
        if token.startswith('vls') and token[3:].isdigit() and int(token[3:]) in VLENS:
            options['vlen'] = int(token[3:])
        elif token.startswith('pf') and token[2:].isdigit() and int(token[2:]) > 0:
            options['prefetch'] = int(token[2:])
        elif token in ('pfl', 'pfo', 'pfg', 'late', 'vfs', 'kreg', 'rcp'):
            options[token] = True
        else:
            raise ValueError(f"unknown option '{token}' in instruction set {instruction_set} (rvv.our2 takes "
                             f"vls<N>, N in {VLENS}, pf<bytes>, pfl, pfo, pfg, late, vfs, kreg and rcp)")
    if options['vlen'] is None:
        raise ValueError(f"{instruction_set}: rvv.our2 is vector-length specific, its name needs vls<N>")
    if (options['pfl'] or options['pfo']) and not options['prefetch']:
        raise ValueError(f"{instruction_set}: pfl and pfo change pf<bytes>, which is missing")
    if options['pfo'] and (options['prefetch'] % 32 or options['prefetch'] > 2016):
        raise ValueError(f"{instruction_set}: pfo puts the distance in the hint's offset field: a multiple of 32, "
                         f"at most 2016")
    if options['pfg'] and not (options['pfl'] and options['pfo']):
        raise ValueError(f"{instruction_set}: pfg gathers the hints of pf<bytes>-pfl-pfo, which it needs")
    if options['kreg'] and not options['vfs']:
        raise ValueError(f"{instruction_set}: kreg changes the numbers of vfs, which is missing")
    if options['rcp'] and not options['vfs']:
        raise ValueError(f"{instruction_set}: rcp changes the divisions of vfs, which is missing")
    return options


def _is_load(node):
    """a statement that only loads a vector into a symbol"""
    from pystencils import astnodes as ast
    from pystencils.typing import CastFunc, VectorMemoryAccess
    if not isinstance(node, ast.SympyAssignment) or not isinstance(node.lhs, sp.Symbol):
        return False
    rhs = node.rhs
    while isinstance(rhs, CastFunc) and not isinstance(rhs, VectorMemoryAccess):  # (a VectorMemoryAccess is a CastFunc)
        rhs = rhs.args[0]
    return isinstance(rhs, VectorMemoryAccess)


def _reads(node):
    """the vector loads in a statement's right-hand side (none for other nodes)"""
    from pystencils import astnodes as ast
    from pystencils.typing import VectorMemoryAccess
    return sorted(node.rhs.atoms(VectorMemoryAccess), key=str) if isinstance(node, ast.SympyAssignment) else []


def _late_loads(body):
    """late: every load statement just before the first statement that uses it, all before the first other node"""
    from pystencils import astnodes as ast
    pending, order = [], []
    for node in body.args:
        if _is_load(node):
            pending.append(node)
            continue
        if isinstance(node, ast.SympyAssignment) and isinstance(node.lhs, sp.Symbol):
            used = {s.name for s in node.rhs.atoms(sp.Symbol)}
            take = [p for p in pending if p.lhs.name in used]
        else:  # a store, or anything else
            take = pending
        order += take
        pending = [p for p in pending if all(p is not q for q in take)]
        order.append(node)
    body._nodes = order + pending


def _gated_hints(loop, hint, distance, per_line):
    """pfg: the loop's loads printed without their hint (loadA), their hints in one block at the top of the body"""
    from pystencils import astnodes as ast
    from pystencils.backends.cbackend import CustomCodeNode, CustomSympyPrinter
    from pystencils.typing import VectorMemoryAccess
    printer, replace, calls, symbols = CustomSympyPrinter(), {}, [], set()
    for node in loop.body.args:
        for load in _reads(node):
            if load not in replace:
                replace[load] = VectorMemoryAccess(load.args[0], load.args[1], True, *load.args[3:])
                call = f"{hint}_read(& {printer.doprint(load.args[0])}, {distance});"
                if call not in calls:
                    calls.append(call)
                symbols |= load.args[0].atoms(sp.Symbol)
    for node in loop.body.args:
        if isinstance(node, ast.SympyAssignment):
            node.rhs = node.rhs.xreplace(replace)
    counter = loop.loop_counter_symbol.name
    code = f"if (({counter} & {per_line - 1}) == 0)\n{{\n" + "".join(f"   {c}\n" for c in calls) + "}"
    loop.body.insert_front(CustomCodeNode(code, symbols, set()))


class _LoopTransform:
    """the vectorizer's hook (cpu/vectorization.py): pfg for loops whose loads all read their own cell, late for
    loops that read neighbours. Equal when its settings are (pystencils_walberla requires the instruction sets of a
    kernel family, e.g. the AA even and odd kernels, to be equal)."""

    def __init__(self, options, hint, per_line):
        self.options, self.hint, self.per_line = options, hint, per_line
        self.key = (tuple(sorted(options.items())), hint, per_line)

    def __eq__(self, other):
        return isinstance(other, _LoopTransform) and self.key == other.key

    def __hash__(self):
        return hash(self.key)

    def __call__(self, loop):
        reads = [load for node in loop.body.args for load in _reads(node)]
        if not reads:
            return
        own_cell = all(all(o == 0 for o in load.args[0].offsets) for load in reads)
        if own_cell and self.options['pfg']:
            _gated_hints(loop, self.hint, self.options['prefetch'], self.per_line)
        elif not own_cell and self.options['late']:
            _late_loads(loop.body)


def get_vector_instruction_set_riscv_our2(data_type='double', instruction_set='rvv.our2-vls256'):
    options = parse_options(instruction_set)
    distance = options['prefetch']
    own_hints = options['pfl'] or options['pfo']  # else rvv.our1's prefetch (pf<D> alone)
    result = instruction_set_for(data_type, dict(options, lmul=1, vf=False, fma=False,
                                                 prefetch=None if own_hints else distance))
    if options['pfg']:
        result['loadA'] = result['loadU']  # the load without its hint (pfg's gated block issues the hints)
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
    if options['vfs']:
        bits = {'float': 32, 'double': 64}[data_type]
        t = {'vector': vector, 'suffix': f'f{bits}m1', 'vl': options['vlen'] // bits, 'rcp': options['rcp']}
        tables = ({}, {}, {})  # splats, negations, products: shared by the splat and the four operators
        result['makeVecConst'] = _Splat(result['makeVecConst'], tables[0])
        for op in '+-*/':
            result[op] = _ScalarOperand(op, t, options['kreg'], tables)
        if options['kreg']:
            result['headers'].append('"rvv_our2_kreg.h"')
        if options['rcp']:
            result['headers'].append('"rvv_our2_rcp.h"')
    for key in ('loadU', 'loadA', 'loadS', 'sqrt', 'abs', 'blendv'):
        if key in result:
            result[key] = f'(({vector})({result[key]}))'
    if options['pfg'] or options['late']:
        per_line = 64 // {'float': 4, 'double': 8}[data_type]  # elements in a 64-byte cache line
        result['loop_transform'] = _LoopTransform(options, 'rvv_our2_prefetch', per_line)
    for key in ('makeVecConstInt', 'makeVecIndex', '+int'):
        result[key] = f'(({integer})({result[key]}))'
    result.update(types)
    result['headers'] = [h for h in result['headers'] if 'rvv_our1_vls' not in h]
    result['headers'].append(f'"rvv_our2_vls{options["vlen"]}.h"')
    return result
