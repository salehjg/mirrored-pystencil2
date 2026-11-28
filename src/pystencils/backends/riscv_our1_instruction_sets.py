"""``rvv.our1``: our experimental RVV backend 1, a copy of pystencils' own ``rvv`` (riscv_instruction_sets.py) with
optional extras. Names (simd_instruction_sets.py): ``<isa>.lgcy`` is pystencils' own, ``<isa>.our<N>`` ours.

pystencils' ``rvv`` stays as it is, so both can be generated and benchmarked side by side. Without options,
``rvv.our1`` produces exactly the code of ``rvv.lgcy``. Options are appended to the name, separated by ``-``, in the
way ``sve256`` names a fixed vector width (e.g. ``rvv.our1-vls256-vf-fma-pf128``):

  ``vls128``, ``vls256``  vector-length specific code for VLEN 128 or 256: every intrinsic gets the full lane count,
                          a scalar loop does the remainder, and a header refuses to compile unless ``-march`` promises
                          at least that VLEN (``zvl128b``/``zvl256b``). Default: vector-length agnostic, like ``rvv``.
  ``m2``, ``m4``          LMUL: each vector spans 2 or 4 registers. Default: ``m1``.
  ``vf``                  an operand that is the same in every lane (a splat of a number or of a scalar symbol) is
                          passed as a scalar to the ``.vf`` form of the operation instead of being splatted.
  ``fma``                 ``a*b + c``, ``c - a*b`` and ``a*b - c`` become ``vfmacc``, ``vfnmsac``, ``vfmsac``. RVV
                          intrinsics are opaque to the compiler, so it cannot contract them itself.
  ``pf<N>``               software prefetch: every vector load and store first prefetches the address N bytes
                          ahead (Zicbop ``prefetch.r``/``prefetch.w``, which are no-ops on cores without Zicbop).

How ``vf`` and ``fma`` work: the printer builds every vector expression by calling ``.format`` on the templates of
this dictionary. The templates of ``makeVecConst`` and of the four arithmetic operators are ``str`` objects with
their own ``format``: a splat remembers which scalar it holds, a product which factors it has, and the operators look
their operands up there. So no printer code changes.
"""

from pystencils.backends.riscv_instruction_sets import get_argument_string
from pystencils.typing import CFunction


def parse_options(instruction_set):
    """``'rvv.our1-vls256-fma'`` -> ``{'vlen': 256, 'lmul': 1, 'vf': False, 'fma': True, 'prefetch': None}``"""
    name, *tokens = instruction_set.split('-')
    if name != 'rvv.our1':
        raise ValueError(f"not an rvv.our1 instruction set: {instruction_set}")
    options = {'vlen': None, 'lmul': 1, 'vf': False, 'fma': False, 'prefetch': None}
    for token in tokens:
        if token in ('vls128', 'vls256'):
            options['vlen'] = int(token[3:])
        elif token in ('m1', 'm2', 'm4'):
            options['lmul'] = int(token[1:])
        elif token in ('vf', 'fma'):
            options[token] = True
        elif token.startswith('pf') and token[2:].isdigit():
            options['prefetch'] = int(token[2:])
        else:
            raise ValueError(f"unknown option '{token}' in instruction set {instruction_set}")
    return options


class _Template(str):
    """A template with tables shared with the other templates of the kernel. Copies (the vectorizer deep-copies
    loops when it cuts off the remainder) must share them too, so a copy is the object itself."""

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class _Splat(_Template):
    """``makeVecConst`` template that remembers which scalar each printed splat holds."""

    def __new__(cls, template, splats):
        obj = super().__new__(cls, template)
        obj.splats = splats
        return obj

    def format(self, *args, **kwargs):
        printed = super().format(*args, **kwargs)
        self.splats[printed] = args[0]
        return printed


class _Operator(_Template):
    """Template of ``+``, ``-``, ``*`` or ``/``; picks the ``.vf`` or fused form when an operand allows it."""

    def __new__(cls, template, op, forms, splats, products):
        obj = super().__new__(cls, template)
        obj.op, obj.forms, obj.splats, obj.products = op, forms, splats, products
        return obj

    def format(self, a, b, **kwargs):
        forms = self.forms
        if 'fma' in forms and self.op in '+-':
            fused = self._fused(a, b, **kwargs)
            if fused is not None:
                return fused

        printed = None
        if 'vf' in forms:
            if b in self.splats:  # vector op scalar
                printed = forms['vf'][self.op].format(a, self.splats[b], **kwargs)
                factors = ('vf', self.splats[b], a)
            elif a in self.splats:  # scalar op vector: + and * commute, - and / have reversed forms
                printed = forms['vf_reversed'][self.op].format(b, self.splats[a], **kwargs)
                factors = ('vf', self.splats[a], b)
        if printed is None:
            printed = super().format(a, b, **kwargs)
            factors = ('vv', a, b)
        if self.op == '*':
            self.products[printed] = factors
        return printed

    def _fused(self, a, b, **kwargs):
        fma = self.forms['fma']
        if self.op == '+':
            for acc, product in ((a, b), (b, a)):
                if product in self.products:
                    form, x, y = self.products[product]
                    return fma[('vfmacc', form)].format(acc, x, y, **kwargs)  # acc + x*y
        elif b in self.products:
            form, x, y = self.products[b]
            return fma[('vfnmsac', form)].format(a, x, y, **kwargs)  # a - x*y
        elif a in self.products:
            form, x, y = self.products[a]
            return fma[('vfmsac', form)].format(b, x, y, **kwargs)  # x*y - b
        return None


def get_vector_instruction_set_riscv_our1(data_type='double', instruction_set='rvv.our1'):
    return instruction_set_for(data_type, parse_options(instruction_set))


def instruction_set_for(data_type, options):
    """The templates for options as parse_options returns them; rvv.our2 builds on them with other VLENs too."""
    vlen, lmul = options['vlen'], options['lmul']

    bits = {'double': 64,
            'float': 32,
            'int': 32}

    base_names = {
        '+': 'fadd_vv[0, 1]',
        '-': 'fsub_vv[0, 1]',
        '*': 'fmul_vv[0, 1]',
        '/': 'fdiv_vv[0, 1]',
        'sqrt': 'fsqrt_v[0]',

        'loadU': f'le{bits[data_type]}_v[0]',
        'storeU': f'se{bits[data_type]}_v[0, 1]',
        'maskStoreU': f'se{bits[data_type]}_v[2, 0, 1]',
        'loadS': f'lse{bits[data_type]}_v[0, 1]',
        'storeS': f'sse{bits[data_type]}_v[0, 2, 1]',
        'maskStoreS': f'sse{bits[data_type]}_v[3, 0, 2, 1]',

        'abs': 'fabs_v[0]',
        '==': 'mfeq_vv[0, 1]',
        '!=': 'mfne_vv[0, 1]',
        '<=': 'mfle_vv[0, 1]',
        '<': 'mflt_vv[0, 1]',
        '>=': 'mfge_vv[0, 1]',
        '>': 'mfgt_vv[0, 1]',
        '&': 'mand_mm[0, 1]',
        '|': 'mor_mm[0, 1]',

        'blendv': 'merge_vvm[0, 1, 2]',
        'any': 'cpop_m[0]',
        'all': 'cpop_m[0]',
    }

    result = dict()

    prefix = '__riscv_v'
    m = f'm{lmul}'
    mask_bits = bits[data_type] // lmul  # vboolN_t: N = SEW / LMUL
    suffix = f'_f{bits[data_type]}{m}'

    if vlen is None:  # vector-length agnostic, as rvv
        width = CFunction(f'{prefix}setvlmax_e{bits[data_type]}{m}()', "int")
        intwidth = CFunction(f'{prefix}setvlmax_e{bits["int"]}{m}()', "int")
        result['bytes'] = f'{prefix}setvlmax_e8{m}()'
        vl = '{loop_stop} - {loop_counter}'
        int_vl = f'({vl})*{bits[data_type]//bits["int"]}'
    else:  # vector-length specific: always the full lane count
        width = vlen * lmul // bits[data_type]
        intwidth = vlen * lmul // bits['int']
        result['bytes'] = vlen * lmul // 8
        vl = str(width)
        int_vl = str(intwidth)

    for intrinsic_id, function_shortcut in base_names.items():
        function_shortcut = function_shortcut.strip()
        name = function_shortcut[:function_shortcut.index('[')]
        if name.startswith('mf'):
            suffix2 = suffix + f'_b{mask_bits}'
        elif name.endswith('_mm') or name.endswith('_m'):
            suffix2 = f'_b{mask_bits}'
        elif intrinsic_id.startswith('mask'):
            suffix2 = suffix + '_m'
        else:
            suffix2 = suffix

        arg_string = get_argument_string(function_shortcut, last=vl)

        result[intrinsic_id] = prefix + name + suffix2 + arg_string

    result['width'] = width
    result['intwidth'] = intwidth

    result['makeVecConst'] = f'{prefix}fmv_v_f_f{bits[data_type]}{m}({{0}}, {vl})'
    result['makeVecConstInt'] = f'{prefix}mv_v_x_i{bits["int"]}{m}({{0}}, {int_vl})'
    result['makeVecIndex'] = f'{prefix}macc_vx_i{bits["int"]}{m}({result["makeVecConstInt"]}, {{1}}, ' + \
                             f'{prefix}id_v_i{bits["int"]}{m}({int_vl}), {int_vl})'

    result['storeS'] = result['storeS'].replace('{2}', f'{{2}}*{bits[data_type]//8}')
    result['loadS'] = result['loadS'].replace('{1}', f'{{1}}*{bits[data_type]//8}')
    result['maskStoreS'] = result['maskStoreS'].replace('{2}', f'{{2}}*{bits[data_type]//8}')

    result['+int'] = f"{prefix}add_vv_i{bits['int']}{m}({{0}}, {{1}}, {int_vl})"

    result['float'] = f'vfloat{bits["float"]}{m}_t'
    result['double'] = f'vfloat{bits["double"]}{m}_t'
    result['int'] = f'vint{bits["int"]}{m}_t'
    result['bool'] = f'vbool{mask_bits}_t'

    result['headers'] = ['<riscv_vector.h>', '"riscv_v_helpers.h"']

    result['any'] += ' > 0x0'
    result['all'] += f' == {prefix}setvl_e{bits[data_type]}{m}({vl})'

    result['cachelineSize'] = 'cachelineSize()'
    result['cachelineZero'] = 'cachelineZero((void*) {0})'

    #   ---- Options beyond rvv ----

    if vlen is not None:
        result['headers'].append(f'"rvv_our1_vls{vlen}.h"')  # refuses to compile without zvl<VLEN>b

    if options['prefetch'] is not None:
        result['headers'].append('"rvv_our1_prefetch.h"')
        distance = options['prefetch']
        for load in ('loadU', 'loadS'):
            result[load] = f'(rvv_our1_prefetch_read({{0}}, {distance}), {result[load]})'
        for store in ('storeU', 'storeS', 'maskStoreU', 'maskStoreS'):
            result[store] = f'(rvv_our1_prefetch_write({{0}}, {distance}), {result[store]})'

    if options['vf'] or options['fma']:
        forms = {}
        f = f'_f{bits[data_type]}{m}'
        if options['vf']:
            forms['vf'] = {op: f'{prefix}{stem}_vf{f}({{0}}, {{1}}, {vl})'
                           for op, stem in (('+', 'fadd'), ('-', 'fsub'), ('*', 'fmul'), ('/', 'fdiv'))}
            forms['vf_reversed'] = {op: f'{prefix}{stem}_vf{f}({{0}}, {{1}}, {vl})'
                                    for op, stem in (('+', 'fadd'), ('-', 'frsub'), ('*', 'fmul'), ('/', 'frdiv'))}
        if options['fma']:
            forms['fma'] = {(stem, form): f'__riscv_{stem}_{form}{f}({{0}}, {{1}}, {{2}}, {vl})'
                            for stem in ('vfmacc', 'vfnmsac', 'vfmsac') for form in ('vv', 'vf')}
        splats, products = {}, {}
        result['makeVecConst'] = _Splat(result['makeVecConst'], splats)
        for op in '+-*/':
            result[op] = _Operator(result[op], op, forms, splats, products)

    return result
