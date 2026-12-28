"""Scripts: a small, safe subset of Python that works on the network of the diagram.

The script is parsed with ``ast`` and executed by the interpreter below, never by Python itself: only the
node types, functions and methods listed here exist. There is no import, no attribute access, no file or
network access. Steps, time, text length and list size are limited.
"""
from __future__ import annotations

import ast
import copy
import math
import operator
import re
import time

import pandapower.shortcircuit as sc

from .common import Context, Result, StudyError, plural

MAX_SOURCE, MAX_STEPS, MAX_SECONDS, MAX_ITEMS, MAX_TEXT, MAX_DEPTH, MAX_STUDIES = 30_000, 600_000, 75.0, 200_000, 20_000, 40, 40
KINDS = {'bus': 'bus', 'line': 'line', 'transformer': 'trafo', 'trafo': 'trafo', 'transformer3w': 'trafo3w', 'trafo3w': 'trafo3w', 'load': 'load', 'generator': 'gen', 'gen': 'gen', 'static_generator': 'sgen', 'sgen': 'sgen',
         'external_grid': 'ext_grid', 'ext_grid': 'ext_grid', 'shunt': 'shunt', 'storage': 'storage', 'switch': 'switch', 'motor': 'motor', 'impedance': 'impedance', 'ward': 'ward', 'xward': 'xward'}
BUS_COLUMNS = {'bus', 'from_bus', 'to_bus', 'hv_bus', 'mv_bus', 'lv_bus'}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
METHODS = {list: {'append', 'extend', 'insert', 'pop', 'sort', 'reverse', 'index', 'count', 'copy'}, dict: {'get', 'keys', 'values', 'items', 'pop', 'update', 'copy'}, str: {'split', 'strip', 'lower', 'upper', 'startswith', 'endswith', 'join', 'replace', 'count'}}
SPEC = re.compile(r'[<>^]?[+\- ]?0?\d{0,3},?(\.\d{1,2})?[dfeg%s]?')


class _Problem(Exception):
    """An error in the script, shown with its line number."""


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Function:
    def __init__(self, machine, name, args, defaults, body, scope):
        self.machine, self.name, self.args, self.defaults, self.body, self.scope = machine, name, args, defaults, body, scope

    def __call__(self, *values, **named):
        return self.machine.call_user(self, values, named)


class Machine:
    def __init__(self, functions, constants=None):
        self.functions, self.steps, self.depth = functions, 0, 0
        self.start, self.line = time.monotonic(), 0
        self.globals = dict(constants or {})

    # limits -----------------------------------------------------------------------------

    def tick(self, count=1):
        self.steps += count
        if self.steps > MAX_STEPS:
            raise _Problem('the script takes too many steps; it may contain an endless loop')
        if time.monotonic() - self.start > MAX_SECONDS:
            raise _Problem(f'the script ran longer than {MAX_SECONDS:g} seconds and was stopped')

    def check(self, value):
        """Keep values small; also catches lists that contain themselves."""
        if isinstance(value, str):
            if len(value) > MAX_TEXT:
                raise _Problem('a text became too long')
        elif isinstance(value, int) and not isinstance(value, bool):
            if value.bit_length() > 2048:
                raise _Problem('a number became too large')
        elif isinstance(value, (list, tuple, dict)):
            count, stack = 0, [value]
            while stack:
                item = stack.pop()
                parts = list(item) + list(item.values()) if isinstance(item, dict) else item
                count += len(parts)
                if count > MAX_ITEMS:
                    raise _Problem('a list became too long')
                stack.extend(p for p in parts if isinstance(p, (list, tuple, dict)))
            self.tick(count // 50)
        return value

    # running ----------------------------------------------------------------------------

    def run(self, source):
        if len(source) > MAX_SOURCE:
            raise StudyError(f'The script is longer than {MAX_SOURCE} characters.')
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise StudyError(f'Line {exc.lineno}: this is not valid ({exc.msg}).')
        except (ValueError, RecursionError, MemoryError):
            raise StudyError('The script cannot be read.')
        try:
            self.block(tree.body, self.globals)
        except (_Break, _Continue):
            raise StudyError(f'Line {self.line}: break and continue work only inside a loop.')
        except _Return:
            raise StudyError(f'Line {self.line}: return works only inside a function.')
        except (_Problem, StudyError) as exc:
            raise StudyError(f'Line {self.line}: {exc}')
        except RecursionError:
            raise StudyError(f'Line {self.line}: the expression is nested too deeply.')
        except ZeroDivisionError:
            raise StudyError(f'Line {self.line}: division by zero.')
        except KeyError as exc:
            raise StudyError(f'Line {self.line}: {exc} is not in the dictionary.')
        except (TypeError, ValueError, IndexError, OverflowError, AttributeError) as exc:
            raise StudyError(f'Line {self.line}: {exc}.')

    def block(self, statements, scope):
        for s in statements:
            self.line = s.lineno
            self.tick()
            method = getattr(self, 'do_' + type(s).__name__, None)
            if method is None:
                raise _Problem(f"'{type(s).__name__.lower()}' is not available in scripts")
            method(s, scope)

    def do_Expr(self, s, scope):
        self.value(s.value, scope)

    def do_Pass(self, s, scope):
        pass

    def do_Break(self, s, scope):
        raise _Break

    def do_Continue(self, s, scope):
        raise _Continue

    def do_Return(self, s, scope):
        raise _Return(self.value(s.value, scope) if s.value else None)

    def do_Assign(self, s, scope):
        value = self.value(s.value, scope)
        for target in s.targets:
            self.assign(target, value, scope)

    def do_AugAssign(self, s, scope):
        self.assign(s.target, self.binary(type(s.op), self.value(s.target, scope, load=True), self.value(s.value, scope)), scope)

    def do_If(self, s, scope):
        self.block(s.body if self.value(s.test, scope) else s.orelse, scope)

    def do_While(self, s, scope):
        while self.value(s.test, scope):
            self.tick()
            try:
                self.block(s.body, scope)
            except _Break:
                return
            except _Continue:
                continue
        self.block(s.orelse, scope)

    def do_For(self, s, scope):
        for item in self.iterate(self.value(s.iter, scope)):
            self.tick()
            self.assign(s.target, item, scope)
            try:
                self.block(s.body, scope)
            except _Break:
                return
            except _Continue:
                continue
        self.block(s.orelse, scope)

    def do_FunctionDef(self, s, scope):
        a = s.args
        if s.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
            raise _Problem('functions take plain arguments only')
        self.name_allowed(s.name)
        scope[s.name] = _Function(self, s.name, [x.arg for x in a.args], [self.value(d, scope) for d in a.defaults], s.body, scope)

    def call_user(self, f, values, named):
        self.tick()
        if self.depth >= MAX_DEPTH:
            raise _Problem(f"'{f.name}' calls itself too often")
        local = dict(zip(f.args[len(f.args) - len(f.defaults):], f.defaults))
        if len(values) > len(f.args) or any(k not in f.args for k in named):
            raise _Problem(f"'{f.name}' takes {plural(len(f.args), 'argument')}: {', '.join(f.args)}")
        local.update(zip(f.args, values))
        local.update(named)
        missing = [a for a in f.args if a not in local]
        if missing:
            raise _Problem(f"'{f.name}' needs a value for {', '.join(missing)}")
        self.depth += 1
        try:
            if isinstance(f.body, ast.AST):
                return self.value(f.body, _Scope(local, f.scope))
            try:
                self.block(f.body, _Scope(local, f.scope))
            except _Return as r:
                return r.value
            return None
        finally:
            self.depth -= 1

    def name_allowed(self, name):
        if name.startswith('__'):
            raise _Problem(f"'{name}' cannot be used as a name")

    def assign(self, target, value, scope):
        if isinstance(target, ast.Name):
            self.name_allowed(target.id)
            scope[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            values = list(self.iterate(value))
            if len(values) != len(target.elts) or any(isinstance(t, ast.Starred) for t in target.elts):
                raise _Problem(f'{len(target.elts)} names for {plural(len(values), "value")}')
            for t, v in zip(target.elts, values):
                self.assign(t, v, scope)
        elif isinstance(target, ast.Subscript):
            box = self.value(target.value, scope)
            if not isinstance(box, (list, dict)) or isinstance(target.slice, ast.Slice):
                raise _Problem('only an entry of a list or dictionary can be set')
            self.check(value)
            box[self.value(target.slice, scope)] = value
            if len(box) > MAX_ITEMS:
                raise _Problem('a list became too long')
        else:
            raise _Problem('use change(kind, name, column, value) to change the network')

    def iterate(self, value):
        if isinstance(value, (list, tuple, str, dict, range)) or type(value).__name__ in ('dict_items', 'dict_keys', 'dict_values', 'zip', 'enumerate', 'list_reverseiterator', 'reversed', 'range_iterator', 'generator'):
            return value
        raise _Problem('this value cannot be gone through one by one')

    # expressions ------------------------------------------------------------------------

    def value(self, e, scope, load=False):
        self.tick()
        method = getattr(self, 'ex_' + type(e).__name__, None)
        if method is None:
            raise _Problem(f"'{type(e).__name__}' is not available in scripts")
        return method(e, scope)

    def ex_Constant(self, e, scope):
        if not isinstance(e.value, (int, float, str, bool, type(None))):
            raise _Problem('only numbers, texts, True, False and None are possible')
        return self.check(e.value)

    def ex_Name(self, e, scope):
        if e.id in scope:
            return scope[e.id]
        if e.id in self.functions:
            return self.functions[e.id]
        raise _Problem(f"'{e.id}' is not known")

    def ex_List(self, e, scope):
        return self.check([self.value(x, scope) for x in e.elts])

    def ex_Tuple(self, e, scope):
        return self.check(tuple(self.value(x, scope) for x in e.elts))

    def ex_Dict(self, e, scope):
        if any(k is None for k in e.keys):
            raise _Problem('** is not available in scripts')
        return self.check({self.value(k, scope): self.value(v, scope) for k, v in zip(e.keys, e.values)})

    def ex_BinOp(self, e, scope):
        return self.binary(type(e.op), self.value(e.left, scope), self.value(e.right, scope))

    def binary(self, op, a, b):
        if op not in BINARY:
            raise _Problem('this operator is not available in scripts')
        if op is ast.Mult:
            for box, n in ((a, b), (b, a)):
                if isinstance(box, (str, list, tuple)) and isinstance(n, int) and len(box) * max(n, 0) > (MAX_TEXT if isinstance(box, str) else MAX_ITEMS):
                    raise _Problem('a list or text became too long')
        if op is ast.Pow:
            a = float(a) if isinstance(a, int) and isinstance(b, int) and (abs(b) > 64 or abs(a) > 1e9) else a
        if op is ast.Mod and isinstance(a, str):
            raise _Problem('use f"{value:.2f}" to write numbers into a text')
        out = BINARY[op](a, b)
        if isinstance(out, complex):
            raise _Problem('the root of a negative number')
        return self.check(out)

    def ex_UnaryOp(self, e, scope):
        value = self.value(e.operand, scope)
        if isinstance(e.op, ast.Not):
            return not value
        if isinstance(e.op, ast.USub):
            return -value
        if isinstance(e.op, ast.UAdd):
            return +value
        raise _Problem('this operator is not available in scripts')

    def ex_BoolOp(self, e, scope):
        value = None
        for part in e.values:
            value = self.value(part, scope)
            if bool(value) != isinstance(e.op, ast.And):
                break
        return value

    def ex_Compare(self, e, scope):
        left = self.check(self.value(e.left, scope))
        for op, right in zip(e.ops, e.comparators):
            right = self.check(self.value(right, scope))
            if not COMPARE[type(op)](left, right):
                return False
            left = right
        return True

    def ex_IfExp(self, e, scope):
        return self.value(e.body if self.value(e.test, scope) else e.orelse, scope)

    def ex_Lambda(self, e, scope):
        a = e.args
        if a.vararg or a.kwarg or a.kwonlyargs:
            raise _Problem('functions take plain arguments only')
        return _Function(self, 'lambda', [x.arg for x in a.args], [self.value(d, scope) for d in a.defaults], e.body, scope)

    def ex_Subscript(self, e, scope):
        box = self.value(e.value, scope)
        if not isinstance(box, (list, tuple, dict, str)):
            raise _Problem('only lists, dictionaries and texts have entries')
        if isinstance(e.slice, ast.Slice):
            parts = [None if p is None else self.value(p, scope) for p in (e.slice.lower, e.slice.upper, e.slice.step)]
            return box[slice(*parts)]
        return box[self.value(e.slice, scope)]

    def _loop(self, generators, scope, produce):
        first, rest = generators[0], generators[1:]
        for item in self.iterate(self.value(first.iter, scope)):
            self.tick()
            self.assign(first.target, item, scope)
            if all(self.value(c, scope) for c in first.ifs):
                if rest:
                    self._loop(rest, scope, produce)
                else:
                    produce(scope)

    def ex_ListComp(self, e, scope):
        out = []
        self._loop(e.generators, _Scope({}, scope), lambda s: out.append(self.value(e.elt, s)))
        return self.check(out)

    ex_GeneratorExp = ex_ListComp

    def ex_DictComp(self, e, scope):
        out = {}

        def add(s):
            out[self.value(e.key, s)] = self.value(e.value, s)
        self._loop(e.generators, _Scope({}, scope), add)
        return self.check(out)

    def ex_JoinedStr(self, e, scope):
        out = []
        for part in e.values:
            if isinstance(part, ast.Constant):
                out.append(part.value)
                continue
            value = self.value(part.value, scope)
            spec = '' if part.format_spec is None else self.ex_JoinedStr(part.format_spec, scope)
            if spec:
                if not SPEC.fullmatch(spec) or not isinstance(value, (int, float, str)):
                    raise _Problem(f"the format '{spec}' is not possible for this value")
                out.append(format(value, spec))
            else:
                out.append(text(value))
        return self.check(''.join(out))

    def ex_Call(self, e, scope):
        if any(isinstance(a, ast.Starred) for a in e.args) or any(k.arg is None for k in e.keywords):
            raise _Problem('* and ** are not available in scripts')
        if isinstance(e.func, ast.Attribute):
            box, name = self.value(e.func.value, scope), e.func.attr
            if name not in METHODS.get(type(box), ()):
                raise _Problem(f"'.{name}' is not available here")
            args = [self.check(self.value(a, scope)) for a in e.args]
            named = {k.arg: self.value(k.value, scope) for k in e.keywords}
            if isinstance(box, str) and name == 'replace' and (len(box) + 1) * (len(args[1]) + 1 if len(args) > 1 else 1) > 100 * MAX_TEXT or name == 'join' and sum(len(x) + len(box) for x in self.iterate(args[0])) > MAX_TEXT:
                raise _Problem('a text became too long')
            self.line = e.lineno
            out = getattr(box, name)(*args, **named)
            if isinstance(box, (list, dict)) and len(box) > MAX_ITEMS:
                raise _Problem('a list became too long')
            return self.check(out) if isinstance(out, (list, str)) else (list(out) if type(out).__name__.startswith('dict_') else out)
        f = self.value(e.func, scope)
        if not isinstance(f, _Function) and not any(f is g for g in self.functions.values()):
            name = getattr(e.func, 'id', 'this')
            raise _Problem(f"'{name}' is not a function" + ('; the script gave this name a value' if name in self.functions else ''))
        args = [self.value(a, scope) for a in e.args]
        named = {k.arg: self.value(k.value, scope) for k in e.keywords}
        self.line = e.lineno
        out = f(*args, **named)
        return out if isinstance(f, _Function) else self.check(out)


class _Scope(dict):
    """Names of a function; reading falls back to the scope around it."""

    def __init__(self, own, parent):
        super().__init__(own)
        self.parent = parent

    def __contains__(self, name):
        return dict.__contains__(self, name) or name in self.parent

    def __missing__(self, name):
        return self.parent[name]


def text(value, room=4000):
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        return f'{value:.6g}'
    if isinstance(value, (list, tuple, dict)):
        parts, used = [], 0
        for item in (value.items() if isinstance(value, dict) else value):
            part = f'{text(item[0], 200)}: {text(item[1], 400)}' if isinstance(value, dict) else text(item, 400)
            used += len(part) + 2
            if used > room:
                parts.append('...')
                break
            parts.append(part)
        return ('{' + ', '.join(parts) + '}') if isinstance(value, dict) else '[' + ', '.join(parts) + ']'
    return 'function' if callable(value) else str(value)


class _Network:
    """The functions a script can call."""

    def __init__(self, ctx, result):
        self.ctx, self.result, self.start = ctx, result, copy.deepcopy(ctx.net)
        self.log, self.solved, self.studies, self.flows, self.outputs = [], False, 0, 0, 0
        self.machine = None

    def _table(self, kind):
        table = KINDS.get(str(kind).lower())
        if table is None:
            raise _Problem(f"there is no kind '{kind}'. Kinds: bus, line, transformer, transformer3w, load, generator, static_generator, external_grid, shunt, storage, switch, motor")
        return table

    def _row(self, kind, name):
        table = self._table(kind)
        i = self.ctx.find(table, name)
        if i is None:
            raise _Problem(f"there is no {kind} '{name}'")
        return table, i

    def elements(self, kind):
        table = self._table(kind)
        return [self.ctx.name(table, i) for i in self.ctx.net[table].index]

    def get(self, kind, name, column):
        table, i = self._row(kind, name)
        if column not in self.ctx.net[table].columns:
            raise _Problem(f"a {kind} has no '{column}'. It has: {', '.join(self.ctx.net[table].columns[:40])}")
        return self._plain(self.ctx.net[table].at[i, column], column)

    def _plain(self, value, column=''):
        if column in BUS_COLUMNS:
            return self.ctx.name('bus', int(value))
        if isinstance(value, str) or value is None:
            return value
        if type(value).__name__ in ('bool', 'bool_'):
            return bool(value)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        return None if math.isnan(number) else (int(number) if number.is_integer() and 'int' in type(value).__name__ else number)

    def change(self, kind, name, column, value):
        table, i = self._row(kind, name)
        df = self.ctx.net[table]
        if column not in df.columns:
            raise _Problem(f"a {kind} has no '{column}'. It has: {', '.join(df.columns[:40])}")
        if column in BUS_COLUMNS:
            value = self.ctx.find('bus', value)
            if value is None:
                raise _Problem('there is no such bus')
        elif df[column].dtype == bool:
            value = bool(value)
        elif df[column].dtype.kind in 'fiu':
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise _Problem(f"'{column}' needs a number")
            if df[column].dtype.kind in 'iu' and float(value) != int(value):
                df[column] = df[column].astype(float)
        elif not isinstance(value, (str, int, float, bool, type(None))):
            raise _Problem(f"'{column}' needs a number or a text")
        df.at[i, column] = value
        self.solved = False

    def reset(self):
        self.ctx.net = copy.deepcopy(self.start)
        self.solved = False

    def load_flow(self):
        self.machine.tick(200)
        self.flows += 1
        self.solved = bool(self.ctx.try_solve())
        return self.solved

    def res(self, kind, name, column):
        table, i = self._row(kind, name)
        if not self.solved and not self.load_flow():
            raise _Problem('the load flow does not converge')
        df = self.ctx.net[f'res_{table}']
        if column not in df.columns:
            raise _Problem(f"there is no result '{column}'. Results: {', '.join(df.columns)}")
        return self._plain(df.at[i, column])

    def voltage(self, bus):
        return self.res('bus', bus, 'vm_pu')

    def loading(self, name):
        for kind in ('line', 'trafo', 'trafo3w'):
            if self.ctx.find(kind, name) is not None:
                return self.res(kind, name, 'loading_percent')
        raise _Problem(f"there is no line or transformer '{name}'")

    def _solution(self):
        if not self.solved and not self.load_flow():
            raise _Problem('the load flow does not converge')
        return self.ctx.net

    def losses(self):
        self._solution()
        return float(self.ctx.losses_mw())

    def lowest_voltage(self):
        return float(self._solution().res_bus.vm_pu.min())

    def highest_voltage(self):
        return float(self._solution().res_bus.vm_pu.max())

    def highest_loading(self):
        net = self._solution()
        return max((float(net[f'res_{t}'].loading_percent.max()) for t in ('line', 'trafo', 'trafo3w') if len(net[t])), default=0.0)

    def short_circuit(self, bus, fault='3ph', case='max'):
        """Ik'' in kA at a bus (IEC 60909)."""
        self.machine.tick(500)
        _table, i = self._row('bus', bus)
        if fault not in ('3ph', '2ph', '1ph') or case not in ('max', 'min'):
            raise _Problem("the fault is '3ph', '2ph' or '1ph' and the case 'max' or 'min'")
        work = Context(copy.deepcopy(self.ctx.net), {}, self.ctx.in_data)
        work.short_circuit_defaults()
        try:
            sc.calc_sc(work.net, bus=i, fault=fault, case=case, ip=False, ith=False)
        except Exception as exc:
            raise _Problem(f'the short circuit cannot be calculated ({exc})')
        return float(work.net.res_bus_sc.ikss_ka.at[i])

    def study(self, name, **settings):
        """Any other network study with its settings; returns its result as dictionaries and lists."""
        from . import STUDIES, clean
        import importlib
        if name not in STUDIES or name == 'script':
            raise _Problem(f"there is no study '{name}'. Studies: {', '.join(k for k in STUDIES if k != 'script')}")
        self.studies += 1
        if self.studies > MAX_STUDIES:
            raise _Problem(f'a script can run {MAX_STUDIES} studies')
        module = importlib.import_module('.' + STUDIES[name][0], __package__)
        out = clean(module.run(Context(copy.deepcopy(self.ctx.net), {**settings, 'study': name}, self.ctx.in_data)))
        self.machine.tick(500)
        for key in ('files', 'overlay'):
            out.pop(key, None)
        return out

    def show(self, *values):
        if len(self.log) >= 2000:
            raise _Problem('the script shows more than 2000 lines')
        self.log.append(' '.join(text(v) for v in values))

    def _output(self):
        self.outputs += 1
        if self.outputs > 40:
            raise _Problem('a script can make 40 tables and charts')

    def table(self, title, rows, columns=None):
        """Rows are lists, or dictionaries with the column names as keys."""
        self._output()
        rows = list(rows)[:5000]
        if not rows:
            return
        if isinstance(rows[0], dict):
            columns = [str(c) for c in (columns or rows[0])]
            rows = [[r.get(c) for c in columns] for r in rows]
        else:
            rows = [list(r) if isinstance(r, (list, tuple)) else [r] for r in rows]
            columns = [str(c) for c in (columns or [f'Column {k + 1}' for k in range(max(len(r) for r in rows))])]

        def cell(v):
            return v if isinstance(v, (int, float, str)) and not isinstance(v, bool) else ('' if v is None else text(v))
        keys = [f'c{k}' for k in range(len(columns))]
        numeric = [all(isinstance(r[k], (int, float)) or r[k] is None for r in rows if k < len(r)) for k in range(len(columns))]
        self.result.table(text(title), [(k, c, 4) if n else (k, c) for k, c, n in zip(keys, columns, numeric)], [dict(zip(keys, (cell(v) for v in r))) for r in rows])

    def chart(self, title, x, y, x_label='', y_label='', kind='line'):
        """``y`` is one list, or a dictionary of lists: one line for every entry."""
        self._output()
        x = [float(v) if isinstance(v, (int, float)) else text(v) for v in x]
        series = y if isinstance(y, dict) else {'': y}
        if kind not in ('line', 'bar', 'scatter', 'step'):
            raise _Problem("the kind of a chart is 'line', 'bar', 'scatter' or 'step'")
        made = []
        for name, values in series.items():
            values = list(values)
            if len(values) != len(x):
                raise _Problem(f'the chart has {len(x)} x values but {len(values)} y values')
            made.append({'name': text(name), 'x': x, 'y': [None if v is None else float(v) for v in values]})
        self.result.chart(text(title), made, text(x_label), text(y_label), kind=kind)

    def mark(self, kind, name, label, tone='info'):
        """A label on the diagram."""
        table, i = self._row(kind, name)
        self.result.overlay(self.ctx.ref(table, i), text(label)[:200], tone if tone in ('good', 'bad', 'warn', 'info') else 'info')


def _range(*args):
    out = range(*args)
    if len(out) > MAX_ITEMS:
        raise _Problem('the range is too long')
    return out


def _sum(values, start=0):
    for v in values:
        if not isinstance(v, (int, float)):
            raise _Problem('only numbers can be summed up')
        start += v
    return start


def _listed(f):
    return lambda *a, **k: list(f(*a, **k))


def run(ctx):
    source = ctx.text('script', '')
    if not source.strip():
        raise StudyError('The script is empty.')
    ctx.fix_converters()
    result = Result('Script')
    api = _Network(ctx, result)
    machine = None

    def as_text(value=''):
        return text(value)
    functions = {'abs': abs, 'min': min, 'max': max, 'sum': _sum, 'round': round, 'len': len, 'range': _range, 'sorted': sorted, 'enumerate': _listed(enumerate), 'zip': _listed(zip), 'reversed': _listed(reversed), 'int': int, 'float': float, 'str': as_text, 'bool': bool, 'list': _listed(list), 'dict': dict, 'any': any, 'all': all,
                 'sqrt': math.sqrt, 'exp': math.exp, 'log': math.log, 'log10': math.log10, 'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'atan2': math.atan2, 'hypot': math.hypot, 'radians': math.radians, 'degrees': math.degrees, 'floor': math.floor, 'ceil': math.ceil,
                 'elements': api.elements, 'get': api.get, 'change': api.change, 'reset': api.reset, 'load_flow': api.load_flow, 'result': api.res, 'voltage': api.voltage, 'loading': api.loading, 'losses': api.losses, 'lowest_voltage': api.lowest_voltage, 'highest_voltage': api.highest_voltage,
                 'highest_loading': api.highest_loading, 'short_circuit': api.short_circuit, 'study': api.study, 'show': api.show, 'print': api.show, 'table': api.table, 'chart': api.chart, 'mark': api.mark}
    machine = api.machine = Machine(functions, {'pi': math.pi})
    machine.run(source)
    made = plural(len(result.data['tables']), 'table') + ' and ' + plural(len(result.data['charts']), 'chart')
    result.verdict('good', f'The script finished. It ran {plural(api.flows, "load flow")} and made {made}.', '' if api.log or api.outputs else 'It showed nothing: use show(...), table(...) or chart(...).')
    if api.log:
        result.data['tables'].insert(0, {'title': 'Messages', 'columns': [{'key': 'text', 'label': 'Text'}], 'rows': [{'text': t} for t in api.log], 'note': ''})
    result.note('The diagram itself is not changed by a script.')
    return result.done(log=api.log, steps=machine.steps)


