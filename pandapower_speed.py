# -*- coding: utf-8 -*-
"""pandapower, faster and with the same results: creating elements and preparing load flows.

Every study builds its pandapower network from the diagram, one ``pp.create_*`` call per element.
pandapower 3.3 writes a new row cell by cell (``DataFrame.at``) and then converts the columns back to
their dtypes one by one, which takes 6 to 10 ms per transformer: 11 of the 12 seconds of a load flow
of the 2224-bus GB network, and more than half of the time of an ordinary study.

``install()`` replaces private helpers of pandapower. In ``pandapower.create``:

* ``_set_entries`` appends the row to the numpy blocks of the table (all columns of one dtype together), or column by
  column where one changes its dtype, and puts them back in one step;
* ``_check_branch_element`` looks its two buses up in the index instead of making a set of all buses for every branch
  (a third of the time of an import with 7,000 buses);
* ``_set_value_if_not_nan`` writes a number into the new row directly when the column already has that dtype.

In ``pandapower.run``:

* ``_init_runpp_options`` gets the start voltage of ``init="auto"``, the mean setpoint of the voltage
  sources, from numpy. pandapower finds it with six ``DataFrame.query`` calls in every load flow, a fifth of
  the time of the studies that solve a plant hundreds of times.

Only plain cases take the fast path (numpy and Int64 columns; numbers, booleans, strings and None as values).
Everything else goes to pandapower's own function, and so does everything when the installed pandas or
pandapower is not one this was checked with. ``verify=True`` runs both on every call and raises when
the tables differ in a value, a dtype, the column order or the index; samples/test_pandapower_speed.py
does that for the networks of the test fixtures and of pandapower.
"""
import ast
import importlib
import inspect
import pkgutil
import sys

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

_FLOAT = np.dtype('float64')
_BOOL = np.dtype('bool')
_OBJECT = np.dtype('object')

_original = {}
counts = {'fast': 0, 'original': 0}


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _is_whole(value):
    """A number that survives float64 and back, the way pandas takes integer columns when a row is added."""
    if not _is_number(value):
        return False
    return 0 <= value < 2 ** 31 and float(value).is_integer()


def _appended(column, value, given):
    """The column (an array) with one more row, or None when pandapower has to do it.

    ``given``: the row has a value for this column. Otherwise the new cell is empty and pandas widens
    the column to hold it: integers become float64 and booleans become objects.
    """
    dtype = column.dtype
    n = len(column)
    if type(dtype) is pd.Int64Dtype:
        # Nullable integers (the references to characteristics): an empty cell is <NA>
        filled = given and value is not None
        if filled and not _is_int(value):
            return None
        data = np.ones(n + 1, dtype=column._data.dtype)
        data[:n] = column._data
        mask = np.ones(n + 1, dtype=bool)
        mask[:n] = column._mask
        if filled:
            data[n] = value
            mask[n] = False
        return type(column)(data, mask)
    if not isinstance(dtype, np.dtype):
        return None
    values = column
    if dtype == _FLOAT:
        if given and not (value is None or _is_number(value)):
            return None
        out = np.empty(n + 1, dtype=_FLOAT)
        out[:n] = values
        out[n] = value if given and value is not None else np.nan
        return out
    if dtype == _OBJECT:
        # A list, dict or array as a value has its own rules in DataFrame.at
        if given and not (value is None or isinstance(value, (str, bool, np.bool_)) or _is_number(value)):
            return None
        out = np.empty(n + 1, dtype=_OBJECT)
        out[:n] = values
        out[n] = value if given else np.nan
        return out
    if dtype == _BOOL:
        if given and not isinstance(value, (bool, np.bool_)):
            return None
        out = np.empty(n + 1, dtype=_BOOL if given else _OBJECT)
        out[:n] = values
        out[n] = value if given else np.nan
        return out
    if dtype.kind in 'iu':
        if given:
            if not _is_whole(value):
                return None
            out = np.empty(n + 1, dtype=dtype)
            out[:n] = values
            out[n] = value
            return out
        out = np.empty(n + 1, dtype=_FLOAT)
        out[:n] = values
        out[n] = np.nan
        return out
    return None


def _column_arrays(df):
    """The columns as arrays of their own type, without a Series around each."""
    arrays = [None] * len(df.columns)
    for block in df._mgr.blocks:
        values = block.values
        for i, position in enumerate(block.mgr_locs.as_array):
            arrays[position] = values if values.ndim == 1 else values[i]
    return arrays


def _row_appended(df, index, entries):
    """The columns of the table with the new row, as arrays, or None when pandapower has to do it."""
    if not _is_int(index) or not isinstance(df.columns, pd.Index) or not df.columns.is_unique:
        return None
    if isinstance(df.index, pd.MultiIndex) or df.index.dtype.kind not in 'iu' or index in df.index:
        return None
    # The first cell pandas sets decides how the row is added; for a column the table does not have yet
    # it adds the column first
    if next(iter(entries), None) not in df.columns:
        return None
    arrays = []
    for name, column in zip(df.columns, _column_arrays(df)):
        new = _appended(column, entries.get(name), name in entries)
        if new is None:
            return None
        arrays.append(new)
    return arrays


_MISSING = object()
_filled_later = {}


def _columns_filled_later(frame, table):
    """{column: value} of the boolean columns that a create function of pandapower fills in any case right after it
    has added the row (``_set_value_if_not_nan(net, index, value, "oltc", "trafo", dtype=bool_, default_val=False)``),
    or without a default from an argument that is a boolean. ``frame``: the running create function.

    An empty cell would turn such a column into objects for a moment and back, a third of the time of a transformer.
    Read from the source of the function: only calls that no condition can skip count.
    """
    code = frame.f_code
    found = _filled_later.get(code)
    if found is None:
        found = _filled_later[code] = {}
        try:
            lines, first = inspect.getsourcelines(code)
            body = ast.parse(''.join(lines)).body[0].body
        except (OSError, TypeError, SyntaxError, IndexError):
            body = []
        added = False
        for statement in body:
            call = statement.value if isinstance(statement, ast.Expr) else None
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                if added and any(isinstance(node, ast.Return) for node in ast.walk(statement)):
                    break
                continue
            if call.func.id == '_set_entries':
                added = True
            elif added and call.func.id == '_set_value_if_not_nan' and len(call.args) >= 5:
                names = call.args[3:5]
                given = {k.arg: k.value for k in call.keywords}
                default = given.get('default_val')
                if all(isinstance(n, ast.Constant) for n in names) and getattr(given.get('dtype'), 'id', '') == 'bool_':
                    if isinstance(default, ast.Constant) and isinstance(default.value, bool):
                        found[(names[1].value, names[0].value)] = default.value
                    elif default is None and isinstance(call.args[2], ast.Name):
                        found[(names[1].value, names[0].value)] = call.args[2].id
    values = {}
    for (name, column), value in found.items():
        if name == table:
            if isinstance(value, str):
                value = frame.f_locals.get(value)
                if not isinstance(value, bool):
                    continue
            values[column] = value
    return values


def _blocks_with_row(df, index, entries, later):
    """The blocks of the table (its columns of one dtype together) with the new row; None when a column would change its
    dtype, or when pandapower has to do it (as in _row_appended). ``later``: see _columns_filled_later."""
    old = df.index
    if type(old) is not pd.Index or old.dtype.kind != 'i' or not _is_int(index) or not df.columns.is_unique:
        return None
    labels = old.to_numpy()
    n = len(labels)
    if not n or (labels == index).any():
        return None
    names = df.columns.tolist()
    if next(iter(entries), None) not in names:
        return None
    blocks = []
    for block in df._mgr.blocks:
        values = block.values
        positions = block.mgr_locs.as_array.tolist()
        if values.ndim == 1:
            name = names[positions[0]]
            grown = _appended(values, entries.get(name), name in entries)
            if grown is None:
                return None
            blocks.append(block.make_block_same_class(grown))
            continue
        dtype = values.dtype
        row = [entries.get(names[position], _MISSING) for position in positions]
        if dtype == _FLOAT:
            for i, value in enumerate(row):
                if value is _MISSING or value is None:
                    row[i] = np.nan
                elif not _is_number(value):
                    return None
        elif dtype == _OBJECT:
            for i, value in enumerate(row):
                if value is _MISSING:
                    row[i] = np.nan
                elif not (value is None or isinstance(value, (str, bool, np.bool_)) or _is_number(value)):
                    return None
        elif dtype == _BOOL:
            for i, value in enumerate(row):
                if value is _MISSING:
                    row[i] = value = later.get(names[positions[i]])
                if not isinstance(value, (bool, np.bool_)):
                    return None
        elif dtype.kind not in 'iu' or not all(value is not _MISSING and _is_whole(value) for value in row):
            return None
        grown = np.empty((len(positions), n + 1), dtype=dtype)
        grown[:, :n] = values
        for i, value in enumerate(row):     # one by one: a list of mixed objects would become an array of strings
            grown[i, n] = value
        blocks.append(block.make_block_same_class(grown))
    labels = np.append(labels, index).astype(old.dtype, copy=False)
    return blocks, pd.Index(labels, dtype=old.dtype, name=old.name)


def _fast_set_entries(net, table, index, preserve_dtypes=True, entries=None, frame=None):
    if entries is None:
        return
    df = net[table]
    grown = None
    if preserve_dtypes and type(df) is pd.DataFrame:
        grown = _blocks_with_row(df, index, entries, _columns_filled_later(frame or sys._getframe(1), table))
    if grown is not None:
        counts['fast'] += 1
        columns = df.columns
        df._mgr = type(df._mgr)(tuple(grown[0]), [columns, grown[1]], verify_integrity=False)
        df._clear_item_cache()
        for name, value in entries.items():
            if name not in columns:
                df.at[index, name] = value
        return
    arrays = _row_appended(df, index, entries) if preserve_dtypes and type(df) is pd.DataFrame else None
    if arrays is None:
        counts['original'] += 1
        _original['_set_entries'](net, table, index, preserve_dtypes, entries=entries)
        return
    counts['fast'] += 1
    columns = df.columns
    # The arrays have the right types and lengths already: skip the checks of pd.DataFrame(dict)
    grown = pd.DataFrame._from_arrays(
        arrays, columns=columns, index=df.index.insert(len(df.index), index), verify_integrity=False)
    # In place, as DataFrame.at does it: callers may hold a reference to the table
    df._mgr = grown._mgr
    df._clear_item_cache()
    # Columns the table did not have: pandas chooses their dtype
    for name, value in entries.items():
        if name not in columns:
            df.at[index, name] = value


def is_string_array(values):
    return len(values) == 0 or infer_dtype(values, skipna=False) == 'string'


def _cell_written(df, index, column, value, dtype, default_val):
    """Writes a plain value into a column that has the wanted dtype already, as df.at does. False: not done."""
    manager = df._mgr
    position = df.columns.get_loc(column)
    if not isinstance(position, int):
        return False
    block = manager.blocks[manager.blknos[position]]
    values = block.values
    if values.ndim != 2:
        return False
    text = dtype is str and values.dtype == _OBJECT
    if not text and values.dtype != dtype:
        return False
    if text:
        # pandapower converts the whole column to strings each time; the rows before are strings already
        if not isinstance(value, str):
            return False
    elif value is None or (isinstance(value, float) and value != value):
        value = default_val
        if value is None or (isinstance(value, float) and value != value):
            return True         # nothing given, no default: the cell stays as it is
    if values.dtype == _FLOAT:
        if not _is_number(value):
            return False
    elif values.dtype == _BOOL:
        if not isinstance(value, (bool, np.bool_)):
            return False
    elif values.dtype != _OBJECT or not isinstance(value, str):
        return False
    labels = df.index.to_numpy()
    if not len(labels) or labels[-1] != index:      # pandapower fills the row it has just added
        return False
    cells = values[manager.blklocs[position]]
    if text and not is_string_array(cells[:-1]):
        return False
    cells[len(labels) - 1] = value
    df._clear_item_cache()
    return True


def _fast_set_value_if_not_nan(net, index, value, column, element_type, dtype=np.float64, default_val=np.nan):
    utils = _original['module']
    df = net[element_type]
    column_exists = column in df.columns
    # Most optional parameters are not given and have no column either
    if not column_exists and (value is None or value is np.nan):
        return
    if column_exists and type(df) is pd.DataFrame and _cell_written(df, index, column, value, dtype, default_val):
        return
    if utils._not_nan(value):
        if not column_exists:
            df.loc[:, column] = pd.Series(data=default_val, index=df.index)
        if df[column].dtype != dtype:
            utils._try_astype(df, column, dtype)
        df.at[index, column] = value
    elif column_exists:
        if utils._not_nan(default_val):
            df.at[index, column] = default_val
        if df[column].dtype != dtype:
            utils._try_astype(df, column, dtype)


def _fast_check_branch_element(net, element_name, index, from_node, to_node, node_name='bus', plural='es'):
    if node_name in net:
        nodes = net[node_name].index
        if _is_int(from_node) and _is_int(to_node) and from_node in nodes and to_node in nodes:
            return
    _original['_check_branch_element'](net, element_name, index, from_node, to_node, node_name, plural)


def _auto_start_voltage(net):
    """Mean voltage setpoint of the external grids, generators and slack converters in service, or None."""
    total, count = 0.0, 0
    for table, column in (('ext_grid', 'vm_pu'), ('gen', 'vm_pu'), ('vsc', 'control_value_ac')):
        df = net[table]
        active = df['in_service'].to_numpy()
        if active.dtype != _BOOL:
            return None
        if table == 'vsc':
            active = active & (df['control_mode_ac'].to_numpy() == 'slack')
        total = total + df[column].to_numpy()[active].sum()
        count += int(active.sum())
    return total / count if count else None


def _fast_init_runpp_options(net, algorithm, calculate_voltage_angles, init, *args, **kwargs):
    asked = kwargs.get('init_vm_pu')
    if init == 'auto' and (asked is None or (isinstance(asked, str) and asked == 'auto')) \
            and not getattr(net, 'user_pf_options', None):
        voltage = _auto_start_voltage(net)
        if voltage is not None:
            kwargs['init_vm_pu'] = voltage
    return _original['_init_runpp_options'](net, algorithm, calculate_voltage_angles, init, *args, **kwargs)


def _checked(name, fast):
    """Runs pandapower's function on a copy of the table and compares."""
    original = _original[name]
    position = {'_set_entries': 0, '_set_value_if_not_nan': 3}[name]

    def both(net, *args, **kwargs):
        table = args[position] if len(args) > position else kwargs['table' if position == 0 else 'element_type']
        before = net[table]
        reference = {table: before.copy(deep=True)}
        original(reference, *args, **kwargs)
        later = {}
        if position == 0:
            frame = sys._getframe(1)
            later = {c: d for c, d in _columns_filled_later(frame, table).items() if c not in kwargs.get('entries', {})}
            fast(net, *args, **kwargs, frame=frame)
        else:
            fast(net, *args, **kwargs)
        assert net[table] is before, f'{name}({table}): the table was replaced'
        for column, default in later.items():       # as they are once the create function has filled them
            if column in reference[table].columns and before[column].dtype == _BOOL:
                assert before[column].iloc[-1] == default
                reference[table][column] = reference[table][column].fillna(default).astype(bool)
        pd.testing.assert_frame_equal(
            net[table], reference[table], check_exact=True, check_index_type='exact',
            check_column_type='exact', check_freq=False, obj=f'{name}({table})')
        for column in before.columns:
            if before[column].dtype == _OBJECT:
                kinds = [type(v) for v in net[table][column]], [type(v) for v in reference[table][column]]
                assert kinds[0] == kinds[1], f'{name}({table}).{column}: {kinds}'

    return both


def _supported():
    if not pd.__version__.startswith('2.'):
        return False
    probe = pd.DataFrame({'a': [1.0]})
    if not hasattr(probe, '_clear_item_cache') or not hasattr(pd.DataFrame, '_from_arrays') \
            or not hasattr(getattr(probe._mgr, 'blocks', [None])[0], 'mgr_locs') \
            or not hasattr(probe._mgr.blocks[0], 'make_block_same_class') or not hasattr(probe._mgr, 'blklocs') \
            or pd.options.mode.copy_on_write:
        return False
    import pandapower
    return pandapower.__version__.startswith('3.3.')


def install(verify=False):
    """Replaces the helpers in every module that uses them. Returns False when it does not apply."""
    if not _supported():
        return False
    utils = importlib.import_module('pandapower.create._utils')
    package = importlib.import_module('pandapower.create')
    fast = {'_set_entries': _fast_set_entries, '_set_value_if_not_nan': _fast_set_value_if_not_nan}
    if not _original:
        if not all(callable(getattr(utils, name, None)) for name in (*fast, '_not_nan', '_try_astype')):
            return False
        _original['module'] = utils
        _original.update({name: getattr(utils, name) for name in fast})
    if verify:
        fast = {name: _checked(name, function) for name, function in fast.items()}
    if callable(getattr(utils, '_check_branch_element', None)):
        _original.setdefault('_check_branch_element', utils._check_branch_element)
        fast['_check_branch_element'] = _fast_check_branch_element
    modules = [utils, package] + [
        importlib.import_module(f'pandapower.create.{m.name}') for m in pkgutil.iter_modules(package.__path__)]
    for module in modules:
        for name, function in fast.items():
            if hasattr(module, name):
                setattr(module, name, function)
    run = importlib.import_module('pandapower.run')
    if callable(getattr(run, '_init_runpp_options', None)):
        _original.setdefault('_init_runpp_options', run._init_runpp_options)
        run._init_runpp_options = _fast_init_runpp_options
    return True
