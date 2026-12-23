# -*- coding: utf-8 -*-
"""pandapower, faster and with the same results: creating elements and preparing load flows.

Every study builds its pandapower network from the diagram, one ``pp.create_*`` call per element.
pandapower 3.3 writes a new row cell by cell (``DataFrame.at``) and then converts the columns back to
their dtypes one by one, which takes 6 to 10 ms per transformer: 11 of the 12 seconds of a load flow
of the 2224-bus GB network, and more than half of the time of an ordinary study.

``install()`` replaces private helpers of pandapower. In ``pandapower.create``:

* ``_set_entries`` appends the row to numpy arrays, one per column, and puts them back in one step;
* ``_set_value_if_not_nan`` skips the dtype conversion when the column already has that dtype.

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
import importlib
import pkgutil

import numpy as np
import pandas as pd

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


def _fast_set_entries(net, table, index, preserve_dtypes=True, entries=None):
    if entries is None:
        return
    df = net[table]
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


def _fast_set_value_if_not_nan(net, index, value, column, element_type, dtype=np.float64, default_val=np.nan):
    utils = _original['module']
    df = net[element_type]
    column_exists = column in df.columns
    # Most optional parameters are not given and have no column either
    if not column_exists and (value is None or value is np.nan):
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
        fast(net, *args, **kwargs)
        assert net[table] is before, f'{name}({table}): the table was replaced'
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
            or not hasattr(getattr(probe._mgr, 'blocks', [None])[0], 'mgr_locs'):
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
