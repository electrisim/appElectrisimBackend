# -*- coding: utf-8 -*-
"""Import of a pandapower network saved with pandapower.to_json.

pandapower's own from_json creates objects of whatever Python class the file names. A file can come from anywhere, so only the tables
are read here, as plain data, into a new network; controllers and other objects are named in the notes.
"""
import json

import pandapower as pp
import pandas as pd

from import_common import Builder, NotReadable

_IGNORED = ('res_', '_', 'std_types', 'controller', 'group', 'pf_', 'profiles', 'user_pf_options')
_CHARACTERISTICS = ('trafo_characteristic_table', 'shunt_characteristic_table')


def is_network(text):
    return '"pandapowerNet"' in str(text or '')[:4000]


def _table(entry):
    """The DataFrame of a table in the file, or None."""
    if not isinstance(entry, dict) or entry.get('_class') not in ('DataFrame', 'GeoDataFrame'):
        return None
    data = entry.get('_object')
    data = json.loads(data) if isinstance(data, str) else data
    if not isinstance(data, dict) or not isinstance(data.get('columns'), list) or not isinstance(data.get('data'), list):
        return None
    frame = pd.DataFrame(data['data'], columns=[str(c) for c in data['columns']], index=data.get('index'))
    return frame


class PandapowerImport(Builder):
    def __init__(self, text):
        try:
            content = json.loads(text)
        except ValueError as problem:
            raise NotReadable(f'The file is no valid JSON: {problem}.') from problem
        content = content.get('_object', content) if isinstance(content, dict) else None
        if isinstance(content, str):
            content = json.loads(content)
        if not isinstance(content, dict) or 'bus' not in content or 'line' not in content:
            raise NotReadable('This JSON file is no pandapower network. Save the network with pandapower.to_json(net, "net.json") and import that file.')
        name, f_hz = content.get('name'), content.get('f_hz')
        super().__init__('pandapower', name if isinstance(name, str) else '', float(f_hz) if isinstance(f_hz, (int, float)) and 40 <= f_hz <= 70 else 50.0)
        self.content = content

    def tables(self):
        net = self.net
        for key, entry in self.content.items():
            frame = _table(entry)
            if key in _CHARACTERISTICS and frame is not None and len(frame):
                net[key] = frame
                continue
            if frame is None or not isinstance(net.get(key), pd.DataFrame) or key.startswith(_IGNORED):
                if key == 'controller' and frame is not None and len(frame):
                    self.note(f'Controllers are not imported: {len(frame)}.')
                elif frame is not None and len(frame) and not key.startswith(_IGNORED) and key != 'bus_geodata':
                    self.list('NOT IMPORTED: tables that Electrisim does not know: {names}.', key)
                continue
            if not len(frame):
                continue
            for column, kind in net[key].dtypes.items():
                if column not in frame.columns and str(kind) in ('bool', 'boolean'):
                    frame[column] = column in ('in_service', 'closed')
                elif column not in frame.columns:
                    # a column of a newer version: as an empty table has it
                    frame[column] = pd.Series([None] * len(frame), index=frame.index, dtype=object) if kind == object else pd.Series(index=frame.index, dtype='float64')
                elif str(kind) in ('bool', 'boolean'):
                    unset = column in ('in_service', 'closed')
                    frame[column] = [unset if v is None or v != v else bool(v) for v in frame[column]]
                elif pd.api.types.is_numeric_dtype(kind):
                    numbers = pd.to_numeric(frame[column], errors='coerce')
                    frame[column] = numbers.astype(kind) if numbers.notna().all() else numbers.astype('float64')
            net[key] = frame
        version = self.content.get('format_version') or self.content.get('version')
        places = _table(self.content.get('bus_geodata'))
        if places is not None and {'x', 'y'} <= set(places.columns) and ('geo' not in net.bus.columns or net.bus.geo.isna().all()):
            net.bus['geo'] = [json.dumps({'type': 'Point', 'coordinates': [float(places.x.at[b]), float(places.y.at[b])]}) if b in places.index else None for b in net.bus.index]
        if isinstance(version, str) and version[:1] in '012':
            net['version'] = net['format_version'] = version
            try:
                pp.convert_format(net)
            except Exception:
                self.note(f'The file was written by pandapower {version}; some values may have other names there. Check the elements.')
        for key, table, column in (('trafo_characteristic_table', 'trafo', 'tap_dependency_table'), ('shunt_characteristic_table', 'shunt', 'step_dependency_table')):
            if column in net[table].columns and net[table][column].fillna(False).astype(bool).any():
                self.list('The values of these elements depend on their tap or step by a table, which the diagram does not have. Check them: {names}.', table)
                if key not in net or not len(net[key]):
                    net[table][column] = False
        if not len(net.bus):
            raise NotReadable('The pandapower network has no busbars.')

    def results(self):
        frame = _table(self.content.get('res_bus'))
        if frame is None or not {'vm_pu', 'va_degree'} <= set(frame.columns):
            return {}
        return {b: (float(u), float(a)) for b, u, a in zip(frame.index, frame.vm_pu, frame.va_degree) if b in self.net.bus.index and u == u and a == a and u}


def read(text):
    """The network of a file written by pandapower.to_json. Raises NotReadable with a message for the user."""
    reader = PandapowerImport(text)
    reader.tables()
    net = reader.finish()
    net.electrisim_results = reader.results()
    return net
