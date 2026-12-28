"""Helpers shared by the network studies: settings, names, load flow, result building."""
from __future__ import annotations

import contextlib
import math

import numpy as np
import pandas as pd


class StudyError(Exception):
    """A problem the user can fix; the text is shown as is."""


def clean(value):
    """Plain JSON types; NaN and infinity become None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [clean(v) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def number(value, default=None, low=None, high=None):
    try:
        out = float(str(value).strip().replace(',', '.')) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    if low is not None:
        out = max(low, out)
    if high is not None:
        out = min(high, out)
    return out


def flag(value, default=False):
    if value is None or value == '':
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('true', '1', 'yes', 'on')


def text_rows(text, columns):
    """Rows of a small table typed in a text box: one per line, split by ; tab or comma.

    Empty lines and lines starting with # are skipped. Missing trailing cells are ''.
    """
    rows = []
    for raw in str(text or '').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        sep = ';' if ';' in line else ('\t' if '\t' in line else ',')
        cells = [c.strip() for c in line.split(sep)]
        cells += [''] * (len(columns) - len(cells))
        rows.append(dict(zip(columns, cells), _line=line))
    return rows


class Result:
    """Builds the dict every study returns.

    ``verdict``  {tone: good|bad|info, text, detail}
    ``tiles``    [{value, label}]
    ``charts``   [{title, note, type: line|bar|scatter, x_label, y_label, series: [{name, x, y}], limits: [{value, label, axis}]}]
    ``tables``   [{title, note, columns: [{key, label, digits, align}], rows: [{..., _id, _name, _tone}]}]
    ``notes``    [text]            assumptions and limits of the method
    ``files``    [{name, mime, content}]   extra downloads
    ``overlay``  [{id, name, text, tone}]  labels for the elements on the diagram
    """

    def __init__(self, title):
        self.data = {'title': title, 'verdict': None, 'tiles': [], 'charts': [], 'tables': [], 'notes': [],
                     'files': [], 'overlay': []}

    def verdict(self, tone, text, detail=''):
        self.data['verdict'] = {'tone': tone, 'text': text, 'detail': detail}

    def tile(self, value, label):
        self.data['tiles'].append({'value': str(value), 'label': label})

    def chart(self, title, series, x_label='', y_label='', kind='line', note='', limits=None, equal=False):
        self.data['charts'].append({'title': title, 'type': kind, 'x_label': x_label, 'y_label': y_label,
                                    'series': series, 'note': note, 'limits': limits or [], 'equal': equal})

    def table(self, title, columns, rows, note=''):
        cols = []
        for column in columns:
            key, label, *rest = column
            cols.append({'key': key, 'label': label, 'digits': rest[0] if rest else None})
        self.data['tables'].append({'title': title, 'note': note, 'columns': cols, 'rows': rows})

    def note(self, *texts):
        self.data['notes'].extend(t for t in texts if t)

    def file(self, name, content, mime='text/plain'):
        self.data['files'].append({'name': name, 'mime': mime, 'content': content})

    def overlay(self, ref, text, tone='info'):
        self.data['overlay'].append({**ref, 'text': text, 'tone': tone})

    def done(self, **extra):
        self.data.update(extra)
        return self.data


class Context:
    """The network of the diagram with the settings of the window."""

    BRANCH_LABEL = {'line': 'Line', 'trafo': 'Transformer', 'trafo3w': 'Three-winding transformer',
                    'impedance': 'Impedance', 'switch': 'Switch', 'bus': 'Bus', 'load': 'Load', 'gen': 'Generator',
                    'sgen': 'Static generator', 'ext_grid': 'External grid', 'shunt': 'Shunt'}

    def __init__(self, net, params, in_data):
        self.net = net
        self.params = params
        self.in_data = in_data
        # Not every element type leaves its name in net.user_friendly_names (asymmetric loads do not).
        self._labels = {str(e['name']): str(e['userFriendlyName']).strip() for e in in_data.values()
                        if isinstance(e, dict) and e.get('name') and e.get('userFriendlyName')}
        self._labels.update({str(k): str(v).strip() for k, v in (getattr(net, 'user_friendly_names', None) or {}).items() if v})

    # --- settings
    def num(self, key, default=None, low=None, high=None):
        return number(self.params.get(key), default, low, high)

    def flag(self, key, default=False):
        return flag(self.params.get(key), default)

    def text(self, key, default=''):
        value = self.params.get(key)
        return default if value in (None, '') else str(value)

    # --- names
    def name(self, table, idx):
        raw = str(self.net[table].at[idx, 'name'])
        label = self._labels.get(raw) or raw
        # "9 is the weakest bus" reads badly: a name that is only a number gets its type in front.
        return f'{self.BRANCH_LABEL.get(table, "")} {label}'.strip() if label.isdigit() else label

    def ref(self, table, idx):
        """Keys the browser uses to find the element on the diagram."""
        df = self.net[table]
        raw = df.at[idx, 'id'] if 'id' in df.columns else None
        return {'id': '' if raw is None or str(raw) in ('nan', 'None') else str(raw), 'name': str(df.at[idx, 'name'])}

    def row_ref(self, table, idx):
        ref = self.ref(table, idx)
        return {'_id': ref['id'], '_name': ref['name']}

    def find(self, table, ref):
        """Index of an element from its diagram id, internal name or the name the user gave it, or None."""
        ref = str(ref or '').strip()
        if not ref:
            return None
        df = self.net[table]
        for column in ('id', 'name'):
            if column in df.columns:
                hit = df.index[df[column].astype(str) == ref]
                if len(hit):
                    return hit[0]
        hits = [i for i in df.index if ref.lower() in (self.name(table, i).lower(), str(self._labels.get(str(df.at[i, 'name']), '')).lower())]
        if len(hits) > 1:
            raise StudyError(f"{len(hits)} elements are called '{ref}'. Give them different names.")
        return hits[0] if hits else None

    def buses_from(self, key):
        """Bus indices from a list of ids or a comma separated text; [] when empty."""
        return self.elements_from(key, 'bus')

    def elements_from(self, key, table):
        """Indices of the elements in a list of ids or a comma separated text; [] when empty."""
        value = self.params.get(key) or []
        if isinstance(value, str):
            value = [v for v in value.replace(';', ',').split(',') if v.strip()]
        out = []
        for ref in value:
            idx = self.find(table, ref)
            if idx is None:
                raise StudyError(f"There is no {self.BRANCH_LABEL.get(table, table).lower()} '{ref}' in the diagram.")
            if idx not in out:
                out.append(int(idx))
        return out

    def short_circuit_defaults(self):
        """Values the IEC 60909 minimum case cannot do without, when the diagram leaves them empty."""
        net = self.net
        if len(net.line):
            if 'endtemp_degree' not in net.line:
                net.line['endtemp_degree'] = np.nan
            net.line['endtemp_degree'] = net.line.endtemp_degree.astype(float).fillna(80.0)
        for low, high in (('s_sc_min_mva', 's_sc_max_mva'), ('rx_min', 'rx_max')):
            if len(net.ext_grid) and high in net.ext_grid:
                if low not in net.ext_grid:
                    net.ext_grid[low] = np.nan
                given = net.ext_grid[low].astype(float)
                net.ext_grid[low] = given.where(given > 0, net.ext_grid[high].astype(float))     # 0 = not entered

    # --- network
    def require_network(self, study):
        import pandapower_electrisim as pe
        message = pe.network_not_ready_message(self.net, study)
        if message:
            raise StudyError(message)

    def fix_converters(self):
        """Replace VSCs, B2B converters and the DC grid by the power they exchange with the AC network.

        Linear models and short-circuit matrices have no converters. Returns a note for the result, or ''.
        """
        net = self.net
        tables = [t for t in ('vsc', 'vsc_stacked', 'vsc_bipolar', 'b2b_vsc') if t in net and len(net[t])]
        if not tables:
            return ''
        import pandapower as pp
        self.solve()
        before = net.res_bus.vm_pu.copy()
        power = []
        for table in tables:
            for i in net[table].index[net[table].in_service.astype(bool)]:
                res = net[f'res_{table}'].loc[i]
                power.append((int(net[table].at[i, 'bus']), float(res.p_mw), float(res.q_mvar)))
        for table in tables + ['load_dc', 'source_dc', 'line_dc', 'bus_dc']:
            if table in net and len(net[table]):
                net[table].drop(net[table].index, inplace=True)
                if f'res_{table}' in net:
                    net[f'res_{table}'] = net[f'res_{table}'].iloc[0:0]
        for bus, p, q in power:
            pp.create_load(net, bus, p_mw=p, q_mvar=q, name='__electrisim_converter__')
        same = self.try_solve()
        if same:
            change = (net.res_bus.vm_pu - before).abs()
            same = not bool((before.notna() & net.res_bus.vm_pu.isna()).any()) and float(change.max()) < 2e-3
        if not same:
            raise StudyError('This study cannot replace the converters (VSC) of the diagram by a fixed power: a part of the AC network gets its voltage from them. '
                             'It needs an External Grid in every part of the AC network.')
        return 'The converters (VSC) keep the active and reactive power of the drawn operating point.'

    def solve(self, net=None, message=None, max_plans=2, **kwargs):
        """AC load flow set up like the Load Flow study. Raises StudyError when it does not converge."""
        import pandapower_electrisim as pe
        net = self.net if net is None else net
        try:
            pe.electrisim_runpp_robust(net, max_plans=max_plans, **{**pe._electrisim_enforce_q_lims_kw(net), **kwargs})
        except Exception as exc:
            raise StudyError(message or (
                "The load flow of the network as drawn does not converge. Run Load Flow first and fix what it reports. "
                f"({exc})"))
        return net

    def try_solve(self, net=None, **kwargs):
        try:
            self.solve(net, **kwargs)
            return True
        except StudyError:
            return False

    def losses_mw(self, net=None):
        net = self.net if net is None else net
        return float(sum(net[t].pl_mw.sum() for t in ('res_line', 'res_trafo', 'res_trafo3w', 'res_impedance')
                         if t in net and len(net[t]) and 'pl_mw' in net[t]))

    def supplied(self, net=None):
        """In-service buses that got a voltage in the last load flow."""
        net = self.net if net is None else net
        vm = net.res_bus.vm_pu
        return [int(b) for b in net.bus.index if bool(net.bus.at[b, 'in_service']) and b in vm.index and pd.notna(vm.at[b])]

    def slack_buses(self):
        net = self.net
        out = set(net.ext_grid.bus[net.ext_grid.in_service.astype(bool)])
        if len(net.gen) and 'slack' in net.gen.columns:
            out |= set(net.gen.bus[net.gen.in_service.astype(bool) & net.gen.slack.fillna(False).astype(bool)])
        return {int(b) for b in out}

    def branch_loadings(self, net=None):
        """[(table, idx, loading %)] of the in-service lines and transformers."""
        net = self.net if net is None else net
        out = []
        for table in ('line', 'trafo', 'trafo3w'):
            res = net[f'res_{table}']
            for idx in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
                if idx in res.index and pd.notna(res.loading_percent.at[idx]):
                    out.append((table, int(idx), float(res.loading_percent.at[idx])))
        return out

    @contextlib.contextmanager
    def out_of_service(self, *elements):
        """Switch (table, idx) elements out inside the block."""
        saved = [(t, i, self.net[t].at[i, 'in_service']) for t, i in elements]
        try:
            for table, idx, _ in saved:
                self.net[table].at[idx, 'in_service'] = False
            yield
        finally:
            for table, idx, value in saved:
                self.net[table].at[idx, 'in_service'] = value


def fmt(value, digits=2, unit=''):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return '—'
    text = f'{value:,.{digits}f}'
    if digits and '.' in text:
        text = text.rstrip('0').rstrip('.')
    if text in ('-0', ''):
        text = '0'
    return f'{text} {unit}'.strip()


def plural(count, word, plural_word=None):
    return f"{count} {word if count == 1 else (plural_word or word + 's')}"
