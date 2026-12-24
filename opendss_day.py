# -*- coding: utf-8 -*-
"""The Daily mode of the OpenDSS load flow: 24 hours with a day's course for loads, sun and wind.

Without load shapes OpenDSS's own Daily mode solves 24 times the same state and leaves the last one, so choosing it
gave the snapshot. Here the loads follow a household or industrial day, PV follows the sun and wind turbines a windy
day, and OpenDSS steps through it hour by hour: tap changers (RegControl), capacitors (CapControl), storage and its
controller act as they do in OpenDSS. The result has the form of the Time Series Simulation, whose window shows it.
"""
from __future__ import annotations

import math
import re

LOAD_DAYS = {
    'household': [0.35, 0.30, 0.27, 0.25, 0.25, 0.28, 0.40, 0.55, 0.60, 0.58, 0.55, 0.57,
                  0.60, 0.58, 0.55, 0.56, 0.62, 0.78, 0.95, 1.00, 0.97, 0.85, 0.65, 0.45],
    'industry': [0.30, 0.28, 0.27, 0.27, 0.30, 0.45, 0.75, 0.95, 1.00, 1.00, 0.98, 0.95,
                 0.85, 0.95, 1.00, 0.98, 0.90, 0.70, 0.50, 0.42, 0.38, 0.35, 0.33, 0.31],
    'constant': [1.0] * 24,
}
SUN = [0, 0, 0, 0, 0, 0.02, 0.12, 0.30, 0.50, 0.70, 0.86, 0.96,
       1.0, 0.98, 0.88, 0.72, 0.52, 0.30, 0.12, 0.02, 0, 0, 0, 0]
WIND = [0.62, 0.66, 0.70, 0.72, 0.70, 0.64, 0.56, 0.48, 0.42, 0.38, 0.36, 0.38,
        0.42, 0.50, 0.58, 0.66, 0.74, 0.82, 0.88, 0.90, 0.86, 0.80, 0.72, 0.66]


def _source_of(element):
    """'sun', 'wind' or None: what the output of a generating element follows."""
    typ, name = str(element.get('typ') or ''), str(element.get('userFriendlyName') or '')
    if typ.startswith('Wind Turbine'):
        return 'wind'
    if not typ.startswith(('Static Generator', 'Asymmetric Static Generator')):
        return None
    if re.search(r'\bpv|solar|photovolt', name, re.I):
        return 'sun'
    if re.search(r'\bwind|\bwtg?\b|turbine', name, re.I) and not re.search(r'(gas|steam|hydro|water)[ -]?turbine', name, re.I):
        return 'wind'
    return None


class Day:
    """One run. ``helpers`` are functions of opendss_electrisim, passed in so that the modules do not import each other."""

    def __init__(self, dss, in_data, dicts, buses, helpers, load_day='household'):
        self.dss, self.dicts, self.h = dss, dicts, helpers
        self.load_day = load_day if load_day in LOAD_DAYS else 'household'
        self.elements = {helpers['sanitize'](e.get('name', '')): e for e in in_data.values()
                         if isinstance(e, dict) and e.get('name') and 'Parameters' not in str(e.get('typ') or '')}
        # ``buses`` also has the ids as keys: each bus once, under its name
        self.buses = {key: bus for key, bus in buses.items() if key in self.elements}

    # ---- the shapes

    def shapes(self, send):
        def shape(name, values):
            send(f"New LoadShape.{name} npts=24 interval=1 mult=({' '.join(f'{v:g}' for v in values)})")

        shape('esim_load', LOAD_DAYS[self.load_day])
        for key in self.dicts['loads']:
            for part in self.h['load_parts'].get(key) or [self.dicts['loads'][key]]:
                if '.' not in part and not str(self.elements.get(key, {}).get('typ', '')).startswith(('Ward', 'Extended Ward')):
                    send(f'Edit Load.{part} daily=esim_load')
        followers = {key: _source_of(self.elements.get(key, {})) for key in self.dicts['generators']}
        if 'sun' in followers.values() or self.dicts['pvsystems']:
            shape('esim_sun', SUN)
        if 'wind' in followers.values():
            shape('esim_wind', WIND)
        for key, source in followers.items():
            if source:
                send(f"Edit Generator.{self.dicts['generators'][key]} daily=esim_{source}")
        for key, name in self.dicts['pvsystems'].items():
            if not str(self.elements.get(key, {}).get('daily') or '').strip():
                send(f'Edit PVSystem.{name} daily=esim_sun')

    # ---- reading one hour

    def _label(self, key):
        return str(self.elements.get(key, {}).get('userFriendlyName') or key)

    def _number(self, key, attribute, default=0.0):
        try:
            return float(self.elements.get(key, {}).get(attribute))
        except (TypeError, ValueError):
            return default

    def _power(self, full_name, terminal=0):
        self.dss.Circuit.SetActiveElement(full_name)
        if not self.dss.CktElement.Enabled():
            return None
        p, q = self.h['power'](self.dss.CktElement.Powers(), terminal)
        return (p, q) if math.isfinite(p) and math.isfinite(q) else None

    def _current(self, terminal):
        element = self.dss.CktElement
        return self.h['current'](element.CurrentsMagAng(), terminal, element.NumConductors(), element.NumPhases(), mag_ang=True)

    def read(self, step, out):
        injected = {}

        def put(table, key, ids, sign, power, **more):
            if power is None:
                return
            p, q = sign * power[0], sign * power[1]
            out.setdefault(table, []).append({'id': ids.get(key, key), 'name': self._label(key), 'p_mw': p, 'q_mvar': q,
                                              'time_step': step, **more})
            bus = self.h['sanitize'](self.elements.get(key, {}).get('bus') or '').lower()
            total = injected.setdefault(bus, [0.0, 0.0])
            total[0] += power[0]
            total[1] += power[1]

        d = self.dicts
        for key, name in d['loads'].items():
            parts = [self._power(part if '.' in part else f'Load.{part}') for part in self.h['load_parts'].get(key) or [name]]
            parts = [p for p in parts if p]
            if parts:
                put('loads', key, d['load_ids'], 1, (sum(p[0] for p in parts), sum(p[1] for p in parts)))
        for key, name in d['generators'].items():
            table = 'gens' if re.fullmatch(r'Generator\d*', str(self.elements.get(key, {}).get('typ') or '')) else 'sgens'
            put(table, key, d['generator_ids'], -1, self._power(f'Generator.{name}'))
        for key, name in d['pvsystems'].items():
            put('sgens', key, d['pvsystem_ids'], -1, self._power(f'PVSystem.{name}'))
        for key, name in d['storages'].items():
            power = self._power(f'Storage.{name}')
            self.dss.Text.Command(f'? Storage.{name}.%stored')
            try:
                soc = float(self.dss.Text.Result())
            except (TypeError, ValueError):
                soc = None
            put('storages', key, d['storage_ids'], 1, power, soc_percent=soc)
        for key, name in d['sources'].items():
            put('externalgrids', key, d['source_ids'], -1, self._power(f'Vsource.{name}'))

        for key, name in d['lines'].items():
            a, b = self._power(f'Line.{name}'), self._power(f'Line.{name}', 1)
            if a is None or b is None:
                continue
            rating = self._number(key, 'max_i_ka')
            current = max(self._current(0), self._current(1))
            element = self.elements.get(key, {})
            out.setdefault('lines', []).append({
                'id': d['line_ids'].get(key, key), 'name': self._label(key), 'time_step': step, 'p_from_mw': a[0], 'p_to_mw': b[0],
                'from_bus': element.get('busFrom'), 'to_bus': element.get('busTo'),
                'loading_percent': current / rating * 100.0 if rating > 0 else 0.0})
        for table, names, ids, windings in (
                ('transformers', d['trafos'], d['trafo_ids'], (('vn_hv_kv', 'sn_mva'), ('vn_lv_kv', 'sn_mva'))),
                ('transformers3w', d['trafos3w'], d['trafo3w_ids'],
                 (('vn_hv_kv', 'sn_hv_mva'), ('vn_mv_kv', 'sn_mv_mva'), ('vn_lv_kv', 'sn_lv_mva')))):
            for key, name in names.items():
                power = self._power(f'Transformer.{name}')
                if power is None:
                    continue
                loading = 0.0
                for terminal, (kv, mva) in enumerate(windings):
                    rated = self._number(key, mva)
                    if rated > 0:
                        loading = max(loading, self._current(terminal) * self._number(key, kv) * math.sqrt(3) / rated * 100.0)
                out.setdefault(table, []).append({'id': ids.get(key, key), 'name': self._label(key), 'time_step': step,
                                                  'loading_percent': loading, 'p_hv_mw': power[0], 'q_hv_mvar': power[1]})
        for bus_id, bus in self.buses.items():
            self.dss.Circuit.SetActiveBus(bus)
            vm = self.h['voltage'](self.dss, bus)
            angles = self.dss.Bus.VMagAngle()
            if vm is None or not math.isfinite(vm):
                continue
            p, q = injected.get(bus.lower(), (0.0, 0.0))
            out.setdefault('busbars', []).append({
                'id': self.elements.get(bus_id, {}).get('name', bus_id), 'name': self._label(bus_id), 'time_step': step, 'vm_pu': vm,
                'va_degree': float(angles[1]) if angles and len(angles) > 1 else 0.0, 'p_mw': p, 'q_mvar': q})
        for name in self.dss.RegControls.AllNames() or []:
            if str(name).lower() == 'none':
                continue
            self.dss.RegControls.Name(name)
            out.setdefault('tap_changers', []).append({'id': name, 'name': self._label(name) if name in self.elements else name,
                                                       'time_step': step, 'tap': int(self.dss.RegControls.TapNumber())})

    def run(self, send):
        self.shapes(send)
        send('set Mode=Daily')
        send('set Stepsize=1h')
        send('set Hour=0')
        send('set Number=1')
        out, failed, restless = {}, [], []
        for step in range(24):
            try:
                self.dss.Text.Command('solve')
            except Exception as error:
                if 'Control Iterations' not in str(error):
                    raise
                restless.append(step)       # a controller switches to and fro; the state itself is solved
            if self.dss.Solution.Converged():
                self.read(step, out)
            else:
                failed.append(step)
        if restless:
            self.h['warn'](f"In time step {', '.join(map(str, restless[:6]))}{' …' if len(restless) > 6 else ''} a controller "
                           'keeps switching to and fro. Widen its band or set ON and OFF further apart.')
        return self.result(out, failed)

    def result(self, out, failed):
        statistics = {}
        for table, field, key in (('busbars', 'vm_pu', 'voltage_statistics'), ('lines', 'loading_percent', 'loading_statistics')):
            series = {}
            for row in out.get(table, []):
                series.setdefault(row['name'], []).append(row[field])
            statistics[key] = {name: {f'min_{field}': min(v), f'max_{field}': max(v), f'avg_{field}': sum(v) / len(v)}
                               for name, v in series.items()}
        return {
            **{table: out.get(table, []) for table in ('busbars', 'lines', 'loads', 'sgens', 'gens', 'storages', 'externalgrids',
                                                       'transformers', 'transformers3w', 'tap_changers')},
            **statistics, 'engine': 'OpenDSS', 'time_steps': 24, 'failed_time_steps': failed, 'timeseries_converged': not failed,
            'time_step_converged': [step not in failed for step in range(24)], 'profile_mode': 'OpenDSS Daily',
            'load_profile': self.load_day, 'load_profile_values': LOAD_DAYS[self.load_day],
            'time_stamps': [f'{hour + 1:02d}:00' for hour in range(24)]}
