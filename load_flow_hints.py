# -*- coding: utf-8 -*-
"""Plain words for a load flow that does not solve, and busbars that nothing hangs on.

``explain_no_convergence`` looks for the share of the load (or generation) the network can carry and says what is at
its limit there. "Power Flow iwamoto_nr did not converge after 100 iterations" does not help anybody to find a load
entered in kW instead of MW. ``leave_out_lone_buses`` takes busbars without any element out of the calculation: one
forgotten busbar stopped the study of the whole network.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandapower as pp

# table -> columns that refer to a bus
_BUS_COLUMNS = {
    'load': ('bus',), 'asymmetric_load': ('bus',), 'sgen': ('bus',), 'asymmetric_sgen': ('bus',), 'gen': ('bus',),
    'ext_grid': ('bus',), 'motor': ('bus',), 'storage': ('bus',), 'shunt': ('bus',), 'ward': ('bus',), 'xward': ('bus',),
    'svc': ('bus',), 'ssc': ('bus',), 'vsc': ('bus',), 'line': ('from_bus', 'to_bus'), 'impedance': ('from_bus', 'to_bus'),
    'tcsc': ('from_bus', 'to_bus'), 'dcline': ('from_bus', 'to_bus'), 'trafo': ('hv_bus', 'lv_bus'),
    'trafo3w': ('hv_bus', 'mv_bus', 'lv_bus'),
}
_CONSUMERS = ('load', 'asymmetric_load', 'motor')
_PRODUCERS = ('sgen', 'asymmetric_sgen')


def found_no_solution(error):
    """True when a load flow failed because the solver found no solution, whatever way it ended.

    The last attempt (iwamoto_nr) does not always end with "did not converge": far from any solution its numbers become
    infinite or the matrix singular, and numpy or scipy stop it with an error of their own.
    """
    if isinstance(error, (pp.LoadflowNotConverged, np.linalg.LinAlgError)):
        return True
    text = str(error).lower()
    return any(words in text for words in ('converge', 'singular', 'infs or nans'))


def leave_out_lone_buses(net, unsupplied):
    """Switch off the buses of ``unsupplied`` that no element in service is connected to; returns their indices."""
    used = set()
    for table, columns in _BUS_COLUMNS.items():
        frame = net.get(table)
        if frame is not None and len(frame):
            if 'in_service' in frame.columns:
                frame = frame[frame['in_service'].astype(bool)]
            for column in columns:
                used.update(frame[column].tolist())
    lone = [bus for bus in unsupplied if bus not in used]
    if lone:
        net.bus.loc[lone, 'in_service'] = False
    return lone


def _scaled(net, loads, generation):
    trial = copy.deepcopy(net)
    for tables, factor in ((_CONSUMERS, loads), (_PRODUCERS, generation)):
        for table in tables:
            if len(trial[table]) and 'scaling' in trial[table].columns:
                trial[table]['scaling'] = trial[table]['scaling'] * factor
    if len(trial.gen):
        trial.gen['p_mw'] = trial.gen['p_mw'] * generation
    if len(trial.storage):
        charging = trial.storage['p_mw'] > 0
        trial.storage['p_mw'] = trial.storage['p_mw'] * np.where(charging, loads, generation)
    return trial


def _solves(net):
    for init in ('dc', 'flat'):
        try:
            pp.runpp(net, algorithm='nr', init=init, calculate_voltage_angles=True, max_iteration=25, numba=True, run_control=False)
        except Exception:   # noqa: BLE001 - not solving is one of the two answers here
            continue
        vm = net.res_bus.vm_pu.dropna()
        if len(vm) and vm.min() > 0.3:
            return True
    return False


def _share(shape, deadline):
    """The largest factor in 0.001 ... 1 for which ``shape(factor)`` solves, and that network. (0, None) if none does."""
    low, solved = 0.0, None
    for factor in (0.001, 0.01, 0.05, 0.2, 0.5, 0.8):
        trial = shape(factor)
        if not _solves(trial):
            high = factor
            break
        low, solved = factor, trial
    else:
        high = 1.0
    if solved is None:
        return 0.0, None
    while high / low > 1.04 and time.monotonic() < deadline:
        middle = (low * high) ** 0.5
        trial = shape(middle)
        if _solves(trial):
            low, solved = middle, trial
        else:
            high = middle
    return low, solved


def _suspicious_branches(net):
    """Lines and transformers whose data stands out: (table, index, text), the most striking first."""
    found = []
    line = net.line[net.line.in_service] if len(net.line) else net.line
    if len(line):
        kv = net.bus.vn_kv.reindex(line.from_bus).to_numpy()
        length, parallel = line.length_km.to_numpy(float), line.parallel.to_numpy(float)
        # impedance and charging against a load usual for the voltage: 100 MVA from 100 kV on, 20 MVA at 20 kV
        with np.errstate(divide='ignore', invalid='ignore'):
            drop = np.hypot(line.r_ohm_per_km, line.x_ohm_per_km).to_numpy(float) * length / parallel / kv ** 2 * np.minimum(100.0, kv)
            charging = 2 * np.pi * net.f_hz * line.c_nf_per_km.to_numpy(float) * 1e-9 * length * parallel * kv ** 2 / np.minimum(100.0, kv)
        for index, d, c, km in zip(line.index, drop, charging, length):
            if d > 2:
                found.append((d, 'line', index, f'{km:g} km long, impedance far too high for its voltage'))
            elif c > 5:
                found.append((c, 'line', index, f'{km:g} km long, its capacitance supplies {c * min(100.0, net.bus.vn_kv.at[line.from_bus.at[index]]):,.0f} Mvar'))
    for index, t in net.trafo.iterrows():
        for side, column in (('hv', 'vn_hv_kv'), ('lv', 'vn_lv_kv')):
            bus_kv = net.bus.vn_kv.at[t[f'{side}_bus']]
            ratio = t[column] / bus_kv if bus_kv else np.inf
            if not 0.7 < ratio < 1.4:
                found.append((max(ratio, 1 / ratio if ratio else np.inf), 'trafo', index, f'{t[column]:g} kV winding on a {bus_kv:g} kV busbar'))
    return [(table, index, text) for _, table, index, text in sorted(found, key=lambda f: -f[0])]


def _percent(share):
    return f'{share * 100:.0f} %' if share >= 0.1 else f'{share * 100:.2g} %'


def explain_no_convergence(net, ref_of, seconds=4.0):
    """Why the load flow does not solve, as {'title', 'text', 'elements': [{'ref', 'text'}]}, or None.

    ``ref_of(table, index)`` gives the {'id', 'name'} of an element for the user.
    """
    if not len(net.bus):
        return None
    deadline = time.monotonic() + seconds
    base = copy.deepcopy(net)
    if 'controller' in base and len(base.controller):
        base.controller = base.controller.iloc[0:0]

    what = None
    for name, shape in (('load', lambda f: _scaled(base, f, 1.0)), ('generation', lambda f: _scaled(base, 1.0, f)),
                        ('load and generation', lambda f: _scaled(base, f, f))):
        share, solved = _share(shape, deadline)
        if solved is not None:
            what = name
            break
        if time.monotonic() > deadline:
            return None
    if what is None:
        return {
            'title': 'The network does not solve even without load and generation.',
            'text': 'Then the data of its lines and transformers is the cause. Check lengths (km), R and X, capacitance (nF per km) '
                    'and the voltages of transformers against those of their busbars.',
            'elements': [{'ref': ref_of(table, index), 'text': text} for table, index, text in _suspicious_branches(net)[:4]]}

    elements = []

    def add(table, index, text):
        ref = ref_of(table, index)
        elements.append({'ref': ref, 'text': f"{ref.get('name') or ref.get('id')}: {text}"})

    # the entered powers that stand out ...
    tables = {'load': _CONSUMERS, 'generation': (*_PRODUCERS, 'gen'), 'load and generation': (*_CONSUMERS, *_PRODUCERS, 'gen')}[what]
    largest = []
    for table in tables:
        frame = net[table]
        column = 'pn_mech_mw' if table == 'motor' else 'p_mw'
        if len(frame) and column in frame.columns:
            power = (frame[column] * (frame['scaling'] if 'scaling' in frame.columns else 1.0)).abs()
            largest += [(power[index], table, index) for index in power.nlargest(2).index]
    largest.sort(reverse=True)
    for power, table, index in largest[:2]:
        if power > 0.2 * largest[0][0]:
            add(table, index, f'{power:g} MW entered')
    # ... and what is at its limit in the last state that solves
    branches = []
    for table in ('line', 'trafo', 'trafo3w'):
        res = solved.get(f'res_{table}')
        if res is not None and len(res):
            loading = res['loading_percent'].replace([np.inf, -np.inf], np.nan).dropna()
            branches += [(value, table, index) for index, value in loading.nlargest(2).items() if value > 100]
    for value, table, index in sorted(branches, reverse=True)[:2]:
        add(table, index, f'loaded to {value:,.0f} % at that point')
    vm = solved.res_bus.vm_pu.dropna()
    if len(vm) and vm.min() < 0.9:
        add('bus', vm.idxmin(), f'voltage down to {vm.min():.2f} pu at that point')
    return {
        'title': f'The network cannot carry the entered {what}.',
        'text': f'The load flow solves only up to about {_percent(share)} of it. Check the values below: a power entered in kW instead '
                'of MW, or a rating, length or voltage on the way to it.',
        'elements': elements}
