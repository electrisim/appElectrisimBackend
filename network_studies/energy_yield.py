"""Energy yield of a wind or solar park: energy, network losses and full-load hours over a year."""
from __future__ import annotations

import json
import math

import numpy as np

from .common import Result, StudyError, fmt
from .probabilistic_load_flow import wind_power


def _curve(ctx, i):
    """Power curve (m/s, p.u. of the rated power) of a Wind Turbine element, or None."""
    name = str(ctx.net.sgen.name.at[i])
    for element in ctx.in_data.values():
        if isinstance(element, dict) and element.get('name') == name and element.get('wind_power_curve_json'):
            try:
                raw = element['wind_power_curve_json']
                points = sorted((float(p['v_ms']), float(p['p_mw'])) for p in (json.loads(raw) if isinstance(raw, str) else raw))
            except (TypeError, ValueError, KeyError):
                return None
            top = max(p for _v, p in points) if points else 0
            return ([v for v, _p in points], [p / top for _v, p in points], top) if top > 0 else None
    return None


def run(ctx):
    ctx.require_network('Energy yield')
    net = ctx.net
    ids = [i for i in net.sgen.index if bool(net.sgen.in_service.at[i])] if len(net.sgen) else []
    if not ids:
        raise StudyError('Draw the turbines or solar plants as Wind Turbine or Static Generator.')
    source = ctx.text('resource', 'wind')
    availability, price = ctx.num('availability_percent', 97.0, 1, 100) / 100, ctx.num('price_mwh', 70.0, 0)
    wake = ctx.num('wake_percent', 8.0 if source == 'wind' else 0.0, 0, 60) / 100
    curves = {i: _curve(ctx, i) for i in ids}
    rated = {i: curves[i][2] if curves[i] else max(abs(float(net.sgen.p_mw.at[i] * net.sgen.scaling.at[i])), float(net.sgen.sn_mva.at[i]) if not float(net.sgen.p_mw.at[i]) and net.sgen.sn_mva.at[i] == net.sgen.sn_mva.at[i] else 0.0) for i in ids}
    total = sum(rated.values())
    if total <= 0:
        raise StudyError('The generators have no rated power.')
    if source == 'wind':
        k, mean = ctx.num('weibull_k', 2.0, 0.5, 10), ctx.num('mean_wind', 9.0, 1, 25)
        scale = mean / math.gamma(1 + 1 / k)
        edges = np.arange(0, 40.01, 0.5)
        cdf = 1 - np.exp(-(edges / scale) ** k)
        states = [((a + b) / 2, 8760 * float(q - p)) for a, b, p, q in zip(edges, edges[1:], cdf, cdf[1:])]

        def share(i, v):
            return float(np.interp(v, curves[i][0], curves[i][1], left=0, right=0)) if curves[i] else float(wind_power(v))
    else:
        yearly = ctx.num('full_load_hours', 1000.0, 50, 3500)
        # sorted output of a solar plant: a power law over the 4380 h of daylight with the wanted full-load hours
        power = 4380 / yearly - 1
        steps = np.linspace(0, 1, 41)
        states = [(float(((a + b) / 2) ** power), 4380 / 40) for a, b in zip(steps, steps[1:])] + [(0.0, 4380.0)]

        def share(_i, v):
            return v
    kva = {i: float(net.sgen.q_mvar.at[i]) / float(net.sgen.p_mw.at[i]) if float(net.sgen.p_mw.at[i]) else 0.0 for i in ids}
    net.sgen.loc[ids, 'scaling'] = 1.0
    gross = delivered = lost = 0.0
    rows, cache = [], {}
    for v, hours in states:
        output = {i: rated[i] * share(i, v) * (1 - wake) for i in ids}
        key = round(sum(output.values()), 4)
        if key not in cache:
            for i in ids:
                net.sgen.at[i, 'p_mw'], net.sgen.at[i, 'q_mvar'] = output[i], output[i] * kva[i]
            ctx.solve(message=f'The load flow does not converge at {fmt(key, 1)} MW of generation.', init='auto')
            cache[key] = (ctx.losses_mw(), max((x[2] for x in ctx.branch_loadings()), default=0.0))
        loss, loading = cache[key]
        gross += key * hours
        lost += loss * hours
        rows.append({'v': v, 'hours': hours, 'mw': key, 'loss': loss, 'loading': loading, 'energy': key * hours / 1000})
    produced = gross * availability
    lost_running = lost * availability
    delivered = produced - lost_running
    result = Result('Energy Yield')
    result.verdict('info', f'The park delivers {fmt(delivered / 1000, 1)} GWh a year: {fmt(delivered / total, 0)} full-load hours.', f'{fmt(lost_running / 1000, 2)} GWh ({fmt(100 * lost_running / produced if produced else 0, 2)} %) are lost in the network.')
    for value, label in ((f'{fmt(total, 1)} MW', 'installed power'), (f'{fmt(produced / 1000, 1)} GWh', 'generated after wake and availability'), (f'{fmt(delivered / 1000, 1)} GWh', 'delivered'), (f'{fmt(100 * delivered / total / 8760, 1)} %', 'capacity factor'),
                         (fmt(delivered * price, 0), f'revenue at {price:g} per MWh'), (f'{fmt(max(r["loading"] for r in rows), 1)} %', 'highest loading')):
        result.tile(value, label)
    shown = [r for r in rows if r['hours'] > 0.05]
    label = 'Wind speed (m/s)' if source == 'wind' else 'Output (p.u.)'
    result.chart('Energy per state', [{'name': 'GWh', 'x': [r['v'] for r in shown], 'y': [r['energy'] for r in shown]}], label, 'GWh a year')
    result.chart('Power and losses', [{'name': 'Generation', 'x': [r['v'] for r in shown], 'y': [r['mw'] for r in shown]}, {'name': 'Losses × 10', 'x': [r['v'] for r in shown], 'y': [10 * r['loss'] for r in shown]}], label, 'MW')
    result.table('States', [('v', label, 2), ('hours', 'Hours a year', 1), ('mw', 'Generation (MW)', 2), ('loss', 'Losses (MW)', 3), ('loading', 'Highest loading (%)', 1), ('energy', 'Energy (GWh)', 3)], shown)
    result.note(f'Losses of all lines and transformers in the diagram, including the part that the drawn loads cause. Wake losses {100 * wake:g} %, availability {100 * availability:g} %.',
                ('Turbines without a power curve of their own use a typical one (3.5, 12.5 and 25 m/s).' if source == 'wind' and any(c is None for c in curves.values()) else ''), '' if source == 'wind' else 'The solar output follows a typical duration curve with the entered full-load hours.')
    return result.done(delivered_mwh=delivered, gross_mwh=gross, loss_mwh=lost)
