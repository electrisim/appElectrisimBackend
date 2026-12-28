"""Three-phase unbalanced load flow: phase voltages, unbalance factor, phase and neutral currents."""
from __future__ import annotations

import math

import numpy as np
import pandapower as pp

from .common import Result, StudyError, fmt

PHASES = 'abc'
SUPPORTED_GROUPS = ('YNyn', 'Dyn', 'Yzn', 'Dd', 'Yy', 'Yyn', 'Dy', 'Yd', 'YNd', 'YNy')


def prepare(ctx):
    """Zero-sequence data runpp_3ph cannot do without. Returns notes about what was assumed."""
    net, notes = ctx.net, []
    for table, label in (('trafo3w', 'three-winding transformers'), ('xward', 'extended wards'), ('ward', 'wards'), ('impedance', 'impedances'),
                         ('svc', 'SVCs'), ('ssc', 'STATCOMs'), ('tcsc', 'TCSCs'), ('vsc', 'VSCs'), ('dcline', 'DC lines')):
        if table in net and len(net[table]) and bool(net[table].in_service.astype(bool).any()):
            raise StudyError(f'The three-phase load flow does not support {label}. Take them out of service or replace them for this study.')
    if not len(net.ext_grid):
        raise StudyError('The three-phase load flow needs an External Grid.')

    # pandapower's three-phase solver has no voltage-controlled generators: they feed in what the
    # balanced load flow gives them.
    if len(net.gen) and bool(net.gen.in_service.astype(bool).any()):
        ctx.solve()
        for g in net.gen.index[net.gen.in_service.astype(bool)]:
            pp.create_sgen(net, int(net.gen.bus.at[g]), p_mw=float(net.res_gen.p_mw.at[g]), q_mvar=float(net.res_gen.q_mvar.at[g]), name=str(net.gen.name.at[g]))
        net.gen.drop(net.gen.index, inplace=True)
        notes.append('Generators feed in the balanced power of the normal load flow in all three phases; they do not hold the voltage here.')

    # The solver counts only elements whose type is exactly "wye" or "delta" and drops the others without
    # a word (a static generator of type "PV", a load without a type).
    for table in ('load', 'sgen', 'asymmetric_load', 'asymmetric_sgen'):
        if len(net[table]):
            net[table]['type'] = ['delta' if str(t).strip().lower() == 'delta' else 'wye' for t in (net[table].type if 'type' in net[table] else [''] * len(net[table]))]

    def fill(table, column, value, what):
        df = net[table]
        if not len(df):
            return
        if column not in df.columns:
            df[column] = np.nan
        blank = ~(df[column].astype(float) > 0)
        if blank.any():
            df[column] = df[column].astype(float)
            df.loc[blank, column] = value[blank] if hasattr(value, 'loc') else value
            notes.append(f"{what} assumed for {', '.join(ctx.name(table, i) for i in df.index[blank][:6])}{' and more' if blank.sum() > 6 else ''}.")
    fill('ext_grid', 's_sc_max_mva', 1000.0, 'Short-circuit power of 1000 MVA')
    fill('ext_grid', 'rx_max', 0.1, 'R/X = 0.1')
    fill('ext_grid', 'x0x_max', 1.0, 'X0/X = 1')
    fill('ext_grid', 'r0x0_max', 0.1, 'R0/X0 = 0.1')
    if len(net.trafo):
        if 'vector_group' not in net.trafo:
            net.trafo['vector_group'] = 'Dyn'
        groups = net.trafo.vector_group.astype(str).str.replace(r'\d+$', '', regex=True)
        for i in net.trafo.index:
            if groups.at[i] not in SUPPORTED_GROUPS:
                raise StudyError(f"Transformer {ctx.name('trafo', i)} has vector group '{net.trafo.vector_group.at[i]}', which the three-phase load flow does not "
                                 f"support. Use one of: {', '.join(SUPPORTED_GROUPS)}.")
        net.trafo['vector_group'] = groups
        fill('trafo', 'vk0_percent', net.trafo.vk_percent, 'Zero-sequence uk0 = uk')
        fill('trafo', 'vkr0_percent', net.trafo.vkr_percent, 'Zero-sequence ukr0 = ukr')
        fill('trafo', 'mag0_percent', 100.0, 'Zero-sequence magnetising impedance of 100 times uk0')
        for column, value in (('mag0_rx', 0.0), ('si0_hv_partial', 0.9)):
            if column not in net.trafo:
                net.trafo[column] = value
            net.trafo[column] = net.trafo[column].astype(float).fillna(value)
        net.trafo.loc[~net.trafo.si0_hv_partial.between(0.01, 0.99), 'si0_hv_partial'] = 0.9
    if len(net.line):
        fill('line', 'r0_ohm_per_km', net.line.r_ohm_per_km * 4, 'R0 = 4 R')
        fill('line', 'x0_ohm_per_km', net.line.x_ohm_per_km * 4, 'X0 = 4 X')
        if 'c0_nf_per_km' not in net.line:
            net.line['c0_nf_per_km'] = net.line.c_nf_per_km * 0.6
        net.line['c0_nf_per_km'] = net.line.c0_nf_per_km.astype(float).fillna(0.0)
    return notes


def solve_3ph(ctx, **kwargs):
    try:
        pp.runpp_3ph(ctx.net, **{'max_iteration': 100, **kwargs})
    except Exception as exc:
        raise StudyError(f'The three-phase load flow does not converge. Check that Load Flow solves and that the single-phase loads are in MW. ({exc})')


def phase_power(net):
    """Total load per phase in MW: three-phase loads in equal parts plus the asymmetric ones."""
    total = np.zeros(3)
    if len(net.load):
        rows = net.load[net.load.in_service.astype(bool)]
        total += float((rows.p_mw * rows.scaling).sum()) / 3
    if len(net.asymmetric_load):
        rows = net.asymmetric_load[net.asymmetric_load.in_service.astype(bool)]
        for k, phase in enumerate(PHASES):
            total[k] += float((rows[f'p_{phase}_mw'] * rows.scaling).sum())
    return total


def _day(ctx, result, vmin, vmax, vuf_limit):
    """The same network in every hour of a day."""
    from .unit_commitment import LOAD_SHAPE, SOLAR, _profile
    net = ctx.net
    load = _profile(ctx.params.get('load_profile'), LOAD_SHAPE, 24, 'load profile')
    sun = SOLAR if ctx.text('renewable', 'constant') == 'solar' else [1.0] * 24
    drawn = {t: net[t].scaling.astype(float).copy() for t in ('load', 'asymmetric_load', 'sgen', 'asymmetric_sgen') if len(net[t])}
    rows = []
    for h in range(24):
        for table, scaling in drawn.items():
            net[table]['scaling'] = scaling * (load[h] if table.endswith('load') else sun[h % len(sun)])
        solve_3ph(ctx)
        res = net.res_bus_3ph
        volts = res[[f'vm_{p}_pu' for p in PHASES]].dropna()
        low, high = volts.min(axis=1), volts.max(axis=1)
        vuf = res.unbalance_percent.dropna()
        loading = max((float(net[f'res_{t}_3ph'].loading_percent.max()) for t in ('line', 'trafo') if len(net[t])), default=0.0)
        broken = low.min() < vmin or high.max() > vmax or vuf.max() > vuf_limit or loading > 100
        rows.append({'h': h + 1, 'load': load[h], 'low': float(low.min()), 'at': ctx.name('bus', low.idxmin()), 'high': float(high.max()), 'vuf': float(vuf.max()), 'loading': loading, '_tone': 'bad' if broken else None})
    for table, scaling in drawn.items():
        net[table]['scaling'] = scaling
    hours = [r['h'] for r in rows]
    result.chart('Phase voltages over the day', [{'name': 'lowest phase voltage', 'x': hours, 'y': [r['low'] for r in rows]}, {'name': 'highest phase voltage', 'x': hours, 'y': [r['high'] for r in rows]}], 'Hour', 'p.u.', kind='step', limits=[{'axis': 'y', 'value': vmin, 'label': 'lowest allowed'}])
    result.chart('Unbalance over the day', [{'name': 'largest unbalance', 'x': hours, 'y': [r['vuf'] for r in rows]}], 'Hour', 'V2/V1 (%)', kind='step', limits=[{'axis': 'y', 'value': vuf_limit, 'label': 'limit'}])
    result.table('Hours', [('h', 'Hour', 0), ('load', 'Load / diagram', 2), ('low', 'Lowest phase voltage (p.u.)', 4), ('at', 'at'), ('high', 'Highest phase voltage (p.u.)', 4), ('vuf', 'Largest unbalance (%)', 3), ('loading', 'Highest loading (%)', 1)], rows)
    bad = sum(bool(r['_tone']) for r in rows)
    result.data['verdict']['detail'] += f" Over the day {bad} of 24 hours break a limit." if bad else ' Every hour of the day stays within the limits.'
    if bad:
        result.data['verdict']['tone'] = 'bad'


def run(ctx):
    ctx.require_network('Three-phase load flow')
    net = ctx.net
    vuf_limit = ctx.num('vuf_limit', 2.0, 0.1, 10)
    vmin, vmax = ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1)
    notes = prepare(ctx)
    solve_3ph(ctx)
    result = Result('Three-Phase Unbalanced Load Flow')
    bus_rows = []
    res = net.res_bus_3ph
    for b in res.index:
        v = [float(res[f'vm_{p}_pu'].at[b]) for p in PHASES]
        if any(math.isnan(x) for x in v):
            continue
        phasors = [v[k] * np.exp(1j * math.radians(float(res[f'va_{p}_degree'].at[b]))) for k, p in enumerate(PHASES)]
        a = np.exp(2j * math.pi / 3)
        v0 = abs(sum(phasors)) / 3
        v1 = abs(phasors[0] + a * phasors[1] + a * a * phasors[2]) / 3
        v2 = abs(phasors[0] + a * a * phasors[1] + a * phasors[2]) / 3
        vuf = 100 * v2 / v1 if v1 else float('nan')
        broken = vuf > vuf_limit or min(v) < vmin or max(v) > vmax
        bus_rows.append({'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'va': v[0], 'vb': v[1], 'vc': v[2], 'vuf': vuf,
                         'v0': 100 * v0 / v1 if v1 else None, '_tone': 'bad' if broken else None, **ctx.row_ref('bus', b)})
        result.overlay(ctx.ref('bus', b), f"A {fmt(v[0], 3)}  B {fmt(v[1], 3)}  C {fmt(v[2], 3)} p.u.\nunbalance {fmt(vuf, 2)} %", 'bad' if broken else 'info')
    if not bus_rows:
        raise StudyError('No bus has a voltage in the three-phase load flow.')
    branch_rows = []
    for table, sides in (('line', ('',)), ('trafo', ('_hv', '_lv'))):
        df = net[f'res_{table}_3ph']
        for i in df.index:
            for side in sides:
                columns = [f'i_{p}{side}_ka' for p in PHASES]
                if any(c not in df for c in columns):
                    columns = [f'i_{p}_from_ka' for p in PHASES]
                currents = [float(df[c].at[i]) for c in columns]
                if any(math.isnan(x) for x in currents):
                    continue
                neutral = next((float(df[c].at[i]) for c in (f'i_n{side}_ka', 'i_n_from_ka') if c in df), None)
                loading = float(df.loading_percent.at[i]) if 'loading_percent' in df else max(
                    float(df[f'loading_{p}_percent'].at[i]) for p in PHASES)
                branch_rows.append({'kind': ctx.BRANCH_LABEL[table] + {'_hv': ', HV side', '_lv': ', LV side'}.get(side, ''),
                                    'element': ctx.name(table, i), 'ia': 1000 * currents[0], 'ib': 1000 * currents[1], 'ic': 1000 * currents[2],
                                    'in': None if neutral is None else 1000 * neutral, 'loading': loading,
                                    '_tone': 'bad' if loading > 100 else None, **ctx.row_ref(table, i)})
    branch_rows.sort(key=lambda r: -r['loading'])
    worst = max(bus_rows, key=lambda r: r['vuf'])
    low = min(bus_rows, key=lambda r: min(r['va'], r['vb'], r['vc']))
    lowest = min(low['va'], low['vb'], low['vc'])
    broken = [r for r in bus_rows if r['_tone']]
    result.verdict('bad' if broken else 'good',
                   f"The largest voltage unbalance is {fmt(worst['vuf'], 2)} % at {worst['bus']}" + (f", above the limit of {vuf_limit:g} %." if worst['vuf'] > vuf_limit else f' (limit {vuf_limit:g} %).'),
                   f"{len(broken)} of {len(bus_rows)} buses break a limit." if broken else 'All phase voltages and the unbalance stay within the limits.')
    result.tile(f"{fmt(worst['vuf'], 2)} %", 'largest voltage unbalance')
    result.tile(f'{fmt(lowest, 3)} p.u.', f"lowest phase voltage ({low['bus']})")
    if branch_rows:
        result.tile(f"{fmt(branch_rows[0]['loading'], 1)} %", f"highest phase loading ({branch_rows[0]['element']})")
    power = phase_power(net)
    result.tile(' / '.join(fmt(p, 3) for p in power) + ' MW', 'load in phase A / B / C')
    result.table('Buses', [('bus', 'Bus'), ('vn', 'kV', 2), ('va', 'Phase A (p.u.)', 4), ('vb', 'Phase B (p.u.)', 4), ('vc', 'Phase C (p.u.)', 4),
                           ('vuf', 'Unbalance V2/V1 (%)', 3), ('v0', 'Zero sequence V0/V1 (%)', 3)], sorted(bus_rows, key=lambda r: -r['vuf']))
    result.table('Lines and transformers', [('kind', 'Type'), ('element', 'Element'), ('ia', 'Phase A (A)', 1), ('ib', 'Phase B (A)', 1), ('ic', 'Phase C (A)', 1),
                                            ('in', 'Neutral (A)', 1), ('loading', 'Highest phase loading (%)', 1)], branch_rows)
    if not len(net.asymmetric_load) and not len(net.asymmetric_sgen):
        result.note('The diagram has no Asymmetric Load or Asymmetric Static Generator, so all phases carry the same current. Add one to see an unbalance.')
    result.note('Unbalance is the ratio of negative to positive sequence voltage. EN 50160 allows 2 % for 95 % of the week.', *notes)
    if ctx.flag('day', False):
        _day(ctx, result, vmin, vmax, vuf_limit)
    return result.done()
