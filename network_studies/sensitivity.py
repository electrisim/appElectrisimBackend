"""Load flow sensitivities: voltage and flow reaction to P and Q at a bus, PTDF and LODF.

Voltages, losses and flows: AC load flow with a small injection, central difference, so taps,
three-winding transformers and constant-impedance loads are all in. LODF: linear (DC) model.
"""
from __future__ import annotations

import pandapower as pp

from .common import Result, StudyError, fmt
from .dcmodel import DcModel

MAX_BUSES = 150


def _probe(ctx, sgen, bus, dp, dq):
    net = ctx.net
    net.sgen.at[sgen, 'bus'] = bus
    out = []
    for sign in (1.0, -1.0):
        net.sgen.at[sgen, 'p_mw'] = sign * dp
        net.sgen.at[sgen, 'q_mvar'] = sign * dq
        ctx.solve(message='The load flow does not converge with a small extra injection: the network is at its limit.',
                  init='results')
        flows = {t: net[f'res_{t}'].iloc[:, 0].copy() for t in ('line', 'trafo', 'trafo3w') if len(net[t])}
        out.append((net.res_bus.vm_pu.copy(), ctx.losses_mw(), flows))
    net.sgen.loc[sgen, ['p_mw', 'q_mvar']] = 0.0
    return out


def run(ctx):
    ctx.require_network('Sensitivity analysis')
    net = ctx.net
    ctx.solve()
    result = Result('Load Flow Sensitivities')
    buses = ctx.supplied()
    slack = ctx.slack_buses()
    system = max(1.0, float(net.load.p_mw.abs().sum()) if len(net.load) else 1.0)
    typed = ctx.num('step_mw')

    def step_at(bus):
        """A power small enough for the bus: 1 MW is nothing at 110 kV and collapses a 0.4 kV bus."""
        return typed or min(1.0, 0.002 * system, 0.01 * float(net.bus.vn_kv.at[bus]) ** 2)
    chosen = ctx.buses_from('bus_ids')
    mode = ctx.text('mode', 'all')
    if mode == 'outage':
        return _outage(ctx, result)
    if mode == 'tap':
        return _taps(ctx, result, buses)

    sgen = pp.create_sgen(net, buses[0], p_mw=0.0, q_mvar=0.0, name='__electrisim_probe__')
    if mode == 'bus':
        if not chosen:
            raise StudyError('Choose the bus to study.')
        bus = chosen[0]
        if bus not in buses:
            raise StudyError(f"Bus {ctx.name('bus', bus)} is not supplied.")
        if bus in slack:
            raise StudyError('This bus holds an External Grid, which fixes its voltage and takes any change of power. Choose another bus.')
        step = step_at(bus)
        p_up, p_down = _probe(ctx, sgen, bus, step, 0.0)
        q_up, q_down = _probe(ctx, sgen, bus, 0.0, step)
        rows = [{'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]),
                 'dvdp': 100 * (p_up[0].at[b] - p_down[0].at[b]) / (2 * step),
                 'dvdq': 100 * (q_up[0].at[b] - q_down[0].at[b]) / (2 * step), **ctx.row_ref('bus', b)} for b in buses]
        rows.sort(key=lambda r: -abs(r['dvdq']))
        own = next(r for r in rows if r['_id'] == ctx.ref('bus', bus)['id'] and r['_name'] == ctx.ref('bus', bus)['name'])
        flows = []
        for table in p_up[2]:
            for i in p_up[2][table].index:
                flows.append({'kind': ctx.BRANCH_LABEL[table], 'element': ctx.name(table, i),
                              'ptdf': (p_up[2][table].at[i] - p_down[2][table].at[i]) / (2 * step), **ctx.row_ref(table, i)})
        flows.sort(key=lambda r: -abs(r['ptdf'] or 0))
        loss = (p_up[1] - p_down[1]) / (2 * step)
        name = ctx.name('bus', bus)
        result.verdict('info', f"1 MVAr more at {name} raises its voltage by {fmt(own['dvdq'], 4)} %, 1 MW more by {fmt(own['dvdp'], 4)} %.",
                       f"1 MW more generation at this bus {'raises' if loss > 0 else 'lowers'} the network losses by {fmt(abs(loss) * 1000, 1)} kW.")
        out_line = ctx.find('line', ctx.params.get('line_id'))
        if out_line is not None:
            _after_outage(ctx, result, bus, int(out_line), sgen)
        result.tile(f"{fmt(own['dvdq'], 4)} %/MVAr", 'voltage per reactive power')
        result.tile(f"{fmt(own['dvdp'], 4)} %/MW", 'voltage per active power')
        result.tile(f"{fmt(loss * 100, 2)} %", 'extra losses per MW generated here')
        result.table(f'Voltage change at every bus per MW and MVAr injected at {name}',
                     [('bus', 'Bus'), ('vn', 'kV', 2), ('dvdp', 'dV/dP (%/MW)', 4), ('dvdq', 'dV/dQ (%/MVAr)', 4)], rows)
        result.table(f'Share of 1 MW injected at {name} that flows through each branch (PTDF)',
                     [('kind', 'Type'), ('element', 'Element'), ('ptdf', 'MW per MW', 4)], flows,
                     'Positive in the direction from the first bus (or the HV side). The External Grid takes the power out.')
        for r in rows:
            result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['dvdq'], 3)} %/MVAr")
    else:
        targets = [b for b in (chosen or buses) if b not in slack and b in buses]
        if not targets:
            raise StudyError('There is no supplied bus to study apart from the External Grid bus.')
        if len(targets) > MAX_BUSES:
            raise StudyError(f'{len(targets)} buses are too many for one run. Select up to {MAX_BUSES} buses on the diagram and start the study again.')
        rows = []
        for b in targets:
            step = step_at(b)
            p_up, p_down = _probe(ctx, sgen, b, step, 0.0)
            q_up, q_down = _probe(ctx, sgen, b, 0.0, step)
            rows.append({'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]),
                         'dvdp': 100 * (p_up[0].at[b] - p_down[0].at[b]) / (2 * step),
                         'dvdq': 100 * (q_up[0].at[b] - q_down[0].at[b]) / (2 * step),
                         'loss_p': (p_up[1] - p_down[1]) / (2 * step), 'loss_q': (q_up[1] - q_down[1]) / (2 * step),
                         **ctx.row_ref('bus', b)})
        rows.sort(key=lambda r: -r['dvdq'])
        weakest, best = rows[0], min(rows, key=lambda r: r['loss_p'])
        if weakest['dvdq'] < 1e-5:
            result.verdict('info', 'A generator or External Grid holds the voltage at every bus studied, so reactive power does not move it.',
                           f"Generation saves most losses at {best['bus']}: {fmt(-best['loss_p'] * 1000, 1)} kW per MW.")
        else:
            result.verdict('info', f"{weakest['bus']} is the weakest bus: 1 MVAr moves its voltage by {fmt(weakest['dvdq'], 4)} %.",
                           f"Generation saves most losses at {best['bus']}: {fmt(-best['loss_p'] * 1000, 1)} kW per MW.")
        result.tile(weakest['bus'], 'weakest bus')
        result.tile(best['bus'], 'best bus for generation (losses)')
        result.table('Sensitivities of each bus to its own power',
                     [('bus', 'Bus'), ('vn', 'kV', 2), ('dvdp', 'dV/dP (%/MW)', 4), ('dvdq', 'dV/dQ (%/MVAr)', 4),
                      ('loss_p', 'Losses per MW', 4), ('loss_q', 'Losses per MVAr (MW)', 4)], rows,
                     'Power is injected at the bus and balanced at the External Grid. Negative losses: generation here lowers them.')
        for r in rows:
            result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['dvdq'], 3)} %/MVAr")
    result.note(f'Central difference of AC load flows around the drawn operating point, with an injection of ±{fmt(typed or min(1.0, 0.002 * system), 4)} MW or MVAr' + ('.' if typed else ' (less at low voltage).'),
                'Generators with voltage control hold their voltage, so buses next to them react little.')
    return result.done()


def _after_outage(ctx, result, bus, line, probe):
    """PTDF of the bus after a line is lost (OTDF), from the linear model."""
    ctx.net.sgen.loc[probe, ['p_mw', 'q_mvar']] = 0.0
    model = DcModel(ctx)
    k, at = model.row('line', line), model.bus_pos(bus)
    column = model.lodf_column(k) if k is not None and at is not None else None
    if column is None:
        result.note(f"{ctx.name('line', line)} is radial or off, so there are no factors after its outage.")
        return
    rows = []
    for t in ('line', 'trafo'):
        for i in ctx.net[t].index:
            m = model.row(t, i)
            if m is not None and m != k:
                now = float(model.ptdf[m, at])
                rows.append({'element': ctx.name(t, i), 'now': now, 'after': now + float(column[m] * model.ptdf[k, at]), **ctx.row_ref(t, i)})
    rows.sort(key=lambda r: -abs(r['after']))
    result.table(f"The same after losing {ctx.name('line', line)} (OTDF)", [('element', 'Element'), ('now', 'PTDF, intact', 4), ('after', 'OTDF, after the outage', 4)], rows)
    result.data['otdf'] = {r['element']: r['after'] for r in rows}


def _taps(ctx, result, buses):
    """Effect of one tap step (up) of every transformer on the voltages and flows."""
    net = ctx.net
    taps = [int(i) for i in (net.trafo.index[net.trafo.in_service.astype(bool)] if len(net.trafo) else []) if net.trafo.tap_step_percent.at[i] == net.trafo.tap_step_percent.at[i]
            and (float(net.trafo.tap_step_percent.at[i]) or ('tap_step_degree' in net.trafo and float(net.trafo.tap_step_degree.fillna(0).at[i])))]
    if not taps:
        raise StudyError('No two-winding transformer has a tap step. Open the transformer and enter Tap Step Percent.')
    base_v = net.res_bus.vm_pu.copy()
    flows = {t: net[f'res_{t}'].iloc[:, 0].copy() for t in ('line', 'trafo') if len(net[t])}
    rows, detail = [], []
    for i in taps:
        old = net.trafo.tap_pos.at[i]
        now = float(old) if old == old else float(net.trafo.tap_neutral.at[i] if net.trafo.tap_neutral.at[i] == net.trafo.tap_neutral.at[i] else 0)
        net.trafo.at[i, 'tap_pos'] = now + 1
        ctx.solve(message=f"The load flow does not converge with one tap step at {ctx.name('trafo', i)}.", init='results')
        dv = 100 * (net.res_bus.vm_pu - base_v)
        moved = max(((abs(net[f'res_{t}'].iloc[:, 0].at[k] - f.at[k]), t, k, net[f'res_{t}'].iloc[:, 0].at[k] - f.at[k]) for t, f in flows.items() for k in f.index if f.at[k] == f.at[k]), default=None)
        net.trafo.at[i, 'tap_pos'] = old
        lv = int(net.trafo.lv_bus.at[i])
        top = dv.loc[buses].abs().idxmax()
        rows.append({'trafo': ctx.name('trafo', i), 'lv': float(dv.at[lv]), 'bus': ctx.name('bus', top), 'dv': float(dv.at[top]), 'branch': ctx.name(moved[1], moved[2]) if moved else '', 'dp': float(moved[3]) if moved else None, **ctx.row_ref('trafo', i)})
        detail += [{'trafo': ctx.name('trafo', i), 'bus': ctx.name('bus', b), 'dv': float(dv.at[b]), **ctx.row_ref('bus', b)} for b in buses if abs(dv.at[b]) > 0.01]
    rows.sort(key=lambda r: -abs(r['dv']))
    result.verdict('info', f"One tap step at {rows[0]['trafo']} moves the voltage most: {fmt(rows[0]['dv'], 3)} % at {rows[0]['bus']}.")
    result.table('Effect of one tap step up', [('trafo', 'Transformer'), ('lv', 'Low-voltage side (%)', 3), ('bus', 'Largest voltage change at'), ('dv', 'dV (%)', 3), ('branch', 'Largest flow change in'), ('dp', 'dP (MW)', 4)], rows)
    result.table('Voltages that move by more than 0.01 %', [('trafo', 'Transformer'), ('bus', 'Bus'), ('dv', 'dV (%)', 3)], sorted(detail, key=lambda r: -abs(r['dv'])))
    result.note('AC load flow with the tap one step higher than drawn. Phase-shifting steps move active power, voltage steps move reactive power.')
    return result.done()


def _outage(ctx, result):
    result.note(ctx.fix_converters())
    model = DcModel(ctx)
    net = ctx.net
    branches = [(t, int(i)) for t in ('line', 'trafo') for i in net[t].index if model.row(t, i) is not None]
    wanted = ctx.find('line', ctx.params.get('line_id'))
    rows, radial = [], []
    for table, i in branches:
        if wanted is not None and (table, i) != ('line', int(wanted)):
            continue
        k = model.row(table, i)
        column = model.lodf_column(k)
        if column is None:
            radial.append(ctx.name(table, i))
            continue
        effects = [(abs(column[model.row(t, j)]), t, j) for t, j in branches if (t, j) != (table, i)]
        for _, t, j in sorted(effects, reverse=True)[:(500 if wanted is not None else 3)]:
            m = model.row(t, j)
            after = model.flow[m] + column[m] * model.flow[k]
            rows.append({'out': ctx.name(table, i), 'flow': model.flow[k], 'element': ctx.name(t, j), 'lodf': column[m],
                         'before': model.flow[m], 'after': after, **ctx.row_ref(t, j)})
    if not rows and not radial:
        raise StudyError('There are no in-service lines or transformers to study.')
    if rows:
        top = max(rows, key=lambda r: abs(r['after']) - abs(r['before']))
        result.verdict('info', f"Losing {top['out']} moves the most power: {top['element']} goes from {fmt(abs(top['before']), 1)} to {fmt(abs(top['after']), 1)} MW.")
    else:
        result.verdict('info', 'The network is radial: every outage cuts something off, so no power moves to another branch.')
    result.table('Line outage distribution factors (LODF)',
                 [('out', 'Switched off'), ('flow', 'Its flow (MW)', 2), ('element', 'Element that takes over'), ('lodf', 'LODF', 4),
                  ('before', 'Before (MW)', 2), ('after', 'After (MW)', 2)], rows,
                 'LODF 0.6: 60 % of the lost flow moves to this element.' + ('' if wanted is not None else ' The three most affected elements per outage.'))
    if radial:
        result.note('Radial, so an outage cuts off what is behind it: ' + ', '.join(radial[:20]) + (' and more' if len(radial) > 20 else '') + '.')
    result.note('Linear (DC) model at the operating point of the AC load flow: active power only, voltages stay at their present values.')
    return result.done()
