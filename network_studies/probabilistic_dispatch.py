"""Probabilistic optimal dispatch: cost and line limits when load and renewables vary (linear OPF per sample)."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from .common import Result, StudyError, fmt
from .dcmodel import DcModel
from .n2_contingency import _rating_mva
from .probabilistic_load_flow import samples, wind_power
from .unit_commitment import _units


def run(ctx):
    ctx.require_network('Probabilistic dispatch')
    converters = ctx.fix_converters()
    net = ctx.net
    count = int(ctx.num('samples', 300, 20, 3000))
    units, assumed = _units(ctx)
    model = DcModel(ctx)
    typed = {(u['table'], u['idx']) for u in units}
    loads = [(int(i), model.bus_pos(net.load.bus.at[i]), float(net.load.p_mw.at[i] * net.load.scaling.at[i])) for i in (net.load.index[net.load.in_service.astype(bool)] if len(net.load) else [])]
    green = [(int(i), model.bus_pos(net.sgen.bus.at[i]), float(net.sgen.p_mw.at[i] * net.sgen.scaling.at[i])) for i in (net.sgen.index[net.sgen.in_service.astype(bool)] if len(net.sgen) else []) if ('sgen', int(i)) not in typed]
    loads, green = [x for x in loads if x[1] is not None], [x for x in green if x[1] is not None]
    if not loads:
        raise StudyError('There is no load in service.')
    sigma = ctx.num('load_sigma_percent', 10.0, 0, 100) / 100
    z_load, z_gen = samples(count, len(loads), len(green), ctx.num('load_correlation', 0.5, 0, 1), ctx.num('renewable_correlation', 0.8, 0, 1), True, 11)
    f_load = np.clip(1 + sigma * z_load, 0, None)
    mean = ctx.num('mean_wind', 7.5, 1, 20)
    f_gen = wind_power(mean / math.gamma(1.5) * np.sqrt(-np.log(np.clip(1 - norm.cdf(z_gen), 1e-12, 1)))) if ctx.text('renewables', 'wind') == 'wind' else np.ones_like(z_gen)
    watched = [(t, int(i), model.row(t, i), _rating_mva(net, t, i) * ctx.num('max_loading_percent', 100.0, 1) / 100) for t in ('line', 'trafo') for i in net[t].index if model.row(t, i) is not None]
    h = model.ptdf[[w[2] for w in watched]]
    limit = np.array([w[3] for w in watched])
    n_u, n_g, n_l = len(units), len(green), len(loads)
    a_flow = np.hstack([h[:, [model.bus_pos(u['bus']) for u in units]], -h[:, [g[1] for g in green]], h[:, [x[1] for x in loads]]])
    cost = np.r_[[u['cost'] for u in units], np.zeros(n_g), np.full(n_l, 5000.0)]
    balance = np.r_[np.ones(n_u), -np.ones(n_g), np.ones(n_l)][None, :]
    totals, power, spilled, missing, busy = [], [], [], [], np.zeros(len(watched))
    rows_used = set()
    for s in range(count):
        p_load = np.array([x[2] for x in loads]) * f_load[s]
        p_gen = np.array([x[2] for x in green]) * f_gen[s] if green else np.zeros(0)
        base = h[:, [g[1] for g in green]] @ p_gen - h[:, [x[1] for x in loads]] @ p_load
        bounds = [(u['pmin'] if u['table'] != 'ext_grid' else 0.0, u['pmax']) for u in units] + [(0, max(p, 0)) for p in p_gen] + [(0, max(p, 0)) for p in p_load]
        need = [p_load.sum() - p_gen.sum()]
        for _ in range(12):          # only the line limits that matter
            use = sorted(rows_used)
            a_ub = np.vstack([a_flow[use], -a_flow[use]]) if use else None
            b_ub = np.r_[limit[use] - base[use], limit[use] + base[use]] if use else None
            out = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=balance, b_eq=need, bounds=bounds, method='highs')
            if not out.success:
                break
            flow = base + a_flow @ out.x
            new = {int(k) for k in np.nonzero(np.abs(flow) > limit * 1.0001 + 1e-6)[0]} - rows_used
            if not new:
                break
            rows_used |= new
        if not out.success:
            continue
        x = out.x
        totals.append(float(np.dot(cost[:n_u], x[:n_u])))
        power.append(x[:n_u])
        spilled.append(float(x[n_u:n_u + n_g].sum()))
        missing.append(float(x[n_u + n_g:].sum()))
        busy += np.abs(flow) > limit * 0.9999
    if len(totals) < 10:
        raise StudyError('Hardly any sample has a feasible dispatch. Check the maximum and minimum powers of the units.')
    totals, power, spilled, missing = np.array(totals), np.array(power), np.array(spilled), np.array(missing)
    n = len(totals)
    result = Result('Probabilistic Dispatch')
    result.note(converters)
    result.verdict('info', f'The dispatch costs {fmt(totals.mean(), 0)} an hour on average, and less than {fmt(np.percentile(totals, 95), 0)} in 95 % of the cases.', f'{n} samples. Load has to be shed in {fmt(100 * (missing > 1e-3).mean(), 1)} % of them, renewables are curtailed in {fmt(100 * (spilled > 1e-3).mean(), 1)} %.')
    result.tile(f'{fmt(totals.mean(), 0)} ± {fmt(totals.std(ddof=1), 0)}', 'cost per hour, mean and standard deviation')
    result.tile(f'{fmt(spilled.mean(), 2)} MW', 'curtailed on average')
    grid = np.linspace(0, 100, 101)
    result.chart('Cost: share of the samples below a value', [{'name': 'Cost', 'x': np.percentile(totals, grid).tolist(), 'y': grid.tolist()}], 'Cost per hour', '% of samples')
    result.table('Units', [('name', 'Unit'), ('mean', 'Mean (MW)', 2), ('std', 'Std. deviation (MW)', 2), ('p5', '5 % (MW)', 2), ('p95', '95 % (MW)', 2), ('full', 'At its maximum (% of samples)', 1)],
                 [{'name': u['name'], 'mean': power[:, k].mean(), 'std': power[:, k].std(ddof=1), 'p5': np.percentile(power[:, k], 5), 'p95': np.percentile(power[:, k], 95), 'full': 100 * float((power[:, k] > u['pmax'] - 1e-4).mean()), **ctx.row_ref(u['table'], u['idx'])} for k, u in enumerate(units)])
    limiting = [{'element': ctx.name(w[0], w[1]), 'share': 100 * b / n, **ctx.row_ref(w[0], w[1])} for w, b in zip(watched, busy) if b]
    if limiting:
        result.table('Elements at their limit', [('element', 'Element'), ('share', '% of samples', 1)], sorted(limiting, key=lambda r: -r['share']))
    if assumed:
        result.note('No cost given, 50 per MWh used: ' + ', '.join(assumed[:12]) + '.')
    result.note('Linear network model without losses, normal distribution of the loads.' + (' Wind power from a Weibull wind speed.' if len(green) else ''))
    return result.done(mean_cost=float(totals.mean()), std_cost=float(totals.std(ddof=1)))
