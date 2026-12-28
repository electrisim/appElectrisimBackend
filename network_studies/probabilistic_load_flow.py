"""Probabilistic load flow: voltages and loadings when loads and generation vary at random.

Monte Carlo (or quasi-Monte Carlo with a Sobol sequence). Loads and renewables follow the chosen
distributions; a common factor correlates the elements of a group.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, qmc

from .common import Result, StudyError, fmt, number


def wind_power(speed, cut_in=3.5, rated=12.5, cut_out=25.0):
    """Typical power curve in p.u.: cubic between cut-in and rated speed."""
    speed = np.asarray(speed, float)
    ramp = (speed ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3)
    return np.where((speed < cut_in) | (speed >= cut_out), 0.0, np.clip(ramp, 0.0, 1.0))


def samples(count, loads, gens, rho_load, rho_gen, quasi, seed):
    """Standard normal samples (count x elements), correlated inside each group by one common factor."""
    size = loads + gens + 2
    if quasi and size <= 1000:
        uniform = qmc.Sobol(size, scramble=True, seed=seed).random(count)
        z = norm.ppf(np.clip(uniform, 1e-9, 1 - 1e-9))
    else:
        z = np.random.default_rng(seed).standard_normal((count, size))
    out = [math.sqrt(rho) * z[:, [k]] + math.sqrt(1 - rho) * part for k, rho, part in ((0, rho_load, z[:, 2:2 + loads]), (1, rho_gen, z[:, 2 + loads:]))]
    return out


def _measured(ctx):
    """Measured powers: a header with element names, then one row of MW values per time. Keeps their correlation."""
    lines = [l for l in str(ctx.params.get('series') or '').splitlines() if l.strip()]
    if not lines:
        return None
    sep = ';' if ';' in lines[0] else ('\t' if '\t' in lines[0] else ',')
    names = [c.strip() for c in lines[0].split(sep) if c.strip()]
    rows = [[number(c) for c in l.split(sep)[:len(names)]] for l in lines[1:]]
    if len(rows) < 10 or any(len(r) != len(names) or None in r for r in rows):
        raise StudyError('Measured series: a first line with the names, then at least 10 lines with one MW value for each.')
    return names, np.array(rows)


def run(ctx):
    ctx.require_network('Probabilistic load flow')
    net = ctx.net
    ctx.solve()
    count = int(ctx.num('samples', 500, 50, 5000))
    quasi = ctx.text('method', 'quasi') == 'quasi'
    sigma = ctx.num('load_sigma_percent', 10.0, 0, 100) / 100
    shape = ctx.text('load_distribution', 'normal')
    model = ctx.text('renewables', 'wind')
    vmin, vmax, load_max = ctx.num('min_vm_pu', 0.95), ctx.num('max_vm_pu', 1.05), ctx.num('max_loading_percent', 100.0)
    n_load, n_gen = len(net.load), len(net.sgen)
    if not n_load and not n_gen:
        raise StudyError('There is no load or static generator that could vary.')
    z_load, z_gen = samples(count, n_load, n_gen, ctx.num('load_correlation', 0.5, 0, 1), ctx.num('renewable_correlation', 0.8, 0, 1), quasi, 7)
    if shape == 'uniform':
        f_load = 1 + sigma * math.sqrt(3) * (2 * norm.cdf(z_load) - 1)
    elif shape == 'lognormal':
        s = math.sqrt(math.log(1 + sigma ** 2))
        f_load = np.exp(s * z_load - s ** 2 / 2)
    else:
        f_load = 1 + sigma * z_load
    f_load = np.clip(f_load, 0, None)
    u_gen = norm.cdf(z_gen)
    if model == 'wind':
        k, mean = ctx.num('weibull_k', 2.0, 0.5, 10), ctx.num('mean_wind', 7.5, 1, 20)
        speed = mean / math.gamma(1 + 1 / k) * (-np.log(np.clip(1 - u_gen, 1e-12, 1))) ** (1 / k)
        f_gen = wind_power(speed)
    elif model == 'normal':
        f_gen = np.clip(1 + ctx.num('renewable_sigma_percent', 20.0, 0, 200) / 100 * z_gen, 0, None)
    else:
        f_gen = np.ones_like(u_gen)
    measured = _measured(ctx)
    if measured:
        names, table = measured
        pick = np.random.default_rng(5).integers(0, len(table), count) if len(table) > count or not quasi else np.resize(np.random.default_rng(5).permutation(len(table)), count)
        done_names = []
        for column, ref in enumerate(names):
            for t, factors in (('load', f_load), ('sgen', f_gen)):
                i = ctx.find(t, ref) if len(net[t]) else None
                if i is not None:
                    now = float(net[t].p_mw.at[i] * net[t].scaling.at[i])
                    if abs(now) < 1e-12:
                        raise StudyError(f"'{ref}' has 0 MW in the diagram, so its series cannot be scaled to it.")
                    factors[:, list(net[t].index).index(i)] = table[pick, column] / now
                    done_names.append(ref)
                    break
            else:
                raise StudyError(f"Measured series: there is no load or static generator called '{ref}'.")
    base = {t: (net[t].p_mw.to_numpy(float).copy(), net[t].q_mvar.to_numpy(float).copy()) for t in ('load', 'sgen') if len(net[t])}
    buses = ctx.supplied()
    branches = [(t, i) for t, i, _ in ctx.branch_loadings()]
    volts, loads, losses, failed = [], [], [], 0
    for n in range(count):
        if n_load:
            net.load['p_mw'], net.load['q_mvar'] = base['load'][0] * f_load[n], base['load'][1] * f_load[n]
        if n_gen:
            net.sgen['p_mw'], net.sgen['q_mvar'] = base['sgen'][0] * f_gen[n], base['sgen'][1] * f_gen[n]
        if not ctx.try_solve(init='results', max_plans=1) and not ctx.try_solve():
            failed += 1
            continue
        volts.append(net.res_bus.vm_pu.loc[buses].to_numpy(float))
        loads.append([float(net[f'res_{t}'].loading_percent.at[i]) for t, i in branches])
        losses.append(ctx.losses_mw())
    if len(volts) < 20:
        raise StudyError(f'Only {len(volts)} of {count} samples solved. The network is too weak for this spread.')
    volts, loads, losses = np.array(volts), np.array(loads), np.array(losses)
    done = len(volts)

    def error(p):
        """Half width of the 95 % confidence interval of a probability, in %."""
        return 196 * math.sqrt(max(p * (1 - p), 1 / done) / done)
    bus_rows = []
    for k, b in enumerate(buses):
        v = volts[:, k]
        low, high = float((v < vmin).mean()), float((v > vmax).mean())
        bus_rows.append({'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'mean': v.mean(), 'std': v.std(ddof=1), 'p5': np.percentile(v, 5), 'p95': np.percentile(v, 95), 'min': v.min(), 'max': v.max(),
                         'low': 100 * low, 'high': 100 * high, '_k': k, '_tone': 'bad' if low + high > 0.05 else None, **ctx.row_ref('bus', b)})
    bus_rows.sort(key=lambda r: (-(r['low'] + r['high']), -r['std']))
    branch_rows = []
    for k, (t, i) in enumerate(branches):
        x = loads[:, k]
        over = float((x > load_max).mean())
        branch_rows.append({'kind': ctx.BRANCH_LABEL[t], 'element': ctx.name(t, i), 'mean': x.mean(), 'std': x.std(ddof=1), 'p95': np.percentile(x, 95), 'max': x.max(), 'over': 100 * over, '_k': k,
                            '_tone': 'bad' if over > 0.05 else None, **ctx.row_ref(t, i)})
    branch_rows.sort(key=lambda r: (-r['over'], -r['p95']))
    any_low = float(((volts < vmin) | (volts > vmax)).any(axis=1).mean())
    any_over = float((loads > load_max).any(axis=1).mean()) if len(branches) else 0.0
    result = Result('Load Flow: Probabilistic')
    result.verdict('bad' if max(any_low, any_over) > 0.05 else 'good', f'A voltage leaves its band with a probability of {fmt(100 * any_low, 1)} %, an element is overloaded with {fmt(100 * any_over, 1)} %.',
                   f'{done} load flows. The 95 % confidence interval of these values is about ±{fmt(max(error(any_low), error(any_over)), 1)} %.')
    result.tile(f'{fmt(100 * any_low, 1)} %', f'a voltage outside {vmin:g} to {vmax:g} p.u.')
    result.tile(f'{fmt(100 * any_over, 1)} %', f'a loading above {load_max:g} %')
    result.tile(f'{fmt(losses.mean(), 3)} ± {fmt(losses.std(ddof=1), 3)} MW', 'losses, mean and standard deviation')
    grid = np.linspace(0, 100, 101)
    shown = [r for r in bus_rows if r['std'] > 1e-7][:5]
    if shown:
        result.chart('Voltage: share of the samples below a value', [{'name': r['bus'], 'x': np.percentile(volts[:, r['_k']], grid).tolist(), 'y': grid.tolist()} for r in shown], 'Voltage (p.u.)', '% of samples', note='The five buses with the largest risk.')
    if branch_rows:
        result.chart('Loading: share of the samples below a value', [{'name': r['element'], 'x': np.percentile(loads[:, r['_k']], grid).tolist(), 'y': grid.tolist()} for r in branch_rows[:5]], 'Loading (%)', '% of samples')
    result.table('Buses', [('bus', 'Bus'), ('vn', 'kV', 2), ('mean', 'Mean (p.u.)', 4), ('std', 'Std. deviation', 5), ('p5', '5 %', 4), ('p95', '95 %', 4), ('min', 'Lowest', 4), ('max', 'Highest', 4), ('low', 'Too low (%)', 2), ('high', 'Too high (%)', 2)],
                 [{k: v for k, v in r.items() if k != '_k'} for r in bus_rows])
    result.table('Lines and transformers', [('kind', 'Type'), ('element', 'Element'), ('mean', 'Mean (%)', 1), ('std', 'Std. deviation', 2), ('p95', '95 % (%)', 1), ('max', 'Highest (%)', 1), ('over', 'Overloaded (% of samples)', 2)],
                 [{k: v for k, v in r.items() if k != '_k'} for r in branch_rows])
    if measured:
        result.note(f"Measured series used for {', '.join(done_names[:8])}: rows are drawn as a whole, so their correlation stays.")
    result.note(f'Loads: {shape} distribution around the diagram values with {100 * sigma:g} % standard deviation, constant power factor.',
                {'wind': 'Static generators: wind power from a Weibull wind speed and a typical power curve; the diagram value is the rated power.', 'normal': 'Static generators: normal distribution around the diagram values.'}.get(model, 'Static generators: constant at the diagram values.'),
                f'{failed} samples had no load flow solution and are not in the statistics.' if failed else '', 'Quasi-Monte Carlo (Sobol sequence): the confidence interval is a cautious estimate.' if quasi else '')
    return result.done(stats={'mean_vm': {r['bus']: r['mean'] for r in bus_rows}, 'std_vm': {r['bus']: r['std'] for r in bus_rows}, 'samples': done})
