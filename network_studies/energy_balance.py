"""Energy balance per transformer: energy fed, energy billed, technical losses, and what stays unexplained."""
from __future__ import annotations

from .common import Result, StudyError, fmt, number, plural, text_rows
from .load_schedule import below


def run(ctx):
    ctx.require_network('Energy balance')
    net = ctx.net
    hours = ctx.num('hours', 720, 1, 8784)
    form = ctx.num('form_factor', 1.15, 1, 3)
    limit = ctx.num('limit_percent', 3.0, 0.1, 100)
    fed, billed = {}, {}
    for row in text_rows(ctx.params.get('energies'), ('name', 'mwh')):
        mwh = number(row['mwh'])
        if mwh is None:
            if not fed and not billed:
                continue
            raise StudyError(f"'{row['_line']}': write transformer or load; MWh.")
        hit = next(((t, int(ctx.find(t, row['name']))) for t in ('trafo', 'load') if len(net[t]) and ctx.find(t, row['name']) is not None), None)
        if hit is None:
            raise StudyError(f"There is no transformer or load '{row['name']}'.")
        (fed if hit[0] == 'trafo' else billed)[hit[1]] = mwh
    if not fed:
        raise StudyError('Enter the metered energy of at least one transformer.')
    for i in net.load.index:
        if int(i) in billed:
            old = complex(net.load.p_mw.at[i], net.load.q_mvar.at[i])
            net.load.at[i, 'p_mw'] = billed[int(i)] / hours
            net.load.at[i, 'q_mvar'] = billed[int(i)] / hours * (old.imag / old.real if old.real else 0.3)
            net.load.at[i, 'scaling'] = 1.0
    ctx.solve()
    rows = []
    for i, energy in fed.items():
        buses = below(net, 'trafo', i)
        if buses is None:
            rows.append({'name': ctx.name('trafo', i), 'fed': energy, 'state': 'not radial: no balance possible', **ctx.row_ref('trafo', i)})
            continue
        loads = [k for k in net.load.index if int(net.load.bus.at[k]) in buses and bool(net.load.in_service.at[k])]
        missing = [k for k in loads if int(k) not in billed]
        sold = sum(billed.get(int(k), float(net.load.p_mw.at[k]) * float(net.load.scaling.at[k]) * hours) for k in loads)
        idle = float(net.trafo.pfe_kw.at[i]) / 1000 * float(net.trafo.parallel.at[i])
        lines = float(net.res_line.pl_mw[net.line.from_bus.isin(buses) & net.line.to_bus.isin(buses)].sum()) if len(net.line) else 0.0
        inner = [k for k in net.trafo.index if k != i and int(net.trafo.hv_bus.at[k]) in buses]
        copper = max(0.0, float(net.res_trafo.pl_mw.at[i]) - idle) + lines + float(net.res_trafo.pl_mw.loc[inner].sum())
        technical = (idle + copper * form ** 2) * hours
        rest = energy - sold - technical
        percent = 100 * rest / energy if energy else 0.0
        suspicious = percent > limit
        rows.append({'name': ctx.name('trafo', i), 'fed': energy, 'sold': sold, 'technical': technical, 'rest': rest, 'percent': percent, 'state': 'check the meters and connections' if suspicious else 'more billed than fed: check the data' if percent < -limit else 'fine', 'n': len(missing), '_tone': 'bad' if suspicious or percent < -limit else '', **ctx.row_ref('trafo', i)})
    known = [r for r in rows if 'percent' in r]
    bad = sorted((r for r in known if r['_tone']), key=lambda r: -abs(r['percent']))
    result = Result('Energy Balance')
    result.verdict('bad' if bad else 'good' if known else 'info', f"{plural(len(bad), 'transformer')} with energy that nobody was billed for: " + ', '.join(f"{r['name']} ({fmt(r['percent'], 1)} %)" for r in bad[:4]) + '.' if bad else f'The balance closes within {limit:g} % at every transformer.' if known else 'No transformer could be balanced.')
    result.tile(f"{fmt(sum(r['fed'] for r in rows), 1)} MWh", 'fed in')
    result.tile(f"{fmt(sum(r['technical'] for r in known), 2)} MWh", 'technical losses')
    result.tile(f"{fmt(sum(r['rest'] for r in known), 2)} MWh", 'unexplained')
    result.table('Transformers', [('name', 'Transformer'), ('fed', 'Metered (MWh)', 2), ('sold', 'Billed (MWh)', 2), ('technical', 'Technical losses (MWh)', 3), ('rest', 'Unexplained (MWh)', 2), ('percent', 'Unexplained (%)', 1), ('n', 'Loads without a bill', 0), ('state', 'Result')], sorted(rows, key=lambda r: -r.get('percent', -1e9)))
    result.note(f'{hours:g} hours. Technical losses: load flow with the mean loads; the copper losses are raised by the square of the form factor {form:g} because the load is not even.', 'Loads without a bill count with the power of the diagram.')
    return result.done(rest={r['name']: r.get('percent') for r in rows})
