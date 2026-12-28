"""Investment comparison: net present cost of variants, with losses and interruptions, and the best year to build."""
from __future__ import annotations

from .common import Result, StudyError, fmt, number, text_rows


def run(ctx):
    rate, years = ctx.num('interest_percent', 6.0, 0, 50) / 100, int(ctx.num('years', 30, 1, 80))
    price, growth = ctx.num('price_mwh', 80.0, 0), ctx.num('price_growth_percent', 0.0, -20, 30) / 100
    ens_price, load_growth = ctx.num('price_ens_mwh', 5000.0, 0), ctx.num('load_growth_percent', 0.0, -10, 20) / 100
    variants = []
    for row in text_rows(ctx.params.get('variants'), ('name', 'invest', 'upkeep', 'losses', 'ens', 'life')):
        values = [number(row[k]) for k in ('invest', 'upkeep', 'losses', 'ens', 'life')]
        if values[0] is None:
            if not variants:
                continue
            raise StudyError(f"Variant '{row['_line']}': the investment is missing.")
        variants.append({'name': row['name'], 'invest': values[0], 'upkeep': values[1] or 0.0, 'losses': values[2] or 0.0, 'ens': values[3] or 0.0, 'life': int(values[4] or 40)})
    if len(variants) < 2:
        raise StudyError('Enter at least two variants. The first one is the reference (for example "Do nothing").')

    def yearly(v, year):
        """Running cost in a year: losses grow with the square of the load, energy not supplied in proportion."""
        load = (1 + load_growth) ** (year - 1)
        return v['upkeep'] + (v['losses'] * load ** 2 * price + v['ens'] * load * ens_price) * (1 + growth) ** (year - 1)

    def present(v, build=0, base=None):
        """Net present cost when ``v`` is built at the end of year ``build``; until then ``base`` runs."""
        total, running = 0.0, []
        for year in range(1, years + 1):
            cost = yearly(v if year > build else base, year)
            total += cost / (1 + rate) ** year
            running.append(total)
        invest, year = 0.0, build
        while year < years:
            used = min(v['life'], years - year)
            invest += v['invest'] / (1 + rate) ** year
            if used < v['life']:             # what is left of the last asset counts as its remaining value
                invest -= v['invest'] * (1 - used / v['life']) / (1 + rate) ** years
            year += v['life']
        return total + invest, invest, running
    reference = variants[0]
    rows, series = [], []
    zero = present(reference)[0]
    for v in variants:
        total, invest, running = present(v)
        saving = [yearly(reference, y) - yearly(v, y) for y in range(1, years + 1)]
        extra, left, payback = v['invest'] - reference['invest'], v['invest'] - reference['invest'], None
        for y, s in enumerate(saving, 1):
            left -= s / (1 + rate) ** y
            if left <= 0 and extra > 0:
                payback = y
                break
        rows.append({'name': v['name'], 'invest': v['invest'], 'running': total - invest, 'total': total, 'gain': zero - total, 'payback': payback})
        series.append({'name': v['name'], 'x': list(range(0, years + 1)), 'y': [v['invest']] + [v['invest'] + r for r in running]})
    best = min(rows, key=lambda r: r['total'])
    winner = next(v for v in variants if v['name'] == best['name'])
    result = Result('Investment Comparison')
    if winner is reference:
        result.verdict('info', f"{reference['name']} stays the cheapest: {fmt(best['total'], 0)} over {years} years.", 'No variant earns its investment back.')
    else:
        result.verdict('good', f"{best['name']} is the cheapest: {fmt(best['gain'], 0)} less than {reference['name']} over {years} years.", f"It pays back after {best['payback']} years." if best['payback'] else '')
        timing = [(present(winner, b, reference)[0], b) for b in range(0, min(years, 26))]
        cheapest = min(timing)
        result.tile('now' if cheapest[1] == 0 else f'in {cheapest[1]} years', f"best time to build {best['name']}")
        result.chart(f"Total cost against the year {best['name']} is built", [{'name': 'Net present cost', 'x': [b for _c, b in timing], 'y': [c for c, _b in timing]}], 'Built after (years)', 'net present cost')
    result.tile(fmt(best['total'], 0), f"net present cost of {best['name']}")
    result.chart('Cost added up over the years', series, 'Year', 'present value', note='Investment in year 0, then losses, interruptions and upkeep, discounted.')
    result.table('Variants', [('name', 'Variant'), ('invest', 'Investment', 0), ('running', 'Losses, interruptions, upkeep (present value)', 0), ('total', 'Net present cost', 0), ('gain', f"Better than {reference['name']}", 0), ('payback', 'Payback (years)', 0)], sorted(rows, key=lambda r: r['total']))
    result.note(f'Interest {100 * rate:g} %, {price:g} per MWh of losses rising {100 * growth:g} % a year, {ens_price:g} per MWh not supplied, load growth {100 * load_growth:g} % a year.',
                'Straight-line remaining value at the end of the period; assets are replaced when their life is over.', 'Losses come from Load Flow or Economic Analysis, energy not supplied from Reliability of Supply.')
    return result.done(totals={r['name']: r['total'] for r in rows})
