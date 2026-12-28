"""Lightning protection: is it needed, and which class (risk of loss of human life, method of IEC 62305-2)."""
from __future__ import annotations

import math

from .common import Result, fmt

PB = {'none': 1.0, 'IV': 0.2, 'III': 0.1, 'II': 0.05, 'I': 0.02}                 # physical damage in spite of the protection system
PSPD = {'none': 1.0, 'III-IV': 0.05, 'II': 0.02, 'I': 0.01}                          # coordinated surge protection
PLACE = {'surrounded': 0.25, 'similar': 0.5, 'isolated': 1.0, 'hilltop': 2.0}
AREA = {'rural': 1.0, 'suburban': 0.5, 'urban': 0.1, 'tall': 0.01}
FIRE = {'explosion': 1.0, 'high': 0.1, 'ordinary': 0.01, 'low': 0.001, 'none': 0.0}
FLOOR = {'soil': 0.01, 'marble': 0.001, 'carpet': 0.0001, 'wood': 0.00001}
USE = {'hospital': 0.1, 'school': 0.1, 'public': 0.05, 'industry': 0.02, 'other': 0.01}
PANIC = {'none': 1.0, 'low': 2.0, 'average': 5.0, 'high': 10.0}


def risks(p, lps, spd):
    """Components of the risk R1 per year."""
    ng, l, w, h = p['ng'], p['l'], p['w'], p['h']
    ad = l * w + 2 * 3 * h * (l + w) + math.pi * (3 * h) ** 2
    nd = ng * ad * p['cd'] * 1e-6
    nm = ng * (2 * 500 * (l + w) + math.pi * 500 ** 2) * 1e-6
    pb, pspd = PB[lps], PSPD[spd]
    peb = {'none': 1.0 if lps == 'none' else 0.05, 'III-IV': 0.05, 'II': 0.02, 'I': 0.01}[spd]
    withstand = p['uw']
    pli = 1.0 if withstand <= 1 else 0.6 if withstand <= 1.5 else 0.3 if withstand <= 2.5 else 0.16 if withstand <= 4 else 0.1
    time = p['hours'] / 8760
    la, lb = p['floor'] * 1e-2 * time, p['fire_protection'] * p['fire'] * p['panic'] * p['use'] * time
    lo = p['lo'] * time
    out = {'RA: touch and step voltage, strike to the building': nd * pb * p['pta'] * la, 'RB: fire, strike to the building': nd * pb * lb, 'RC: failure of systems, strike to the building': nd * pspd * lo, 'RM: failure of systems, strike nearby': nm * pspd * min(1, 1 / withstand) ** 2 * lo * p['wiring'] ** 2}
    ru = rv = rw = rz = 0.0
    for length, buried in p['lines']:
        ci = 0.5 if buried else 1.0
        nl = ng * 40 * length * ci * p['ce'] * p['ct'] * 1e-6
        ni = ng * 4000 * length * ci * p['ce'] * p['ct'] * 1e-6
        ru += nl * peb * la
        rv += nl * peb * lb
        rw += nl * pspd * lo
        rz += ni * pspd * pli * lo
    out.update({'RU: touch voltage, strike to a line': ru, 'RV: fire, strike to a line': rv, 'RW: failure of systems, strike to a line': rw, 'RZ: failure of systems, strike near a line': rz})
    return out, nd, ad


def run(ctx):
    lines = [(ctx.num('power_line_m', 1000.0, 0), ctx.text('power_line', 'buried') == 'buried'), (ctx.num('data_line_m', 1000.0, 0), ctx.text('data_line', 'buried') == 'buried')]
    p = {'ng': ctx.num('ng', 2.5, 0.01, 100), 'l': ctx.num('length_m', 40.0, 1), 'w': ctx.num('width_m', 20.0, 1), 'h': ctx.num('height_m', 12.0, 0.5), 'cd': PLACE.get(ctx.text('place', 'similar'), 0.5), 'ce': AREA.get(ctx.text('area', 'suburban'), 0.5), 'ct': 0.2 if ctx.flag('own_transformer', False) else 1.0,
         'fire': FIRE.get(ctx.text('fire', 'ordinary'), 0.01), 'floor': FLOOR.get(ctx.text('floor', 'marble'), 0.001), 'use': USE.get(ctx.text('use', 'other'), 0.01), 'panic': PANIC.get(ctx.text('panic', 'none'), 1.0), 'fire_protection': {'none': 1.0, 'manual': 0.5, 'automatic': 0.2}.get(ctx.text('fire_protection', 'manual'), 1.0),
         'hours': ctx.num('hours', 8760, 1, 8760), 'uw': ctx.num('withstand_kv', 1.5, 0.35, 10), 'pta': 1.0, 'lo': {'none': 0.0, 'hospital': 0.001, 'intensive': 0.01, 'explosive': 0.1}.get(ctx.text('systems', 'none'), 0.0), 'wiring': 0.2, 'lines': [x for x in lines if x[0] > 0]}
    allowed = ctx.num('tolerable', 1e-5, 1e-9, 1)
    now_lps, now_spd = ctx.text('lps', 'none'), ctx.text('spd', 'none')
    now_lps, now_spd = now_lps if now_lps in PB else 'none', now_spd if now_spd in PSPD else 'none'
    parts, nd, ad = risks(p, now_lps, now_spd)
    total = sum(parts.values())
    options = []
    for lps in PB:
        for spd in PSPD:
            r = sum(risks(p, lps, spd)[0].values())
            options.append({'lps': lps, 'spd': spd, 'risk': r, 'ok': r <= allowed, 'effort': list(PB).index(lps) * 3 + list(PSPD).index(spd)})
    fits = sorted((o for o in options if o['ok']), key=lambda o: o['effort'])

    def words(o):
        return ('no lightning protection system' if o['lps'] == 'none' else f"a lightning protection system of class {o['lps']}") + (' and no surge protection' if o['spd'] == 'none' else f" and surge protection for level {o['spd']}")

    def power(value):
        return f'{value * 1e5:.3g} · 10⁻⁵'
    result = Result('Lightning Risk')
    if total <= allowed:
        result.verdict('good', f'The risk of {power(total)} a year is below the tolerable {power(allowed)}.', f'With {words({"lps": now_lps, "spd": now_spd})}.')
    elif fits:
        result.verdict('bad', f'Protection is needed: the risk is {power(total)} a year, {power(allowed)} is tolerable.', f'The smallest measure that is enough: {words(fits[0])}.')
    else:
        result.verdict('bad', f'The risk is {power(total)} a year, and none of the standard measures brings it below {power(allowed)}.', 'Lower the fire load, add automatic fire fighting, or divide the building.')
    result.tile(f'{nd * 1000:.3g}', 'strikes to the building in 1000 years')
    result.tile(f'{fmt(ad, 0)} m²', 'collection area')
    names = [k for k, v in parts.items() if v > 0]
    if names:
        result.chart('Parts of the risk', [{'name': 'risk', 'x': names, 'y': [parts[k] * 1e5 for k in names]}], '', '10⁻⁵ a year', kind='bar')
    result.table('Measures compared', [('lps', 'Lightning protection system'), ('spd', 'Surge protection'), ('risk', 'Risk (10⁻⁵ a year)', 3), ('ok', 'Enough')], [{'lps': 'none' if o['lps'] == 'none' else f"class {o['lps']}", 'spd': 'none' if o['spd'] == 'none' else f"level {o['spd']}", 'risk': o['risk'] * 1e5, 'ok': 'yes' if o['ok'] else 'no'} for o in sorted(options, key=lambda o: o['effort'])])
    result.note('Only the loss of human life is judged (risk R1), for the building as one zone.', f"Ground flash density {p['ng']:g} per km² and year. Take the value of your area from the national lightning map.", 'The probabilities and loss factors are the usual values of the method. Some countries set their own: check them with the national supplement before you use the result as evidence.')
    return result.done(risk=total, parts=parts, nd=nd, ad=ad, best=[fits[0]['lps'], fits[0]['spd']] if fits else None)
