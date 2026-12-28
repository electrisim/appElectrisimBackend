"""Cable pulling: tension and side wall pressure along a route, pulled from either end."""
from __future__ import annotations

import math

from .common import Result, StudyError, fmt, number, text_rows

G = 9.81


def route(text):
    """[(kind, length m, slope deg at its start, turn deg, radius, direction)] from the rows of the window."""
    out = []
    slope = 0.0
    for row in text_rows(text, ('kind', 'a', 'b', 'direction')):
        kind, a, b, turn = row['kind'].lower(), number(row['a']), number(row['b']), row['direction'].lower()
        if kind in ('kind', 'type'):
            continue
        if a is None or a <= 0 or not (kind.startswith('straight') or kind.startswith('bend')):
            raise StudyError(f"'{row['_line']}': write straight; length m; slope in degrees   or   bend; radius m; angle; horizontal, up or down.")
        if kind.startswith('straight'):
            slope = b if b is not None else slope
            out.append({'kind': 'straight', 'length': a, 'slope': slope, 'text': f'straight {a:g} m' + (f', {slope:+g}°' if slope else '')})
        else:
            if b is None or not 0 < b <= 180:
                raise StudyError(f"'{row['_line']}': the angle of a bend is between 0 and 180 degrees.")
            direction = turn if turn in ('up', 'down') else 'horizontal'
            out.append({'kind': 'bend', 'radius': a, 'angle': b, 'direction': direction, 'slope': slope, 'text': f'{direction} bend {b:g}°, {a:g} m radius'})
            slope += {'up': b, 'down': -b}.get(direction, 0)
    if not out:
        raise StudyError('Enter the route, one section per line.')
    return out


def reverse(sections):
    out = []
    for s in reversed(sections):
        s = dict(s)
        if s['kind'] == 'straight':
            s['slope'] = -s['slope']
        else:
            end = s['slope'] + {'up': s['angle'], 'down': -s['angle']}.get(s['direction'], 0)
            s['slope'] = -end
        out.append(s)
    return out


def pull(sections, weight, friction, start, factor):
    """[(tension N at the end, side pressure N/m, curve)] of every section. ``weight`` in N/m."""
    tension, out = start, []
    for s in sections:
        points, pressure = [tension], 0.0
        if s['kind'] == 'straight':
            angle = math.radians(s['slope'])
            tension = max(0.0, tension + weight * s['length'] * (friction * factor * math.cos(angle) + math.sin(angle)))
            length = s['length']
            points.append(tension)
        else:
            count = max(20, int(s['angle'] * 4))
            turn = math.radians(s['angle']) / count
            length = s['radius'] * math.radians(s['angle'])
            angle, sign = math.radians(s['slope']), {'up': 1, 'down': -1}.get(s['direction'], 0)

            def rate(t, at):
                # the pull presses the cable to the inside of the bend, its weight down
                if sign:
                    normal = abs(sign * t / s['radius'] - weight * math.cos(at))
                else:
                    normal = math.hypot(t / s['radius'], weight * math.cos(at))
                return s['radius'] * (friction * factor * normal + weight * math.sin(at))
            for _ in range(count):
                k1 = rate(tension, angle)
                k2 = rate(max(0.0, tension + k1 * turn / 2), angle + sign * turn / 2)
                tension = max(0.0, tension + k2 * turn)
                angle += sign * turn
                points.append(tension)
            pressure = max(points) / s['radius']
        out.append({'tension': tension, 'pressure': pressure, 'length': length, 'points': points})
    return out


def run(ctx):
    sections = route(ctx.params.get('route'))
    d, bore = ctx.num('cable_mm', 45.0, 1), ctx.num('duct_mm', 0.0, 0)
    count = int(ctx.num('cables', 1, 1, 4))
    weight = ctx.num('weight_kg_m', 3.0, 0.01) * count * G
    friction = ctx.num('friction', 0.35, 0.01, 2)
    factor, laid = 1.0, 'one cable'
    clearance = bore - d if bore else None
    if count >= 3 and bore:
        ratio = d / max(bore - d, 1e-6)
        if bore / d < 2.5 or ctx.text('formation', 'auto') == 'triangle':
            if ratio >= 1:
                raise StudyError('The cables do not fit into the duct.')
            factor, laid = 1 / math.sqrt(1 - ratio ** 2), 'triangle'
            factor_side = factor / 2
        else:
            factor, laid = 1 + 4 / 3 * ratio ** 2, 'cradle'
            factor_side = (3 * factor - 2) / 3
        # free height above the highest cable, from the geometry of three touching circles in a larger one
        clearance = bore / 2 - 1.366 * d + (bore - d) / 2 * math.sqrt(max(0.0, 1 - ratio ** 2)) if laid == 'triangle' else (bore - d) / 2 * (2 - 2 * ratio ** 2)
    else:
        factor_side = 1.0 / (count if count > 1 else 1)
    area, stress = ctx.num('area_mm2', 240.0, 0.5), {'copper': 70.0, 'aluminium': 40.0}.get(ctx.text('conductor', 'copper'), 70.0)
    allowed = ctx.num('max_tension_kn', None, 0.001)
    # with three single cables pulled together two of them carry the pull
    allowed = allowed * 1000 if allowed else stress * area * int(ctx.num('cores', 1, 1, 5)) * (min(count, 2) if count > 1 else 1)
    side = ctx.num('max_side_kn_m', 7.3, 0.01) * 1000
    back = ctx.num('back_tension_kn', 0.0, 0) * 1000
    ways = {}
    for name, part in (('from start to end', sections), ('from end to start', reverse(sections))):
        steps = pull(part, weight, friction, back, factor)
        ways[name] = {'sections': part, 'steps': steps, 'tension': max(max(s['points']) for s in steps), 'pressure': max(s['pressure'] for s in steps) * factor_side}
        ways[name]['use'] = max(ways[name]['tension'] / allowed, ways[name]['pressure'] / side)
    best = min(ways, key=lambda w: ways[w]['use'])
    good = ways[best]['use'] <= 1
    result = Result('Cable Pulling')
    if good:
        result.verdict('good', f"Pull {best}: {fmt(ways[best]['tension'] / 1000, 2)} kN, {fmt(allowed / 1000, 2)} kN allowed.", f"Highest side wall pressure {fmt(ways[best]['pressure'] / 1000, 2)} kN/m of {fmt(side / 1000, 2)} kN/m.")
    else:
        result.verdict('bad', f"The cable cannot be pulled in one go: the better direction ({best}) needs {fmt(ways[best]['tension'] / 1000, 2)} kN and presses with {fmt(ways[best]['pressure'] / 1000, 2)} kN/m.", 'A pit or an intermediate winch, wider bends, or more lubricant (less friction) help.')
    result.tile(f"{fmt(ways[best]['tension'] / 1000, 2)} kN", f'highest tension, {best}')
    result.tile(f"{fmt(ways[best]['pressure'] / 1000, 2)} kN/m", 'highest side wall pressure')
    result.tile(f"{fmt(sum(s['length'] for s in ways[best]['steps']), 0)} m", 'length of the route')
    series = []
    for name, w in ways.items():
        x, y, at = [], [], 0.0
        for s in w['steps']:
            n = len(s['points']) - 1
            x += [at + s['length'] * k / n for k in range(n + 1)]
            y += [p / 1000 for p in s['points']]
            at += s['length']
        series.append({'name': name, 'x': x, 'y': y})
    result.chart('Tension along the route', series, 'Distance pulled (m)', 'kN', limits=[{'axis': 'y', 'value': allowed / 1000, 'label': 'allowed'}] if ways[best]['tension'] > 0.3 * allowed else None)
    result.table(f'Sections, pulled {best}', [('n', 'No.', 0), ('text', 'Section'), ('length', 'Length (m)', 1), ('tension', 'Tension at its end (kN)', 2), ('pressure', 'Side wall pressure (kN/m)', 2)],
                 [{'n': k + 1, 'text': s['text'], 'length': r['length'], 'tension': r['tension'] / 1000, 'pressure': r['pressure'] * factor_side / 1000 or None, '_tone': 'bad' if r['tension'] > allowed or r['pressure'] * factor_side > side else ''} for k, (s, r) in enumerate(zip(ways[best]['sections'], ways[best]['steps']))])
    if bore:
        fill = 100 * count * d ** 2 / bore ** 2
        limit = {1: 53, 2: 31}.get(count, 40)
        jam = 1.05 * bore / d
        checks = [{'what': 'Filling of the duct (%)', 'value': fill, 'limit': f'{limit} at most', '_tone': 'bad' if fill > limit else ''}, {'what': 'Clearance (mm)', 'value': clearance, 'limit': '6 at least; 12 is better', '_tone': 'bad' if clearance < 6 else ''}]
        if count == 3:
            checks.append({'what': 'Jam ratio', 'value': jam, 'limit': 'not between 2.8 and 3.2', '_tone': 'bad' if 2.8 < jam < 3.2 else ''})
        result.table('Duct', [('what', 'Check'), ('value', 'Value', 2), ('limit', 'Limit')], checks)
        if any(c['_tone'] for c in checks):
            result.data['verdict']['detail'] += ' Check the duct: ' + ', '.join(c['what'].split(' (')[0].lower() for c in checks if c['_tone']) + '.'
            result.data['verdict']['tone'] = 'bad'
    result.note(f'Friction {friction:g}, weight correction {fmt(factor, 3)} ({laid}).', 'In bends the pressing force of the pull and the weight of the cable are followed step by step.', f'Allowed pull: {fmt(allowed / 1000, 2)} kN' + ('' if ctx.num('max_tension_kn', None, 0.001) else f' ({stress:g} N/mm² in the conductor, pulling eye)') + '. The data of the cable manufacturer decide.')
    return result.done(tension={k: w['tension'] for k, w in ways.items()}, pressure={k: w['pressure'] for k, w in ways.items()}, best=best)
