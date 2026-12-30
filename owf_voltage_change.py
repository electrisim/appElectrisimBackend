# -*- coding: utf-8 -*-
"""Rapid voltage changes (RVC) at the connection point of a designed offshore wind farm.

Switching operations and outages are compared with the limits of ENA Engineering Recommendation P28 Issue 2 (2018), which
the British Grid Code uses as well, or with the user's own limits. As P28 asks for: minimum short-circuit power, r.m.s. voltage
over one cycle refreshed every half cycle (IEC 61000-4-30), transformers closed at a voltage zero with 0.5 pu of remanent flux.

    load flow    cables, filter, STATCOM, loss of a circuit: the state before and right after, with the tap changers and the
                 STATCOMs as they were, and the state after the STATCOMs in service have brought the voltage back within their rating
    simulation   inrush of the transformers: a saturable core for each phase behind the impedance of the grid
"""
from __future__ import annotations

import math

import numpy as np

KNEE = 1.2                  # flux (pu) where the core saturates
MAGNETISING_X = 500.0       # pu, below the knee
AIR_CORE = 2.0              # reactance of the saturated winding over the short-circuit impedance
TIMING_ERROR_S = 0.001      # scatter of a circuit breaker with controlled switching
FLUX_ERROR = 0.1            # pu, uncertainty of the remanent flux then
DURATION_S = 2.4

# (until second, permitted change in %); after the last one the steady-state limit
LIMITS = {
    'p28_infrequent': ('P28 Issue 2, infrequent events (up to 4 a month)', ((0.1, 10.0), (2.0, 6.0)), ((0.8, 6.0),)),
    'p28_very_infrequent': ('P28 Issue 2, very infrequent events (1 in 3 months)', ((0.1, 12.0), (2.0, 10.0)), ((0.8, 6.0),)),
}


def limits(ctx):
    """{'name', 'dip', 'rise', 'steady'} for the chosen set."""
    r = ctx['rvc']
    if r['limits'] == 'own':
        return {'name': 'Own limits', 'dip': ((2.0, r['max_pct']),), 'rise': ((2.0, r['max_pct']),), 'steady': ctx['step_limit_pct']}
    name, dip, rise = LIMITS[r['limits']]
    return {'name': name, 'dip': dip, 'rise': rise, 'steady': ctx['step_limit_pct']}


def permitted(steps, steady, t):
    """Limit (%) at the times t after the start of the change."""
    out = np.full(np.shape(t), float(steady))
    for until, value in reversed(steps):
        out = np.where(np.asarray(t) <= until + 1e-9, max(value, steady), out)
    return out


# ------------------------------------------------------------------------------- transformer inrush

def inrush(cases, f, duration=DURATION_S, dt=1e-4):
    """R.m.s. voltage at the connection point while transformers are energised, all cases side by side.

    case: {'r_s', 'x_s' (grid up to the connection point), 'r_1', 'x_1' (from there to the transformer, with its winding resistance),
    'x_air' (pu on the transformer rating), 'flux' (remanent, pu), 'controlled'}. Returns [{'t', 'u' (worst phase, pu), 'i_peak'}]."""
    w, n = 2 * math.pi * f, len(cases)
    shift = np.array([0.0, -2 * math.pi / 3, 2 * math.pi / 3])
    col = lambda k: np.repeat(np.array([float(c[k]) for c in cases])[:, None], 3, axis=1)
    rs, xs, r1, x1, xa = (col(k) for k in ('r_s', 'x_s', 'r_1', 'x_1', 'x_air'))
    flux, phase = np.zeros((n, 3)), np.zeros((n, 3))
    for i, c in enumerate(cases):
        if c['controlled']:             # every pole closes when the flux to come equals the remanent one, except for the scatter
            phase[i], flux[i] = math.pi / 2, math.sin(w * TIMING_ERROR_S) + FLUX_ERROR
        else:                           # first phase at a voltage zero with the remanent flux in the worse direction
            phase[i], flux[i] = shift, c['flux'] * np.array([1.0, -0.5, -0.5])
    r, x, i_knee = rs + r1, xs + x1, KNEE / MAGNETISING_X

    def slope(psi, t):
        size = np.abs(psi)
        g = np.where(size > KNEE, 1 / xa, 1 / MAGNETISING_X)
        i = np.sign(psi) * np.where(size > KNEE, i_knee + (size - KNEE) / xa, size / MAGNETISING_X)
        e = np.sin(w * t + phase)
        d = (e - r * i) / (1 + x * g)
        return d, i, e - rs * i - xs * g * d

    steps = int(round(duration / dt))
    per = int(round(1 / f / dt / 2))                    # samples of a half cycle
    dt = 1 / f / per / 2
    square, top = np.zeros((steps // per, n, 3)), np.zeros(n)
    psi, sums = flux.copy(), np.zeros((n, 3))
    for k in range((steps // per) * per):
        t = k * dt
        d1, i, u = slope(psi, t)
        d2, _, _ = slope(psi + w * dt * d1, t + dt)
        psi = psi + 0.5 * w * dt * (d1 + d2)
        sums += u * u
        top = np.maximum(top, np.abs(i).max(axis=1))
        if k % per == per - 1:
            square[k // per] = sums
            sums = np.zeros((n, 3))
    u = np.sqrt((square[1:] + square[:-1]) / (2 * per)) * math.sqrt(2)             # one cycle, refreshed every half cycle
    t = (np.arange(len(u)) + 2) / (2 * f)                                         # end of each cycle; the first is the first full one
    return [{'t': t, 'u': u[:, i, :].min(axis=1), 'i_peak': float(top[i])} for i in range(n)]


def _transformers(ctx, layout, o):
    """The transformers in the order they are energised from the grid: (key, name, MVA, data, r and x in ohm at the grid voltage)."""
    kv, cables = ctx['grid']['kv'], o['cables']
    ohm = lambda t: (t['vkr_percent'] / 100 * kv ** 2 / t['sn_mva'], t['vk_percent'] / 100 * kv ** 2 / t['sn_mva'])
    at = np.zeros(2)
    if cables['grid'] and not o['direct']:
        at = at + np.array([cables['grid']['r_ohm_per_km'], cables['grid']['x_ohm_per_km']]) * ctx['grid_km'] / o['n_grid']
    out = []
    if o['trafo_on']:
        out.append(('trafo_on', f'Energising a grid transformer of {o["trafo_on"]["sn_mva"]:g} MVA', o['trafo_on']['sn_mva'], o['trafo_on'], at))
        at = at + ohm(o['trafo_on'])
    if o.get('hvdc'):                       # the converter at sea energises the platform and the array cables
        return [('trafo_hvdc', out[0][1].replace('grid transformer', 'converter transformer on land'), *out[0][2:])]
    c = min(o['circuits'], key=lambda x: x['sea_km'])                               # the shortest cable: the strongest supply
    for k in ('land', 'landfall', 'sea'):
        if cables[k]:
            at = at + np.array([cables[k]['r_ohm_per_km'], cables[k]['x_ohm_per_km']]) * c[f'{k}_km'] * (kv / o['export_kv']) ** 2
    out.append(('trafo_off', f'Energising an offshore transformer of {o["trafo_off"]["sn_mva"]:g} MVA through the export cable', o['trafo_off']['sn_mva'], o['trafo_off'], at))
    at = at + ohm(o['trafo_off'])
    string = max(layout['strings'], key=lambda s: s['n'])
    t = ctx['trafo_wt']
    out.append(('trafo_wt', f'Energising an array cable string with {string["n"]} turbine transformers of {t["sn_mva"]:g} MVA', string['n'] * t['sn_mva'], t, at))
    return out


def _judge(ctx, series, before=1.0):
    """{'max_pct', 'steady_pct', 'limit_pct' (where it is closest), 'used' (share of the limit)} of a course of r.m.s. voltage."""
    lim = limits(ctx)
    change = 100 * (series['u'] - before)
    allowed = np.where(change < 0, permitted(lim['dip'], lim['steady'], series['t']), permitted(lim['rise'], lim['steady'], series['t']))
    k = int(np.argmax(np.abs(change) / allowed))
    return {'max_pct': float(change[int(np.argmax(np.abs(change)))]), 'steady_pct': float(change[-1]), 'limit_pct': float(allowed[k]),
            'at_s': float(series['t'][k]), 'used': float(abs(change[k]) / allowed[k])}


def transformer_events(ctx, layout, o):
    kv, s_min, rx, want = ctx['grid']['kv'], ctx['grid']['s_sc_min_mva'], ctx['grid']['rx'], ctx['rvc']['trafo_switching']
    z = kv ** 2 / s_min
    xs = z / math.hypot(1, rx)
    items, cases = _transformers(ctx, layout, o), []
    for _key, _name, sn, data, (r, x) in items:
        base = kv ** 2 / sn
        for controlled in (False, True):
            cases.append({'r_s': rx * xs / base, 'x_s': xs / base, 'r_1': r / base + data['vkr_percent'] / 200, 'x_1': x / base,
                          'x_air': AIR_CORE * data['vk_percent'] / 100, 'flux': ctx['rvc']['remanence_pu'], 'controlled': controlled})
    runs = inrush(cases, ctx['frequency'])
    rows, curves = [], []
    for i, (key, name, sn, _data, _at) in enumerate(items):
        plain, tuned = (_judge(ctx, runs[2 * i + j]) for j in (0, 1))
        controlled = want == 'controlled' or (want == 'auto' and plain['used'] > 0.9)       # P28: closer than 10 % to the limit is marginal
        used = tuned if controlled else plain
        rows.append({'key': key, 'event': name, 'kind': 'switching', 'method': 'inrush', 'controlled': controlled, **used, 'uncontrolled_pct': plain['max_pct'],
                     'controlled_pct': tuned['max_pct'], 'i_peak_pu': runs[2 * i + (1 if controlled else 0)]['i_peak'],
                     'status': 'pass' if used['used'] <= 1.0 else 'review'})
        thin = slice(None, None, 2)
        curves.append({'key': key, 'name': name, 't': [round(float(v), 4) for v in runs[2 * i]['t'][thin]],
                       'uncontrolled_pct': [round(100 * float(v - 1), 3) for v in runs[2 * i]['u'][thin]],
                       'controlled_pct': [round(100 * float(v - 1), 3) for v in runs[2 * i + 1]['u'][thin]]})
    return rows, curves


# ------------------------------------------------------------------------------- load flows before and after

class _Events:
    """The equivalent network at the minimum short-circuit power, with elements switched on and off."""

    def __init__(self, ctx, design):
        from owf_network import Plant
        self.plant, self.rating = Plant(design), design['statcom_mvar']
        if design.get('hvdc'):              # what the converters have left beside their active power
            cv = design['converter']
            self.rating = cv['q_curve'][-1]['q_max_mvar']
        self.net, self.ctx, self.q_turbines = self.plant.net, ctx, 0.0
        z = 1.0 / ctx['grid']['s_sc_min_mva']                                   # pu per MVA
        x = z / math.hypot(1, ctx['grid']['rx'])
        self.z = complex(ctx['grid']['rx'] * x, x)

    def switch(self, on, *names):
        """Elements with these names; a name that ends with _ stands for all that begin with it."""
        for table in ('line', 'trafo', 'shunt'):
            t = getattr(self.net, table)
            if len(t):
                t.loc[[any(str(x) == n or (n.endswith('_') and str(x).startswith(n)) for n in names) for x in t.name], 'in_service'] = on

    def flow(self, output, u, injections):
        """P and Q at the connection point for its voltage u and the injection of every STATCOM."""
        net, plant = self.net, self.plant
        net.sgen.loc[plant.turbines, 'p_mw'] = plant.rated * output
        net.sgen.loc[plant.turbines, 'q_mvar'] = self.q_turbines
        net.sgen.loc[plant.statcoms, 'q_mvar'] = injections
        net.ext_grid['vm_pu'] = u
        for start in ('dc', 'flat'):
            try:
                plant.pp.runpp(net, init=start, calculate_voltage_angles=False, trafo_model='pi', max_iteration=40)
                break
            except plant.pp.LoadflowNotConverged:
                if start == 'flat':
                    raise
        return -float(net.res_ext_grid.p_mw.sum()) - 1j * float(net.res_ext_grid.q_mvar.sum())

    def balanced(self, output, given=None):
        """Taps settled and STATCOMs so that no reactive power is exchanged at 1 pu: the state before a change. given: their injections."""
        n = len(self.plant.statcoms)
        q = np.zeros(n) if given is None else given
        if given is None:                       # turbines that compensate the cables keep doing so through the event; without wind they stand still
            self.q_turbines = 0.0
            if self.plant.design.get('turbine_q') == 'compensate' and output > 0:
                self.plant.operate(output)
                self.q_turbines = self.net.sgen.q_mvar.loc[self.plant.turbines].to_numpy(float).copy()
        for _ in range(6 if given is None else 1):
            s, last = self.flow(output, 1.0, q), {}
            for _tap in range(10):
                if not self.plant._move_taps(last):
                    break
                s = self.flow(output, 1.0, q)
            if given is not None or abs(s.imag) < 0.2:
                break
            q = q - s.imag / n
        return q, s

    def _voltage(self, output, q, source):
        u = 1.0
        for _ in range(12):
            s = self.flow(output, u, q)
            # u^2 that belongs to the injection s: |u - z s*/u| = source
            a = 2 * (self.z * np.conj(s)).real + source ** 2
            new = math.sqrt((a + math.sqrt(max(0.0, a * a - 4 * abs(self.z * s) ** 2))) / 2)
            done = abs(new - u) < 2e-5
            u = new
            if done:
                break
        return u, s

    def change(self, output, q, before, q_after=None, lost=None):
        """(right after, after the reaction of the STATCOMs) in %, and the injection right after: the change of the voltage from the state
        `before` to the present one, with the grid behind its impedance. lost: a STATCOM that is out of service then."""
        source = abs(1.0 - self.z * np.conj(before))
        now = np.array(q if q_after is None else q_after, float)
        first, s = self._voltage(output, now, source)
        u, free = first, np.array([i != lost and lost != 'all' for i in range(len(now))])
        if self.rating and free.any() and abs(first - 1.0) > 1e-3:
            for _ in range(4):
                step = (1.0 - u) / self.z.imag / free.sum()                 # Mvar of each one that would remove the change
                new = np.where(free, np.clip(now + step, -self.rating, self.rating), now)
                if np.abs(new - now).max() < 0.5:
                    break
                try:
                    u, _ = self._voltage(output, new, source)
                except self.plant.pp.LoadflowNotConverged:
                    break
                now = new
        return (100 * (first - 1.0), 100 * (u - 1.0)), s


def load_flow_events(ctx, layout, o):
    import owf_sizing as sizing
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    lim, n = limits(ctx), o['n_circuits']
    far = max(range(n), key=lambda i: o['circuits'][i]['sea_km']) + 1
    cable = (f'owf_land_{far}', f'owf_landfall_{far}', f'owf_sea_{far}')
    rows = []

    def row(key, event, kind, change, before, after):
        (pct, end) = change
        early = lim['dip' if pct < 0 else 'rise'][-1][1]              # the STATCOMs take less than the two seconds of this limit
        short, late = abs(pct) / max(early, lim['steady']), abs(end) / lim['steady']
        used = max(short, late)
        rows.append({'key': key, 'event': event, 'kind': kind, 'method': 'load flow', 'max_pct': float(pct), 'steady_pct': float(end),
                     'limit_pct': max(early, lim['steady']) if short >= late else lim['steady'], 'used': float(used),
                     'delta_q_mvar': float(after.imag - before.imag), 'delta_p_mw': float(after.real - before.real),
                     'status': 'pass' if used <= 1.0 else 'fail' if kind == 'switching' else 'review'})
    trafos = [f'owf_trafo_offshore_{far}{x}' for x in 'abcdef']
    filter_bay = ('owf_filter', 'owf_filter_reactor')
    e = _Events(ctx, design)
    skipped = []

    def event(key, name, kind, calculate):
        """One row; a state without a load flow solution is named instead of ending the check."""
        try:
            row(key, name, kind, *_pair(*calculate()))
        except e.plant.pp.LoadflowNotConverged:
            skipped.append(name)

    def switched(names, on, output, start=None, lost=None):
        """The change when the elements are switched, from a balanced state without (on) or with them. They are switched on afterwards."""
        try:
            e.switch(not on, *names)
            q, s0 = start or e.balanced(output)
            e.switch(on, *names)
            return e.change(output, q, s0, lost=lost), s0
        finally:
            e.switch(True, *names)
    if o.get('hvdc'):
        import owf_hvdc_checks
        owf_hvdc_checks.voltage_events(ctx, layout, o, event, switched, e)
        return rows, skipped
    # an export cable with its reactors; its offshore transformers are still open
    e.switch(False, *trafos)
    event('cable', 'Energising an export cable with its shunt reactors', 'switching',
          lambda: switched((*cable, f'owf_reactor_offshore_{far}', f'owf_reactor_onshore_{far}'), True, 0.0))
    e.switch(True, *trafos)
    if o['filter_mvar']:
        both = o['filter_reactor_mvar'] > 0
        event('filter', f'Switching the harmonic filter of {o["filter_mvar"]:g} Mvar' + (f' together with its shunt reactor of {o["filter_reactor_mvar"]:g} Mvar' if both else ', which has no shunt reactor'),
              'switching', lambda: switched(filter_bay, True, 0.0))
        if both:
            event('filter_reactor', 'Loss of the shunt reactor of the filter while the filter stays in service', 'outage', lambda: switched(('owf_filter_reactor',), False, 0.0))
    if o['statcom_mvar']:
        def trip(sign):
            """The STATCOM of one circuit at its rating, then without it; the others as in normal operation."""
            before = q.copy()
            before[far - 1] = sign * o['statcom_mvar']
            _, s0 = e.balanced(1.0, before)
            after = before.copy()
            after[far - 1] = 0.0
            return e.change(1.0, before, s0, after, far - 1), s0
        q, _ = e.balanced(1.0)
        found = []
        for sign in (1, -1):
            try:
                found.append(trip(sign))
            except e.plant.pp.LoadflowNotConverged:         # it cannot take up that much at full power
                pass
        name = f'Trip of a STATCOM at its rating of {o["statcom_mvar"]:g} Mvar'
        if found:
            row('statcom', name, 'outage', *_pair(*max(found, key=lambda x: abs(x[0][0][0]))))
        else:
            skipped.append(name)
        e.balanced(1.0)
    out = (*cable, f'owf_reactor_offshore_{far}')
    if n > 1:
        event('circuit', f'Trip of an export circuit at full power ({o["circuits"][far - 1]["mw"]:.0f} MW)', 'outage', lambda: switched(out, False, 1.0))
    event('farm', f'Trip of all export circuits at full power ({ctx["installed_mw"]:g} MW)', 'outage',
          lambda: switched(('owf_land_', 'owf_landfall_', 'owf_sea_', 'owf_reactor_offshore_'), False, 1.0))
    return rows, skipped


def _pair(change, before):
    values, after = change
    return values, before, after


# ------------------------------------------------------------------------------- the check

def rapid_voltage_change(ctx, layout, o):
    lim = limits(ctx)
    inrush_rows, curves = transformer_events(ctx, layout, o)
    rows, skipped = load_flow_events(ctx, layout, o)
    first = [r for r in rows if r['key'] == 'cable']
    rows = first + inrush_rows + [r for r in rows if r['key'] != 'cable']
    switching, outages = ([r for r in rows if r['kind'] == k] for k in ('switching', 'outage'))
    over = [r for r in rows if r['used'] > 1.0]
    states = {r['status'] for r in rows}
    status = 'fail' if 'fail' in states else 'review' if 'review' in states or skipped else 'pass'
    lower = lambda r: r['event'][0].lower() + r['event'][1:]
    worst = max(switching, key=lambda r: r['used'])
    text = (f'Switching operations change the voltage at the connection point by at most {max(abs(r["max_pct"]) for r in switching):.1f} % '
            f'at minimum short-circuit power; closest to its limit is {lower(worst)}: {worst["max_pct"]:+.1f} %, {100 * worst["used"]:.0f} % of the limit.')
    tuned = [r for r in inrush_rows if r['controlled']]
    if tuned:
        dip = max(tuned, key=lambda r: abs(r['uncontrolled_pct']))
        text += (f' The circuit breakers for {_listed([_SHORT[r["key"]] for r in tuned])} need controlled switching (point on wave): without it the inrush current would cause a dip of '
                 f'up to {abs(dip["uncontrolled_pct"]):.1f} %.')
    if outages:
        bad = max(outages, key=lambda r: r['used'])
        text += f' Largest change after an outage: {bad["max_pct"]:+.1f} % ({lower(bad)}).'
    if over:
        text += f' Above the limit: {"; ".join(lower(r) for r in over)}.'
    if skipped:
        text += f' Not calculated, because the load flow has no solution: {"; ".join(x[0].lower() + x[1:] for x in skipped)}.'
    text += f' Limits: {lim["name"]}, steady state {lim["steady"]:g} %.'
    return {'status': status, 'text': text, 'rows': rows, 'curves': curves, 'limits': {**lim, 'dip': [list(v) for v in lim['dip']], 'rise': [list(v) for v in lim['rise']]},
            'controlled_switching': [r['key'] for r in tuned], 'remanence_pu': ctx['rvc']['remanence_pu'],
            'assumptions': [
                f'Minimum short-circuit power of {ctx["grid"]["s_sc_min_mva"]:,.0f} MVA, 1 pu before the change. The largest change is the one before any control acts; '
                'at the end the STATCOMs in service have reacted within their rating, the tap changers have not moved. The turbines keep their power.',
                f'Transformers: closed at a voltage zero, {ctx["rvc"]["remanence_pu"]:g} pu remanent flux, saturation from {KNEE:g} pu, reactance of the saturated winding {AIR_CORE:g} times the '
                'short-circuit impedance; each phase on its own. Not included: sympathetic inrush, resonance with the cables, currents between the phases.',
                f'Controlled switching: {1000 * TIMING_ERROR_S:g} ms scatter of the circuit breaker and {FLUX_ERROR:g} pu uncertainty of the remanent flux.',
                'Generic transformer data: repeat the inrush in an EMT study with the saturation curve of the manufacturer.']}


_SHORT = {'trafo_on': 'the grid transformers', 'trafo_hvdc': 'the converter transformers', 'trafo_off': 'the offshore transformers', 'trafo_wt': 'the array cable strings'}


def _listed(names):
    return names[0] if len(names) == 1 else f'{", ".join(names[:-1])} and {names[-1]}'
