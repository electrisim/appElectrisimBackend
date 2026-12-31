"""One site in a large network over a year: DC power flow for each of the 8,760 hours.

A DC power flow is linear, so the flows of an hour are the sum of the flows of a few injection patterns (the load of an
area, wind, sun, the other power plants, the site), each times its factor in that hour. The network is factorised once,
one power flow is solved per pattern, and the 8,760 hours are a matrix product. The result is that of 8,760 separate DC
power flows (samples/test_site_hourly.py compares them with pandapower), in seconds instead of many minutes.

Balance: what the load and the site need and wind and sun do not give comes from the other power plants. Below the output of the
case all of them go down together, above it each goes up in proportion to what it has left to its maximum.
"""
from __future__ import annotations

import io
import time
from types import SimpleNamespace

import numpy as np
import pandapower as pp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from . import site_outages
from .common import Result, StudyError, fmt, plural
from .hourly_profiles import HOURS, MONTH_OF_HOUR, MONTH_START, MONTHS, own_table, site_shape, typical, when

BLOCK = 730
SQ3 = 3 ** 0.5
F_BUS, T_BUS, RATE = 0, 1, 5


class DcNetwork:
    """Susceptance matrix of the network, factorised once."""

    def __init__(self, net):
        try:
            pp.rundcpp(net)
        except Exception as exc:
            raise StudyError(f'The DC load flow of the network as drawn has no solution. Run Load Flow first and fix what it reports. ({exc})')
        self.net, inner = net, net._ppc['internal']
        self.base = float(inner['baseMVA'])
        branch = np.real(inner['branch'])
        self.f, self.t = branch[:, F_BUS].astype(int), branch[:, T_BUS].astype(int)
        self.n, self.count = inner['bus'].shape[0], len(branch)
        self.matrix, self.to_flow = inner['Bbus'].tocsc(), inner['Bf'].tocsr()
        self.angle = np.asarray(inner['V'], dtype=float).ravel()
        self.flow = np.asarray(self.to_flow @ self.angle + np.asarray(inner['Pfinj']).ravel()).ravel() * self.base
        links = coo_matrix((np.ones(self.count), (self.f, self.t)), shape=(self.n, self.n))
        _n, self.part = connected_components(links, directed=False)
        self.reference = int(np.atleast_1d(inner['ref'])[0])
        table = np.real(net._ppc['bus'])
        self._inside = {}
        for row in table:
            if int(row[1]) != 4:
                self._inside[int(row[0])] = len(self._inside)
        if len(self._inside) != self.n:
            raise StudyError('The network could not be prepared for the DC power flow (bus numbering).')
        self._rows()

    def _rows(self):
        """(table, index, winding) of every branch of the solver."""
        net = self.net
        active = np.asarray(net._ppc['internal']['branch_is']).astype(bool)
        position = np.where(active, np.cumsum(active) - 1, -1)
        self.element = {}
        for table, (start, end) in net._pd2ppc_lookups['branch'].items():
            if table in ('line', 'trafo', 'trafo3w', 'impedance'):
                index = list(net[table].index)
                for k in range(start, end):
                    if position[k] >= 0:
                        winding, i = divmod(k - start, len(index))
                        self.element[int(position[k])] = (table, int(index[i]), winding)

    def at(self, bus):
        """Row of a bus in the matrix, or None without supply."""
        return self._inside.get(int(self.net._pd2ppc_lookups['bus'][int(bus)]))

    def use(self, part):
        """Factorises the part of the network the site is in."""
        self.kept = np.flatnonzero(self.part == part)
        self.kept = self.kept[self.kept != (self.reference if self.part[self.reference] == part else self.kept[0])]
        try:
            self.solver = splu(self.matrix[np.ix_(self.kept, self.kept)].tocsc())
        except RuntimeError as exc:
            raise StudyError(f'The network cannot be solved: a part of it has no connection. ({exc})')

    def flows(self, injections):
        """MW on every branch for injections in MW (one column per pattern)."""
        angle = np.zeros_like(injections)
        angle[self.kept] = self.solver.solve(injections[self.kept] / self.base)
        return np.asarray(self.to_flow @ angle) * self.base


def ratings(network):
    """MW a branch may carry; infinite without a rating."""
    net, limit = network.net, np.full(network.count, np.inf)
    for k, (table, i, winding) in network.element.items():
        row = net[table].loc[i]
        if table == 'line' and 0 < row.max_i_ka < 9999:
            limit[k] = SQ3 * net.bus.vn_kv.at[row.from_bus] * row.max_i_ka * row.df * row.parallel
        elif table == 'trafo' and row.sn_mva > 0:
            limit[k] = row.sn_mva * row.parallel * (row.df if 'df' in net.trafo and row.df > 0 else 1.0)
        elif table == 'trafo3w':
            limit[k] = float(row[('sn_hv_mva', 'sn_mv_mva', 'sn_lv_mva')[winding]]) or np.inf
    return limit


class System:
    """Loads and generators of the case, sorted into patterns that go up and down together."""

    def __init__(self, ctx, network, part, own):
        net = ctx.net
        self.network, self.part, self.own = network, part, own
        self.details = {e['name']: e for e in ctx.in_data.values() if isinstance(e, dict) and e.get('name')}
        self.words = {kind: [w.strip().lower() for w in ctx.text(f'{kind}_names').replace(';', ',').split(',') if w.strip()] for kind in ('wind', 'solar')}
        self.ctx = ctx
        self.patterns, self.load_mw = {}, {}
        zero = lambda: np.zeros(network.n)  # noqa: E731
        self.fixed = zero()                         # everything of the case that keeps its power
        self.wind, self.solar, self.low, self.high = zero(), zero(), zero(), zero()
        self.known_areas = set()
        for i in self._active('load'):
            self._load(net, i)
        for table in ('gen', 'sgen'):
            for i in self._active(table):
                self._machine(net, table, i)
        for i in self._active('ext_grid'):
            position = self._place(net.ext_grid.bus.at[i])
            if position is not None:                # a grid connection helps like a power plant without a maximum
                self.low[position] += max(0.0, float(net.res_ext_grid.p_mw.at[i]))
                self.high[position] += max(1.0, float(net.load.p_mw.abs().sum()))
        for table, sign in (('storage', -1), ('motor', -1), ('ward', -1), ('xward', -1)):
            for i in self._active(table):
                position, result = self._place(net[table].bus.at[i]), net[f'res_{table}']
                if position is not None and i in result.index and np.isfinite(result.p_mw.at[i]):
                    self.fixed[position] += sign * float(result.p_mw.at[i])
        if 'dcline' in net and len(net.dcline):
            for i in self._active('dcline'):
                for end in ('from', 'to'):
                    position, power = self._place(net.dcline.at[i, f'{end}_bus']), float(net.res_dcline.at[i, f'p_{end}_mw'])
                    if position is not None:
                        self.fixed[position] -= power
        if len(net.shunt):
            for i in self._active('shunt'):
                position = self._place(net.shunt.bus.at[i])
                if position is not None:
                    self.fixed[position] -= float(net.res_shunt.p_mw.at[i])

    def _active(self, table):
        frame = self.ctx.net[table] if table in self.ctx.net else ()
        return [i for i in frame.index if bool(frame.in_service.at[i])] if len(frame) else []

    def _place(self, bus):
        """Row of the bus when it is in the same connected network as the site."""
        position = self.network.at(bus)
        return position if position is not None and self.network.part[position] == self.part else None

    def _load(self, net, i):
        position = self._place(net.load.bus.at[i])
        if position is None:
            return
        mw = float(net.load.p_mw.at[i] * net.load.scaling.at[i])
        detail = self.details.get(net.load.name.at[i], {})
        names = [str(detail.get(k) or '').strip() for k in ('area', 'zone')]
        self.known_areas |= {n for n in names if n}
        column = next((f'load:{n.lower()}' for n in names if f'load:{n.lower()}' in self.own), 'load')
        self.patterns.setdefault(column, np.zeros(self.network.n))[position] -= mw
        self.load_mw[column] = self.load_mw.get(column, 0.0) + mw

    def _machine(self, net, table, i):
        position = self._place(net[table].bus.at[i])
        if position is None:
            return
        frame = net[table]
        mw = float(net[f'res_{table}'].p_mw.at[i])
        detail = self.details.get(frame.name.at[i], {})
        top = next((v for v in (self._number(detail.get('p_max_mw')), self._number(detail.get('max_p_mw')), self._number(frame.at[i, 'max_p_mw']) if 'max_p_mw' in frame else None) if v), None)
        top = max(top or 0.0, mw)
        label = self.ctx.name(table, i).lower()
        kind = next((k for k in ('solar', 'wind') if any(w in label for w in self.words[k])), None) or {'wind': 'wind', 'solar': 'solar', 'renewable': 'solar'}.get(str(detail.get('resource') or ''))
        if kind is None and table == 'sgen' and str(detail.get('typ', '')).startswith('Wind Turbine'):
            kind = 'wind'
        if kind:
            getattr(self, kind)[position] += top
        elif mw <= 0:
            self.fixed[position] += mw
        else:
            self.low[position] += mw
            self.high[position] += top - mw

    @staticmethod
    def _number(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if 0 < value < 9998 else None

    def profile(self, name, shapes):
        """Factor on the power in the case (loads) or on the rated power (wind, sun) in every hour."""
        values = self.own.get(name)
        if values is None and name.startswith('load'):
            values = self.own.get('load')
        if values is None:
            return shapes['load' if name.startswith('load') else name]
        if name.startswith('load'):
            # MW or p.u.: a column scaled to its highest value either way, as the case is the peak hour
            return values / values.max() if values.max() > 0 else values
        return np.clip(values, 0.0, None) if values.max() <= 1.5 else values / values.max()


def dispatch(need, wind, solar, low, high):
    """(share of wind and sun used, factor of the case output, factor of the room above it, MW missing) for every hour."""
    renewable = wind + solar
    used = np.where(need < renewable, np.clip(need, 0, None) / np.where(renewable > 0, renewable, 1.0), 1.0)
    rest = np.clip(need - renewable * used, 0, None)
    down = np.minimum(rest / low if low > 0 else np.zeros_like(rest), 1.0)
    above = np.clip(rest - low, 0, None)
    up = above / high if high > 0 else np.zeros_like(rest)
    missing = np.clip(above - high, 0, None)
    return used, down, up, missing


def headroom(flow, effect, limit, only_new=False):
    """MW the site may add in each hour (columns) before a branch (rows) reaches its limit: (MW, row of that branch).
    ``only_new``: a branch that is over its limit without the site does not count in these hours."""
    room = (np.sign(effect[:, None]) * limit[:, None] - flow) / effect[:, None]
    if only_new:
        room = np.where(np.abs(flow) > limit[:, None], np.inf, room)
    row = np.argmin(room, axis=0)
    return np.clip(room[row, np.arange(flow.shape[1])], 0, None), row


def calculate(ctx):
    """All hours for the settings of the window; what the report and the tests need of it."""
    started = time.perf_counter()
    ctx.require_network('The hourly site study')
    note = ctx.fix_converters()
    net = ctx.net
    chosen = ctx.buses_from('bus_id')
    if not chosen:
        raise StudyError('Choose the bus where the site is connected.')
    bus = chosen[0]
    own = own_table(ctx.text('hourly_table'))
    shapes = typical()
    factor = ctx.num('load_factor_percent', 100.0, 1, 300) / 100
    limit_share = ctx.num('limit_percent', 100.0, 10, 200) / 100
    cutoff = ctx.num('cutoff_percent', 3.0, 0.1, 50) / 100
    lowest_kv = ctx.num('lowest_kv', 60.0, 0)
    only_new = ctx.flag('only_new')

    peak = ctx.num('site_load_mw', 0.0, 0)
    rated = ctx.num('site_generation_mw', 0.0, 0)
    site_load = own['site_load_mw'] if 'site_load_mw' in own else peak * site_shape(ctx.text('site_load_shape', 'data_center'), shapes['load'])
    kind = ctx.text('site_generation_shape', 'solar')
    network = DcNetwork(net)
    where = network.at(bus)
    if where is None:
        raise StudyError(f"The bus '{ctx.name('bus', bus)}' has no supply.")
    network.use(network.part[where])
    system = System(ctx, network, network.part[where], own)
    site_generation = own['site_generation_mw'] if 'site_generation_mw' in own else rated * (system.profile(kind, shapes) if kind in ('wind', 'solar') else np.ones(HOURS))
    if not site_load.any() and not site_generation.any():
        raise StudyError('Enter the load or the generation of the site.')
    if system.low.sum() + system.high.sum() <= 0:
        raise StudyError('The network has no power plant apart from wind and sun, so nothing can balance the load. Add a Generator or an External Grid.')
    net_site = site_generation - site_load          # MW into the network

    # ---- the patterns and their factors
    load_names = list(system.patterns)
    loads = {name: factor * system.profile(name, shapes) for name in load_names}
    wind, solar = system.profile('wind', shapes), system.profile('solar', shapes)
    demand = sum((system.load_mw[n] * loads[n] for n in load_names), np.zeros(HOURS)) - system.fixed.sum()
    low, high, wind_mw, solar_mw = (float(v.sum()) for v in (system.low, system.high, system.wind, system.solar))
    at_site = np.zeros(network.n)
    at_site[where] = 1.0
    columns = [system.fixed, *(system.patterns[n] for n in load_names), system.wind, system.solar, system.low, system.high, at_site]
    # Each pattern is balanced at the reference bus on its own; in every hour these parts cancel out.
    parts = network.flows(np.column_stack(columns))
    fixed_flow = _phase_shifters(network)

    def factors(extra):
        used, down, up, missing = dispatch(demand - extra, wind_mw * wind, solar_mw * solar, low, high)
        return np.vstack([np.ones(HOURS), *(loads[n] for n in load_names), wind * used, solar * used, down, up, extra]), used, missing
    without, used0, _missing0 = factors(np.zeros(HOURS))
    with_site, used, missing = factors(net_site)

    # MW on each branch per MW of the site, by what balances it: power plants below and above their output in the case, or
    # wind and sun that the load cannot take
    from_low = parts[:, -1] - (parts[:, -3] / low if low else parts[:, -2] / high)
    from_high = parts[:, -1] - (parts[:, -2] / high if high else parts[:, -3] / low)
    from_surplus = parts[:, -1] - ((parts[:, -5] + parts[:, -4]) / (wind_mw + solar_mw) if wind_mw + solar_mw else 0.0)
    rating = ratings(network)
    limit = rating * limit_share
    voltage = np.array([max(_kv(net, network.element.get(k))) for k in range(network.count)])
    watched = np.flatnonzero(np.isfinite(limit) & (voltage >= lowest_kv) & (network.part[network.f] == network.part[where]))
    if not len(watched):
        raise StudyError(f'No line or transformer of {fmt(lowest_kv, 1)} kV or more has a rating, so there is nothing to compare the flows with. Enter "Max. I" of the lines, or lower the voltage from which branches are watched.')
    near = watched[np.maximum(np.abs(from_low[watched]), np.abs(from_high[watched])) >= cutoff]
    if not len(near):
        near = watched[np.argsort(-np.abs(from_low[watched]))[:5]]

    # ---- all hours
    top0, top1 = np.zeros(network.count), np.zeros(network.count)
    over0, over1, worst_hour = np.zeros(network.count, int), np.zeros(network.count, int), np.zeros(network.count, int)
    worst, worst_row = np.zeros(HOURS), np.zeros(HOURS, int)
    room = {sign: (np.zeros(HOURS), np.zeros(HOURS, int)) for sign in (-1, 1)}
    for start in range(0, HOURS, BLOCK):
        hours = slice(start, start + BLOCK)
        rows, bound = watched, limit[watched][:, None]
        flow0 = parts[rows] @ without[:, hours] + fixed_flow[rows, None]
        flow1 = parts[rows] @ with_site[:, hours] + fixed_flow[rows, None]
        load0, load1 = np.abs(flow0) / bound, np.abs(flow1) / bound
        over0[rows] += (load0 > 1 + 1e-6).sum(axis=1)
        over1[rows] += (load1 > 1 + 1e-6).sum(axis=1)
        top0[rows] = np.maximum(top0[rows], load0.max(axis=1))
        high1 = load1.max(axis=1)
        worst_hour[rows] = np.where(high1 > top1[rows], start + load1.argmax(axis=1), worst_hour[rows])
        top1[rows] = np.maximum(top1[rows], high1)
        mine = np.searchsorted(watched, near)
        worst[hours] = load1[mine].max(axis=0)
        worst_row[hours] = near[load1[mine].argmax(axis=0)]
        surplus, upper = used0[hours] < 1, without[-2, hours] > 0
        for sign in (-1, 1):
            for effect, picked in ((from_low[near], ~upper & ~surplus), (from_high[near], upper), (from_surplus[near], surplus)):
                strong = np.abs(effect) >= min(cutoff, np.abs(effect).max())
                if picked.any():
                    mw, row = headroom(flow0[mine][strong][:, picked], sign * effect[strong], limit[near][strong], only_new)
                    room[sign][0][hours][picked] = mw
                    room[sign][1][hours][picked] = near[strong][row]
    draws = bool(site_load.max() >= site_generation.max())
    year = SimpleNamespace(**{k: v for k, v in locals().items() if k != 'ctx'})
    # ---- the same hours with one line or transformer out of service
    year.outage = site_outages.check(year, ctx.num('outage_limit_percent', 100.0, 10, 200) / 100, -1 if draws else 1) if ctx.flag('n_1') else None
    year.seconds = time.perf_counter() - started
    return year


def run(ctx):
    return _report(ctx, calculate(ctx))


def _phase_shifters(network):
    """Flows that phase-shifting transformers cause without any injection."""
    inner = network.net._ppc['internal']
    shift = np.asarray(inner['Pbusinj'], dtype=float).ravel() * network.base
    own = np.asarray(inner['Pfinj'], dtype=float).ravel() * network.base
    if not shift.any() and not own.any():
        return np.zeros(network.count)
    return network.flows(-shift[:, None])[:, 0] + own


def _kv(net, element):
    if element is None:
        return (0.0,)
    table, i, winding = element
    if table == 'line':
        return (float(net.bus.vn_kv.at[net.line.from_bus.at[i]]),)
    if table == 'trafo':
        return (float(net.bus.vn_kv.at[net.trafo.lv_bus.at[i]]),)     # a unit transformer counts with its lower voltage
    if table == 'trafo3w':
        return (float(net.bus.vn_kv.at[net.trafo3w.at[i, ('hv_bus', 'mv_bus', 'lv_bus')[winding]]]),)
    return (float(net.bus.vn_kv.at[net[table].from_bus.at[i]]),)


def _report(ctx, v):
    net, near, site, network, bus = ctx.net, v.near, v.net_site, v.network, v.bus
    worst, over0, over1, top0, top1 = v.worst, v.over0, v.over1, v.top0, v.top1
    # loadings are kept as a share of the limit; people read them in % of the rating
    worst, top0, top1 = worst * v.limit_share, top0 * v.limit_share, top1 * v.limit_share
    draws, outage = v.draws, v.outage
    sign, word = (-1, 'draw') if draws else (1, 'feed in')
    intact, room_row = v.room[sign]
    room = outage.room if outage else intact
    wanted = np.clip(sign * site, 0, None)
    lost = np.clip(wanted - room, 0, None)
    limited = lost > 1e-3
    energy, wanted_energy = float(lost.sum()), float(wanted.sum())
    intact_hours = int((wanted - intact > 1e-3).sum())
    name = lambda k: ctx.name(*network.element[k][:2])  # noqa: E731
    lost_name = lambda o: ctx.name(*outage.outages[o][:2])  # noqa: E731

    def pair(number):
        """(row of the watched branch, outage) of a number the outage check gave."""
        return divmod(int(number), len(outage.outages))

    def limiter(h):
        if outage and outage.room_id[h] >= 0:
            m, o = pair(outage.room_id[h])
            return f'{name(int(v.watched[m]))} after the outage of {lost_name(o)}'
        return name(room_row[h])
    firm = float(room.min())
    site_name = ctx.name('bus', bus)
    result = Result('Site Study: DC Power Flow for 8,760 Hours')
    size = f'{fmt(wanted.max(), 0)} MW'
    if limited.any():
        hour = int(np.argmax(lost))
        result.verdict('bad', f'{site_name} cannot {word} its full power in {int(limited.sum()):,} of 8,760 hours{" if any one line or transformer may be out" if outage else ""}.',
                       ((f'With everything in service it is {intact_hours:,} hours. ' if intact_hours else 'With everything in service it has its full power all year. ') if outage else '')
                       + f'{fmt(energy / 1000, 1)} GWh a year ({fmt(100 * energy / wanted_energy, 2)} %) would overload a line or transformer{" now or after an outage" if outage else ""}. The tightest hour is {when(hour)}: {fmt(room[hour], 0)} MW of {fmt(wanted[hour], 0)} MW, limited by {limiter(hour)}.')
    else:
        result.verdict('good', f'{site_name} can {word} {size} in all 8,760 hours{", also with any one line or transformer out" if outage else ""}.', f'The network has room for at least {fmt(firm, 0)} MW in every hour.')
    if outage and outage.cut_off:
        cut = [lost_name(o) for o in outage.cut_off]
        said = result.data['verdict']
        result.verdict('bad' if limited.any() else 'warn', said['text'] if limited.any() else f'{site_name} can {word} {size} in all 8,760 hours, but it depends on one connection.',
                       f'The outage of {" or ".join(cut[:3])}{" or others" if len(cut) > 3 else ""} cuts the site off from the network. Apart from that: {said["detail"]}')
    for value, label in ((f'{len(net.bus):,}', 'buses in the network'), ('8,760', f'hours solved in {fmt(v.seconds, 1)} s'), (size, f'highest power of the site ({"load" if draws else "generation"})'),
                         (f'{fmt(firm, 0)} MW', f'available in every hour{(", with any other outage" if outage.cut_off else ", with any one outage") if outage else ""}'), (f'{int(limited.sum()):,} h', 'with less than the site needs'), (f'{fmt(100 * worst.max(), 0)} %', f'highest loading of the branches it affects{", all in service" if outage else ""}'),
                         *(((f'{len(outage.outages) - len(outage.split):,}', 'outages checked in each hour'), (f'{fmt(100 * outage.worst.max() * outage.share, 0)} %', 'highest loading after an outage')) if outage else ())):
        result.tile(value, label)

    for title, note, values in ((f'Highest loading in every hour of the year{", all in service" if outage else ""}', 'The most loaded of the lines and transformers that the site affects.', worst),
                                *((('Highest loading after an outage, in every hour of the year', 'The most loaded line or transformer after the worst single outage of the hour.', outage.worst * outage.share),) if outage else ())):
        result.data['charts'].append({
            'title': title, 'note': f'{note} One column per day, midnight at the bottom.', 'type': 'heatmap', 'x_label': 'Day of the year', 'y_label': 'Hour',
            'unit': '%', 'height': 230, 'x': list(range(1, 366)), 'y': list(range(24)), 'z': np.round((100 * values).reshape(365, 24).T, 1).tolist(), 'x_ticks': [[int(d) + 1, m] for d, m in zip(MONTH_START, MONTHS)], 'y_ticks': [[0, '0:00'], [6, '6:00'], [12, '12:00'], [18, '18:00'], [23, '23:00']]})
    order = np.linspace(0, HOURS - 1, 220).astype(int)
    shown = min(max(3 * wanted.max(), 1.0), max(room.max(), wanted.max()))
    label = 'Room for the site with any one outage' if outage else 'Room for the site'
    all_in = lambda x, y: [{'name': 'Room with all in service', 'x': x, 'y': np.minimum(y, shown).tolist()}] if outage else []  # noqa: E731
    result.chart(f'Power the network can {"supply" if draws else "take"} at the site, sorted', [
        {'name': f'{label}{" (cut at " + fmt(shown, 0) + " MW)" if room.max() > shown else ""}', 'x': order.tolist(), 'y': np.minimum(np.sort(room)[::-1][order], shown).tolist()},
        *all_in(order.tolist(), np.sort(intact)[::-1][order]), {'name': 'Site, sorted', 'x': order.tolist(), 'y': np.sort(wanted)[::-1][order].tolist()}], 'Hours of the year', 'MW')
    centre = int(np.argmax(lost)) if limited.any() else int(np.argmin(room))
    first = min(max(0, centre // 24 * 24 - 72), HOURS - 168)
    week = np.arange(first, first + 168)
    result.chart(f'The tightest week, from {when(first)}', [
        {'name': label, 'x': list(range(168)), 'y': np.minimum(room[week], shown).tolist()}, *all_in(list(range(168)), intact[week]), {'name': 'Site', 'x': list(range(168)), 'y': wanted[week].tolist()}], 'Hour of the week', 'MW')

    ranked = sorted(near, key=lambda k: (-int(over1[k]), -top1[k]))
    rows = []
    for k in ranked[:100]:
        table, i, _w = network.element[k]
        effect = max(v.from_low[k], v.from_high[k], key=abs)
        rows.append({'name': name(k), 'kv': float(v.voltage[k]), 'mw': float(v.limit[k]), 'share': 100 * abs(float(effect)), 'top0': 100 * float(top0[k]), 'top1': 100 * float(top1[k]), 'h0': int(over0[k]), 'h1': int(over1[k]),
                     'when': when(int(v.worst_hour[k])), **ctx.row_ref(table, i), **({'_tone': 'bad'} if over1[k] else {})})
    percent = fmt(100 * v.limit_share, 0)
    if outage:
        _outage_tables(ctx, v, result, room, limited, name, lost_name, pair)
    result.table(f'Lines and transformers the site affects{", all in service" if outage else ""}', [('name', 'Element'), ('kv', 'kV', 1), ('mw', 'Limit (MW)', 0), ('share', 'Share of the site (%)', 1), ('top0', 'Highest loading without the site (%)', 1), ('top1', 'with the site (%)', 1),
                                                             ('h0', 'Hours over the limit without', 0), ('h1', 'with the site', 0), ('when', 'Worst hour')], rows,
                 f'{plural(len(near), "branch", "branches")} carry {fmt(100 * v.cutoff, 1)} % or more of the site\'s power{"; the first 100 are listed" if len(near) > 100 else ""}. Limit: {percent} % of the rating.')
    months = [{'month': MONTHS[m], 'site': float(wanted[MONTH_OF_HOUR == m].sum()) / 1000, 'hours': int(limited[MONTH_OF_HOUR == m].sum()), 'lost': float(lost[MONTH_OF_HOUR == m].sum()) / 1000, 'room': float(room[MONTH_OF_HOUR == m].min()), 'top': 100 * float(worst[MONTH_OF_HOUR == m].max()),
               **({'after': 100 * float(outage.worst[MONTH_OF_HOUR == m].max() * outage.share)} if outage else {})} for m in range(12)]
    result.table('Months', [('month', 'Month'), ('site', 'Energy of the site (GWh)', 1), ('hours', 'Hours with too little room', 0), ('lost', 'Energy beyond the room (GWh)', 2), ('room', 'Least room (MW)', 0), ('top', f'Highest loading{", all in service" if outage else ""} (%)', 1), *((('after', 'after an outage (%)', 1),) if outage else ())], months)

    system, missing = v.system, v.missing
    curtailed = float(((1 - v.used) * (v.wind_mw * v.wind + v.solar_mw * v.solar)).sum())
    own = [c for c in v.own if c in ('load', 'wind', 'solar', 'site_load_mw', 'site_generation_mw') or c.startswith('load:') and c in system.patterns]
    unknown = [c for c in v.own if c.startswith('load:') and c not in system.patterns]
    result.note(
        f'Method: DC power flow (active power, no losses, all voltages 1 p.u.). It says nothing about voltages or reactive power. {_outage_note(v)}',
        f'Not calculated: {plural(len(outage.split) - len(outage.cut_off), "outage", "outages")} that cut a part of the network off (radial lines, for example). The site would keep its supply.' if outage and len(outage.split) > len(outage.cut_off) else '',
        f'Hourly values from your table: {", ".join(own)}. Everything else follows typical shapes, not measured data.' if own else 'Load, wind and sun follow typical shapes of a hot-summer system, not measured data. Load a table of hourly values for a real year.',
        f'The case is taken as the peak hour: {fmt(sum(system.load_mw.values()) * v.factor, 0)} MW of load at the highest value of the load profile. Rated power: wind {fmt(v.wind_mw, 0)} MW, sun {fmt(v.solar_mw, 0)} MW.',
        'The other power plants cover the rest: together down from their output in the case, up in proportion to what is left to their maximum. There are no prices in the study, so real dispatch can load lines differently.',
        f'Wind and sun are reduced by {fmt(curtailed / 1000, 0)} GWh a year in hours when they exceed the load.' if curtailed > 500 else '',
        f'In {int((missing > 0.1).sum()):,} hours the power plants of the case cannot cover the load (up to {fmt(missing.max(), 0)} MW); they run above their maximum in the calculation.' if (missing > 0.1).any() else '',
        f'Already over the limit without the site: {plural(int((over0[v.watched] > 0).sum()), "branch", "branches")} in the whole network. {"These overloads are not counted against the site in the hours in which they exist without it." if v.only_new else "Where the site makes such an overload worse, it has no room in these hours."}' if (over0[v.watched] > 0).any() else '',
        f'No area or zone of the loads is called {", ".join(c[5:] for c in unknown)}; the diagram has {", ".join(sorted(system.known_areas)[:12]) or "none"}.' if unknown else '', v.note)
    table = io.StringIO()
    table.write('hour,month,day,clock,site_mw,room_mw,shortfall_mw,highest_loading_percent,most_loaded,limiting_element'
                + (',room_after_outage_mw,shortfall_after_outage_mw,limiting_outage,limiting_element_after_outage,highest_loading_after_outage_percent,worst_outage,most_loaded_after_outage' if outage else '') + '\n')
    quoted = lambda text: '"' + text.replace('"', "'") + '"'  # noqa: E731
    names = {int(k): quoted(name(int(k))) for k in set(v.worst_row) | set(room_row)}
    after = {-1: ','}
    for number in set(outage.worst_id.tolist()) | set(outage.room_id.tolist()) if outage else ():
        if number >= 0:
            m, o = pair(number)
            after[number] = f'{quoted(lost_name(o))},{quoted(name(int(v.watched[m])))}'
    for h in range(HOURS):
        m = int(MONTH_OF_HOUR[h])
        table.write(f'{h + 1},{m + 1},{h // 24 - int(MONTH_START[m]) + 1},{h % 24},{sign * site[h]:.2f},{intact[h]:.2f},{max(wanted[h] - intact[h], 0):.2f},{100 * worst[h]:.2f},{names[int(v.worst_row[h])]},{names[int(room_row[h])]}'
                    + (f',{room[h]:.2f},{lost[h]:.2f},{after[int(outage.room_id[h])]},{100 * outage.worst[h] * outage.share:.2f},{after[int(outage.worst_id[h])]}' if outage else '') + '\n')
    result.file('site-8760-hours.csv', '\ufeff' + table.getvalue(), 'text/csv')
    result.overlay(ctx.ref('bus', bus), f'Site {size}: {int(limited.sum()):,} h limited', 'bad' if limited.any() else 'good')
    if outage:
        rows, ranked = _after_outage(v, ctx, name, lost_name, pair)
    for row, k in zip(rows[:12], ranked):
        table_name, i, _w = network.element[k]
        result.overlay(ctx.ref(table_name, i), f'max {row["top1"]:.0f} %{" after an outage" if outage else ""}, {row["h1"]:,} h over', 'bad' if row['h1'] else 'info')
    return result.done(seconds=v.seconds, hours=HOURS, limited_hours=int(limited.sum()), firm_mw=firm, shortfall_mwh=energy, buses=len(net.bus), limited_hours_all_in_service=intact_hours)


def _outage_note(v):
    outage = v.outage
    if not outage:
        return 'All lines and transformers are in service: outages (N-1) are not part of this calculation. Tick them in the window to include them.'
    count = len(outage.outages) - len(outage.split)
    return (f'Every hour is calculated with everything in service and with each of {count:,} lines and transformers of {fmt(v.lowest_kv, 1)} kV or more out of service, one at a time (N-1). '
            f'The power plants do not change their output after an outage. Outages of power plants, busbars and double circuits are not included. Loading allowed after an outage: {fmt(100 * outage.share, 0)} % of the rating.')


def _outage_tables(ctx, v, result, room, limited, name, lost_name, pair):
    outage, network = v.outage, v.network
    numbers, hours = np.unique(outage.room_id[limited], return_counts=True)
    found = []
    for number, count in sorted(zip(numbers.tolist(), hours.tolist()), key=lambda x: -x[1])[:100]:
        mine = np.flatnonzero(limited & (outage.room_id == number))
        h = int(mine[np.argmin(room[mine])])
        if number >= 0:
            m, o = pair(number)
            k, lost = int(v.watched[m]), lost_name(o)
        else:
            k, lost = int(v.room[outage.sign][1][h]), 'none (all in service)' if len(set(v.room[outage.sign][1][mine])) == 1 else 'none (all in service), several elements'
        found.append({'outage': lost, 'name': name(k), 'hours': count, 'room': float(room[h]), 'when': when(h), **ctx.row_ref(*network.element[k][:2]), '_tone': 'bad'})
    if found:
        result.table('Outages that limit the site', [('outage', 'Out of service'), ('name', 'Overloaded without a limit on the site'), ('hours', 'Hours in which this limits the site', 0), ('room', 'Least room (MW)', 0), ('when', 'Hour of the least room')], found,
                     f'What sets the limit in the {int(limited.sum()):,} hours in which the site gets less than it needs{"; the first 100 of " + format(len(numbers), ",") if len(numbers) > 100 else ""}.')
    rows, _branches = _after_outage(v, ctx, name, lost_name, pair)
    if rows:
        more = int((outage.top_id >= 0).sum())
        result.table('Lines and transformers after an outage', [('name', 'Element'), ('kv', 'kV', 1), ('mw', 'Limit (MW)', 0), ('outage', 'Worst outage'), ('top0', 'Highest loading without the site (%)', 1), ('top1', 'with the site (%)', 1),
                                                                ('h0', 'Hours over the limit without', 0), ('h1', 'with the site', 0), ('when', 'Worst hour')], rows,
                     f'Hours in which at least one outage would load the element beyond {fmt(100 * outage.share, 0)} % of its rating{"; the first 100 of " + format(more, ",") + " are listed" if more > 100 else ""}. Only outages after which it carries {fmt(100 * v.cutoff, 1)} % or more of the site\'s power count.')


def _after_outage(v, ctx, name, lost_name, pair):
    """Rows of the 100 most loaded branches after an outage, and the branches."""
    outage, network = v.outage, v.network
    rows, branches = [], []
    for m in sorted(np.flatnonzero(outage.top_id >= 0), key=lambda m: (-int(outage.hours_over1[m]), -outage.top1[m]))[:100]:
        k = int(v.watched[m])
        branches.append(k)
        rows.append({'name': name(k), 'kv': float(v.voltage[k]), 'mw': float(outage.limit[m]), 'outage': lost_name(pair(outage.top_id[m])[1]), 'top0': 100 * float(outage.top0[m] * outage.share), 'top1': 100 * float(outage.top1[m] * outage.share),
                     'h0': int(outage.hours_over0[m]), 'h1': int(outage.hours_over1[m]), 'when': when(int(outage.top_hour[m])), **ctx.row_ref(*network.element[k][:2]), **({'_tone': 'bad'} if outage.hours_over1[m] else {})})
    return rows, branches
