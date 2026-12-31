"""N-1 for the hourly site study: every line and transformer out of service, one at a time, in each of the 8,760 hours.

The DC power flow after an outage is linear as well: branch m carries its own flow plus a fixed share of the flow the lost
branch had (line outage distribution factor). So a pair (outage, branch) is one row of the pattern matrix like the row of a
branch without an outage, and no hour is solved again.

There are millions of pairs. The hours are grouped, and a pair is calculated for a group only when the largest change the
outage can cause in the group says that it can matter: over the limit, the highest loading of its branch or of an hour, or
the least room of the site. A pair that is left out cannot change a result, so the results are those of all pairs in all hours
(samples/test_site_hourly.py compares them with single power flows).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .hourly_profiles import HOURS

BLOCK = 256        # outages solved together
GROUP = 96         # hours in a group at most
SPLIT = 1e-6       # 1 - own share of a branch below this: its outage cuts the network in two


def outages_of(network, parts, voltage, lowest_kv, part):
    """[(table, index, branches to take out, circuits)]: every line and transformer from ``lowest_kv``."""
    net, found = network.net, {}
    for k, (table, i, _winding) in network.element.items():
        if network.part[network.f[k]] == part:
            found.setdefault((table, i), []).append(k)
    out = []
    for (table, i), branches in found.items():
        if max(voltage[k] for k in branches) < lowest_kv:
            continue
        circuits = 1
        if table in ('line', 'trafo') and 'parallel' in net[table]:
            circuits = max(1, int(net[table].parallel.at[i]))
        if table == 'trafo3w':
            # The star point has no load, so without two of the windings the third one carries nothing. A winding with
            # nothing behind it does not count.
            branches = [k for k in branches if np.abs(parts[k]).max() > 1e-9][:3]
            branches = branches[:max(1, len(branches) - 1)] if branches else []
        if branches:
            out.append((table, i, tuple(branches), circuits))
    return out


class Shares:
    """Shares of the flow of lost branches that the other branches take over."""

    def __init__(self, network, outages):
        self.network, self.outages = network, outages
        self.first = np.array([o[2][0] for o in outages], dtype=int)
        self.second = np.array([o[2][-1] for o in outages], dtype=int)

    def of(self, chosen):
        """(share of the first, share of the second lost branch) for all branches and the chosen outages, and which
        outages leave the network in one piece."""
        network, a, b = self.network, self.first[chosen], self.second[chosen]
        circuits = np.array([self.outages[o][3] for o in chosen], dtype=float)
        column = np.arange(len(chosen))
        flow_a = self._transfer(a)
        own = flow_a[a, column] / circuits
        whole = 1 - own > SPLIT
        with np.errstate(divide='ignore', invalid='ignore'):
            # One of several circuits: only its part of the flow has to go elsewhere, also to the circuits that stay
            one = flow_a / circuits / np.where(whole, 1 - own, np.inf)
        two = np.zeros_like(one)
        pairs = np.flatnonzero(a != b)
        if len(pairs):
            flow_b = self._transfer(b[pairs])
            for n, j in enumerate(pairs):
                left = np.eye(2) - np.array([[flow_a[a[j], j], flow_b[a[j], n]], [flow_a[b[j], j], flow_b[b[j], n]]])
                whole[j] = abs(np.linalg.det(left)) > SPLIT
                if whole[j]:
                    both = np.column_stack([flow_a[:, j], flow_b[:, n]]) @ np.linalg.inv(left)
                    one[:, j], two[:, j] = both[:, 0], both[:, 1]
        return one, two, whole

    def _transfer(self, branches):
        """MW on every branch for 1 MW from the start to the end of each given branch."""
        inject, column = np.zeros((self.network.n, len(branches))), np.arange(len(branches))
        inject[self.network.f[branches], column] = 1.0
        inject[self.network.t[branches], column] = -1.0
        return self.network.flows(inject)


def hour_groups(values, regime):
    """Hours with similar factors and the same way of balancing."""
    done, open_ = [], [np.flatnonzero(regime == r) for r in np.unique(regime)]
    while open_:
        hours = open_.pop()
        if len(hours) <= GROUP:
            done.append(hours)
            continue
        here = values[:, hours]
        order = np.argsort(here[np.argmax(np.ptp(here, axis=1))], kind='stable')
        open_ += [hours[order[:len(order) // 2]], hours[order[len(order) // 2:]]]
    return done


def check(v, limit_share, sign):
    """``v``: what calculate() of the site study knows; ``limit_share``: loading allowed after an outage;
    ``sign``: -1 for a site that draws power, 1 for one that feeds in."""
    network, watched = v.network, v.watched
    outages = outages_of(network, v.parts, v.voltage, v.lowest_kv, network.part[v.where])
    effects = np.column_stack([v.from_low, v.from_high, v.from_surplus]) * sign
    regime = np.where(v.used0 < 1, 2, np.where(v.without[-2] > 0, 1, 0))
    size = np.abs(np.column_stack(v.columns)).sum(axis=0)
    size[-1] = 0.0
    groups = hour_groups(v.without * size[:, None], regime)
    hours = np.concatenate(groups)              # from here on the hours are in the order of the groups
    m_count = len(watched)
    s = SimpleNamespace(
        v=v, count=len(outages), limit=(v.rating * limit_share)[watched], effects=effects, cut=min(v.cutoff, np.abs(effects[v.near, :2]).max()),
        starts=np.cumsum([0] + [len(g) for g in groups[:-1]]), slices=[], kinds=np.array([regime[g[0]] for g in groups]), x0=v.without[:, hours], x1=v.with_site[:, hours],
        worst=np.zeros(HOURS), worst_id=np.full(HOURS, -1), room=v.room[sign][0][hours], room_id=np.full(HOURS, -1),
        top0=np.zeros(m_count), top1=np.zeros(m_count), top_id=np.full(m_count, -1), top_hour=np.zeros(m_count, int), over0=np.zeros((m_count, HOURS), bool), over1=np.zeros((m_count, HOURS), bool),
        known=np.zeros(m_count, bool), least=np.zeros(m_count), pairs=0, calculated=0)
    s.slices = [slice(a, a + len(g)) for a, g in zip(s.starts, groups)]
    s.slack = [np.zeros((m_count, len(groups)), np.float32) for _ in range(6)]
    result = SimpleNamespace(outages=outages, limit=s.limit, share=limit_share, sign=sign, split=[], cut_off=[])
    shares = Shares(network, outages)
    # Range of the flow of the lost branches in every group of hours
    ranges = {}
    for x in ('x0', 'x1'):
        low, high = (np.zeros((network.count, len(groups)), np.float32) for _ in range(2))
        for at in range(0, network.count, 512):
            flow = v.parts[at:at + 512] @ getattr(s, x) + v.fixed_flow[at:at + 512, None]
            low[at:at + 512], high[at:at + 512] = np.minimum.reduceat(flow, s.starts, axis=1), np.maximum.reduceat(flow, s.starts, axis=1)
        ranges[x] = low, high
    s.ranges, s.most = ranges, np.maximum(*(np.maximum(high, -low).max(axis=1) for low, high in ranges.values())).astype(float)
    # The outages that matter most to the site first, a few at a time: then the bounds rule out most of the others
    order = np.argsort(-np.abs(effects[shares.first, :2]).max(axis=1) * np.maximum(ranges['x1'][1], -ranges['x1'][0]).max(axis=1)[shares.first], kind='stable')
    rows_of = {}
    for row, k in enumerate(watched):
        rows_of.setdefault(network.element[int(k)][:2], []).append(row)
    start, step, fresh = 0, 16, 0
    while start < len(order):
        chosen = order[start:start + step]
        one, two, whole = shares.of(chosen)
        for o in chosen[~whole]:
            _split(v, result, int(o))
        a, b = shares.first[chosen], shares.second[chosen]
        one, two = one[watched], two[watched]
        effect = [effects[watched, d][:, None] + one * effects[a, d] + two * effects[b, d] for d in range(3)]
        related = np.maximum(np.abs(effect[0]), np.abs(effect[1])) >= s.cut
        related[:, ~whole] = False
        for j, o in enumerate(chosen):          # a lost branch has no loading; one circuit of several leaves the others
            if outages[o][3] == 1:
                related[rows_of.get(outages[o][:2], []), j] = False
        concerned = related.any(axis=1)
        if start >= fresh:                      # tighter bounds now and then, always for branches seen the first time
            s.known[:] = False
            fresh = 3 * (start + step)
        _slack(s, np.flatnonzero(concerned & ~s.known))
        m, j = np.nonzero(related)
        s.pairs += len(m)
        for at in range(0, len(m), 50_000):
            _pairs(s, m[at:at + 50_000], j[at:at + 50_000], chosen, a, b, one, two, effect)
        start, step = start + step, min(2 * step, BLOCK)
    back = np.argsort(hours)
    for key in ('worst', 'worst_id', 'room', 'room_id'):
        setattr(result, key, getattr(s, key)[back])
    result.hours_over0, result.hours_over1 = s.over0.sum(axis=1), s.over1.sum(axis=1)
    result.top0, result.top1, result.top_id, result.top_hour = s.top0, s.top1, s.top_id, hours[s.top_hour]
    result.pairs, result.calculated = s.pairs, s.calculated
    return result


def _slack(s, places):
    """How much an outage has to change the flow of a branch before it can matter, for groups of hours. The six tables
    hold, for flows from start to end and the other way: the change that matters without the site, with it, and for the
    room of the site. (Results found later only make it more: old tables stay valid.)"""
    v, idle = s.v, s.room <= 0
    for at in range(0, len(places), 16):        # few at a time, so that the work stays in the cache of the processor
        m = places[at:at + 16]
        k, limit = v.watched[m], s.limit[m][:, None]
        own = np.abs(s.effects[k]).max(axis=1)[:, None]
        for n, (x, top, over) in enumerate(((s.x0, s.top0, s.over0), (s.x1, s.top1, s.over1))):
            flow = v.parts[k] @ x
            flow += v.fixed_flow[k][:, None]
            if n == 0:
                room = limit - own * s.room
                room[:, idle] = np.inf
                _tables(s, 4, m, room, flow)
            # up to the highest loading so far, to the limit (in hours not known to be over it), to the worst of the hour
            level = np.repeat(np.minimum(top[m], 1.0)[:, None], HOURS, axis=1)
            known = np.flatnonzero(over[m].any(axis=1))
            level[known] = np.where(over[m[known]], top[m[known]][:, None], level[known])
            if n:
                np.minimum(level, s.worst, out=level)
            level *= limit
            _tables(s, 2 * n, m, level, flow)
        s.least[m] = np.min([table[m].min(axis=1) for table in s.slack], axis=0)
        s.known[m] = True


def _tables(s, n, m, level, flow):
    s.slack[n][m] = np.minimum.reduceat(level - flow, s.starts, axis=1)
    level += flow
    s.slack[n + 1][m] = np.minimum.reduceat(level, s.starts, axis=1)


def _pairs(s, m, j, chosen, a, b, one, two, effect):
    v, most_room = s.v, np.maximum.reduceat(s.room, s.starts)
    first, second = one[m, j], two[m, j]
    push = np.column_stack([e[m, j] for e in effect])
    larger = np.maximum(np.abs(push).max(axis=1) - np.abs(s.effects[v.watched[m]]).max(axis=1), 0)
    # Most pairs cannot matter in any hour of the year; that takes one number per pair
    change = np.abs(first) * s.most[a[j]] + np.abs(second) * s.most[b[j]] + larger * most_room.max() + 2e-6 * s.limit[m]
    left = np.flatnonzero(change > s.least[m])
    if not len(left):
        return
    m, j, first, second, push, larger = (x[left] for x in (m, j, first, second, push, larger))
    limit, a, b, ids = s.limit[m], a[j], b[j], m * s.count + chosen[j]

    # ---- can the outage matter in a group of hours? Largest change of the flow against what is needed
    share1, share2 = first[:, None].astype(np.float32), second[:, None].astype(np.float32)
    small = 1e-6 * limit[:, None].astype(np.float32)           # single precision of the tables
    use = []
    for n, x in enumerate(('x0', 'x1')):
        low, high = s.ranges[x]
        up = np.maximum(share1 * low[a], share1 * high[a])
        down = np.maximum(-share1 * low[a], -share1 * high[a])
        if second.any():
            up += np.maximum(share2 * low[b], share2 * high[b])
            down += np.maximum(-share2 * low[b], -share2 * high[b])
        up += small
        down += small
        use.append((up > s.slack[2 * n][m]) | (down > s.slack[2 * n + 1][m]))
        if n == 0:
            here = push[:, s.kinds]
            strong = np.abs(here) >= s.cut
            more = larger[:, None] * most_room
            use.append(strong & np.where(here > 0, up + more > s.slack[4][m], down + more > s.slack[5][m]))
    plain, room, site = use

    rows = v.parts[v.watched[m]] + first[:, None] * v.parts[a] + second[:, None] * v.parts[b]
    constant = v.fixed_flow[v.watched[m]] + first * v.fixed_flow[a] + second * v.fixed_flow[b]
    for g, hours in enumerate(s.slices):
        for table, work in ((plain[:, g] | room[:, g], _without_site), (site[:, g], _with_site)):
            chosen_pairs = np.flatnonzero(table)
            for at in range(0, len(chosen_pairs), 1024):
                p = chosen_pairs[at:at + 1024]
                s.calculated += len(p) * (hours.stop - hours.start)
                flow = rows[p] @ (s.x0 if work is _without_site else s.x1)[:, hours] + constant[p][:, None]
                work(s, hours, m[p], ids[p], flow, limit[p][:, None], push[p, s.kinds[g]])


def _over(over, m, hours, load):
    hit = load > 1 + 1e-6
    for n in np.flatnonzero(hit.any(axis=1)):
        over[m[n], hours] |= hit[n]


def _with_site(s, hours, m, ids, flow, limit, _push):
    load = np.abs(flow) / limit
    row = load.argmax(axis=0)
    high = load[row, np.arange(load.shape[1])]
    better = np.flatnonzero(high > s.worst[hours])
    s.worst[hours.start + better], s.worst_id[hours.start + better] = high[better], ids[row[better]]
    high = load.max(axis=1)
    for n in np.flatnonzero(high > s.top1[m]):
        if high[n] > s.top1[m[n]]:
            s.top1[m[n]], s.top_id[m[n]], s.top_hour[m[n]] = high[n], ids[n], hours.start + load[n].argmax()
    _over(s.over1, m, hours, load)


def _without_site(s, hours, m, ids, flow, limit, push):
    load = np.abs(flow) / limit
    np.maximum.at(s.top0, m, load.max(axis=1))
    _over(s.over0, m, hours, load)
    strong = np.abs(push) >= s.cut
    if strong.any():
        push, flow, ids = push[strong][:, None], flow[strong], ids[strong]
        room = (np.sign(push) * limit[strong] - flow) / push
        if s.v.only_new:
            room = np.where(load[strong] > 1, np.inf, room)
        row = room.argmin(axis=0)
        low = np.clip(room[row, np.arange(room.shape[1])], 0, None)
        better = np.flatnonzero(low < s.room[hours])
        s.room[hours.start + better], s.room_id[hours.start + better] = low[better], ids[row[better]]


def _split(v, r, o):
    """An outage that cuts the network in two: noted, not calculated."""
    network, (table, i, branches, _circuits) = v.network, r.outages[o]
    b = list(branches)
    if np.abs(v.parts[b] @ v.with_site[:, ::73] + v.fixed_flow[b][:, None]).max() < 1e-3 and np.abs(v.parts[b, -1]).max() < 1e-6:
        return                                  # nothing behind it
    r.split.append(o)
    if np.abs(v.parts[b, -1]).max() < 1 - 1e-6:
        return
    out = {k for k, e in network.element.items() if e[:2] == (table, i)}
    stay = np.array([k not in out for k in range(network.count)])
    links = coo_matrix((np.ones(stay.sum()), (network.f[stay], network.t[stay])), shape=(network.n, network.n))
    _n, part = connected_components(links, directed=False)
    # The site is cut off without a power plant or grid on its side, and also when it is left in a small island
    mine = part == part[v.where]
    if (v.system.low + v.system.high)[mine].sum() <= 0 or 2 * mine.sum() < (network.part == network.part[v.where]).sum():
        r.cut_off.append(o)
