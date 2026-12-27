# -*- coding: utf-8 -*-
"""Current rating of a buried cable for the varying load of a wind farm.

IEC 60287 rates a cable for the same current for ever. The cable and above all the soil around it take days to months to
warm up, and CIGRE TB 610 (Offshore generation cable connections, WG B1.40) therefore sizes export cables for a "worst
case load event": a preconditioning load that has lasted for ever, followed by plateaus of rising load, with the highest
permitted conductor temperature at the end (appendix D.4 and D.5).

The level of the temperature comes from the steady state rating (cable_ampacity_iec60287, checked against CIGRE TB 880),
its course in time from the transient method of IEC 60853-2:

- in the cable: a ladder of thermal resistances and capacitances, every layer split with van Wormer's coefficient,
- in the soil: the line source with its image at the surface, own term E1(D^2 / 16 d t) - E1(L^2 / d t) and
  E1(d^2 / 4 d t) - E1(d'^2 / 4 d t) for every neighbouring cable, times the attainment factor of the cable,
- a load that changes in steps: superposition of the responses, the losses going with the square of the current.

g(t) is the temperature rise t after the losses are switched on, over the final rise. A load event with the losses
p0 (for ever), p1, p2 ... (relative to those of the highest current) reaches S = p0 + sum (p_k - p_k-1) g(t - t_k-1), and
the rating rises by 1 / sqrt(S). The charging current does not vary with the wind (TB 610, equation 13-1): with the
reactive current Iq and the active current Ip at full power, S Ip^2 + Iq^2 may not exceed the square of the steady rating.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import exp1

import cable_ampacity_iec60287 as amp

# volumetric heat capacities [J/m3K]
HEAT = {'copper': 3.45e6, 'aluminium': 2.5e6, 'lead': 1.45e6, 'stainless_steel': 3.8e6, 'steel': 3.8e6}
HEAT_INSULATION, HEAT_FILLER = 2.4e6, 2.0e6

# load events: (load before for ever, ((load, hours), ...)), in per unit of the highest current
PROFILES = {
    'tb610_worst_case': {
        'name': 'CIGRE TB 610: worst case wind load event',
        'events': ((0.70, ((0.83, 1000.0), (0.95, 120.0), (1.0, 80.0))),)},
    'tb610_two_cases': {
        'name': 'CIGRE TB 610: two load cases of 100 h at full load',
        'events': ((0.80, ((1.0, 100.0),)), (0.50, ((1.0, 100.0),)))},
    'continuous': {'name': 'IEC 60287: continuous full load', 'events': ((1.0, ()),)},
}


def soil_diffusivity(rho):
    """Thermal diffusivity [m2/s] of soil with the thermal resistivity rho [Km/W] (Neher: 4.68e-7 / rho^0.8)."""
    return 4.68e-7 / rho ** 0.8


def _van_wormer(d_in, d_out):
    x = d_out / d_in
    return 0.5 if x < 1.0001 else 1 / (2 * math.log(x)) - 1 / (x * x - 1)


def _capacity(layer, d_in, d_out):
    """Heat capacity of a layer [J/mK], per core or of the whole cable as the layer is."""
    kind = str(layer.get('type', 'thermal')).lower()
    material = str(layer.get('material') or 'lead').lower()
    metal = next((v for k, v in HEAT.items() if material.startswith(k)), 3.0e6)
    if kind in ('tube_sheath', 'sheath', 'tube', 'foil'):
        return metal * math.pi * layer['t'] * (layer['d_out'] - layer['t']) * 1e-6
    if kind in ('armour_wires', 'armour'):
        return metal * layer['n'] * math.pi / 4 * layer['d_wire'] ** 2 * 1e-6
    if kind == 'sl_filler':
        return HEAT_FILLER * math.pi / 4 * (layer['D_under_armour'] ** 2 - 3 * layer['D_core'] ** 2) * 1e-6
    return HEAT_INSULATION * math.pi / 4 * (d_out ** 2 - d_in ** 2) * 1e-6


class Response:
    """g(t) of the conductor of the hottest cable. neighbours_m: horizontal distances of the cables that heat it."""

    def __init__(self, study, lambda1, lambda2, neighbours_m=()):
        self.lambdas = lambda1, lambda2
        m = amp._Model(study)
        layers = [x for x in study['cable']['layers'] if str(x.get('type', '')).lower() != 'core_assembly']
        n = m.n
        caps, sources, links = [n * HEAT[m.cond_mat if m.cond_mat in HEAT else 'aluminium'] * 0.88 * math.pi / 4 * m.dc_mm ** 2 * 1e-6], [1.0], []

        def shell(t, c, d_in, d_out):
            p = _van_wormer(d_in, d_out)
            caps[-1] += p * c
            caps.append((1 - p) * c)
            sources.append(0.0)
            links.append(1 / t)
        for e, layer in zip(m.elements, layers):
            k = n if e['per_core'] else 1
            if e['kind'] == 'metal':
                caps[-1] += k * _capacity(layer, 0, 0)
                sources[-1] += lambda2 if e['role'] == 'armour' else lambda1
            else:
                shell(e['T'] * e['fac'] / k, k * _capacity(layer, e['d_in'], e['d_out']), e['d_in'], e['d_out'])
        ins = study['installation']
        self.rho, d_ext = float(ins['rho_soil']), m.De_mm
        if ins['type'] == 'ducts':
            for rho, heat, d_out in ((ins['rho_fill'], 2.5e6, ins['duct_inner_mm']), (ins['rho_duct'], HEAT_INSULATION, ins['duct_outer_mm'])):
                shell(rho / (2 * math.pi) * math.log(d_out / d_ext), heat * math.pi / 4 * (d_out ** 2 - d_ext ** 2) * 1e-6, d_ext, d_out)
                d_ext = d_out
        self.d, self.depth = d_ext / 1000.0, float(ins['depth_mm']) / 1000.0
        self.diffusivity = soil_diffusivity(self.rho)
        self.total = 1.0 + lambda1 + lambda2                                # heat into the soil per watt of conductor loss
        self.near = [abs(x) for x in neighbours_m if abs(x) > 1e-6]
        # ladder with the outer surface held at its temperature
        k = len(links)
        g = np.zeros((k, k))
        for i, link in enumerate(links):
            g[i, i] += link
            if i + 1 < k:
                g[i + 1, i + 1] += link
                g[i, i + 1] -= link
                g[i + 1, i] -= link
        root = 1 / np.sqrt(np.array(caps[:k]))
        rate, vec = np.linalg.eigh(root[:, None] * g * root[None, :])
        self.rates = rate
        self.weights = root[0] * vec[0] * (vec.T @ (root * np.array(sources[:k]))) / rate
        self.inside = float(self.weights.sum())
        self.outside = self.total * self.rho / (2 * math.pi) * (math.log(4 * self.depth / self.d) +
                                                                sum(math.log(math.hypot(x, 2 * self.depth) / x) for x in self.near))

    def soil(self, seconds):
        t = np.maximum(np.asarray(seconds, float), 1e-3) * self.diffusivity
        rise = exp1(self.d ** 2 / (16 * t)) - exp1(self.depth ** 2 / t)
        for x in self.near:
            rise = rise + exp1(x * x / (4 * t)) - exp1((x * x + 4 * self.depth ** 2) / (4 * t))
        return self.total * self.rho / (4 * math.pi) * rise

    def cable(self, seconds):
        t = np.asarray(seconds, float)[..., None]
        return (self.weights * -np.expm1(-self.rates * t)).sum(axis=-1)

    def __call__(self, hours):
        s = np.asarray(hours, float) * 3600.0
        inside = self.cable(s)
        return (inside + inside / self.inside * self.soil(s)) / (self.inside + self.outside)

    def loss_factor(self, events):
        """S of the worst event: the temperature rise it reaches over that of full load for ever."""
        return max(max(self.course(e, np.cumsum([h for _x, h in e[1]]))) if e[1] else e[0] ** 2 for e in events)

    def course(self, event, hours, constant=0.0):
        """Temperature rise during an event, relative to the highest load for ever. constant: share of the losses that
        does not vary with the load (charging current)."""
        hours = np.asarray(hours, float)
        level = lambda x: constant + (1 - constant) * x * x
        rise, last, start = np.full(len(hours), level(event[0])), level(event[0]), 0.0
        for load, duration in event[1]:
            on = hours > start + 1e-9
            rise[on] += (level(load) - last) * self(hours[on] - start)
            last, start = level(load), start + duration
        return rise


def rating(steady, s, reactive_share=0.0):
    """Highest current for the event. s: loss factor; reactive_share: (Iq / I)^2 at full power."""
    return steady / math.sqrt(s + (1 - s) * reactive_share)


def equivalent_current(i, q_share, s):
    """The continuous current with the same highest temperature (i: magnitude, q_share: (Iq / I)^2)."""
    return i * np.sqrt(s + (1 - s) * q_share)


class Load:
    """Load of a cable over time: worst case events, or a measured or simulated series of hourly values."""

    def __init__(self, name, events=(), series=None):
        self.name = name
        self.series = None if series is None else np.clip(np.asarray(series, float), 0.0, 1.0)
        if self.series is not None and len(self.series):
            top = self.series.max()
            self.series = self.series / top if top > 0 else self.series
            events = ((math.sqrt(float((self.series ** 2).mean())), ()),)       # TB 610, equation 13-2
        self.events = tuple((float(p), tuple((float(x), float(h)) for x, h in steps)) for p, steps in events)
        self.key = (self.events, None if self.series is None else self.series.tobytes())
        self._hash = hash(self.key)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, Load) and self._hash == other._hash and self.key == other.key

    def __lt__(self, other):                    # only so that a tuple with it can be sorted
        return self._hash < other._hash

    @property
    def continuous(self):
        return self.series is None and all(p >= 1.0 and not steps for p, steps in self.events)

    def loss_factor(self, response):
        if self.continuous:
            return 1.0
        if self.series is None:
            return min(1.0, response.loss_factor(self.events))
        return float(min(1.0, self.rise(response).max()))

    def rise(self, response, constant=0.0):
        """Relative temperature rise at the end of every hour of the series."""
        from scipy.signal import fftconvolve
        p = constant + (1 - constant) * self.series ** 2
        start = constant + (1 - constant) * self.events[0][0] ** 2
        step = np.diff(np.concatenate([[start], p]))
        return start + fftconvolve(step, response(np.arange(1, len(p) + 1)))[:len(p)]

    def curve(self, response, constant=0.0):
        """(hours, load, relative temperature rise) of the event that heats the cable most, for a chart."""
        if self.series is not None:
            r = self.rise(response, constant)
            end = int(r.argmax())
            cut = slice(max(0, end - 1500), min(len(r), end + 200))
            step = max(1, (cut.stop - cut.start) // 400)
            return [float(h) for h in range(0, cut.stop - cut.start, step)], self.series[cut][::step].tolist(), r[cut][::step].tolist()
        event = max(self.events, key=lambda e: response.loss_factor((e,)))
        total = sum(h for _x, h in event[1]) or 1000.0
        lead = 0.1 * total
        hours = np.unique(np.concatenate([np.linspace(0, total, 160)] + [s + np.geomspace(0.5, 60, 14) for s in np.cumsum([0.0] + [h for _x, h in event[1]])[:-1]]))
        hours = hours[hours <= total]
        load = np.full(len(hours), event[0])
        start = 0.0
        for x, h in event[1]:
            load[hours > start + 1e-9] = x
            start += h
        return ([0.0] + (hours + lead).tolist(), [event[0]] + load.tolist(),
                [constant + (1 - constant) * event[0] ** 2] + response.course(event, hours, constant).tolist())


CONTINUOUS = Load(PROFILES['continuous']['name'], PROFILES['continuous']['events'])
