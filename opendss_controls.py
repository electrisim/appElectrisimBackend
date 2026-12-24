# -*- coding: utf-8 -*-
"""RegControl, CapControl and StorageController of the OpenDSS load flow.

What each needs from OpenDSS and did not get:

* A CapControl watches a circuit element. Without one, OpenDSS reads through a null pointer and takes the server
  process down with it.
* A StorageController watches the line or transformer whose power it limits (not the storage) and takes the storages by
  their names, without "Storage.".
* Settings in volts are secondary voltages. With the preset PT ratio a tap changer of a 20 kV transformer aimed at
  0.62 pu and a capacitor was always off; without an entry the ratio now follows from the voltage of the bus (120 V).
"""
from __future__ import annotations

import math
import re

CONTROL_TYPES = ('RegControl', 'CapControl', 'StorageController')
SECONDARY_V = 120.0


def is_control(element):
    return isinstance(element, dict) and str(element.get('typ') or '').startswith(CONTROL_TYPES)


def control_mode(in_data, wanted, inverter_controls):
    """The OpenDSS ControlMode for a network.

    Tap changers, capacitor and storage controllers act in Static mode only: in Time mode a snapshot ends before
    their delay does. The inverter controls give the same result in both; they keep Time where nothing else is there.
    """
    if any(is_control(e) and enabled(e) for e in in_data.values()):
        return wanted
    return 'Time' if inverter_controls and str(wanted).lower() == 'static' else wanted


def enabled(element):
    return str(element.get('enabled', 'true')).strip().lower() not in ('false', 'no', '0', 'off')


def number(value, default=0.0):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


class Branches:
    """The lines and transformers of the network, and how far each bus is from the grid."""

    def __init__(self, in_data, lines, trafos, trafos3w, sanitize):
        self.sanitize = sanitize
        self.at_bus = {}        # bus: [(other bus, full name of the element, terminal at this bus)]
        self.by_name = {}       # full name: [bus of terminal 1, bus of terminal 2, ...]
        self.names = {}         # full name: name on the diagram
        self.references = {}    # what a user or the frontend may call it: full name
        self.kv = {}
        sources = []
        for e in in_data.values():
            if not isinstance(e, dict):
                continue
            typ = str(e.get('typ') or '')
            key = sanitize(e.get('name') or '')
            if typ.startswith('Bus'):
                for name in (key, sanitize(e.get('id') or '')):
                    self.kv[name.lower()] = number(e.get('vn_kv'))
                continue
            if typ.startswith(('External Grid', 'Source 1ph')):
                sources.append(self.bus(e.get('bus')))
                continue
            if typ.startswith('Switch'):
                self._join([self.bus(e.get('bus')), self.bus(e.get('element'))], None)
                continue
            for kind, names, ends in (('Line', lines, ('busFrom', 'busTo')), ('Transformer', trafos, ('busFrom', 'busTo')),
                                      ('Transformer', trafos3w, ('hv_bus', 'mv_bus', 'lv_bus'))):
                if key in names and typ.startswith(('Line', 'Transformer', 'Three', 'Two')):
                    full = f'{kind}.{names[key]}'
                    self.names[full] = str(e.get('userFriendlyName') or e.get('name'))
                    for reference in (key, sanitize(e.get('id') or ''), self.names[full]):
                        self.references.setdefault(reference.strip().lower(), full)
                    self.by_name[full] = [self.bus(e.get(end)) for end in ends]
                    self._join(self.by_name[full], full)
                    break
        self.distance = {bus: 0 for bus in sources if bus}
        queue = list(self.distance)
        for bus in queue:
            for other, _, _ in self.at_bus.get(bus, []):
                if other not in self.distance:
                    self.distance[other] = self.distance[bus] + 1
                    queue.append(other)

    def bus(self, reference):
        return self.sanitize(reference or '').lower()

    def _join(self, buses, full):
        for i, bus in enumerate(buses):
            for other in buses[:i] + buses[i + 1:]:
                if bus and other:
                    self.at_bus.setdefault(bus, []).append((other, full, i + 1))

    def _far(self, bus):
        return self.distance.get(bus, 10 ** 6)

    def named(self, reference):
        """(full name, terminal on the side of the grid) of the line or transformer a user names."""
        text = str(reference or '').strip()
        full = self.references.get(text.lower()) or self.references.get(self.sanitize(text).lower())
        if not full:
            return None
        buses = self.by_name[full]
        return full, min(range(len(buses)), key=lambda i: self._far(buses[i])) + 1

    def at_grid(self):
        """The lines and transformers that leave the buses of the external grids, with their terminal there."""
        found = {}
        for bus, distance in self.distance.items():
            if distance == 0:
                for other, full, terminal in self.at_bus.get(bus, []):
                    if full and self._far(other) > 0:
                        found.setdefault(full, terminal)
        return list(found.items())

    def feeding(self, bus):
        """The line or transformer through which a bus is supplied, with its terminal on the side of the grid."""
        candidates = [(self._far(other), full) for other, full, _ in self.at_bus.get(bus, []) if full]
        if not candidates or min(candidates)[0] > self._far(bus):
            return None
        full = min(candidates)[1]
        buses = self.by_name[full]
        return full, min(range(len(buses)), key=lambda i: self._far(buses[i])) + 1


def pt_ratio(entered, preset, setting, nominal_v, who, warn):
    """The PT ratio to use: the one entered, or the one that makes the nominal voltage 120 V."""
    ratio = number(entered)
    if nominal_v <= 0:
        return ratio if ratio > 0 else preset
    automatic = nominal_v / SECONDARY_V
    if ratio <= 0:
        return automatic
    target = setting * ratio / nominal_v
    if 0.8 <= target <= 1.2:
        return ratio
    if abs(ratio - preset) < 1e-9:
        warn(f"{who}: the preset PT ratio of {preset:g} does not suit this voltage (it would aim at {target:.2f} pu). "
             f"Calculated with {automatic:.4g}, which makes the nominal voltage {SECONDARY_V:g} V.")
        return automatic
    warn(f"{who}: with a PT ratio of {ratio:g} the setting of {setting:g} V means {target:.2f} pu. "
         f"{automatic:.4g} makes the nominal voltage {SECONDARY_V:g} V; leave the field empty for it.")
    return ratio


class Controls:
    """Creates the controllers. ``find(reference, dict)`` gives the OpenDSS name of an element of the diagram."""

    def __init__(self, dss, in_data, send, warn, find, sanitize, in_service, lines, trafos, trafos3w, capacitors, storages):
        self.dss, self.in_data, self.send, self.warn, self.find, self.sanitize = dss, in_data, send, warn, find, sanitize
        # Only what is in service: a controller of a disabled storage crashes OpenDSS
        off = {sanitize(e.get('name') or '') for e in in_data.values() if isinstance(e, dict) and not in_service(e)}
        lines, trafos, trafos3w, self.capacitors, self.storages = (
            {key: name for key, name in names.items() if key not in off} for names in (lines, trafos, trafos3w, capacitors, storages))
        self.trafos = trafos
        self.branches = Branches(in_data, lines, trafos, trafos3w, sanitize)

    @staticmethod
    def who(kind, data):
        name = str(data.get('userFriendlyName') or '').strip()
        return f"{kind} '{name}'" if name and name != kind else kind

    def _element(self, names, key):
        return next((e for e in self.in_data.values() if isinstance(e, dict) and names.get(self.sanitize(e.get('name') or '')) == key), {})

    def _find_or_at_bus(self, reference, names, types):
        """An element by its name, or the one of the given types at the bus of that name."""
        found = self.find(reference, names)
        if found or not reference:
            return found
        for e in self.in_data.values():
            if isinstance(e, dict) and str(e.get('typ') or '').startswith(types) and str(reference) in (
                    str(e.get('busFrom', '')), str(e.get('busTo', '')), str(e.get('bus', ''))):
                return self.find(e.get('name'), names)
        return None

    def _only(self, names, what, who, reference):
        """Without an entry: the only element there is. Otherwise the message says what is missing."""
        if not str(reference or '').strip():
            if len(names) == 1:
                return next(iter(names.values()))
            self.warn(f'{who} does nothing: choose its {what}.' if names else f'{who} does nothing: the network has no {what}.')
        else:
            self.warn(f"{who} does nothing: there is no {what} '{reference}' in service.")
        return None

    def reg_control(self, name, data):
        who = self.who('RegControl', data)
        reference = data.get('transformer') or data.get('element') or data.get('bus')
        trafo = (self._find_or_at_bus(reference, self.trafos, ('Transformer', 'Two Winding'))
                 or self._only(self.trafos, 'transformer', who, reference))
        if not trafo:
            return
        winding = 1 if int(number(data.get('winding'), 2)) == 1 else 2
        vreg = number(data.get('vreg')) or SECONDARY_V
        element = self._element(self.trafos, trafo)
        kv = self.branches.kv.get(self.branches.bus(element.get('busFrom' if winding == 1 else 'busTo')), 0.0)
        self.dss.Transformers.Name(trafo)
        self.dss.Transformers.Wdg(winding)
        nominal = (kv or self.dss.Transformers.kV()) * 1000.0
        if not self.dss.Transformers.IsDelta():
            nominal /= math.sqrt(3)
        ratio = pt_ratio(data.get('ptratio'), 60.0, vreg, nominal, who, self.warn)
        self.send(f"New RegControl.{name} Transformer={trafo} Winding={winding} VReg={vreg:g} Band={number(data.get('band')) or 3.0:g} "
                  f"PTRatio={ratio:.6g} CTPrim={number(data.get('ctprim')) or 300.0:g} "
                  f"Delay={number(data.get('delaying', data.get('delay')), 15.0):g} Enabled={'yes' if enabled(data) else 'no'}")

    def cap_control(self, name, data):
        who = self.who('CapControl', data)
        reference = data.get('capacitor') or data.get('element') or data.get('bus')
        capacitor = (self._find_or_at_bus(reference, self.capacitors, ('Capacitor',))
                     or self._only(self.capacitors, 'capacitor', who, reference))
        if not capacitor:
            return
        kind = {'kvar': 'kvar', 'current': 'Current', 'time': 'Time'}.get(
            str(data.get('control_type') or data.get('type') or '').strip().lower(), 'Voltage')
        element = self._element(self.capacitors, capacitor)
        bus = self.branches.bus(element.get('bus'))
        on, off = number(data.get('on_setting', data.get('onsetting')), 115.0), number(data.get('off_setting', data.get('offsetting')), 125.0)
        ratio = 1.0
        watched, terminal = f'Capacitor.{capacitor}', 1
        if kind == 'Voltage':
            nominal = self.branches.kv.get(bus, 0.0) * 1000.0 / math.sqrt(3)
            ratio = pt_ratio(data.get('ptratio'), 1.0, (on + off) / 2, nominal, who, self.warn)
            if on >= off:
                self.warn(f'{who}: the ON setting ({on:g} V) must be below the OFF setting ({off:g} V), or the capacitor switches back and forth.')
        elif kind in ('kvar', 'Current'):
            found = self.branches.named(data.get('monitor')) or self.branches.feeding(bus)
            if not found:
                self.warn(f'{who} does nothing: no line or transformer supplies its capacitor, so there is no {"reactive power" if kind == "kvar" else "current"} to watch.')
                return
            watched, terminal = found
            size = abs(number(element.get('q_mvar'))) * max(1.0, number(element.get('step'), 1.0)) * 1000.0
            if on <= off:
                self.warn(f'{who}: for {kind} control the ON setting ({on:g}) must be above the OFF setting ({off:g}).')
            elif kind == 'kvar' and on - off < size:
                self.warn(f'{who}: ON and OFF setting are {on - off:g} kvar apart, less than the {size:g} kvar of the capacitor, '
                          'so switching it on makes it switch off again. Set them further apart.')
        self.send(f"New CapControl.{name} Capacitor={capacitor} Element={watched} Terminal={terminal} Type={kind} "
                  f"ONSetting={on:g} OFFSetting={off:g} CTRatio={number(data.get('ctratio')) or 1.0:g} PTRatio={ratio:.6g} "
                  f"Delay={number(data.get('delay'), 15.0):g} Enabled={'yes' if enabled(data) else 'no'}")

    def most_loaded_phase(self):
        """1, 2 or 3. The controller takes three times the power of this phase.

        Its own choice, the highest of the phases, reads a value OpenDSS does not set: one run in 50, and one in 4 in a
        process that has run for long, discharged at full power whatever the target.
        """
        power = [0.0, 0.0, 0.0]
        for e in self.in_data.values():
            typ = str(e.get('typ') or '') if isinstance(e, dict) else ''
            if typ.startswith('Asymmetric Load'):
                for i, phase in enumerate('abc'):
                    power[i] += number(e.get(f'p_{phase}_mw'))
            elif typ.startswith('Load 1ph'):
                phase = str(e.get('phase') or e.get('phases') or '1').strip().upper()[:1]
                power[{'A': 0, 'B': 1, 'C': 2, '1': 0, '2': 1, '3': 2}.get(phase, 0)] += number(e.get('p_mw'))
        return power.index(max(power)) + 1

    def storage_controller(self, name, data):
        who = self.who('StorageController', data)
        if not enabled(data):
            return      # the storages keep their own dispatch
        entered = data.get('element') or data.get('storage') or ''
        references = [str(r).strip() for r in (entered if isinstance(entered, (list, tuple)) else re.split('[;,]', str(entered))) if str(r).strip()]
        storages = [s for s in (self.find(r, self.storages) for r in references) if s]
        if not storages:
            only = self._only(self.storages, 'storage', who, ', '.join(references))
            storages = [only] if only else []
        if not storages:
            return
        watched = self.branches.named(data.get('monitor'))
        if not watched:
            at_grid = self.branches.at_grid()
            if not at_grid:
                self.warn(f'{who} does nothing: there is no line or transformer at the external grid whose power it could watch.')
                return
            watched = at_grid[0]
            if str(data.get('monitor') or '').strip():
                self.warn(f"{who}: there is no line or transformer '{data.get('monitor')}'; it watches '{self.branches.names[watched[0]]}' at the external grid.")
            elif len(at_grid) > 1:
                self.warn(f"{who} watches '{self.branches.names[watched[0]]}' only, one of {len(at_grid)} lines and transformers at the "
                          'external grid. Choose the one it should limit.')
        mode = {'follow': 'Follow', 'loadfollow': 'Follow', 'support': 'Support', 'time': 'Time'}.get(str(data.get('mode') or '').strip().lower(), 'PeakShave')
        target, low = number(data.get('kwtarget', data.get('kWTarget'))), number(data.get('kwtarget_low'))
        if mode != 'Time' and target <= 0:
            self.warn(f'{who}: the kW target is 0, so the storage discharges until it is empty.')
        parts = [f'New StorageController.{name} Element={watched[0]} Terminal={watched[1]} MonPhase={self.most_loaded_phase()} ElementList=[{" ".join(storages)}] '
                 f'ModeDischarge={mode} kWTarget={target:g}']
        if mode in ('Time', 'Follow'):
            parts.append(f"TimeDischargeTrigger={number(data.get('discharge_hour'), 17.0):g}")
        if low > 0 and mode == 'PeakShave':
            parts.append(f'ModeCharge=PeakShaveLow kWTargetLow={low:g}')
        else:
            parts.append(f"TimeChargeTrigger={number(data.get('charge_hour'), 2.0):g}")
        if number(data.get('pct_rate_charge')) > 0:
            parts.append(f"%RateCharge={number(data.get('pct_rate_charge')):g}")
        reserve = number(data.get('pct_reserve', data.get('reserve')), 20.0)
        for storage in storages:        # the reserve belongs to the storage; the controller's own setting comes too early
            self.send(f'Storage.{storage}.DispMode=EXTERNAL')
            self.send(f'Storage.{storage}.%Reserve={reserve:g}')
        self.send(' '.join(parts))
