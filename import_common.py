# -*- coding: utf-8 -*-
"""What the imports of other programs share (powerfactory_import.py, bus_branch_import.py): notes for the user, element
names, what holds the voltage in every island, and the comparison with the results in the file."""
import math

import networkx as nx
import numpy as np
import pandapower as pp
import pandas as pd
from pandapower import topology as top


class NotReadable(ValueError):
    """The text is no DGS file this can read; the message is for the user."""


class Builder:
    """A pandapower network that is being built, with what the user has to know about it."""

    def __init__(self, program, name, f_hz):
        self.program = program
        self.net = pp.create_empty_network(name=name, f_hz=f_hz)
        self.lists, self.notes, self.attributes, self.names = {}, [], {}, {}
        self._listed = set()
        self.slack, self.reference = [], []         # rows of ext_grid; rows of gen that the file says to balance the network
        self.types = {'line': {}, 'trafo': {}}      # row -> name of the type
        self.machines = []                          # (rated power, table, row) of what can take over the balance
        self._parts = {}                            # table -> its first rows, see short()

    def short(self, *tables, rows=300):
        """Puts the rows of long tables aside. pandapower copies the whole table for every new element, so a case of 9,000 busbars
        spent most of its time on that. The last row stays: it gives the next element its number. join() before reading a table."""
        for table in tables:
            frame = self.net[table]
            if len(frame) > rows:
                self._parts.setdefault(table, []).append(frame.iloc[:-1])
                self.net[table] = frame.iloc[-1:].copy()

    def join(self):
        for table, parts in self._parts.items():
            self.net[table] = pd.concat([*parts, self.net[table]])
        self._parts = {}

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def list(self, text, name):
        """A note with the names it is about; ``text`` has {n} for their number and {names} for them."""
        names = self.lists.setdefault(text, [])
        if (text, name) not in self._listed:
            self._listed.add((text, name))
            names.append(name)

    def unique(self, table, name):
        """Element names repeat in such files; the diagram tells its elements apart by them."""
        used = self.names.setdefault(table, set())
        base, n, new = name or table, 1, name or table
        while new in used:
            n += 1
            new = f'{base} ({n})'
        used.add(new)
        return new

    def attribute(self, table, index, **values):
        """Diagram attributes the import has no column for."""
        self.attributes.setdefault(table, {}).setdefault(int(index), {}).update({k: v for k, v in values.items() if v is not None})

    @staticmethod
    def _group(high, low, hours):
        """'YNd5' of the windings and the clock number."""
        return f'{high}{low.lower()}{int(round(hours)) % 12}'

    @staticmethod
    def _angle(degrees):
        """Between -180 and 180: 355 instead of -5 degrees misleads the start of the load flow in a loop."""
        turned = degrees % 360.0
        return turned - 360.0 if turned > 180.0 else turned

    @staticmethod
    def _part(vkr, vk):
        """The resistive part, no larger than the whole."""
        return math.copysign(min(abs(vkr), abs(vk)), vkr)

    def balance(self):
        """What holds the voltage angle of every island: external grids, else the reference machine, else the largest one.
        A part without any is without voltage, there as here."""
        net = self.net
        rated = {i: s for s, _, i in self.machines}
        fed = {int(net.ext_grid.bus.at[i]) for i in self.slack}
        machines = {}
        for i in rated:
            machines.setdefault(int(net.gen.bus.at[i]), []).append(i)
        islands = sorted(nx.connected_components(top.create_nxgraph(net, respect_switches=True)), key=len, reverse=True)
        dead = []
        for number, island in enumerate(islands):
            if island & fed:
                continue
            found = [i for b in island for i in machines.get(b, [])]
            chosen = [i for i in found if i in self.reference] or sorted(found, key=lambda i: -rated[i])[:1]
            for index in chosen[:1]:
                net.gen.at[index, 'slack'] = True
                net.gen.at[index, 'slack_weight'] = 1.0
                name, how = net.gen.at[index, 'name'], f'the reference machine in {self.program}' if index in self.reference else 'the largest one'
                if number == 0 and not fed:
                    self.note(f'The network has no external grid: generator "{name}" balances it, {how}.')
                else:
                    self.list('Separate parts of the network are balanced by their own generators: {names}.', name)
            if not chosen:
                dead += [b for b in island if net.bus.in_service.at[b]]
        if len(dead) == net.bus.in_service.sum():
            self.note('The network has neither an external grid nor a generator that holds the voltage. Add an External Grid before you calculate.')
            return
        for b in dead:
            net.bus.at[b, 'in_service'] = False
            self.list('WITHOUT VOLTAGE: nothing supplies these busbars; they and all that is connected are out of service: {names}.', net.bus.name.at[b])
        off = {b for b in net.bus.index if not net.bus.in_service.at[b]}
        for table, ends in (*(t for t in (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus', 'lv_bus')), ('impedance', ('from_bus', 'to_bus')))),
                            *((t, ('bus',)) for t in ('load', 'sgen', 'gen', 'shunt', 'storage', 'motor', 'ward', 'xward'))):
            for index in net[table].index:
                if off and any(net[table].at[index, end] in off for end in ends):
                    net[table].at[index, 'in_service'] = False

    def finish(self):
        for table, names in self.types.items():
            if names:
                self.net[table]['std_type'] = [names.get(i) for i in self.net[table].index]
        notes = list(self.notes)
        for text, names in self.lists.items():
            shown = ', '.join(names[:8]) + (f' and {len(names) - 8} more' if len(names) > 8 else '')
            notes.append(text.format(n=len(names), names=shown))
        notes.sort(key=lambda t: not t.startswith(('NOT IMPORTED', 'ENTER', 'WITHOUT VOLTAGE')))
        net = self.net
        net.electrisim_program = self.program
        net.electrisim_import_notes = notes
        net.electrisim_attributes = self.attributes
        net.electrisim_results = {}                 # row of bus -> (voltage in pu, angle) in the file
        return net


def shunts_of_impedances(net):
    """The impedance element of the diagram has no shunt part. What an impedance has of it becomes shunts at its ends."""
    if not len(net.impedance) or not {'gf_pu', 'bf_pu', 'gt_pu', 'bt_pu'} <= set(net.impedance.columns):
        return
    for index, z in net.impedance.iterrows():
        for bus, end, g, b in ((z.from_bus, 'i', 'gf_pu', 'bf_pu'), (z.to_bus, 'j', 'gt_pu', 'bt_pu')):
            values = [0.0 if z[k] is None or z[k] != z[k] else float(z[k]) for k in (g, b)]
            if any(values):
                pp.create_shunt(net, int(bus), p_mw=values[0] * z.sn_mva, q_mvar=-values[1] * z.sn_mva, vn_kv=float(net.bus.vn_kv.at[bus]), in_service=bool(z.in_service),
                                name=f'{z["name"] or f"Impedance {index}"} shunt {end}')
    for column in ('gf_pu', 'bf_pu', 'gt_pu', 'bt_pu'):
        net.impedance[column] = 0.0


def compare_results(net):
    """The load flow of the imported network against the voltages in the file: (largest difference in pu, busbar, True when it needs
    the reactive power limits of the generators), None without results in the file, False when it does not converge."""
    stored = net.electrisim_results
    if not stored:
        return None

    def worst(**options):
        pp.runpp(net, calculate_voltage_angles=True, max_iteration=30, **options)
        return max(((abs(float(net.res_bus.vm_pu.at[b]) - u), b) for b, (u, _) in stored.items() if np.isfinite(net.res_bus.vm_pu.at[b])), default=None)
    best = None
    starts = ({'init_vm_pu': np.array([stored.get(b, (1.0, 0.0))[0] for b in net.bus.index]), 'init_va_degree': np.array([stored.get(b, (1.0, 0.0))[1] for b in net.bus.index])},
              {'init': 'dc'}, {'init': 'flat'})
    for limits in (False, True):
        for start in starts:
            try:
                found = worst(enforce_q_lims=limits, **start)
            except Exception:
                continue
            if found is None:
                return None
            if best is None or found[0] < best[0]:
                best = (*found, limits)
            break
        if best is not None and best[0] < 0.002:
            break
    return False if best is None else (best[0], net.bus.name.at[best[1]], best[2])


_COUNTED = (('bus', 'busbar'), ('line', 'line'), ('trafo', 'transformer'), ('trafo3w', 'three-winding transformer'), ('ext_grid', 'external grid'), ('gen', 'generator'),
            ('sgen', 'static generator'), ('storage', 'battery'), ('load', 'load'), ('asymmetric_load', 'unbalanced load'), ('motor', 'motor'), ('shunt', 'shunt'), ('impedance', 'impedance'), ('switch', 'switch'),
            ('ward', 'ward'), ('xward', 'extended ward'))


def report(net):
    """What the window after the import shows."""
    def words(table, word):
        n = len(net[table])
        return f'{n} {word if n == 1 else word[:-1] + "ies" if word.endswith("y") else word + ("es" if word.endswith("ch") else "s")}'
    result = {'title': f'Imported from {net.electrisim_program}{": " + net.name if net.name else ""}',
              'counts': [words(table, word) for table, word in _COUNTED if len(net[table])], 'notes': list(net.electrisim_import_notes)}
    check = compare_results(net)
    if check is False:
        result['check'] = {'ok': False, 'text': f'The file has load flow results of {net.electrisim_program}, but the load flow of the imported network does not converge. See the notes below.'}
    elif check:
        difference, bus, limits = check
        same = difference < 0.002
        size = f'{difference:.5f} pu (busbar {bus})' if difference >= 1e-5 else 'below 0.00001 pu'
        text = f'Compared with the load flow results in the file: the voltages {"agree" if same else "differ"}, the largest difference is {size}.'
        if not same:
            text += ' The file may hold another state than its last load flow. Automatic tap changers, controllers or the load options can be the reason, too; see the notes.'
        elif limits:
            text += ' For this, the generators keep to their reactive power limits: switch "Enforce Q Limits" on in the Load Flow dialog.'
        result['check'] = {'ok': bool(same), 'text': text}
    return result
