"""CIM exchange: write and read CGMES 2.4.15 (profiles EQ, SSH, TP and SV, bus-branch model)."""
from __future__ import annotations

import base64
import io
import math
import uuid
import xml.etree.ElementTree as ET
import zipfile
from xml.sax.saxutils import escape, quoteattr

import pandapower as pp

CIM = 'http://iec.ch/TC57/2013/CIM-schema-cim16#'
ENTSOE = 'http://entsoe.eu/CIM/SchemaExtension/3/1#'
MD = 'http://iec.ch/TC57/61970-552/ModelDescription/1#'
RDF = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#'
PROFILES = {'EQ': ('http://entsoe.eu/CIM/EquipmentCore/3/1', 'http://entsoe.eu/CIM/EquipmentOperation/3/1', 'http://entsoe.eu/CIM/EquipmentShortCircuit/3/1'), 'SSH': ('http://entsoe.eu/CIM/SteadyStateHypothesis/1/1',),
            'TP': ('http://entsoe.eu/CIM/Topology/4/1',), 'SV': ('http://entsoe.eu/CIM/StateVariables/4/1',)}
MAX_BYTES = 200 * 1024 * 1024


class CgmesProblem(ValueError):
    """The files cannot be read; the text is shown to the user."""


# ---------------------------------------------------------------------------------- writing

class _File:
    def __init__(self, profile, when, depends=()):
        self.profile, self.id = profile, _uid('model', profile, when)
        self.when, self.depends, self.items = when, depends, []

    def add(self, kind, ident, about=False, **values):
        """One object. Keys use __ for the dot; a value starting with # is a reference, an enum is ('enum', text)."""
        rows = []
        for key, value in values.items():
            if value is None:
                continue
            name = key.replace('__', '.')
            if isinstance(value, tuple):
                rows.append(f'    <cim:{name} rdf:resource={quoteattr(CIM + value[1])}/>')
            elif isinstance(value, str) and value.startswith('#'):
                rows.append(f'    <cim:{name} rdf:resource={quoteattr(value)}/>')
            else:
                text = str(value).lower() if isinstance(value, bool) else (f'{value:.10g}' if isinstance(value, float) else str(value))
                rows.append(f'    <cim:{name}>{escape(text)}</cim:{name}>')
        tag = f'rdf:about="#{ident}"' if about else f'rdf:ID="{ident}"'
        self.items.append(f'  <cim:{kind} {tag}>\n' + '\n'.join(rows) + f'\n  </cim:{kind}>')

    def text(self):
        head = [f'  <md:FullModel rdf:about="urn:uuid:{self.id[1:]}">', f'    <md:Model.scenarioTime>{self.when}</md:Model.scenarioTime>', f'    <md:Model.created>{self.when}</md:Model.created>', '    <md:Model.description>Written by Electrisim</md:Model.description>',
                '    <md:Model.version>1</md:Model.version>', '    <md:Model.modelingAuthoritySet>http://electrisim.com</md:Model.modelingAuthoritySet>']
        head += [f'    <md:Model.profile>{p}</md:Model.profile>' for p in PROFILES[self.profile]] + [f'    <md:Model.DependentOn rdf:resource="urn:uuid:{d.id[1:]}"/>' for d in self.depends] + ['  </md:FullModel>']
        return '\n'.join(['<?xml version="1.0" encoding="UTF-8"?>', f'<rdf:RDF xmlns:rdf="{RDF}" xmlns:cim="{CIM}" xmlns:md="{MD}" xmlns:entsoe="{ENTSOE}">'] + head + self.items + ['</rdf:RDF>', ''])


def _uid(*parts):
    return '_' + str(uuid.uuid5(uuid.NAMESPACE_URL, 'electrisim/' + '/'.join(str(p) for p in parts)))


def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _tap(row, sides):
    """The tap changer of a transformer row, or None. A position without a range gets the range it needs."""
    percent, neutral = _num(row.tap_step_percent), _num(row.tap_neutral)
    position = _num(row.tap_pos, neutral)
    low, high = min(_num(row.tap_min, neutral), position, neutral), max(_num(row.tap_max, neutral), position, neutral)
    if not percent or high <= low:
        return None
    side = str(row.tap_side).lower()
    return {'side': side if side in sides else 'hv', 'low': low, 'high': high, 'neutral': neutral, 'pos': position, 'percent': percent}


def write(ctx, when='2026-01-01T00:00:00Z'):
    """{'EQ': xml, ...} of the network with its load flow solution, and notes about what is left out."""
    net, notes = ctx.net, []
    ctx.solve()
    eq = _File('EQ', when)
    ssh, tp = _File('SSH', when, (eq,)), _File('TP', when, (eq,))
    sv = _File('SV', when, (tp, ssh))
    omega = 2 * math.pi * float(net.f_hz)
    region, sub_region = _uid('region'), _uid('subregion')
    eq.add('GeographicalRegion', region, IdentifiedObject__name='Electrisim')
    eq.add('SubGeographicalRegion', sub_region, IdentifiedObject__name='Electrisim', SubGeographicalRegion__Region='#' + region)
    base = {}
    for kv in sorted({float(v) for v in net.bus.vn_kv}):
        base[kv] = _uid('basevoltage', kv)
        eq.add('BaseVoltage', base[kv], IdentifiedObject__name=f'{kv:g} kV', BaseVoltage__nominalVoltage=kv)
    limit_type = _uid('limittype')
    eq.add('OperationalLimitType', limit_type, IdentifiedObject__name='PATL', OperationalLimitType__direction=('enum', 'OperationalLimitDirectionKind.absoluteValue'))
    # buses joined by closed switches are one topological node
    group = {int(b): int(b) for b in net.bus.index}

    def root(b):
        while group[b] != b:
            b = group[b]
        return b
    for s in net.switch.index[(net.switch.et == 'b') & net.switch.closed.astype(bool)] if len(net.switch) else []:
        group[root(int(net.switch.bus.at[s]))] = root(int(net.switch.element.at[s]))
    node, level = {}, {}
    for b in net.bus.index:
        if root(int(b)) != int(b) or not bool(net.bus.in_service.at[b]):
            continue
        name, kv = ctx.name('bus', b), float(net.bus.vn_kv.at[b])
        station, level[int(b)], node[int(b)] = _uid('substation', b), _uid('voltagelevel', b), _uid('node', b)
        eq.add('Substation', station, IdentifiedObject__name=name, Substation__Region='#' + sub_region)
        eq.add('VoltageLevel', level[int(b)], IdentifiedObject__name=name, VoltageLevel__Substation='#' + station, VoltageLevel__BaseVoltage='#' + base[kv])
        tp.add('TopologicalNode', node[int(b)], IdentifiedObject__name=name, TopologicalNode__BaseVoltage='#' + base[kv], TopologicalNode__ConnectivityNodeContainer='#' + level[int(b)])
        vm = _num(net.res_bus.vm_pu.at[b], None)
        if vm is not None:
            sv.add('SvVoltage', _uid('svvoltage', b), SvVoltage__v=vm * kv, SvVoltage__angle=_num(net.res_bus.va_degree.at[b]), SvVoltage__TopologicalNode='#' + node[int(b)])

    def terminal(owner, number, bus, connected=True, p=None, q=None):
        ident, at = _uid('terminal', owner, number), root(int(bus))
        eq.add('Terminal', ident, IdentifiedObject__name=f'T{number}', ACDCTerminal__sequenceNumber=number, Terminal__ConductingEquipment='#' + owner, Terminal__phases=('enum', 'PhaseCode.ABC'))
        ssh.add('Terminal', ident, True, ACDCTerminal__connected=bool(connected))
        if at in node:
            tp.add('Terminal', ident, True, Terminal__TopologicalNode='#' + node[at])
        if p is not None and math.isfinite(p):
            sv.add('SvPowerFlow', _uid('svflow', ident), SvPowerFlow__p=float(p), SvPowerFlow__q=float(_num(q)), SvPowerFlow__Terminal='#' + ident)
        return ident

    def limit(term, amps):
        if 0 < amps < 9e4:
            group_id = _uid('limitset', term)
            eq.add('OperationalLimitSet', group_id, IdentifiedObject__name='Rating', OperationalLimitSet__Terminal='#' + term)
            eq.add('CurrentLimit', _uid('limit', term), IdentifiedObject__name='PATL', CurrentLimit__value=float(amps), OperationalLimit__OperationalLimitSet='#' + group_id, OperationalLimit__OperationalLimitType='#' + limit_type)
    open_ends = {(int(net.switch.element.at[s]), int(net.switch.bus.at[s]), net.switch.et.at[s]) for s in net.switch.index if not bool(net.switch.closed.at[s])} if len(net.switch) else set()
    for i in net.line.index:
        row = net.line.loc[i]
        ident, km, par = _uid('line', i), float(row.length_km), float(row.parallel)
        on = bool(row.in_service)
        zero = {c: _num(row[c], None) if c in net.line else None for c in ('r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km')}
        eq.add('ACLineSegment', ident, IdentifiedObject__name=ctx.name('line', i), Conductor__length=km, ConductingEquipment__BaseVoltage='#' + base[float(net.bus.vn_kv.at[row.from_bus])], ACLineSegment__r=float(row.r_ohm_per_km) * km / par, ACLineSegment__x=float(row.x_ohm_per_km) * km / par,
               ACLineSegment__bch=omega * float(row.c_nf_per_km) * 1e-9 * km * par, ACLineSegment__gch=_num(row.g_us_per_km) * 1e-6 * km * par, ACLineSegment__r0=None if zero['r0_ohm_per_km'] is None else zero['r0_ohm_per_km'] * km / par,
               ACLineSegment__x0=None if zero['x0_ohm_per_km'] is None else zero['x0_ohm_per_km'] * km / par, ACLineSegment__b0ch=None if zero['c0_nf_per_km'] is None else omega * zero['c0_nf_per_km'] * 1e-9 * km * par, ACLineSegment__g0ch=0.0,
               ACLineSegment__shortCircuitEndTemperature=_num(row.endtemp_degree, 80.0) if 'endtemp_degree' in net.line else 80.0)
        res = net.res_line.loc[i] if i in net.res_line.index else None
        for number, side in ((1, 'from'), (2, 'to')):
            bus = int(row[f'{side}_bus'])
            term = terminal(ident, number, bus, on and (int(i), bus, 'l') not in open_ends, None if res is None else res[f'p_{side}_mw'], None if res is None else res[f'q_{side}_mvar'])
            limit(term, 1000 * float(row.max_i_ka * row.df) * par)

    def transformer(ident, name, ends, tap, on, res):
        """``ends``: [(bus, rated kV, rated MVA, r, x, g, b, clock)] with ohm on the side of the end."""
        eq.add('PowerTransformer', ident, IdentifiedObject__name=name, Equipment__EquipmentContainer=None, PowerTransformer__isPartOfGeneratorUnit=False)
        for n, (bus, kv, s, r, x, g, b, clock, side) in enumerate(ends, 1):
            term = terminal(ident, n, bus, on, None if res is None else res[f'p_{side}_mw'], None if res is None else res[f'q_{side}_mvar'])
            end = _uid('end', ident, n)
            eq.add('PowerTransformerEnd', end, IdentifiedObject__name=f'{name} {side.upper()}', TransformerEnd__endNumber=n, TransformerEnd__Terminal='#' + term, TransformerEnd__BaseVoltage='#' + base[float(net.bus.vn_kv.at[bus])], PowerTransformerEnd__PowerTransformer='#' + ident,
                   PowerTransformerEnd__ratedU=float(kv), PowerTransformerEnd__ratedS=float(s), PowerTransformerEnd__r=float(r), PowerTransformerEnd__x=float(x), PowerTransformerEnd__g=float(g), PowerTransformerEnd__b=float(b),
                   PowerTransformerEnd__connectionKind=('enum', 'WindingConnection.' + ('Yn' if clock % 2 == 0 else 'D')), PowerTransformerEnd__phaseAngleClock=int(clock), TransformerEnd__grounded=clock % 2 == 0)
            if tap and tap['side'] == side:
                changer = _uid('tap', ident)
                eq.add('RatioTapChanger', changer, IdentifiedObject__name=f'{name} tap', TapChanger__lowStep=int(tap['low']), TapChanger__highStep=int(tap['high']), TapChanger__neutralStep=int(tap['neutral']), TapChanger__normalStep=int(tap['neutral']), TapChanger__neutralU=float(kv), TapChanger__ltcFlag=True,
                       RatioTapChanger__stepVoltageIncrement=float(tap['percent']), RatioTapChanger__TransformerEnd='#' + end, RatioTapChanger__tculControlMode=('enum', 'TransformerControlMode.volt'))
                ssh.add('RatioTapChanger', changer, True, TapChanger__step=float(tap['pos']), TapChanger__controlEnabled=False)
                sv.add('SvTapStep', _uid('svtap', ident), SvTapStep__position=float(tap['pos']), SvTapStep__TapChanger='#' + changer)
    for i in net.trafo.index if len(net.trafo) else []:
        row = net.trafo.loc[i]
        par, sn, kv = float(row.parallel), float(row.sn_mva), float(row.vn_hv_kv)
        zb = kv ** 2 / sn / par
        r, z = float(row.vkr_percent) / 100 * zb, float(row.vk_percent) / 100 * zb
        g = _num(row.pfe_kw) / 1000 * par / kv ** 2
        b = -math.sqrt(max((_num(row.i0_percent) / 100 * sn * par / kv ** 2) ** 2 - g ** 2, 0))
        shift = _num(row.shift_degree) % 360
        clock = int(round(shift / 30)) % 12
        if abs(shift - 30 * clock) > 0.5:
            notes.append(f"Phase shift of {ctx.name('trafo', i)} rounded to a vector group.")
        tap = _tap(row, ('hv', 'lv'))
        transformer(_uid('trafo', i), ctx.name('trafo', i), [(int(row.hv_bus), kv, sn * par, r, math.sqrt(max(z ** 2 - r ** 2, 0)), g, b, 0, 'hv'), (int(row.lv_bus), float(row.vn_lv_kv), sn * par, 0, 0, 0, 0, clock, 'lv')], tap, bool(row.in_service), net.res_trafo.loc[i])
    for i in net.trafo3w.index if len(net.trafo3w) else []:
        row = net.trafo3w.loc[i]
        kv, pairs = [float(row[f'vn_{s}_kv']) for s in ('hv', 'mv', 'lv')], []
        size = [float(row[f'sn_{s}_mva']) for s in ('hv', 'mv', 'lv')]
        for name, a, b in (('hv', 0, 1), ('mv', 1, 2), ('lv', 0, 2)):
            zb = kv[0] ** 2 / min(size[a], size[b])
            r, z = float(row[f'vkr_{name}_percent']) / 100 * zb, float(row[f'vk_{name}_percent']) / 100 * zb
            pairs.append(complex(r, math.sqrt(max(z ** 2 - r ** 2, 0))))
        star = [(pairs[0] + pairs[2] - pairs[1]) / 2, (pairs[0] + pairs[1] - pairs[2]) / 2, (pairs[1] + pairs[2] - pairs[0]) / 2]
        g = _num(row.pfe_kw) / 1000 / kv[0] ** 2
        mag = -math.sqrt(max((_num(row.i0_percent) / 100 * size[0] / kv[0] ** 2) ** 2 - g ** 2, 0))
        clocks = [0] + [int(round(_num(row[f'shift_{s}_degree']) % 360 / 30)) % 12 for s in ('mv', 'lv')]
        tap = _tap(row, ('hv', 'mv', 'lv'))
        transformer(_uid('trafo3w', i), ctx.name('trafo3w', i), [(int(row[f'{s}_bus']), kv[k], size[k], star[k].real * (kv[k] / kv[0]) ** 2, star[k].imag * (kv[k] / kv[0]) ** 2, g if not k else 0, mag if not k else 0, clocks[k], s) for k, s in enumerate(('hv', 'mv', 'lv'))], tap, bool(row.in_service), net.res_trafo3w.loc[i])

    def container(bus):
        return '#' + level[root(int(bus))] if root(int(bus)) in level else None
    for table in ('load',):
        for i in net[table].index:
            ident, bus = _uid(table, i), int(net[table].bus.at[i])
            p, q = _num(net[f'res_{table}'].p_mw.get(i)), _num(net[f'res_{table}'].q_mvar.get(i))
            eq.add('EnergyConsumer', ident, IdentifiedObject__name=ctx.name(table, i), Equipment__EquipmentContainer=container(bus))
            ssh.add('EnergyConsumer', ident, True, EnergyConsumer__p=p, EnergyConsumer__q=q)
            terminal(ident, 1, bus, bool(net[table].in_service.at[i]), p, q)
    for table in ('gen', 'sgen'):
        for i in net[table].index if len(net[table]) else []:
            ident, bus, kv = _uid(table, i), int(net[table].bus.at[i]), float(net.bus.vn_kv.at[net[table].bus.at[i]])
            p, q = _num(net[f'res_{table}'].p_mw.get(i)), _num(net[f'res_{table}'].q_mvar.get(i))
            rated = max(_num(net[table].sn_mva.at[i]), math.hypot(p, q), 0.001)
            unit, name = _uid('unit', table, i), ctx.name(table, i)
            limits = [_num(net[table][c].at[i], None) if c in net[table] else None for c in ('min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar')]
            eq.add('GeneratingUnit', unit, IdentifiedObject__name=name, Equipment__EquipmentContainer=container(bus), GeneratingUnit__initialP=p, GeneratingUnit__nominalP=rated, GeneratingUnit__minOperatingP=limits[0] if limits[0] is not None else min(0.0, p),
                   GeneratingUnit__maxOperatingP=limits[1] if limits[1] is not None else max(rated, p), GeneratingUnit__genControlSource=('enum', 'GeneratorControlSource.unavailable'))
            ssh.add('GeneratingUnit', unit, True, GeneratingUnit__normalPF=0.0)
            control = _uid('control', table, i) if table == 'gen' else None
            term = terminal(ident, 1, bus, bool(net[table].in_service.at[i]), -p, -q)
            eq.add('SynchronousMachine', ident, IdentifiedObject__name=name, Equipment__EquipmentContainer=container(bus), RotatingMachine__GeneratingUnit='#' + unit, RotatingMachine__ratedS=rated, RotatingMachine__ratedU=kv, SynchronousMachine__type=('enum', 'SynchronousMachineKind.generator'),
                   SynchronousMachine__minQ=limits[2], SynchronousMachine__maxQ=limits[3], SynchronousMachine__satDirectSubtransX=_num(net[table].xdss_pu.at[i], None) if 'xdss_pu' in net[table] else None, RegulatingCondEq__RegulatingControl='#' + control if control else None)
            ssh.add('SynchronousMachine', ident, True, RotatingMachine__p=-p, RotatingMachine__q=-q, RegulatingCondEq__controlEnabled=bool(control), SynchronousMachine__operatingMode=('enum', 'SynchronousMachineOperatingMode.generator'), SynchronousMachine__referencePriority=0)
            if control:
                eq.add('RegulatingControl', control, IdentifiedObject__name=name, RegulatingControl__mode=('enum', 'RegulatingControlModeKind.voltage'), RegulatingControl__Terminal='#' + term)
                ssh.add('RegulatingControl', control, True, RegulatingControl__discrete=False, RegulatingControl__enabled=True, RegulatingControl__targetValue=float(net.gen.vm_pu.at[i]) * kv, RegulatingControl__targetValueUnitMultiplier=('enum', 'UnitMultiplier.k'))
    slack = None
    for i in net.ext_grid.index:
        ident, bus, kv = _uid('ext_grid', i), int(net.ext_grid.bus.at[i]), float(net.bus.vn_kv.at[net.ext_grid.bus.at[i]])
        p, q, on = _num(net.res_ext_grid.p_mw.at[i]), _num(net.res_ext_grid.q_mvar.at[i]), bool(net.ext_grid.in_service.at[i])
        control, name = _uid('control', 'ext_grid', i), ctx.name('ext_grid', i)
        term = terminal(ident, 1, bus, on, -p, -q)
        sk = {c: _num(net.ext_grid[f's_sc_{c}_mva'].at[i], None) if f's_sc_{c}_mva' in net.ext_grid else None for c in ('max', 'min')}
        ratio = {c: _num(net.ext_grid[c].at[i], None) if c in net.ext_grid else None for c in ('rx_max', 'rx_min', 'r0x0_max', 'x0x_max')}
        eq.add('ExternalNetworkInjection', ident, IdentifiedObject__name=name, Equipment__EquipmentContainer=container(bus), RegulatingCondEq__RegulatingControl='#' + control, ExternalNetworkInjection__governorSCD=0.0, ExternalNetworkInjection__maxP=99999.0, ExternalNetworkInjection__minP=-99999.0, ExternalNetworkInjection__maxQ=99999.0,
               ExternalNetworkInjection__minQ=-99999.0, ExternalNetworkInjection__maxInitialSymShCCurrent=sk['max'] / math.sqrt(3) / kv * 1000 if sk['max'] else None, ExternalNetworkInjection__minInitialSymShCCurrent=sk['min'] / math.sqrt(3) / kv * 1000 if sk['min'] else None,
               ExternalNetworkInjection__maxR1ToX1Ratio=ratio['rx_max'], ExternalNetworkInjection__minR1ToX1Ratio=ratio['rx_min'], ExternalNetworkInjection__maxR0ToX0Ratio=ratio['r0x0_max'], ExternalNetworkInjection__maxZ0ToZ1Ratio=ratio['x0x_max'], ExternalNetworkInjection__ikSecond=False, ExternalNetworkInjection__voltageFactor=1.1)
        eq.add('RegulatingControl', control, IdentifiedObject__name=name, RegulatingControl__mode=('enum', 'RegulatingControlModeKind.voltage'), RegulatingControl__Terminal='#' + term)
        ssh.add('ExternalNetworkInjection', ident, True, ExternalNetworkInjection__p=-p, ExternalNetworkInjection__q=-q, RegulatingCondEq__controlEnabled=True, ExternalNetworkInjection__referencePriority=1 if slack is None else 0)
        ssh.add('RegulatingControl', control, True, RegulatingControl__discrete=False, RegulatingControl__enabled=True, RegulatingControl__targetValue=float(net.ext_grid.vm_pu.at[i]) * kv, RegulatingControl__targetValueUnitMultiplier=('enum', 'UnitMultiplier.k'))
        slack = slack or node.get(root(bus))
    for i in net.shunt.index if len(net.shunt) else []:
        row = net.shunt.loc[i]
        ident, bus = _uid('shunt', i), int(row.bus)
        kv = _num(row.vn_kv) or float(net.bus.vn_kv.at[bus])
        eq.add('LinearShuntCompensator', ident, IdentifiedObject__name=ctx.name('shunt', i), Equipment__EquipmentContainer=container(bus), ShuntCompensator__nomU=kv, ShuntCompensator__maximumSections=max(1, int(_num(row.max_step, 1))), ShuntCompensator__normalSections=int(_num(row.step, 1)),
               LinearShuntCompensator__bPerSection=-float(row.q_mvar) / kv ** 2, LinearShuntCompensator__gPerSection=float(row.p_mw) / kv ** 2, LinearShuntCompensator__b0PerSection=0.0, LinearShuntCompensator__g0PerSection=0.0)
        ssh.add('LinearShuntCompensator', ident, True, ShuntCompensator__sections=float(_num(row.step, 1)), RegulatingCondEq__controlEnabled=False)
        sv.add('SvShuntCompensatorSections', _uid('svshunt', i), SvShuntCompensatorSections__sections=float(_num(row.step, 1)), SvShuntCompensatorSections__ShuntCompensator='#' + ident)
        terminal(ident, 1, bus, bool(row.in_service), _num(net.res_shunt.p_mw.get(i)), _num(net.res_shunt.q_mvar.get(i)))
    island = _uid('island')
    rows = ''.join(f'\n    <cim:TopologicalIsland.TopologicalNodes rdf:resource="#{n}"/>' for n in node.values())
    sv.items.append(f'  <cim:TopologicalIsland rdf:ID="{island}">\n    <cim:IdentifiedObject.name>Island 1</cim:IdentifiedObject.name>\n    <cim:TopologicalIsland.AngleRefTopologicalNode rdf:resource="#{slack}"/>{rows}\n  </cim:TopologicalIsland>')
    left = [label for table, label in (('xward', 'extended wards'), ('ward', 'wards'), ('impedance', 'impedances'), ('storage', 'storage'), ('motor', 'motors'), ('asymmetric_load', 'asymmetric loads'), ('asymmetric_sgen', 'asymmetric generators'), ('vsc', 'VSCs'), ('dcline', 'DC lines'), ('svc', 'SVCs'), ('ssc', 'STATCOMs')) if table in net and len(net[table])]
    if left:
        notes.append('Not part of the CIM files: ' + ', '.join(left) + '.')
    return {'EQ': eq.text(), 'SSH': ssh.text(), 'TP': tp.text(), 'SV': sv.text()}, notes


def write_zip(ctx, name='electrisim'):
    """The four profiles in one ZIP file, base64 text for the browser."""
    files, notes = write(ctx)
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for profile, text in files.items():
            z.writestr(f'{name}_{profile}.xml', text)
    return base64.b64encode(out.getvalue()).decode('ascii'), notes


# ---------------------------------------------------------------------------------- reading

class _Object(dict):
    kind = ''


def _load(texts):
    """rdf:ID -> object with the values of all profiles together."""
    objects = {}
    for text in texts:
        raw = text.encode('utf-8') if isinstance(text, str) else text
        if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
            raw = raw.decode('utf-16', 'replace').encode('utf-8')
        if b'<!DOCTYPE' in raw or b'<!ENTITY' in raw or b'\0' in raw[:200]:
            raise CgmesProblem('The file contains a document type definition, which CIM files do not need. It was not read.')
        try:
            tree = ET.fromstring(text)
        except ET.ParseError as exc:
            raise CgmesProblem(f'One of the files is not valid XML: {exc}')
        for node in tree:
            ident = node.get(f'{{{RDF}}}ID') or node.get(f'{{{RDF}}}about')
            kind = node.tag.rsplit('}', 1)[-1]
            if ident is None or kind == 'FullModel':
                continue
            item = objects.setdefault(ident.lstrip('#').replace('urn:uuid:', '_'), _Object())
            if not item.kind or kind not in ('Terminal', 'Equipment'):
                item.kind = kind
            for child in node:
                key = child.tag.rsplit('}', 1)[-1]
                target = child.get(f'{{{RDF}}}resource')
                item[key] = (target.lstrip('#') if target.startswith('#') else target.rsplit('#', 1)[-1]).replace('urn:uuid:', '_') if target is not None else (child.text or '').strip()
    return objects


def unpack(files):
    """XML texts from [{name, data (base64)}]: single XML files or ZIP archives (one ZIP inside another at most)."""
    texts, total = [], 0
    queue = []
    for item in files if isinstance(files, list) else []:
        try:
            queue.append((base64.b64decode((item.get('data') if isinstance(item, dict) else '') or ''), 0))
        except ValueError:
            raise CgmesProblem('A file arrived damaged. Try again.')
    while queue:
        raw, depth = queue.pop(0)
        if raw[:2] == b'PK':
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    for info in z.infolist():
                        kind = info.filename.lower().rsplit('.', 1)[-1]
                        if kind != 'xml' and (kind != 'zip' or depth):
                            continue
                        total += info.file_size
                        if total > MAX_BYTES or len(texts) + len(queue) > 500:
                            raise CgmesProblem('The files are larger than 200 MB when unpacked.')
                        if kind == 'xml':
                            texts.append(z.read(info))
                        else:
                            queue.append((z.read(info), depth + 1))
            except zipfile.BadZipFile:
                raise CgmesProblem('The ZIP file is damaged.')
        elif raw.strip():
            texts.append(raw)
    if not texts:
        raise CgmesProblem('No XML file was found.')
    return texts


def read(texts, f_hz=50.0):
    """CGMES profiles (EQ, SSH, TP and, if there, SV) -> (pandapower network, notes)."""
    objects = _load(texts)
    of = {}
    for ident, item in objects.items():
        of.setdefault(item.kind, []).append(ident)
    if not of.get('BaseVoltage') or not of.get('Terminal'):
        raise CgmesProblem('The equipment profile (EQ) is missing: no base voltages or terminals were found.')
    net, notes = pp.create_empty_network(f_hz=f_hz, sn_mva=100.0), []
    omega = 2 * math.pi * f_hz

    def value(item, key, default=0.0):
        return _num(item.get(key), default)

    def name(ident):
        return objects[ident].get('IdentifiedObject.name') or ident[:12]
    terminals = {}
    for t in of['Terminal']:
        terminals.setdefault(objects[t].get('Terminal.ConductingEquipment'), []).append(t)
    for ids in terminals.values():
        ids.sort(key=lambda t: int(value(objects[t], 'ACDCTerminal.sequenceNumber', 1)))
    with_tp = any('Terminal.TopologicalNode' in objects[t] for t in of['Terminal'])
    key = 'Terminal.TopologicalNode' if with_tp else 'Terminal.ConnectivityNode'
    buses, used = {}, {}

    def base_kv(ident):
        item = objects.get(ident, {})
        ref = item.get('TopologicalNode.BaseVoltage') or item.get('VoltageLevel.BaseVoltage')
        if ref in objects:
            return value(objects[ref], 'BaseVoltage.nominalVoltage')
        parent = item.get('ConnectivityNode.ConnectivityNodeContainer') or item.get('TopologicalNode.ConnectivityNodeContainer') or item.get('Bay.VoltageLevel')
        return base_kv(parent) if parent in objects else 0.0

    def bus(terminal):
        ident = objects[terminal].get(key)
        if ident is None:
            return None
        if ident not in buses:
            kv = base_kv(ident)
            if kv <= 0:
                raise CgmesProblem(f'Node {ident} has no base voltage. The boundary files (EQ_BD, TP_BD) may be missing.')
            label = (objects[ident].get('IdentifiedObject.name') if ident in objects else None) or f'Node {len(buses) + 1}'
            used[label] = used.get(label, 0) + 1
            buses[ident] = pp.create_bus(net, kv, name=label if used[label] == 1 else f'{label} ({used[label]})')
        return buses[ident]

    def connected(terminal):
        return objects[terminal].get('ACDCTerminal.connected', 'true').lower() != 'false'
    amps = {}
    for c in of.get('CurrentLimit', []):
        term = objects.get(objects[c].get('OperationalLimit.OperationalLimitSet'), {}).get('OperationalLimitSet.Terminal')
        owner = objects.get(term, {}).get('Terminal.ConductingEquipment')
        level = value(objects[c], 'CurrentLimit.value')
        if owner and level > 0:
            amps[owner] = min(amps.get(owner, 1e9), level)
    without_rating, rated_voltage = 0, {}
    for i in of.get('ACLineSegment', []) + of.get('SeriesCompensator', []) + of.get('EquivalentBranch', []):
        item, ends = objects[i], terminals.get(i, [])
        kind = item.kind
        if len(ends) < 2 or bus(ends[0]) is None or bus(ends[1]) is None:
            notes.append(f'{name(i)} is not connected at both ends and was left out.')
            continue
        a, b = bus(ends[0]), bus(ends[1])
        km = value(item, 'Conductor.length') or 1.0
        r, x = value(item, f'{kind}.r'), value(item, f'{kind}.x')
        on = connected(ends[0]) and connected(ends[1])
        if abs(complex(r, x)) < 1e-6:
            pp.create_switch(net, a, b, 'b', closed=on, name=name(i))
            continue
        if abs(net.bus.vn_kv.at[a] - net.bus.vn_kv.at[b]) > 0.05 * net.bus.vn_kv.at[a]:
            zb = float(net.bus.vn_kv.at[a]) ** 2 / 100
            pp.create_impedance(net, a, b, r / zb, x / zb, 100, name=name(i), in_service=on)
            continue
        without_rating += i not in amps
        zero = {}
        if value(item, 'ACLineSegment.x0'):
            zero = dict(r0_ohm_per_km=value(item, 'ACLineSegment.r0') / km, x0_ohm_per_km=value(item, 'ACLineSegment.x0') / km, c0_nf_per_km=value(item, 'ACLineSegment.b0ch') / omega * 1e9 / km)
        made = pp.create_line_from_parameters(net, a, b, km, r / km, x / km, value(item, 'ACLineSegment.bch') / omega * 1e9 / km, amps.get(i, 99000.0) / 1000, name=name(i), in_service=connected(ends[0]) or connected(ends[1]), g_us_per_km=value(item, 'ACLineSegment.gch') * 1e6 / km, type='ol', **zero)
        if not on:                                     # open at one end: the other end still feeds the charging
            for end, at in ((ends[0], a), (ends[1], b)):
                if not connected(end):
                    pp.create_switch(net, at, made, 'l', closed=False, type='LBS')
    ends_of, changer = {}, {}
    for e in of.get('PowerTransformerEnd', []):
        ends_of.setdefault(objects[e].get('PowerTransformerEnd.PowerTransformer'), []).append(e)
    for c in of.get('RatioTapChanger', []):
        changer[objects[c].get('RatioTapChanger.TransformerEnd')] = objects[c]
    phase = sum(len(of.get(k, [])) for k in ('PhaseTapChangerLinear', 'PhaseTapChangerSymmetrical', 'PhaseTapChangerAsymmetrical', 'PhaseTapChangerTabular'))
    if phase:
        notes.append(f'{phase} phase-shifting tap changers were read without their phase shift.')
    for i in of.get('PowerTransformer', []):
        ends = sorted(ends_of.get(i, []), key=lambda e: -value(objects[e], 'PowerTransformerEnd.ratedU'))
        terms = [objects[e].get('TransformerEnd.Terminal') for e in ends]
        if len(ends) not in (2, 3) or any(t not in objects or bus(t) is None for t in terms):
            notes.append(f'Transformer {name(i)} is not connected and was left out.')
            continue
        at, on = [bus(t) for t in terms], all(connected(t) for t in terms)
        kv = [value(objects[e], 'PowerTransformerEnd.ratedU') for e in ends]
        size = [value(objects[e], 'PowerTransformerEnd.ratedS') or 100.0 for e in ends]
        # every end impedance on the voltage of the highest one
        z = [complex(value(objects[e], 'PowerTransformerEnd.r'), value(objects[e], 'PowerTransformerEnd.x')) * (kv[0] / u) ** 2 for e, u in zip(ends, kv)]
        y = sum(complex(value(objects[e], 'PowerTransformerEnd.g'), value(objects[e], 'PowerTransformerEnd.b')) * (u / kv[0]) ** 2 for e, u in zip(ends, kv))
        clock = [value(objects[e], 'PowerTransformerEnd.phaseAngleClock') for e in ends]
        shift = [((c - clock[0]) % 12) * 30.0 for c in clock]
        tap = {}
        for side, e in zip(('hv', 'lv') if len(ends) == 2 else ('hv', 'mv', 'lv'), ends):
            c = changer.get(e)
            if c is not None and value(c, 'RatioTapChanger.stepVoltageIncrement'):
                neutral = value(c, 'TapChanger.neutralStep')
                tap = dict(tap_side=side, tap_neutral=neutral, tap_min=value(c, 'TapChanger.lowStep'), tap_max=value(c, 'TapChanger.highStep'), tap_pos=value(c, 'TapChanger.step', value(c, 'TapChanger.normalStep', neutral)), tap_step_percent=value(c, 'RatioTapChanger.stepVoltageIncrement'))
        core = dict(pfe_kw=max(y.real, 0) * kv[0] ** 2 * 1000, i0_percent=100 * abs(y) * kv[0] ** 2 / size[0])
        if len(ends) == 2:
            zb, total = kv[0] ** 2 / size[0], z[0] + z[1]
            pp.create_transformer_from_parameters(net, at[0], at[1], size[0], kv[0], kv[1], 100 * total.real / zb, max(100 * abs(total) / zb, 1e-3), shift_degree=shift[1], name=name(i), in_service=on, tap_changer_type='Ratio' if tap else None, **core, **tap)
        else:
            data = {}
            for side, a, b in (('hv', 0, 1), ('mv', 1, 2), ('lv', 0, 2)):
                zb, pair = kv[0] ** 2 / min(size[a], size[b]), z[a] + z[b]
                data[f'vk_{side}_percent'], data[f'vkr_{side}_percent'] = max(100 * abs(pair) / zb, 1e-3), 100 * pair.real / zb
            pp.create_transformer3w_from_parameters(net, *at, *kv, *size, data['vk_hv_percent'], data['vk_mv_percent'], data['vk_lv_percent'], data['vkr_hv_percent'], data['vkr_mv_percent'], data['vkr_lv_percent'], shift_mv_degree=shift[1], shift_lv_degree=shift[2], name=name(i), in_service=on,
                                                    tap_changer_type='Ratio' if tap else None, **core, **tap)
        rated_voltage[i] = kv
    one = {k: v[0] for k, v in terminals.items() if v}

    def single(i):
        t = one.get(i)
        return (None, False) if t is None or bus(t) is None else (bus(t), connected(t))
    for kind in ('EnergyConsumer', 'ConformLoad', 'NonConformLoad', 'StationSupply'):
        for i in of.get(kind, []):
            at, on = single(i)
            if at is not None:
                pp.create_load(net, at, value(objects[i], 'EnergyConsumer.p', value(objects[i], 'EnergyConsumer.pfixed')), value(objects[i], 'EnergyConsumer.q', value(objects[i], 'EnergyConsumer.qfixed')), name=name(i), in_service=on)
    for i in of.get('EquivalentInjection', []):
        at, on = single(i)
        if at is not None:
            pp.create_load(net, at, value(objects[i], 'EquivalentInjection.p'), value(objects[i], 'EquivalentInjection.q'), name=name(i), in_service=on)

    def set_point(item, at):
        control = objects.get(item.get('RegulatingCondEq.RegulatingControl'), {})
        if control.get('RegulatingControl.mode', '').endswith('voltage') and control.get('RegulatingControl.enabled', 'true') != 'false' and item.get('RegulatingCondEq.controlEnabled', 'true') != 'false':
            kv = value(control, 'RegulatingControl.targetValue')
            far = objects.get(control.get('RegulatingControl.Terminal'), {}).get(key)
            level = float(net.bus.vn_kv.at[buses[far]]) if far in buses else float(net.bus.vn_kv.at[at])
            if 0.5 < kv / level < 1.5:
                return kv / level
        return None
    priority = []
    for i in of.get('ExternalNetworkInjection', []):
        at, on = single(i)
        if at is None:
            continue
        item, kv = objects[i], float(net.bus.vn_kv.at[at])
        extra = {}
        if value(item, 'ExternalNetworkInjection.maxInitialSymShCCurrent'):
            extra = dict(s_sc_max_mva=value(item, 'ExternalNetworkInjection.maxInitialSymShCCurrent') * math.sqrt(3) * kv / 1000, rx_max=value(item, 'ExternalNetworkInjection.maxR1ToX1Ratio', 0.1) or 0.1, r0x0_max=value(item, 'ExternalNetworkInjection.maxR0ToX0Ratio', 0.1) or 0.1, x0x_max=value(item, 'ExternalNetworkInjection.maxZ0ToZ1Ratio', 1.0) or 1.0)
        priority.append((value(item, 'ExternalNetworkInjection.referencePriority'), 'grid', i, at, on, set_point(item, at), -value(item, 'ExternalNetworkInjection.p'), -value(item, 'ExternalNetworkInjection.q'), extra))
    for i in of.get('SynchronousMachine', []) + of.get('AsynchronousMachine', []):
        at, on = single(i)
        if at is None:
            continue
        item = objects[i]
        priority.append((value(item, 'SynchronousMachine.referencePriority'), 'machine', i, at, on, set_point(item, at), -value(item, 'RotatingMachine.p'), -value(item, 'RotatingMachine.q'), {}))
    angle = {objects[v].get('SvVoltage.TopologicalNode'): value(objects[v], 'SvVoltage.angle') for v in of.get('SvVoltage', [])}
    ranked = sorted((p for p in priority if p[4]), key=lambda p: (p[0] <= 0, p[0], p[1] != 'grid', -abs(p[6])))
    reference = ranked[0][2] if ranked else None
    node_of = {b: ident for ident, b in buses.items()}
    for _prio, kind, i, at, on, volts, p, q, extra in priority:
        item = objects[i]
        rated = value(item, 'RotatingMachine.ratedS') or max(math.hypot(p, q), 0.001)
        if i == reference:
            pp.create_ext_grid(net, at, vm_pu=volts or 1.0, va_degree=angle.get(node_of[at], 0.0), name=name(i), **extra)
        elif volts:
            q_limits = {k: value(item, f'SynchronousMachine.{c}') for k, c in (('min_q_mvar', 'minQ'), ('max_q_mvar', 'maxQ')) if f'SynchronousMachine.{c}' in item}
            pp.create_gen(net, at, p, vm_pu=volts, sn_mva=rated, name=name(i), in_service=on, **(q_limits if len(q_limits) == 2 else {}))
        else:
            pp.create_sgen(net, at, p, q, sn_mva=rated, name=name(i), in_service=on)
    if reference is None:
        raise CgmesProblem('No machine or external network injection in service was found that could balance the network.')
    for i in of.get('LinearShuntCompensator', []):
        at, on = single(i)
        if at is not None:
            item = objects[i]
            kv = value(item, 'ShuntCompensator.nomU') or float(net.bus.vn_kv.at[at])
            pp.create_shunt(net, at, -value(item, 'LinearShuntCompensator.bPerSection') * kv ** 2, value(item, 'LinearShuntCompensator.gPerSection') * kv ** 2, vn_kv=kv, step=int(value(item, 'ShuntCompensator.sections', value(item, 'ShuntCompensator.normalSections', 1))),
                            max_step=max(1, int(value(item, 'ShuntCompensator.maximumSections', 1))), name=name(i), in_service=on)
    if not with_tp:
        for kind in ('Breaker', 'Disconnector', 'LoadBreakSwitch', 'Switch'):
            for i in of.get(kind, []):
                ends = terminals.get(i, [])
                if len(ends) == 2 and bus(ends[0]) is not None and bus(ends[1]) is not None:
                    closed = objects[i].get('Switch.open', objects[i].get('Switch.normalOpen', 'false')).lower() != 'true'
                    pp.create_switch(net, bus(ends[0]), bus(ends[1]), 'b', closed=closed, type='CB' if kind == 'Breaker' else 'DS', name=name(i))
        notes.append('No topology profile (TP): the switches were read one by one.')
    if without_rating:
        notes.append(f'{without_rating} lines have no current limit in the files.')
    skipped = {k: len(of[k]) for k in ('StaticVarCompensator', 'VsConverter', 'CsConverter', 'NonlinearShuntCompensator', 'ACDCConverter') if of.get(k)}
    if skipped:
        notes.append('Not read: ' + ', '.join(f'{n} {k}' for k, n in skipped.items()) + '.')
    return net, notes
