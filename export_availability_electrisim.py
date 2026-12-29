"""Design availability of the export system of an offshore wind farm (Polish requirements).

The Polish regulation on offshore wind export systems (Regulation of the Minister of Climate and
Environment of 25 May 2022, Dz.U. 2022 item 1257, chapter 3, section 1) sets the minimum availability
of the export system ("zespol urzadzen sluzacych do wyprowadzenia mocy", here: the export system).
The export system runs from the HV terminals of the offshore substation transformers to the
ownership boundary at the connection point. The offshore transformers, the array cables and the
turbines belong to the wind farm.

- Section 18: availability is the ability of the export system to export the connection capacity.
- Section 19: the design availability goes into the design documentation sent to the TSO.
- Section 20: operational availability with respect to energy at least 99 % (98 % with a single
  connection). In the 25-year life (section 16) it may twice be lower, but not below 97 % (83 %).
- Section 21: the operational formulas, quarter-hour by quarter-hour.
  Dr = sum(1 - Px / PMFW) * 100 / k and Dp = sum(EWx / EPx) * 100 / k.
- Section 24: the loss of power after the outage of a single device of the export system must not
  exceed the smaller of 2/3 of the connection capacity (more than one connection) and 1100 MW.

The TSO procedure "Proces weryfikacji dostepnosci projektowej zespolu urzadzen sluzacych do
wyprowadzenia mocy z MFW" (July 2022) gives the design availability by the FCU method, at a wind farm
output equal to 100 % of the connection capacity:

    MTBF = 1 / FR                                   [years]
    AOD  = (1 - MTBF*8760 / (MTBF*8760 + MTTR*24)) * 8760   [h/year]
    EOD  = AOD * CDF                                [h/year]
    FCU  = count * EOD / 8760 * 100                 [%]
    design availability = 100 - sum(FCU)

CDF is the share of the connection capacity that cannot be exported while the device is out. Here it
comes from load flows of the diagram: the device is taken out, the parts of the network it cuts off
are de-energised (their turbines are lost), and the output of the remaining turbines is reduced until
no line or transformer of the export system is overloaded and every bus of the export system stays
within its voltage limits.

Criterion 1: the design availability is at least the 25-year average of section 20,
(23 * 99 + 2 * 97) / 25 = 98.84 % for two or more export cables between the onshore and the offshore
substation, (23 * 98 + 2 * 83) / 25 = 96.80 % for one export cable.
Criterion 2: the design availability with the FCU of the export cable line added back (the partial
design availability) is at least 99 % (98 % with one export cable).

The failure data are the TSO reference values (CIGRE TB 379, TB 815, TB 509-514, TB 642, ENTSO-E,
IEEE), the values of the latest CIGRE surveys (TB 815 cables, TB 947 and TB 513 switchgear and circuit
breakers, TB 939 transformers and reactors), or for each device the lower failure rate of the two sets
with the repair time of the same set. The STATCOM and its coupling transformer, which the TSO list does
not give, have Electrisim defaults in every set.

The export system ends at the connection point: the TSO's bays and circuit breakers there are not counted.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import time

import numpy as np

HOURS = 8760.0
LIFE_YEARS = 25                       # section 16
DP_BASE = {True: 99.0, False: 98.0}   # section 20: more than one export cable / one export cable
DP_LOW = {True: 97.0, False: 83.0}
INCIDENT_MW = 1100.0                  # section 24.1.2
LOSS_SHARE = 2.0 / 3.0                # section 24.1.1
ZU_MIN_KV = 100.0
MAX_RUNS_PER_CASE = 12
CRITICAL_CDF = 0.99

SECTIONS = {
    'ppsl': 'Connection point (PP) to onshore substation (SL)',
    'sl': 'Onshore substation (SL)',
    'land': 'Export cable SL–SM, onshore section',
    'sea': 'Export cable SL–SM, offshore section',
    'sm': 'Offshore substation (SM), export system part',
    'other': 'Other devices (not on the TSO list)',
}

# key: section, label (kv filled in), unit, export_cable (part of the export cable line, criterion 2)
DEVICE_TYPES = {
    'ppsl_cable': ('ppsl', 'Cable {kv} kV', 'km', False),
    'ppsl_joint': ('ppsl', 'Cable joint {kv} kV', 'pcs', False),
    'ppsl_termination': ('ppsl', 'Cable termination {kv} kV', 'pcs', False),
    'ppsl_ohl': ('ppsl', 'Overhead line {kv} kV', 'km', False),
    'ppsl_busduct': ('ppsl', 'Busduct / GIL {kv} kV', 'pcs', False),
    'sl_hv_switchgear': ('sl', 'Switchgear {kv} kV (busbar system or section)', 'pcs', False),
    'sl_hv_cb': ('sl', 'Circuit breaker {kv} kV', 'pcs', False),
    'sl_trafo': ('sl', 'Transformer {kv} kV', 'pcs', False),
    'sl_lv_switchgear': ('sl', 'Switchgear {kv} kV (busbar system or section)', 'pcs', False),
    'sl_lv_cb': ('sl', 'Circuit breaker {kv} kV', 'pcs', False),
    'sl_mv_cb': ('sl', 'Circuit breaker {kv} kV (MV winding of the transformer)', 'pcs', False),
    'sl_reactor': ('sl', 'Shunt reactor {kv} kV (export cable compensation)', 'pcs', False),
    'land_cable': ('land', 'Cable {kv} kV, onshore', 'km', True),
    'land_ohl': ('land', 'Overhead line {kv} kV, onshore', 'km', True),
    'land_joint': ('land', 'Cable joint {kv} kV, onshore', 'pcs', True),
    'land_termination': ('land', 'Cable termination {kv} kV, onshore', 'pcs', True),
    'sea_cable': ('sea', 'Cable {kv} kV, offshore', 'km', True),
    'sea_joint': ('sea', 'Cable joint {kv} kV, offshore', 'pcs', True),
    'sea_termination': ('sea', 'Cable termination {kv} kV, offshore', 'pcs', True),
    'sm_switchgear': ('sm', 'Switchgear {kv} kV (busbar section or bay)', 'pcs', False),
    'sm_cb': ('sm', 'Circuit breaker {kv} kV', 'pcs', False),
    'sm_reactor': ('sm', 'Shunt reactor {kv} kV (export cable compensation)', 'pcs', False),
    'interlink_cable': ('sm', 'Interlink cable {kv} kV between offshore substations', 'km', False),
    'statcom': ('other', 'STATCOM {kv} kV', 'pcs', False),
    'statcom_trafo': ('other', 'STATCOM transformer {kv} kV (part of the STATCOM)', 'pcs', False),
    'svc': ('other', 'SVC {kv} kV', 'pcs', False),
    'capacitor': ('other', 'Shunt capacitor {kv} kV', 'pcs', False),
    'other_trafo': ('other', 'Other transformer {kv} kV', 'pcs', False),
}

# TSO reference values: FR [failures/year per km or per piece], MTTR [days], source of FR, source of MTTR
TSO_DATA = {
    'ppsl_cable': (0.000670, 45.00, 'CIGRE TB 379, internal failures only', 'CIGRE TB 379, OFGEM'),
    'ppsl_joint': (0.001130, 26.50, 'CIGRE TB 815, internal failures only', 'CIGRE TB 815'),
    'ppsl_termination': (0.004444, 21.10, 'CIGRE TB 815, internal failures only', 'CIGRE TB 815'),
    'ppsl_ohl': (0.004220, 7.00, 'ENTSO-E Nordic and Baltic Grid Disturbance Statistics',
                 'DNV; CIGRE reliability study methodology for HVDC grids'),
    'ppsl_busduct': (0.000180, 8.33, 'DNV (CIGRE TB 513)', 'DNV; CIGRE reliability study methodology for HVDC grids'),
    'sl_hv_switchgear': (0.004600, 42.60, 'DNV (CIGRE TB 509-514)', 'TSO, as the circuit breaker'),
    'sl_hv_cb': (0.004900, 42.60, 'ENTSO-E Nordic and Baltic Grid Disturbance Statistics', 'TSO'),
    'sl_trafo': (0.006000, 93.20, 'CIGRE TB 642', 'TSO'),
    'sl_lv_switchgear': (0.003600, 46.50, 'DNV (CIGRE TB 509-514)', 'TSO, as the circuit breaker'),
    'sl_lv_cb': (0.005900, 46.50, 'ENTSO-E Nordic and Baltic Grid Disturbance Statistics', 'TSO'),
    'sl_mv_cb': (0.005900, 46.50, 'TSO, as the onshore circuit breaker on the export cable side (the TSO list has no '
                 'MV circuit breaker)', 'TSO, as that circuit breaker'),
    'sl_reactor': (0.005500, 93.20, 'DNV (CIGRE TB 642)', 'TSO, as the transformer'),
    'land_cable': (0.000670, 45.00, 'CIGRE TB 379, internal failures only', 'CIGRE TB 379, OFGEM'),
    'land_ohl': (0.004220, 7.00, 'TSO, as the overhead line PP–SL', 'TSO, as the overhead line PP–SL'),
    'land_joint': (0.000266, 26.50, 'CIGRE TB 815, internal failures only', 'CIGRE TB 815'),
    'land_termination': (0.001369, 21.10, 'CIGRE TB 815, internal failures only', 'TSO, as the PP–SL termination'),
    'sea_cable': (0.000377, 65.00, 'CIGRE TB 815, internal failures only', 'OFGEM'),
    'sea_joint': (0.000266, 65.00, 'TSO, as the onshore joint', 'TSO, as the offshore cable'),
    'sea_termination': (0.001369, 45.00, 'TSO, as the onshore termination', 'TSO, corrected for offshore'),
    'sm_switchgear': (0.002900, 61.50, 'DNV (CIGRE TB 509-514)', 'TSO, corrected for offshore'),
    'sm_cb': (0.003000, 61.50, 'IEEE survey', 'TSO, corrected for offshore'),
    'sm_reactor': (0.005500, 108.20, 'TSO, as the onshore reactor', 'TSO, corrected for offshore'),
    'interlink_cable': (0.000377, 65.00, 'TSO, as the offshore export cable', 'TSO, as the offshore export cable'),
}
NO_DATA = (None, None, 'no reference value: enter FR and MTTR to include it', '')

# Devices the TSO list does not give: the same values in every data set. Replace them with the supplier's data
# (TSO procedure, step 2: values other than the reference values need the supplier's statement).
OWN_DATA = {
    'statcom': (0.063, 0.25, 'Electrisim default for the STATCOM (converter, cooling and control); no TSO reference '
                'value, replace it with the supplier\'s data', 'Electrisim default (6 hours)'),
    'statcom_trafo': (0.024, 90.0, 'Electrisim default for the STATCOM coupling transformer; no TSO reference value, '
                      'replace it with the supplier\'s data', 'Electrisim default'),
}
DATA_SET_NAMES = {
    'tso': 'TSO reference values',
    'cigre': 'Latest CIGRE surveys',
    'lowest': 'Lowest failure rate of the TSO and CIGRE sets',
}


def _kv_class(kv):
    kv = float(kv or 0)
    if kv >= 500:
        return '500+'
    if kv >= 300:
        return '300-500'
    if kv >= 200:
        return '200-300'
    return '100-200'


def cigre_value(key, kv):
    """Failure data of the latest CIGRE surveys. Where the attached brochures give nothing newer than the
    TSO table, the TSO value is kept and the source says so."""
    tso = TSO_DATA.get(key, NO_DATA)
    cls = _kv_class(kv)
    land_cls = '315-499' if float(kv or 0) >= 315 else ('220-314' if float(kv or 0) >= 220 else '110-219')
    if key in ('ppsl_cable', 'land_cable'):
        # 220-314 kV: the published 0.229 per 100 km-year; the brochure gives 0.0202 if the oversheath failures of
        # one utility (31 of the 34 faults) are left out, which rests on 3 faults and is not used
        fr = {'315-499': 0.000511, '220-314': 0.00229, '110-219': 0.000199}[land_cls]
        mttr = {'315-499': 23.8, '220-314': 13.1, '110-219': 33.9}[land_cls]
        note = (' (as published; 0.0202 per 100 km-year without the oversheath failures of one utility)'
                if land_cls == '220-314' else '')
        return (fr, mttr, f'CIGRE TB 815 Table 10a: XLPE {land_cls} kV, internal failures{note}',
                f'CIGRE TB 815 Table 17a: extruded cables {land_cls} kV, mean outage time')
    if key in ('ppsl_joint', 'land_joint'):
        fr = {'315-499': 0.00113, '220-314': 0.000266, '110-219': 0.000160}[land_cls]
        return (fr, 26.5, f'CIGRE TB 815 Table 11: extruded joints {land_cls} kV', 'CIGRE TB 815 Table 17b: joints')
    if key in ('ppsl_termination', 'land_termination'):
        return (tso[0], 21.1, 'CIGRE TB 815 Table 11, internal failures (as the TSO)',
                'CIGRE TB 815 Table 17b: terminations')
    if key in ('sea_cable', 'interlink_cable'):
        return (0.00103, 105.0, 'CIGRE TB 815 Tables 28 and 31: AC XLPE submarine, 4 of 7 faults internal or '
                'unknown at 0.18 per 100 km·year (small sample)',
                'CIGRE TB 815 9.6: mean outage time of the reported submarine cable failures')
    if key == 'sea_joint':
        return (tso[0], 105.0, 'TSO, as the onshore joint (CIGRE TB 815)', 'CIGRE TB 815 9.6, as the offshore cable')
    if key == 'sea_termination':
        return (tso[0], tso[1], 'TSO (CIGRE TB 815)', 'TSO: no CIGRE value for offshore terminations')
    if key in ('sl_hv_switchgear', 'sl_lv_switchgear', 'sm_switchgear'):
        if cls in ('300-500', '500+'):
            return (0.004413, tso[1], 'CIGRE TB 947: GIS 300-500 kV, 2014-2017, per circuit-breaker bay', tso[3])
        if cls == '200-300':
            return (0.0033, tso[1], 'CIGRE TB 513: GIS 200-300 kV, 2004-2007, per circuit-breaker bay '
                    '(TB 947 gives no 200-300 kV value in its text)', tso[3])
        return (0.000255, tso[1], 'CIGRE TB 947: GIS 100-200 kV, 2014-2017, per circuit-breaker bay', tso[3])
    if key in ('sl_hv_cb', 'sl_lv_cb'):
        return (0.004757, tso[1], 'CIGRE TB 947: all circuit breakers, 2014-2017', tso[3])
    if key == 'sm_cb':
        return (0.000679, tso[1], 'CIGRE TB 947: GIS-type circuit breakers, 2014-2017', tso[3])
    if key == 'sl_trafo':
        fr = {'500+': 0.0047, '300-500': 0.0038, '200-300': 0.0029, '100-200': 0.0023}[cls]
        return (fr, tso[1], f'CIGRE TB 939 Table 7: substation transformers {cls} kV', tso[3])
    if key in ('sl_reactor', 'sm_reactor'):
        fr = {'500+': 0.0057, '300-500': 0.0051, '200-300': 0.0004, '100-200': 0.0011}[cls]
        extra = ' (1 failure in 2218 unit-years)' if cls == '200-300' else ''
        return (fr, tso[1], f'CIGRE TB 939 Table 8: shunt reactors {cls} kV{extra}', tso[3])
    if key in TSO_DATA:
        return (tso[0], tso[1], f'TSO ({tso[2]}): no newer value in the CIGRE brochures', tso[3])
    return NO_DATA


def lowest_value(key, kv):
    """The lower failure rate of the TSO and the CIGRE set, with the repair time of the same set; with the same failure
    rate in both, the shorter repair time."""
    tso = TSO_DATA.get(key, NO_DATA)
    cig = cigre_value(key, kv)
    if tso[0] is None:
        return cig
    if cig[0] is None:
        return tso
    if cig[0] < tso[0] - 1e-12:
        return (cig[0], cig[1], f'CIGRE, lower than the TSO value {tso[0]:g}: {cig[2]}', cig[3])
    if tso[0] < cig[0] - 1e-12:
        return (tso[0], tso[1], f'TSO, lower than the CIGRE value {cig[0]:g}: {tso[2]}', tso[3])
    if cig[1] is not None and tso[1] is not None and cig[1] < tso[1] - 1e-12:
        return (cig[0], cig[1], f'CIGRE (the same FR in both sets, shorter repair time): {cig[2]}', cig[3])
    return (tso[0], tso[1], f'TSO (the same FR in both sets): {tso[2]}', tso[3])


def failure_data(key, kv, data_set):
    if key in OWN_DATA:
        return OWN_DATA[key]
    if data_set == 'cigre':
        return cigre_value(key, kv)
    if data_set == 'lowest':
        return lowest_value(key, kv)
    return TSO_DATA.get(key, NO_DATA)


# =========================================================================== FCU method
def mtbf_years(fr):
    return 1.0 / fr if fr and fr > 0 else None


def aod_hours(fr, mttr_days):
    """Average outage duration per device and year (TSO procedure)."""
    if not fr or fr <= 0 or mttr_days is None or mttr_days <= 0:
        return 0.0
    up = HOURS / fr                     # MTBF in hours
    down = float(mttr_days) * 24.0
    return (1.0 - up / (up + down)) * HOURS


def fcu_percent(count, fr, mttr_days, cdf):
    return float(count or 0) * aod_hours(fr, mttr_days) * float(cdf or 0) / HOURS * 100.0


def criterion1_limit(multi):
    return ((LIFE_YEARS - 2) * DP_BASE[bool(multi)] + 2 * DP_LOW[bool(multi)]) / LIFE_YEARS


def criterion2_limit(multi):
    return DP_BASE[bool(multi)]


def loss_limit_mw(connection_mw, multi):
    return min(LOSS_SHARE * connection_mw, INCIDENT_MW) if multi else INCIDENT_MW


def assess(rows, multi):
    """Design availability, partial availability and both criteria from the device rows."""
    total = sum(r['fcu'] for r in rows)
    cable = sum(r['fcu'] for r in rows if r.get('export_cable'))
    avail = 100.0 - total
    partial = avail + cable
    c1, c2 = criterion1_limit(multi), criterion2_limit(multi)
    return {
        'fcu_total_percent': total, 'fcu_export_cable_percent': cable,
        'availability_percent': avail, 'partial_availability_percent': partial,
        'criterion1': {'limit': c1, 'value': avail, 'pass': avail >= c1 - 1e-9},
        'criterion2': {'limit': c2, 'value': partial, 'pass': partial >= c2 - 1e-9},
        'positive': avail >= c1 - 1e-9 and partial >= c2 - 1e-9,
    }


# =========================================================================== expected energy availability
def _gamma(x):
    return math.gamma(x)


def wind_output_distribution(mean_ms=9.5, k=2.2, cut_in=3.0, rated=11.0, cut_out=25.0, step=0.05):
    """Plant output (share of the connection capacity) over a Weibull wind speed distribution:
    a generic power curve, cubic from cut-in to rated, no wake losses. Returns (outputs, weights)."""
    mean_ms = max(0.5, float(mean_ms))
    k = max(1.0, float(k))
    c = mean_ms / _gamma(1.0 + 1.0 / k)
    v = np.arange(step / 2.0, 40.0, step)
    w = (k / c) * (v / c) ** (k - 1.0) * np.exp(-(v / c) ** k) * step
    w = w / w.sum()
    x = np.where(v < cut_in, 0.0,
                 np.where(v < rated, (v ** 3 - cut_in ** 3) / max(1e-9, rated ** 3 - cut_in ** 3),
                          np.where(v <= cut_out, 1.0, 0.0)))
    return np.clip(x, 0.0, 1.0), w


def energy_availability(rows, mean_ms, k, cut_in, rated, cut_out):
    """Expected Dp of section 21.1.2: the time average of EW/EP. A device that is out caps the export at
    (1 - CDF) of the connection capacity; quarter-hours without wind count as fully available."""
    x, w = wind_output_distribution(mean_ms, k, cut_in, rated, cut_out)
    pos = x > 1e-9
    loss = 0.0
    for r in rows:
        q = float(r.get('count') or 0) * aod_hours(r.get('fr'), r.get('mttr')) / HOURS
        c = float(r.get('cdf') or 0)
        if q <= 0 or c <= 0:
            continue
        cap = 1.0 - c
        ratio = np.zeros_like(x)
        ratio[pos] = np.maximum(0.0, x[pos] - cap) / x[pos]
        loss += q * float((ratio * w).sum())
    return {'dp_expected_percent': 100.0 - 100.0 * loss, 'capacity_factor': float((x * w).sum()),
            'time_at_full_output_percent': float(w[x >= 0.999].sum() * 100.0),
            'time_without_output_percent': float(w[~pos].sum() * 100.0)}


# =========================================================================== helpers
class _StudyError(Exception):
    pass


def _num(value, default):
    try:
        out = float(str(value).replace(',', '.'))
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _flag(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None or value == '':
        return default
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def _r(value, digits=3):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def _friendly(net, name):
    names = getattr(net, 'user_friendly_names', None) or {}
    out = str(names.get(str(name), name)).strip()
    return out if out and out not in ('nan', 'None') else ''


def _bus_label(net, b):
    return _friendly(net, net.bus.at[int(b), 'name']) or f'Bus {int(b)}'


def _cell(net, table, idx):
    df = net[table]
    if 'id' in df.columns:
        v = df.at[idx, 'id']
        if v is not None and str(v) not in ('', 'nan', 'None'):
            return str(v)
    return None


def _el_label(net, table, idx):
    kind = {'line': 'Line', 'trafo': 'Transformer', 'trafo3w': 'Transformer', 'shunt': 'Shunt reactor',
            'ssc': 'STATCOM', 'svc': 'SVC', 'impedance': 'Impedance', 'load': 'Load', 'sgen': 'Generator',
            'gen': 'Generator', 'switch': 'Switch'}.get(table, table)
    name = _friendly(net, net[table].at[idx, 'name']) if 'name' in net[table].columns else ''
    return name or f'{kind} {idx}'


def _kv(net, b):
    v = float(net.bus.at[int(b), 'vn_kv'])
    return int(round(v)) if abs(v - round(v)) < 0.05 else round(v, 1)


def _resolve_bus(net, ref):
    if ref is None or str(ref).strip() == '':
        return None
    try:
        import voltage_stability_electrisim as vs
        return vs._resolve_bus(net, ref)
    except Exception:  # noqa: BLE001
        return None


def _default_poc(net, in_data):
    for el in in_data.values():
        if isinstance(el, dict) and str(el.get('typ') or '').startswith('PlantSupervisoryController') \
                and _flag(el.get('enabled'), True):
            b = _resolve_bus(net, el.get('control_bus'))
            if b is not None:
                return b, 'the control bus of the Plant Supervisory Controller'
    if len(net.ext_grid):
        active = net.ext_grid[net.ext_grid.in_service.astype(bool)]
        if len(active):
            return int(active.bus.iloc[0]), 'the External Grid bus'
    return None, None


_BRANCH_COLS = {'line': ('from_bus', 'to_bus'), 'trafo': ('hv_bus', 'lv_bus'),
                'trafo3w': ('hv_bus', 'mv_bus', 'lv_bus'), 'impedance': ('from_bus', 'to_bus')}
_BUS_TABLES = ('shunt', 'ssc', 'svc', 'sgen', 'load', 'gen', 'storage', 'ward', 'xward', 'ext_grid',
               'motor', 'asymmetric_load', 'asymmetric_sgen')


def _table(net, name):
    return net[name] if name in net and len(net[name]) else None


def _graph(net):
    import pandapower.topology as top
    return top.create_nxgraph(net, respect_switches=True, include_out_of_service=False)


# =========================================================================== export system topology
_OFFSHORE_WORDS = ('offshore', 'submarine', 'subsea', 'sea cable', 'marine', 'morsk', 'export cable offshore')
_ONSHORE_WORDS = ('onshore', 'land', 'lądow', 'ladow', 'underground')


def _words(net, idx):
    parts = [_el_label(net, 'line', idx)]
    for col in ('std_type', 'name'):
        if col in net.line.columns:
            v = net.line.at[idx, col]
            if v is not None and str(v) not in ('nan', 'None'):
                parts.append(str(v))
    return ' '.join(parts).lower()


def _line_kind(net, idx):
    text = _words(net, idx)
    if any(w in text for w in ('busduct', 'gil', 'szynoprzew', 'bus duct')):
        return 'busduct'
    t = str(net.line.at[idx, 'type']).lower() if 'type' in net.line.columns else 'cs'
    return 'ohl' if t == 'ol' else 'cable'


def _site(net, idx):
    text = _words(net, idx)
    if any(w in text for w in _OFFSHORE_WORDS):
        return 'sea'
    if any(w in text for w in _ONSHORE_WORDS):
        return 'land'
    return None


class _Zu:
    """The export system found in the diagram."""

    def __init__(self):
        self.poc = None
        self.sm_trafos = []          # (table, idx, sm_bus)
        self.sm_buses = []
        self.sl_trafos = []          # (table, idx)
        self.sl_hv, self.sl_lv = [], []
        self.buses = set()           # buses of the export system (connection point included)
        self.corridor = set()
        self.subs = {}               # bus -> role: sl_hv, sl_lv, sm, on, off
        self.chains = []
        self.lines = set()
        self.notes = []


def _edge_key(graph, a, b, prefer=('trafo3w', 'trafo', 'line', 'impedance', 'switch')):
    data = graph.get_edge_data(a, b) or {}
    keys = [k for k in data.keys() if isinstance(k, tuple)]
    for t in prefer:
        for k in keys:
            if k[0] == t:
                return k
    return keys[0] if keys else None


def _trafo_buses(net, table, idx):
    return [int(net[table].at[idx, c]) for c in _BRANCH_COLS[table]]


def find_export_system(net, poc, unit_buses, zu_min_kv=ZU_MIN_KV):
    import networkx as nx
    zu = _Zu()
    zu.poc = int(poc)
    graph = _graph(net)
    if zu.poc not in graph:
        raise _StudyError('The connection point is not energised. Check the External Grid and the switches.')
    paths = nx.single_source_shortest_path(graph, zu.poc)
    vn = net.bus.vn_kv
    sm_keys = {}
    unreached = 0
    for ub in unit_buses:
        path = paths.get(ub)
        if not path:
            unreached += 1
            continue
        rev = list(reversed(path))   # unit ... connection point
        for a, b in zip(rev, rev[1:]):
            k = _edge_key(graph, a, b)
            if k and k[0] in ('trafo', 'trafo3w') and float(vn.at[b]) >= zu_min_kv and float(vn.at[b]) > float(vn.at[a]) + 1e-6:
                sm_keys[(k[0], int(k[1]))] = int(b)
                break
    if unreached:
        zu.notes.append(f'{unreached} turbine(s) are not connected to the connection point and are left out.')
    if not sm_keys:
        raise _StudyError('No offshore substation transformer was found: no transformer steps the turbines up to '
                          f'{zu_min_kv:g} kV or more on the way to the connection point. The export system starts at '
                          'the HV terminals of the offshore substation transformers.')
    zu.sm_trafos = [(t, i, b) for (t, i), b in sm_keys.items()]
    zu.sm_buses = sorted({b for _t, _i, b in zu.sm_trafos})

    g = graph.copy()
    g.remove_edges_from([e for e in g.edges(keys=True) if isinstance(e[2], tuple) and (e[2][0], int(e[2][1])) in sm_keys])
    g.remove_node(zu.poc)
    buses = set()
    for comp in nx.connected_components(g):
        if comp & set(zu.sm_buses):
            buses |= comp
    buses.add(zu.poc)
    zu.buses = buses

    # the corridor: what is left after pruning dead ends (auxiliary supplies, tertiary windings)
    sub = graph.subgraph(buses).copy()
    sub.remove_edges_from([e for e in sub.edges(keys=True) if isinstance(e[2], tuple) and (e[2][0], int(e[2][1])) in sm_keys])
    keep = set(zu.sm_buses) | {zu.poc}
    changed = True
    while changed:
        changed = False
        for n in list(sub.nodes):
            if n in keep:
                continue
            elements = {(k[0], int(k[1])) for _a, _b, k in sub.edges(n, keys=True) if isinstance(k, tuple)}
            # a dead end: one neighbour, or one element only (the tertiary winding of a transformer)
            if len(set(sub.neighbors(n)) - {n}) <= 1 or len(elements) <= 1:
                sub.remove_node(n)
                changed = True
    zu.corridor = set(sub.nodes)

    # onshore substation transformers: transformers inside the corridor
    for table in ('trafo', 'trafo3w'):
        df = _table(net, table)
        if df is None:
            continue
        for idx in df.index:
            if not bool(df.at[idx, 'in_service']) or (table, int(idx)) in sm_keys:
                continue
            bs = _trafo_buses(net, table, idx)
            inside = [b for b in bs if b in zu.corridor]
            if len(inside) >= 2:
                zu.sl_trafos.append((table, int(idx)))
                hv = max(inside, key=lambda b: float(vn.at[b]))
                if hv not in zu.sl_hv:
                    zu.sl_hv.append(hv)
                for b in inside:
                    if b != hv and float(vn.at[b]) >= zu_min_kv and b not in zu.sl_lv:
                        zu.sl_lv.append(b)

    # export system lines and chains
    for idx in net.line.index:
        if not bool(net.line.at[idx, 'in_service']):
            continue
        fb, tb = int(net.line.at[idx, 'from_bus']), int(net.line.at[idx, 'to_bus'])
        if fb in zu.corridor and tb in zu.corridor:
            zu.lines.add(int(idx))
    _classify_buses(net, zu)
    _build_chains(net, zu)
    return zu


def _attached(net, b):
    """Elements other than lines at bus b: (table, idx)."""
    out = []
    for table in _BUS_TABLES:
        df = _table(net, table)
        if df is None:
            continue
        for idx in df.index[(df.bus == b) & df.in_service.astype(bool)]:
            out.append((table, int(idx)))
    for table in ('trafo', 'trafo3w', 'impedance'):
        df = _table(net, table)
        if df is None:
            continue
        for idx in df.index:
            if bool(df.at[idx, 'in_service']) and b in _trafo_buses(net, table, idx):
                out.append((table, int(idx)))
    sw = _table(net, 'switch')
    if sw is not None:
        for idx in sw.index:
            if str(sw.at[idx, 'et']) == 'b' and bool(sw.at[idx, 'closed']) and \
                    (int(sw.at[idx, 'bus']) == b or int(sw.at[idx, 'element']) == b):
                out.append(('switch', int(idx)))
    return out


def _lines_at(net, zu, b):
    return [i for i in zu.lines if int(net.line.at[i, 'from_bus']) == b or int(net.line.at[i, 'to_bus']) == b]


def _classify_buses(net, zu):
    for b in zu.sm_buses:
        zu.subs[b] = 'sm'
    for b in zu.sl_hv:
        zu.subs.setdefault(b, 'sl_hv')
    for b in zu.sl_lv:
        zu.subs.setdefault(b, 'sl_lv')
    for b in zu.corridor:
        if b == zu.poc or b in zu.subs:
            continue
        lines = _lines_at(net, zu, b)
        others = [a for a in _attached(net, b) if a[0] not in ('load',)]
        neighbours = set()
        for i in lines:
            neighbours.add(int(net.line.at[i, 'to_bus']) if int(net.line.at[i, 'from_bus']) == b else int(net.line.at[i, 'from_bus']))
        if others or len(neighbours) > 2:
            zu.subs[b] = 'sub'      # a compensation or switching station; onshore/offshore set by its cables


def _build_chains(net, zu):
    """Protection zones: lines in series through buses that have nothing but the two lines."""
    used = set()
    terminals = set(zu.subs) | {zu.poc}

    def other_end(i, b):
        fb, tb = int(net.line.at[i, 'from_bus']), int(net.line.at[i, 'to_bus'])
        return tb if fb == b else fb

    for start in sorted(terminals, key=lambda b: (b != zu.poc, b)):
        for i in sorted(_lines_at(net, zu, start)):
            if i in used:
                continue
            seq, buses, b = [], [start], start
            cur = i
            while True:
                used.add(cur)
                seq.append(cur)
                nb = other_end(cur, b)
                buses.append(nb)
                if nb in terminals or nb not in zu.corridor:
                    break
                nxt = [j for j in _lines_at(net, zu, nb) if j not in used]
                if len(nxt) != 1:
                    break
                b, cur = nb, nxt[0]
            if buses[-1] == buses[0] and len(seq) > 1:
                continue
            zu.chains.append({'lines': seq, 'buses': buses, 'a': buses[0], 'b': buses[-1]})


# =========================================================================== device list
def _chain_kind(zu, ch):
    ra, rb = zu.subs.get(ch['a'], 'poc' if ch['a'] == zu.poc else 'end'), \
        zu.subs.get(ch['b'], 'poc' if ch['b'] == zu.poc else 'end')
    roles = {ra, rb}
    if zu.sl_trafos and roles <= {'poc', 'sl_hv'}:
        return 'ppsl'
    if 'sm' in roles and roles & {'sl_lv', 'poc', 'sub', 'sl_hv'}:
        return 'export'
    if roles == {'sm'}:
        return 'interlink'
    if 'sm' in roles:
        return 'export'
    if not zu.sl_trafos:
        return 'export'
    return 'export' if roles & {'sl_lv', 'sub'} else 'ppsl'


def _orient(net, zu, ch):
    """Export chains run from the onshore end to the offshore end."""
    if zu.subs.get(ch['a']) == 'sm' and zu.subs.get(ch['b']) != 'sm':
        ch['lines'] = list(reversed(ch['lines']))
        ch['buses'] = list(reversed(ch['buses']))
        ch['a'], ch['b'] = ch['b'], ch['a']


def _sites(net, ch, onshore_km):
    """onshore / offshore of every line of an export chain, from the names, walking from the offshore end."""
    sites = [_site(net, i) for i in ch['lines']]
    named = any(s is not None for s in sites)
    if onshore_km is not None:
        out, run = [], 0.0
        for i in ch['lines']:
            length = float(net.line.at[i, 'length_km'])
            on = max(0.0, min(length, onshore_km - run))
            out.append(('split', on, length - on))
            run += length
        return out, True
    out = [None] * len(sites)
    cur = 'sea'
    for pos in range(len(sites) - 1, -1, -1):
        if sites[pos] is not None:
            cur = sites[pos]
        out[pos] = cur
    return out, named


def _ceil_sections(length, section):
    if length <= 0 or section <= 0:
        return 0
    return max(0, int(math.ceil(length / section - 1e-9)) - 1)


def chain_devices(net, zu, ch, params):
    """Cable km, joints and terminations of one circuit of a chain (TB 815 counting: per single-core
    joint or per three-core joint, per single-core termination)."""
    land_sec = max(0.05, _num(params.get('land_section_km'), 1.0))
    sea_sec = max(0.5, _num(params.get('sea_section_km'), 50.0))
    kind = ch['kind']
    kv = _kv(net, ch['a'])
    dev = {}

    def add(key, n, why):
        if n <= 0:
            return
        cnt, notes = dev.get(key, (0.0, []))
        dev[key] = (cnt + n, notes + [why])

    if kind in ('ppsl',):
        prev_kind = None
        for pos, i in enumerate(ch['lines']):
            length = float(net.line.at[i, 'length_km'])
            lk = _line_kind(net, i)
            name = _el_label(net, 'line', i)
            if lk == 'ohl':
                add('ppsl_ohl', length, f'{name}: {length:g} km')
            elif lk == 'busduct':
                add('ppsl_busduct', 1, f'{name}')
            else:
                add('ppsl_cable', length, f'{name}: {length:g} km')
                j = _ceil_sections(length, land_sec) * 3
                add('ppsl_joint', j, f'{name}: {j // 3} joint bays x 3 single-core joints')
                if pos == 0 or prev_kind == 'ohl':
                    add('ppsl_termination', 3, f'{name}: 3 terminations at its start')
                if pos == len(ch['lines']) - 1:
                    add('ppsl_termination', 3, f'{name}: 3 terminations at its end')
            if pos > 0 and lk == 'cable' and prev_kind == 'cable':
                add('ppsl_joint', 3, f'joint bay between {_el_label(net, "line", ch["lines"][pos - 1])} and {name}')
            if pos > 0 and lk == 'ohl' and prev_kind == 'cable':
                add('ppsl_termination', 3, f'cable sealing ends before {name}')
            prev_kind = lk
        return dev

    if kind == 'interlink':
        total = sum(float(net.line.at[i, 'length_km']) for i in ch['lines'])
        add('interlink_cable', total, f'{total:g} km')
        return dev

    # export cable SL - SM
    sites, _named = _sites(net, ch, _num(params.get('onshore_km'), None) if str(params.get('onshore_km') or '').strip() else None)
    segs = []   # (site, km, line)
    for i, s in zip(ch['lines'], sites):
        length = float(net.line.at[i, 'length_km'])
        if isinstance(s, tuple):
            if s[1] > 1e-9:
                segs.append(('land', s[1], i))
            if s[2] > 1e-9:
                segs.append(('sea', s[2], i))
        else:
            segs.append((s, length, i))
    for pos, (site, km, i) in enumerate(segs):
        name = _el_label(net, 'line', i)
        if site == 'land' and _line_kind(net, i) == 'ohl':
            add('land_ohl', km, f'{name}: {km:g} km')
            if pos > 0:
                add('land_termination', 3, f'cable sealing ends before {name}')
            continue
        add(f'{site}_cable', km, f'{name}: {km:g} km')
        if site == 'land':
            j = _ceil_sections(km, land_sec)
            add('land_joint', j * 3, f'{name}: {j} joint bays x 3 single-core joints')
        else:
            j = _ceil_sections(km, sea_sec)
            add('sea_joint', j, f'{name}: {j} field joints (three-core, delivery length {sea_sec:g} km)')
        if pos > 0:
            prev_site, _pk, pi = segs[pos - 1]
            if pi != i and _line_kind(net, pi) == 'ohl':
                add('land_termination', 3, f'cable sealing ends between {_el_label(net, "line", pi)} and {name}')
            elif pi == i:
                add('land_joint', 3, f'{name}: transition joint bay at the landfall (3 single-core joints)')
            elif prev_site == 'land' or site == 'land':
                add('land_joint', 3, f'joint bay between {_el_label(net, "line", pi)} and {name}'
                    + (' (transition joints at the landfall)' if prev_site != site else ''))
            else:
                add('sea_joint', 1, f'joint between {_el_label(net, "line", pi)} and {name}')
    if not (segs and segs[0][0] == 'land' and _line_kind(net, segs[0][2]) == 'ohl'):
        add('land_termination', 3, f'3 terminations at the onshore end ({_bus_label(net, ch["a"])})')
    add('sea_termination', 3, f'3 terminations at the offshore substation ({_bus_label(net, ch["b"])})')
    ch['kv'] = kv
    return dev


# =========================================================================== outages
class _Outage:
    def __init__(self, gid, label, kind, items, cells=None):
        self.id = gid
        self.label = label
        self.kind = kind
        self.items = items          # [('line', idx, 'par'|'oos'), ('bus', b, 'oos'), ('switch', i, 'open') ...]
        self.cells = cells or []
        self.result = None


def _apply(work, items):
    for table, idx, how in items:
        if table == 'bus':
            _bus_out(work, {idx})
        elif table == 'switch':
            work.switch.at[idx, 'closed'] = False
        elif how == 'par':
            par = int(_num(work[table].at[idx, 'parallel'], 1))
            if par > 1:
                work[table].at[idx, 'parallel'] = par - 1
            else:
                work[table].at[idx, 'in_service'] = False
        else:
            work[table].at[idx, 'in_service'] = False


def _bus_out(work, dead):
    dead = {int(b) for b in dead}
    if not dead:
        return
    work.bus.loc[list(dead), 'in_service'] = False
    for table, cols in _BRANCH_COLS.items():
        df = _table(work, table)
        if df is None:
            continue
        mask = np.zeros(len(df), dtype=bool)
        for c in cols:
            mask |= df[c].isin(dead).values
        if mask.any():
            df.loc[mask, 'in_service'] = False
    for table in _BUS_TABLES:
        df = _table(work, table)
        if df is None:
            continue
        mask = df.bus.isin(dead).values
        if mask.any():
            df.loc[mask, 'in_service'] = False
    sw = _table(work, 'switch')
    if sw is not None:
        mask = sw.bus.isin(dead).values | ((sw.et.astype(str) == 'b').values & sw.element.isin(dead).values)
        if mask.any():
            sw.loc[mask, 'closed'] = False


def _deenergise(work, poc):
    """Take out everything that the outage separated from the connection point."""
    import networkx as nx
    if not bool(work.bus.at[poc, 'in_service']):
        _bus_out(work, set(work.bus.index[work.bus.in_service.astype(bool)]))
        return set()
    graph = _graph(work)
    comp = nx.node_connected_component(graph, poc) if poc in graph else {poc}
    live = set(int(b) for b in work.bus.index[work.bus.in_service.astype(bool)])
    _bus_out(work, live - set(comp))
    return set(comp)


def _signature(work):
    parts = []
    for table in ('bus', 'line', 'trafo', 'trafo3w', 'impedance', 'shunt', 'ssc', 'svc', 'sgen', 'load', 'gen'):
        df = _table(work, table)
        if df is None:
            continue
        parts.append(table)
        parts.append(tuple(df.in_service.astype(bool).tolist()))
        if 'parallel' in df.columns:
            parts.append(tuple(int(_num(v, 1)) for v in df.parallel.tolist()))
    sw = _table(work, 'switch')
    if sw is not None:
        parts.append(tuple(sw.closed.astype(bool).tolist()))
    return hash(tuple(parts))


class _QSolver:
    """Steady state of the network with the reactive power at the connection point held at a target.

    The STATCOMs become reactive power sources and share the reactive power in proportion to their
    ratings; when they reach their ratings the turbines take the rest within their capability. One
    variable moves the devices and a secant search on it meets the target, each step a plain
    Newton-Raphson load flow. Reactor steps and transformer taps stay as set in the diagram.
    """

    def __init__(self, net, zu, in_data, params, unit_p, notes):
        self.zu = zu
        self.unit_p = unit_p
        mode = str(params.get('q_mode') or 'zero').strip().lower()
        self.mode = mode if mode in ('zero', 'value', 'psc', 'none') else 'zero'
        self.q_value = _num(params.get('q_poc_mvar'), 0.0)
        self.psc = None
        if self.mode == 'psc':
            self.psc = self._psc_rule(in_data, notes)
            if self.psc is None:
                self.mode = 'zero'
        self.tol_q = max(1.0, 0.002 * max(1.0, sum(unit_p.values())))
        self.v_floor, self.v_ceil = 0.9, 1.1
        self.helpers = {}            # ssc index -> helper sgen index
        self.stat = []               # (helper sgen, q_min, q_max)
        self.turb = {}               # sgen index -> (curve points or None, sn_mva)
        if self.mode != 'none':
            self._prepare(net, in_data, notes)

    # ------------------------------------------------------------------ setup
    def _psc_rule(self, in_data, notes):
        for el in in_data.values():
            if not (isinstance(el, dict) and str(el.get('typ') or '').startswith('PlantSupervisoryController')
                    and _flag(el.get('enabled'), True)):
                continue
            mode = str(el.get('control_mode') or 'Q')
            if mode == 'Q':
                q = _num(el.get('q_set_mvar'), 0.0)
                return {'label': f'Q = {q:g} Mvar (Plant Supervisory Controller)', 'fn': lambda p, q=q: q}
            if mode == 'cosphi':
                cos = max(0.01, min(1.0, _num(el.get('cos_phi'), 1.0)))
                sign = -1.0 if str(el.get('excitation') or 'Overexcited').lower().startswith('under') else 1.0
                tan = math.tan(math.acos(cos))
                return {'label': f'cos phi = {cos:g} (Plant Supervisory Controller)', 'fn': lambda p, t=tan, s=sign: s * abs(p) * t}
            if mode == 'QP':
                pts = []
                try:
                    for pt in json.loads(el.get('qp_characteristic_json') or '[]'):
                        pts.append((float(pt['p_mw']), float(pt['q_mvar'])))
                except (TypeError, ValueError, KeyError):
                    pts = []
                pts.sort()
                if pts:
                    def fn(p, pts=pts):
                        if p <= pts[0][0]:
                            return pts[0][1]
                        for (p0, q0), (p1, q1) in zip(pts, pts[1:]):
                            if p <= p1:
                                return q0 + (q1 - q0) * (p - p0) / (p1 - p0) if p1 > p0 else q1
                        return pts[-1][1]
                    return {'label': 'Q(P) characteristic of the Plant Supervisory Controller', 'fn': fn}
            notes.append(f'The Plant Supervisory Controller runs in {mode} mode, which the study does not follow; '
                         'it holds Q = 0 at the connection point instead.')
            return None
        notes.append('The diagram has no Plant Supervisory Controller, so the study holds Q = 0 at the connection point.')
        return None

    def _prepare(self, net, in_data, notes):
        import pandapower as pp
        curves = {}
        for el in in_data.values():
            if isinstance(el, dict) and el.get('name') and el.get('q_capability_curve_json'):
                try:
                    pts = [(float(p['p_mw']), float(p['q_min_mvar']), float(p['q_max_mvar']))
                           for p in json.loads(el['q_capability_curve_json'])]
                    if pts:
                        curves[str(el['name'])] = sorted(pts)
                except (TypeError, ValueError, KeyError):
                    pass
        df = _table(net, 'ssc')
        if df is not None:
            for idx in df.index:
                if not bool(df.at[idx, 'in_service']):
                    continue
                q_max = abs(_num(df.at[idx, 'q_max_mvar'], 0.0)) if 'q_max_mvar' in df.columns else 0.0
                q_min = -abs(_num(df.at[idx, 'q_min_mvar'], 0.0)) if 'q_min_mvar' in df.columns else 0.0
                if q_max <= 0 and q_min >= 0:
                    notes.append(f'The STATCOM {_el_label(net, "ssc", idx)} has no Q rating, so the study leaves it out.')
                    df.at[idx, 'in_service'] = False
                    continue
                sg = pp.create_sgen(net, bus=int(df.at[idx, 'bus']), p_mw=0.0, q_mvar=0.0,
                                    name=f'__statcom_{idx}', in_service=True)
                df.at[idx, 'in_service'] = False
                self.helpers[int(idx)] = int(sg)
                self.stat.append((int(sg), q_min, q_max))
        for idx in self.unit_p:
            name = str(net.sgen.at[idx, 'name'])
            sn = abs(_num(net.sgen.at[idx, 'sn_mva'], 0.0)) if 'sn_mva' in net.sgen.columns else 0.0
            self.turb[idx] = (curves.get(name), sn)

    def _turb_range(self, idx, p):
        pts, sn = self.turb[idx]
        if pts:
            if p <= pts[0][0]:
                return pts[0][1], pts[0][2]
            for a, b in zip(pts, pts[1:]):
                if p <= b[0]:
                    f = (p - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 1.0
                    return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])
            return pts[-1][1], pts[-1][2]
        if sn > abs(p):
            q = math.sqrt(sn * sn - p * p)
            return -q, q
        return 0.0, 0.0

    # ------------------------------------------------------------------ one state
    def _export(self, work):
        """P and Q from the export system into the connection point (generator convention)."""
        poc = self.zu.poc
        p = q = 0.0
        for i in self.zu.lines:
            if not bool(work.line.at[i, 'in_service']):
                continue
            if int(work.line.at[i, 'from_bus']) == poc:
                p -= _num(work.res_line.at[i, 'p_from_mw'], 0.0)
                q -= _num(work.res_line.at[i, 'q_from_mvar'], 0.0)
            elif int(work.line.at[i, 'to_bus']) == poc:
                p -= _num(work.res_line.at[i, 'p_to_mw'], 0.0)
                q -= _num(work.res_line.at[i, 'q_to_mvar'], 0.0)
        for table, idx in self.zu.sl_trafos:
            if not bool(work[table].at[idx, 'in_service']):
                continue
            for side in ('hv', 'mv', 'lv'):
                col = f'{side}_bus'
                if col in work[table].columns and int(work[table].at[idx, col]) == poc:
                    p -= _num(work['res_' + table].at[idx, f'p_{side}_mw'], 0.0)
                    q -= _num(work['res_' + table].at[idx, f'q_{side}_mvar'], 0.0)
        return p, q

    def _target(self, p):
        if self.mode == 'value':
            return self.q_value
        if self.mode == 'psc' and self.psc:
            return self.psc['fn'](p)
        return 0.0

    def _stages(self, work, turbines=True):
        stages = []
        live_stat = [(sg, lo, hi) for sg, lo, hi in self.stat if bool(work.sgen.at[sg, 'in_service'])]
        if live_stat:
            stages.append(('stat', live_stat))
        live_turb = [i for i in self.turb if bool(work.sgen.at[i, 'in_service'])]
        if live_turb and turbines:
            stages.append(('turb', live_turb))
        return stages

    def _capacity(self, work, stages, k, direction):
        kind, items = stages[k]
        if kind == 'stat':
            return sum(hi if direction > 0 else -lo for _sg, lo, hi in items)
        total = 0.0
        for i in items:
            lo, hi = self._turb_range(i, float(work.sgen.at[i, 'p_mw']))
            total += hi if direction > 0 else -lo
        return total

    def _set(self, work, u, stages=None):
        stages = stages if stages is not None else self._stages(work)
        for k, (kind, items) in enumerate(stages):
            level = max(-1.0, min(1.0, u - k if u > 0 else u + k)) if abs(u) > k else 0.0
            if kind == 'stat':
                for sg, lo, hi in items:
                    work.sgen.at[sg, 'q_mvar'] = level * hi if level >= 0 else -level * lo
            else:
                for i in items:
                    lo, hi = self._turb_range(i, float(work.sgen.at[i, 'p_mw']))
                    work.sgen.at[i, 'q_mvar'] = level * hi if level >= 0 else -level * lo
        return len(stages)

    def _nr(self, work, warm):
        import pandapower_electrisim as pe
        attempts = [{'init': 'results', 'max_iteration': 30}] if warm else []
        attempts += [{'init': 'auto', 'max_iteration': 30}, {'init': 'flat', 'max_iteration': 60}]
        last = None
        for a in attempts:
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    pe.electrisim_runpp(work, algorithm='nr', calculate_voltage_angles=True, **a)
                return True, None
            except Exception as exc:  # noqa: BLE001
                last = exc
        return False, str(last)

    def solve(self, work, warm, u_hint=0.0, turbines=True):
        """Returns (converged, error, u, q_export, q_target, q_reached, runs). With turbines=False only the STATCOMs
        hold the target and the turbines keep their set points (the evaluator dispatches them)."""
        if self.mode == 'none':
            import pandapower_electrisim as pe
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    pe.electrisim_runpp_robust(work, algorithm='nr', calculate_voltage_angles=True, max_plans=2)
                _p, q = self._export(work)
                return True, None, 0.0, q, None, True, 1
            except Exception as exc:  # noqa: BLE001
                return False, str(exc), 0.0, None, None, False, 1
        stages = self._stages(work, turbines)
        n = len(stages)
        runs = 0
        state = {'last_ok': None}

        def f(u, warm_now):
            nonlocal runs
            self._set(work, u, stages)
            ok, err = self._nr(work, warm_now)
            runs += 1
            state['last_ok'] = ok
            if not ok:
                return None, err, None
            p, q = self._export(work)
            t = self._target(p)
            return q - t, None, (q, t)

        u_max = float(max(1, n))
        u0 = max(-u_max, min(u_max, u_hint)) if n else 0.0
        f0, err, qt0 = f(u0, warm)
        if f0 is None and u0 != 0.0:
            u0 = 0.0
            f0, err, qt0 = f(u0, False)
        if f0 is None:
            return False, err, u0, None, None, False, runs
        good = (u0, f0, qt0)
        if abs(f0) <= self.tol_q or n == 0:
            return True, None, u0, qt0[0], qt0[1], abs(f0) <= self.tol_q, runs
        lo = (u0, f0) if f0 < 0 else None      # export below target: inject more (u up)
        hi = (u0, f0) if f0 > 0 else None
        fail_up, fail_dn = u_max + 1.0, -u_max - 1.0
        prev = None
        for _ in range(14):
            u, fu = good[0], good[1]
            if lo and hi:
                guess = lo[0] - lo[1] * (hi[0] - lo[0]) / (hi[1] - lo[1])
                a, b = sorted((lo[0], hi[0]))
                if not (a + 0.05 * (b - a) < guess < b - 0.05 * (b - a)):
                    guess = 0.5 * (a + b)
            else:
                direction = 1.0 if fu < 0 else -1.0
                if prev is not None and abs(prev[0] - u) > 1e-9 and abs(prev[1] - fu) > 1e-9 \
                        and (prev[1] - fu) / (prev[0] - u) > 0:
                    slope = (prev[1] - fu) / (prev[0] - u)
                else:
                    k = min(n - 1, int(abs(u) + (1e-9 if direction * u >= 0 else -1e-9)))
                    slope = max(1.0, 0.9 * self._capacity(work, stages, max(0, k), direction))
                step = max(-0.6, min(0.6, -fu / slope))
                guess = max(-u_max, min(u_max, u + step))
            # stay inside the range where the load flow solved
            if guess >= fail_up:
                guess = 0.5 * (good[0] + fail_up)
            if guess <= fail_dn:
                guess = 0.5 * (good[0] + fail_dn)
            if abs(guess - good[0]) < 1e-6:
                break
            fg, err, qtg = f(guess, True)
            if fg is None:
                if guess > good[0]:
                    fail_up = guess
                else:
                    fail_dn = guess
                if abs(fail_up - fail_dn) < 1e-4:
                    break
                continue
            prev = (good[0], good[1])
            good = (guess, fg, qtg)
            if abs(fg) <= self.tol_q:
                return True, None, guess, qtg[0], qtg[1], True, runs
            if fg < 0:
                lo = (guess, fg)
            else:
                hi = (guess, fg)
            if not (lo and hi) and abs(guess) >= u_max - 1e-9:
                break   # every device at its limit: the target is out of reach
        if not state['last_ok']:   # put the network back at the best point
            f(good[0], True)
        return True, None, good[0], good[2][0], good[2][1], abs(good[1]) <= self.tol_q, runs

    # ------------------------------------------------------------------ balanced dispatch
    def _set_turbines(self, work, units, t):
        """Spread a total reactive power t over the turbines in proportion to their capability; returns the clipped
        total and the group's range."""
        los, his = [], []
        for i in units:
            lo, hi = self._turb_range(i, float(work.sgen.at[i, 'p_mw']))
            los.append(lo)
            his.append(hi)
        slo, shi = sum(los), sum(his)
        t = min(shi, max(slo, t))
        for i, lo, hi in zip(units, los, his):
            if t >= 0:
                work.sgen.at[i, 'q_mvar'] = t * hi / shi if shi > 1e-9 else 0.0
            else:
                work.sgen.at[i, 'q_mvar'] = t * lo / slo if slo < -1e-9 else 0.0
        return t, slo, shi

    @staticmethod
    def _imbalance(work, info):
        """Reactive power towards the connection point at the onshore end plus the same at the offshore end of the
        group's export cables: zero when the two ends share the cable's charging equally."""
        h, n_on, n_off = 0.0, 0, 0
        for idx, end in info.get('on', []):
            if bool(work.line.at[idx, 'in_service']):
                h -= _num(work.res_line.at[idx, f'q_{end}_mvar'], 0.0)
                n_on += 1
        for idx, end in info.get('off', []):
            if bool(work.line.at[idx, 'in_service']):
                h += _num(work.res_line.at[idx, f'q_{end}_mvar'], 0.0)
                n_off += 1
        return h if (n_on and n_off) else 0.0

    def solve_balanced(self, work, warm, groups, state):
        """The STATCOMs hold the reactive power at the connection point; the turbines of each group share the charging
        of their export cables equally between its two ends, and take what the STATCOMs cannot, with their terminal
        voltage kept within the limits. One damped secant step per load flow for every control variable; a step that
        does not solve is halved. Returns (converged, error, u, q_export, q_target, q_reached, runs)."""
        live = [(sg, lo, hi) for sg, lo, hi in self.stat if bool(work.sgen.at[sg, 'in_service'])]
        has_target = self.mode != 'none'
        u = max(-1.0, min(1.0, float(state.get('u') or 0.0))) if live else 0.0
        t = {g: float((state.get('t') or {}).get(g, 0.0)) for g in groups}
        buses = {g: sorted({int(work.sgen.at[i, 'bus']) for i in info['units']}) for g, info in groups.items()}
        s_u0 = max(1.0, sum(hi - lo for _sg, lo, hi in live) / 2.0)
        tol_h = max(3.0, self.tol_q)
        vlo = {g: -1e9 for g in groups}       # learned bounds of the group's Q that keep its turbines within the
        vhi = {g: 1e9 for g in groups}        # voltage limits
        runs, hist, err, good, halvings = 0, None, None, None, 0
        q = tgt = None
        e_u = 0.0
        restarted = False

        def apply(u_, t_):
            for sg, lo, hi in live:
                work.sgen.at[sg, 'q_mvar'] = u_ * hi if u_ >= 0 else -u_ * lo
            bnd = {}
            for g, info in groups.items():
                t_[g], slo, shi = self._set_turbines(work, info['units'], t_[g])
                bnd[g] = (slo, shi)
            return bnd

        for _k in range(18):
            bounds = apply(u, t)
            ok, err = self._nr(work, warm or runs > 0)
            runs += 1
            if not ok:
                if good is not None and halvings < 4:
                    halvings += 1
                    u = 0.5 * (u + good[0])
                    t = {g: 0.5 * (t[g] + good[1][g]) for g in groups}
                    continue
                if good is None and not restarted and (abs(u) > 1e-9 or any(abs(v) > 1e-9 for v in t.values())):
                    restarted = True
                    u, t = 0.0, {g: 0.0 for g in groups}
                    continue
                if good is None:
                    return False, err, u, None, None, False, runs
                u, t = good[0], dict(good[1])
                apply(u, t)
                ok, err = self._nr(work, True)
                runs += 1
                if not ok:
                    return False, err, u, None, None, False, runs
                _p, q = self._export(work)
                tgt = self._target(_p) if has_target else None
                e_u = (q - tgt) if has_target else 0.0
                break
            halvings = 0
            good = (u, dict(t))
            _p, q = self._export(work)
            tgt = self._target(_p) if has_target else None
            e_u = (q - tgt) if has_target else 0.0
            e_g = {g: self._imbalance(work, info) for g, info in groups.items()}
            vm = {g: min((_num(work.res_bus.at[b_, 'vm_pu'], 1.0) for b_ in bs), default=1.0) for g, bs in buses.items()}
            vx = {g: max((_num(work.res_bus.at[b_, 'vm_pu'], 1.0) for b_ in bs), default=1.0) for g, bs in buses.items()}
            # learn the voltage bounds of each group (about 0.002 pu per Mvar and turbine group as a start)
            for g in groups:
                k_v = 400.0
                if hist and abs(vm[g] - hist['vm'][g]) > 1e-4 and abs(t[g] - hist['t'][g]) > 1e-3:
                    sens = (t[g] - hist['t'][g]) / (vm[g] - hist['vm'][g])
                    if sens > 50.0:
                        k_v = min(5000.0, sens)
                if vm[g] < self.v_floor + 0.001:
                    vlo[g] = max(vlo[g], t[g] + (self.v_floor + 0.004 - vm[g]) * k_v)
                if vx[g] > self.v_ceil - 0.001:
                    vhi[g] = min(vhi[g], t[g] - (vx[g] - self.v_ceil + 0.004) * k_v)
            lim = {g: (max(bounds[g][0], min(vlo[g], bounds[g][1])), min(bounds[g][1], max(vhi[g], bounds[g][0])))
                   for g in groups}
            v_ok = all(self.v_floor <= vm[g] and vx[g] <= self.v_ceil for g in groups)
            settled = {g: abs(e_g[g]) <= tol_h
                       or (e_g[g] > 0 and t[g] <= lim[g][0] + 0.5) or (e_g[g] < 0 and t[g] >= lim[g][1] - 0.5)
                       for g in groups}
            if abs(e_u) <= self.tol_q and all(settled.values()) and v_ok:
                break
            # turbines: balance the cable charging of their group, within the limits
            bal = {}
            for g in groups:
                slope = 2.0
                if hist and abs(t[g] - hist['t'][g]) > 1e-6:
                    sl = (e_g[g] - hist['e_g'][g]) / (t[g] - hist['t'][g])
                    if sl > 0.3:
                        slope = sl
                cap = max(10.0, 0.1 * (bounds[g][1] - bounds[g][0]))
                step = max(-cap, min(cap, -e_g[g] / slope))
                bal[g] = min(lim[g][1], max(lim[g][0], t[g] + step))
            dt = sum(bal[g] - t[g] for g in groups)
            # STATCOMs: hold the connection point, allowing for the turbines' move
            new_u, short = u, (e_u + dt) if has_target else 0.0
            if has_target and live:
                s_u = s_u0
                if hist and abs(u - hist['u']) > 1e-9:
                    sl = (e_u - hist['e_u'] - (sum(t.values()) - sum(hist['t'].values()))) / (u - hist['u'])
                    if sl > 1.0:
                        s_u = sl
                want = u - (e_u + dt) / s_u
                reach = max(-1.0, min(1.0, want))
                short = (e_u + dt) + s_u * (reach - u)      # what the STATCOMs cannot take at their ratings
                new_u = u + max(-0.4, min(0.4, reach - u))
            new_t = dict(bal)
            if has_target and abs(short) > self.tol_q:
                room = {g: (lim[g][1] - bal[g]) if short < 0 else (bal[g] - lim[g][0]) for g in groups}
                total = sum(max(0.0, r) for r in room.values())
                if total > 1e-9:
                    take = max(-total, min(total, short))
                    for g in groups:
                        cap = max(10.0, 0.1 * (bounds[g][1] - bounds[g][0]))
                        mv = max(-cap, min(cap, take * max(0.0, room[g]) / total))
                        new_t[g] = min(lim[g][1], max(lim[g][0], bal[g] - mv))
            hist = {'u': u, 'e_u': e_u, 't': dict(t), 'e_g': dict(e_g), 'vm': dict(vm)}
            if abs(new_u - u) < 1e-6 and all(abs(new_t[g] - t[g]) < 0.05 for g in groups):
                break   # every device at its limit
            u, t = new_u, new_t
        state['u'], state['t'] = u, dict(t)
        reached = (not has_target) or abs(e_u) <= self.tol_q
        return True, None, u, q, tgt, reached, runs


def unit_groups(net, zu, units):
    """Turbines that can be curtailed apart: the ones behind each offshore substation transformer, joined when
    their collection systems are connected. Returns ({sgen index: group}, {group: label})."""
    import networkx as nx
    g = _graph(net).copy()
    g.remove_nodes_from([b for b in zu.buses if b in g])
    comp_of = {}
    for n, comp in enumerate(nx.connected_components(g)):
        for b in comp:
            comp_of[b] = n
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    sm_of = {}
    for table, idx, hv in zu.sm_trafos:
        comps = sorted({comp_of[b] for b in _trafo_buses(net, table, idx) if b in comp_of})
        for c in comps[1:]:
            parent[find(c)] = find(comps[0])
        for c in comps:
            sm_of.setdefault(c, set()).add(hv)
    member = {}
    for idx, bus, _p in units:
        c = comp_of.get(bus)
        member[idx] = find(c) if c is not None else -1
    labels, hv_of = {}, {}
    for grp in sorted(set(member.values())):
        hvs = sorted({h for c, hs in sm_of.items() if find(c) == grp for h in hs})
        hv_of[grp] = set(hvs)
        labels[grp] = ', '.join(_bus_label(net, h) for h in hvs) if hvs else 'turbines'
    return member, labels, hv_of


def group_paths(net, zu, hv_of):
    """Elements and buses of the export system that only the turbines of one group use: {group: (elements, buses)}.
    Used to raise first the groups that the limiting element does not carry."""
    import networkx as nx
    sub = _graph(net).subgraph(zu.buses)
    paths = {}
    for g, hvs in hv_of.items():
        els, bs = set(), set()
        for h in hvs:
            try:
                path = nx.shortest_path(sub, h, zu.poc)
            except Exception:  # noqa: BLE001 - no path: nothing owned
                continue
            bs |= set(path)
            for a, b in zip(path, path[1:]):
                for k in (sub.get_edge_data(a, b) or {}):
                    if isinstance(k, tuple):
                        els.add((k[0], int(k[1])))
        paths[g] = (els, bs)
    own = {}
    for g, (els, bs) in paths.items():
        oe, ob = set(), set()
        for h, (e2, b2) in paths.items():
            if h != g:
                oe |= e2
                ob |= b2
        own[g] = (els - oe, bs - ob)
    return own


class _Evaluator:
    """Largest output the export system carries with a device out.

    All turbines are first curtailed together; then the turbines behind each offshore substation are raised on
    their own as far as the export system allows, so an outage on one export circuit does not hold back the others.
    """

    def __init__(self, net, zu, solver, unit_p, groups, limits, progress=None, cancel=None, own=None):
        self.net = net
        self.zu = zu
        self.solver = solver
        self.unit_p = unit_p                  # sgen index -> MW at 100 % of the connection capacity
        self.groups = groups                  # sgen index -> group id
        self.own = own or {}                  # group -> (elements, buses) only that group uses
        self.relief = bool(limits.get('relief', True))
        self.q_band = float(limits.get('q_band', 1e9))
        solver.v_floor, solver.v_ceil = limits['vmin'], limits['vmax']
        self.pairs = {}                       # group -> ends of its export cables for the charging balance
        self.live_groups = {}
        self.state = {}
        self.t_hint = {}
        self.q_hits = 0                       # operating points that missed the reactive power target
        self.lim_line = limits['loading_lines']
        self.lim_trafo = limits['loading_trafos']
        self.vmin, self.vmax = limits['vmin'], limits['vmax']
        self.tol = limits['tol_mw']
        self.progress = progress
        self.cancel = cancel
        self.cache = {}
        self.runs = 0
        self.lfs = 0
        self.u_hint = 0.0

    # ------------------------------------------------------------------ one operating point
    def _solve(self, work, sig, svec, warm):
        key = (sig, tuple(sorted((g, round(s, 6)) for g, s in svec.items())))
        if key in self.cache:
            return self.cache[key]
        if self.cancel is not None and self.cancel.is_set():
            raise _StudyError('Stopped by user')
        for idx, p in self.unit_p.items():
            if bool(work.sgen.at[idx, 'in_service']):
                work.sgen.at[idx, 'p_mw'] = p * svec.get(self.groups.get(idx), 0.0)
        if self.relief:
            ok, err, u, q, qt, reached, runs = self.solver.solve_balanced(work, warm, self.live_groups, self.state)
        else:
            ok, err, u, q, qt, reached, runs = self.solver.solve(work, warm, self.u_hint)
        self.runs += runs
        self.lfs += 1
        out = {'svec': dict(svec), 'conv': ok, 'error': err, 'q_export': q, 'q_target': qt, 'q_reached': reached,
               'u': u}
        if ok:
            out.update(self._check(work, out))
            out['turbine_q'] = self._turbine_q(work)
        else:
            out.update({'ok': False, 'thermal_only': False, 'max_loading': None, 'max_ratio': None, 'worst': None,
                        'vm_min': None,
                        'vm_max': None, 'flows': [], 'p_poc_mw': None,
                        'violation': f'the load flow did not solve ({str(err)[:160]})'})
        self.cache[key] = out
        return out

    def _check(self, work, sol=None):
        net, zu = work, self.zu
        # the element nearest its own limit: lines and transformers have their own loading limits
        worst, worst_val, worst_ratio, worst_lim = None, -1.0, -1.0, None
        lines = [i for i in zu.lines if bool(net.line.at[i, 'in_service'])]
        for i in lines:
            v = _num(net.res_line.at[i, 'loading_percent'], float('nan'))
            if math.isfinite(v) and v / self.lim_line > worst_ratio:
                worst, worst_val, worst_ratio, worst_lim = ('line', i), v, v / self.lim_line, self.lim_line
        for table, i in zu.sl_trafos:
            if not bool(net[table].at[i, 'in_service']):
                continue
            v = _num(net['res_' + table].at[i, 'loading_percent'], float('nan'))
            if math.isfinite(v) and v / self.lim_trafo > worst_ratio:
                worst, worst_val, worst_ratio, worst_lim = (table, i), v, v / self.lim_trafo, self.lim_trafo
        vm = []
        check = set(zu.corridor)
        for info in self.live_groups.values():
            for i in info['units']:
                check.add(int(net.sgen.at[i, 'bus']))
        for b in check:
            if bool(net.bus.at[b, 'in_service']):
                v = _num(net.res_bus.at[b, 'vm_pu'], float('nan'))
                if math.isfinite(v):
                    vm.append((v, b))
        vmin = min(vm) if vm else (None, None)
        vmax = max(vm) if vm else (None, None)
        thermal = worst_ratio > 1.0 + 1e-8
        v_low = vmin[0] is not None and vmin[0] < self.vmin - 5e-4
        v_high = vmax[0] is not None and vmax[0] > self.vmax + 5e-4
        q_off = False
        if sol and sol.get('q_target') is not None and sol.get('q_export') is not None:
            q_off = abs(float(sol['q_export']) - float(sol['q_target'])) > self.q_band
            self.q_hits += int(q_off)
        parts = []
        if q_off:
            parts.append(f'the reactive power at the connection point stays at {float(sol["q_export"]):.0f} Mvar '
                         f'(target {float(sol["q_target"]):.0f} Mvar)')
        if thermal:
            parts.append(f'{_el_label(self.net, worst[0], worst[1])} loaded {worst_val:.1f} % (limit {worst_lim:g} %)')
        if v_low:
            parts.append(f'{_bus_label(self.net, vmin[1])} at {vmin[0]:.3f} pu')
        if v_high:
            parts.append(f'{_bus_label(self.net, vmax[1])} at {vmax[0]:.3f} pu')
        flows = []
        for i in lines:
            if abs(_num(net.res_line.at[i, 'p_from_mw'], 0.0)) > 0.5:
                flows.append(('line', i))
        for table, i in zu.sl_trafos:
            if bool(net[table].at[i, 'in_service']):
                flows.append((table, i))
        p_exp, _q = self.solver._export(work)
        v_bus = vmin[1] if v_low else (vmax[1] if v_high else None)
        return {'ok': not (thermal or v_low or v_high or q_off), 'thermal_only': thermal and not (v_low or v_high or q_off),
                'worst_el': (worst[0], int(worst[1])) if (thermal and worst) else None, 'v_bus': v_bus,
                'max_loading': worst_val if worst_val >= 0 else None,
                'max_ratio': worst_ratio if worst_ratio >= 0 else None,
                'loading_limit': worst_lim,
                'worst': _el_label(self.net, worst[0], worst[1]) if worst else None,
                'vm_min': vmin[0], 'vm_max': vmax[0], 'violation': ', '.join(parts), 'flows': flows,
                'p_poc_mw': p_exp}

    # ------------------------------------------------------------------ searches
    def _search(self, work, sig, make, lo, lo_r, hi, hi_r, tol, budget):
        """Largest x in [lo, hi] that passes; make(x) gives the group scales, lo passes and hi fails."""
        while (hi - lo) > tol and budget() > 0:
            mid = 0.5 * (lo + hi)
            if lo_r.get('max_ratio') and hi_r.get('max_ratio') and hi_r.get('conv') and hi_r.get('thermal_only') \
                    and hi_r['max_ratio'] > lo_r['max_ratio'] + 1e-11:
                guess = lo + (1.0 - lo_r['max_ratio']) * (hi - lo) / (hi_r['max_ratio'] - lo_r['max_ratio'])
                span = hi - lo
                mid = min(max(guess, lo + 0.1 * span), hi - 0.1 * span) if span > 2 * tol else 0.5 * (lo + hi)
            r = self._solve(work, sig, make(mid), True)
            if r['ok']:
                lo, lo_r = mid, r
            else:
                hi, hi_r = mid, r
        return lo, lo_r, hi, hi_r

    def _turbine_q(self, work):
        tq = {}
        for i, g in self.groups.items():
            if bool(work.sgen.at[i, 'in_service']):
                tq[g] = tq.get(g, 0.0) + _num(work.sgen.at[i, 'q_mvar'], 0.0)
        return tq

    def _owners(self, r):
        """Groups whose own export path holds the element that limited the operating point r."""
        el, vb = r.get('worst_el'), r.get('v_bus')
        return {g for g, (els, bs) in self.own.items() if (el is not None and el in els) or (vb is not None and vb in bs)}

    def set_pairs(self, chains, hv_of):
        """Ends of each group's export cables: (line, end) at the onshore end and at the offshore substation."""
        for ch in chains:
            if ch.get('kind') != 'export' or not ch.get('lines'):
                continue
            g = next((gg for gg, hvs in hv_of.items() if ch['b'] in hvs), None)
            if g is None:
                continue
            first, last = ch['lines'][0], ch['lines'][-1]
            end_a = 'from' if int(self.net.line.at[first, 'from_bus']) == ch['a'] else 'to'
            end_b = 'from' if int(self.net.line.at[last, 'from_bus']) == ch['b'] else 'to'
            pr = self.pairs.setdefault(g, {'on': [], 'off': []})
            pr['on'].append((first, end_a))
            pr['off'].append((last, end_b))

    def evaluate(self, outage):
        work = copy.deepcopy(self.net)
        _apply(work, outage.items)
        for ssc_idx, sg in self.solver.helpers.items():
            if any(t == 'ssc' and i == ssc_idx for t, i, _h in outage.items):
                work.sgen.at[sg, 'in_service'] = False
        live = _deenergise(work, self.zu.poc)
        p_grp = {}
        for idx, p in self.unit_p.items():
            if bool(work.sgen.at[idx, 'in_service']):
                g = self.groups.get(idx)
                p_grp[g] = p_grp.get(g, 0.0) + p
        p_conn = sum(p_grp.values())
        lost = sum(self.unit_p.values()) - p_conn
        res = {'p_conn_mw': p_conn, 'lost_mw': lost, 'runs': 0, 'live_buses': len(live), 'groups': {}}
        if p_conn <= 1e-6:
            res.update({'p_max_mw': 0.0, 'status': 'lost', 'detail': 'no turbine stays connected to the connection point',
                        'final': None})
            return res
        sig = _signature(work)
        before = self.lfs
        cap = MAX_RUNS_PER_CASE if len(p_grp) <= 1 else 8 + 12 * len(p_grp)
        self.live_groups = {}
        for idx, g in self.groups.items():
            if bool(work.sgen.at[idx, 'in_service']):
                info = self.live_groups.setdefault(g, {'units': [], **self.pairs.get(g, {'on': [], 'off': []})})
                info['units'].append(idx)
        self.state = {'u': self.u_hint, 't': dict(self.t_hint)}

        def budget():
            return cap - (self.lfs - before)

        def uniform(s):
            return {g: s for g in p_grp}

        first = self._solve(work, sig, uniform(1.0), False)
        if first['ok']:
            res.update({'p_max_mw': p_conn, 'status': 'full', 'detail': '', 'final': first,
                        'groups': {g: 1.0 for g in p_grp}, 'group_mw': {g: (p, p) for g, p in p_grp.items()}})
            res['runs'] = self.lfs - before
            return res
        # all turbines together (coarse when the groups are refined one by one afterwards)
        tol_s = max(1e-4, self.tol / p_conn)
        if len(p_grp) > 1:
            tol_s = max(tol_s, 0.03)
        hi, hi_r, lo, lo_r = 1.0, first, None, None
        trials = []
        if first['conv'] and first['thermal_only'] and first['max_ratio']:
            trials.append(min(0.999, 1.0 / first['max_ratio'] * 0.999))
        trials += [0.75, 0.5, 0.25, 0.0]
        seen = set()
        for s in trials:
            s = round(max(0.0, min(s, hi - 1e-6)), 6)
            if s in seen or s >= hi:
                continue
            seen.add(s)
            r = self._solve(work, sig, uniform(s), True)
            if r['ok']:
                lo, lo_r = s, r
                break
            hi, hi_r = s, r
            if budget() <= 0:
                break
        if lo is None:
            res.update({'p_max_mw': 0.0, 'status': 'blocked', 'final': hi_r,
                        'detail': f'even with no export: {hi_r.get("violation") or "the load flow did not solve"}'})
            res['runs'] = self.lfs - before
            return res
        lo, lo_r, hi, hi_r = self._search(work, sig, uniform, lo, lo_r, hi, hi_r, tol_s, budget)
        svec = uniform(lo)
        best_r, limit_r = lo_r, hi_r
        # then each offshore substation on its own
        if len(p_grp) > 1:
            held = self._owners(limit_r)
            order = sorted(p_grp, key=lambda k: (k in held, -p_grp[k], str(k)))
            for sweep in range(2):            # a second sweep gives back what a later group freed
                raised = False
                for g in order:
                    if svec[g] >= 1.0 - 1e-9 or budget() <= 0:
                        continue

                    def one(x, g=g, base=dict(svec)):
                        v = dict(base)
                        v[g] = x
                        return v

                    r1 = self._solve(work, sig, one(1.0), True)
                    if r1['ok']:
                        svec, best_r, raised = one(1.0), r1, True
                        continue
                    g_lo, g_r, _h, g_hr = self._search(work, sig, one, svec[g], best_r, 1.0, r1,
                                                       max(1e-4, self.tol / p_grp[g]), budget)
                    if g_lo > svec[g] + max(1e-4, self.tol / p_grp[g]):
                        raised = True
                    if g_lo > svec[g] + 1e-9:
                        svec, best_r = one(g_lo), g_r
                    limit_r = g_hr
                if not raised:
                    break
        p_max = sum(p_grp[g] * svec[g] for g in p_grp)
        res['group_mw'] = {g: (p_grp[g], p_grp[g] * svec[g]) for g in p_grp}
        res.update({'p_max_mw': p_max, 'status': 'curtailed', 'final': best_r, 'groups': svec,
                    'detail': f'at higher output: {limit_r.get("violation") or "the load flow did not solve"}'})
        res['runs'] = self.lfs - before
        return res


def _units(net, params):
    df = _table(net, 'sgen')
    if df is None:
        raise _StudyError('The diagram has no Static Generators or Wind Turbines, so there is no wind farm to export. '
                          'Add the turbines and try again.')
    rows = []
    for idx in df.index:
        if not bool(df.at[idx, 'in_service']):
            continue
        p = abs(_num(df.at[idx, 'p_mw'], 0.0))
        s = abs(_num(df.at[idx, 'sn_mva'], 0.0)) if 'sn_mva' in df.columns else 0.0
        rows.append((int(idx), int(df.at[idx, 'bus']), p if p > 0 else s))
    if not rows or sum(r[2] for r in rows) <= 0:
        raise _StudyError('The turbines have no rated power. Enter P in the Static Generator dialogs.')
    return rows


def _study(in_data, x, progress=None, cancel=None):
    import pandapower as pp
    import pandapower_electrisim as pe

    t_start = time.time()
    params = in_data[x]
    f0 = 60.0 if abs(_num(params.get('frequency'), 50.0) - 60.0) < 1 else 50.0
    ds = str(params.get('data_set') or '').strip().lower()
    data_set = 'cigre' if ds.startswith('cigre') else ('lowest' if ds.startswith('low') else 'tso')
    basis = 'connection' if str(params.get('cdf_basis') or '').strip().lower().startswith('conn') else 'capability'
    warnings, notes = [], []

    def say(msg):
        if progress:
            progress(msg)

    say('Building the network model...')
    with contextlib.redirect_stdout(io.StringIO()):
        net = pp.create_empty_network(f_hz=f0)
        busbars = pe.create_busbars(in_data, net)
        pe.create_other_elements(in_data, net, x, busbars)
    names = dict(getattr(net, 'user_friendly_names', None) or {})
    for el in in_data.values():
        if isinstance(el, dict) and el.get('name') and el.get('userFriendlyName'):
            names.setdefault(str(el['name']), str(el['userFriendlyName']))
    net.user_friendly_names = names
    not_ready = pe.network_not_ready_message(net, 'Export system availability', needs='source')
    if not_ready:
        raise _StudyError(not_ready)
    if not len(net.ext_grid):
        raise _StudyError('Export system availability needs an External Grid at the connection point.')

    poc_ref = params.get('poc_bus_id')
    poc = _resolve_bus(net, poc_ref)
    poc_source = 'chosen in the dialog'
    if poc is None and poc_ref is not None and str(poc_ref).strip() not in ('', 'auto'):
        raise _StudyError(f'The connection point chosen in the dialog ({poc_ref}) is not a bus of this diagram. '
                          'Choose it again.')
    if poc is None:
        poc, poc_source = _default_poc(net, in_data)
    if poc is None:
        raise _StudyError('Choose the connection point (bus) in the dialog.')

    units = _units(net, params)
    kv_in = params.get('export_kv', params.get('zu_min_kv'))
    kv_auto = kv_in is None or str(kv_in).strip().lower() in ('', 'auto', 'none', 'nan', 'null')
    zu_min = ZU_MIN_KV if kv_auto else max(30.0, _num(kv_in, ZU_MIN_KV))
    zu = find_export_system(net, poc, [u[1] for u in units], zu_min)
    notes += zu.notes
    sm_kvs = sorted({_kv(net, b) for _t, _i, b in zu.sm_trafos})
    export_kv = sm_kvs[0] if sm_kvs else zu_min
    hv_txt = '/'.join(str(v) for v in sm_kvs)
    export_kv_note = (f'the high-voltage side of the offshore substation transformers ({hv_txt} kV), the first transformers '
                      f'that step the turbines up to {ZU_MIN_KV:g} kV or more on the way to the connection point'
                      if kv_auto else
                      f'entered in the dialog ({zu_min:g} kV): the offshore substation transformers step up to {hv_txt} kV')

    # turbines that reach the connection point
    import networkx as nx
    reach = nx.node_connected_component(_graph(net), poc)
    units = [u for u in units if u[1] in reach]
    installed = sum(u[2] for u in units)
    conn = _num(params.get('connection_mw'), 0.0)
    if conn <= 0:
        conn = installed
        conn_source = 'the installed power of the turbines in the diagram'
    else:
        conn_source = 'entered in the dialog'
    p_ref = min(conn, installed)
    if installed < conn - 1e-6:
        warnings.append(f'The turbines in the diagram give {installed:.1f} MW, less than the connection capacity of '
                        f'{conn:.1f} MW, so the study runs them at {installed:.1f} MW.')
    scale = p_ref / installed
    unit_p = {u[0]: u[2] * scale for u in units}
    for idx, p in unit_p.items():
        net.sgen.at[idx, 'p_mw'] = p
    groups, group_labels, group_hv = unit_groups(net, zu, units)

    # protection zones and their kinds
    for n, ch in enumerate(zu.chains):
        ch['kind'] = _chain_kind(zu, ch)
        if ch['kind'] == 'export':
            _orient(net, zu, ch)
        ch['parallel'] = min(int(_num(net.line.at[i, 'parallel'], 1)) for i in ch['lines'])
        ch['km'] = sum(float(net.line.at[i, 'length_km']) for i in ch['lines'])
    for b, role in list(zu.subs.items()):
        if role == 'sub':
            sea = False
            for ch in zu.chains:
                if b in (ch['a'], ch['b']) and ch['kind'] == 'export':
                    sites, _named = _sites(net, ch, None)
                    pos = 0 if ch['a'] == b else len(ch['lines']) - 1
                    s = sites[pos]
                    sea = sea or s == 'sea'
            zu.subs[b] = 'off' if sea else 'on'
    exports = [ch for ch in zu.chains if ch['kind'] == 'export']
    ppsl = [ch for ch in zu.chains if ch['kind'] == 'ppsl']
    n_export = sum(ch['parallel'] for ch in exports)
    multi = n_export >= 2
    k_e, k_p = 0, 0
    for ch in zu.chains:
        if ch['kind'] == 'export':
            k_e += 1
            ch['label'] = f'Export cable {k_e}'
        elif ch['kind'] == 'ppsl':
            k_p += 1
            ch['label'] = f'PP–SL connection {k_p}'
        else:
            ch['label'] = f'Interlink {_bus_label(net, ch["a"])} – {_bus_label(net, ch["b"])}'
        ch['span'] = f'{_bus_label(net, ch["a"])} – {_bus_label(net, ch["b"])}'
    if not exports:
        warnings.append('No export cable between the onshore and the offshore substation was found, so criterion 2 '
                        'has no export cable line to add back.')
    if not any(_site(net, i) for ch in exports for i in ch['lines']) and exports \
            and not str(params.get('onshore_km') or '').strip():
        warnings.append('No export cable section is named onshore or offshore, so all export cable sections are taken '
                        'as offshore. Put "onshore" or "offshore" in the line names, or enter the onshore length in the dialog.')

    # ------------------------------------------------------------------ outages
    outages = {}

    def outage(gid, label, kind, items, cells=None):
        if gid not in outages:
            outages[gid] = _Outage(gid, label, kind, items, cells)
        return gid

    def chain_outage(ch):
        how = 'par' if ch['parallel'] > 1 else 'oos'
        cells = [c for c in (_cell(net, 'line', i) for i in ch['lines']) if c]
        label = ch['label'] + (' (one circuit)' if ch['parallel'] > 1 else '') + f' – {ch["span"]}'
        return outage(f'chain:{ch["lines"][0]}', label, 'circuit', [('line', i, how) for i in ch['lines']], cells)

    def element_outage(table, idx, kind_label, sm=False):
        par = int(_num(net[table].at[idx, 'parallel'], 1)) if 'parallel' in net[table].columns else 1
        how = 'par' if par > 1 else 'oos'
        label = f'{kind_label} {_el_label(net, table, idx)}' + (' (one unit)' if par > 1 else '')
        return outage(f'{table}:{idx}', label.strip(), 'smtrafo' if sm else table, [(table, idx, how)],
                      [c for c in [_cell(net, table, idx)] if c])

    def bus_outage(b):
        return outage(f'bus:{b}', f'Busbar {_bus_label(net, b)}', 'bus', [('bus', b, 'oos')],
                      [c for c in [_cell(net, 'bus', b)] if c])

    # ------------------------------------------------------------------ devices
    sl_bus = params.get('sl_busbar') or 'single'
    sm_bus = params.get('sm_busbar') or 'single'
    systems = {'sl': 2 if str(sl_bus).startswith('double') else 1, 'sm': 2 if str(sm_bus).startswith('double') else 1}
    # the lower voltage of the onshore substation, where it has other busbars than the grid side
    systems['sl_lv'] = 2 if str(params.get('sl_lv_busbar') or sl_bus).startswith('double') else 1
    devices = []   # dicts: key, kv, count, group, comment

    def device(key, kv, count, gid, comment, cdf_zero=False):
        devices.append({'key': key, 'kv': kv, 'count': count, 'group': gid, 'comment': comment,
                        'cdf_zero': cdf_zero})

    chain_rows = []
    for ch in zu.chains:
        gid = chain_outage(ch)
        dev = chain_devices(net, zu, ch, params)
        kv = _kv(net, ch['a'])
        for key, (cnt, why) in dev.items():
            device(key, kv, cnt * ch['parallel'], gid,
                   f'{ch["label"]}: ' + '; '.join(why) + (f' (x {ch["parallel"]} circuits)' if ch['parallel'] > 1 else ''))
        chain_rows.append({
            'label': ch['label'], 'kind': ch['kind'], 'span': ch['span'], 'parallel': ch['parallel'],
            'km': _r(ch['km'], 3),
            'lines': [{'name': _el_label(net, 'line', i), 'km': _r(float(net.line.at[i, 'length_km']), 3),
                       'site': (_sites(net, ch, None)[0][p] if ch['kind'] == 'export' else ch['kind']),
                       'type': _line_kind(net, i), 'max_i_ka': _r(_num(net.line.at[i, 'max_i_ka'], 0.0), 3),
                       'cell_id': _cell(net, 'line', i)} for p, i in enumerate(ch['lines'])],
            'devices': {k: _r(v[0] * ch['parallel'], 3) for k, v in dev.items()},
            'outage': gid})

    for table, idx in zu.sl_trafos:
        gid = element_outage(table, idx, 'Transformer')
        par = int(_num(net[table].at[idx, 'parallel'], 1)) if 'parallel' in net[table].columns else 1
        kvs = '/'.join(str(_kv(net, b)) for b in _trafo_buses(net, table, idx))
        device('sl_trafo', kvs, par, gid, f'{_el_label(net, table, idx)} ({kvs} kV)')
        if table != 'trafo3w':
            continue
        # the MV winding (a tertiary feeding the auxiliary supply, say) has its own circuit breaker: it sits in the
        # transformer's protection zone, so its failure takes the transformer out
        for wb in _trafo_buses(net, table, idx):
            if wb in zu.corridor or float(net.bus.vn_kv.at[wb]) >= zu_min - 1e-6:
                continue
            if not [a for a in _attached(net, wb) if a != (table, idx)]:
                continue
            device('sl_mv_cb', _kv(net, wb), par, gid,
                   f'{_el_label(net, table, idx)}: circuit breaker of its {_kv(net, wb)} kV winding at {_bus_label(net, wb)} '
                   '(in the transformer\'s protection zone: a failure takes the transformer out)')
    for table, idx, b in zu.sm_trafos:
        element_outage(table, idx, 'Offshore substation transformer', sm=True)

    reactive = []
    for table, key_on, key_off in (('shunt', 'sl_reactor', 'sm_reactor'), ('ssc', 'statcom', 'statcom'),
                                   ('svc', 'svc', 'svc')):
        df = _table(net, table)
        if df is None:
            continue
        for idx in df.index:
            if not bool(df.at[idx, 'in_service']):
                continue
            b = int(df.at[idx, 'bus'])
            if b not in zu.corridor or b == zu.poc:
                continue
            offshore = zu.subs.get(b) in ('sm', 'off')
            key = key_off if offshore else key_on
            label = {'shunt': 'Shunt reactor', 'ssc': 'STATCOM', 'svc': 'SVC'}[table]
            if table == 'shunt' and _num(df.at[idx, 'q_mvar'], 0.0) < 0:
                key, label = 'capacitor', 'Shunt capacitor'
            gid = element_outage(table, idx, label)
            device(key, _kv(net, b), 1, gid, f'{_el_label(net, table, idx)} at {_bus_label(net, b)}')
            if table == 'ssc':
                device('statcom_trafo', _kv(net, b), 1, gid,
                       f'coupling transformer of {_el_label(net, table, idx)} (part of the STATCOM element: a failure takes '
                       'the STATCOM out)')
            reactive.append((table, idx))

    # switchgear and circuit breakers at each substation of the export system
    substations = []
    bays_by_bus = {}
    for b in sorted(set(zu.subs) | {zu.poc}):
        role = 'poc' if b == zu.poc else zu.subs[b]
        offshore = role in ('sm', 'off')
        bays = []
        for ch in zu.chains:
            for end in ('a', 'b'):
                if ch[end] == b:
                    bays.append((f'{ch["label"]}', chain_outage(ch), ch['parallel']))
        for table, idx in _attached(net, b):
            if table in ('trafo', 'trafo3w'):
                sm = any(t == table and i == idx for t, i, _b in zu.sm_trafos)
                is_sl = (table, idx) in zu.sl_trafos
                par = int(_num(net[table].at[idx, 'parallel'], 1)) if 'parallel' in net[table].columns else 1
                if sm or is_sl:
                    gid = element_outage(table, idx, 'Offshore substation transformer' if sm else 'Transformer', sm=sm)
                else:
                    gid = element_outage(table, idx, 'Transformer')
                bays.append((f'Transformer {_el_label(net, table, idx)}', gid, par))
            elif table in ('shunt', 'ssc', 'svc'):
                label = {'shunt': 'Shunt reactor', 'ssc': 'STATCOM', 'svc': 'SVC'}[table]
                bays.append((f'{label} {_el_label(net, table, idx)}', element_outage(table, idx, label), 1))
            elif table in ('load', 'sgen', 'gen', 'storage', 'motor'):
                bays.append((f'{_el_label(net, table, idx)} (auxiliary)', None, 1))
            elif table == 'switch':
                other = int(net.switch.at[idx, 'element']) if int(net.switch.at[idx, 'bus']) == b else int(net.switch.at[idx, 'bus'])
                if other > b:     # count a bus coupler once
                    gid = outage(f'switch:{idx}', f'Bus coupler {_el_label(net, "switch", idx)}', 'switch',
                                 [('switch', idx, 'open')])
                    bays.append((f'Bus coupler {_el_label(net, "switch", idx)}', gid, 1))
        bays_by_bus[b] = bays
        kv = _kv(net, b)
        if role == 'poc':
            # the TSO's substation: its busbar, bays and circuit breakers are not part of the export system
            substations.append({'bus': _bus_label(net, b), 'cell_id': _cell(net, 'bus', b), 'kv': kv,
                                'role': role, 'bays': [x[0] for x in bays], 'systems': 1, 'counted': False})
            continue
        if offshore:
            sw_key, cb_key = 'sm_switchgear', 'sm_cb'
        elif role == 'sl_hv' or (zu.sl_hv and float(net.bus.vn_kv.at[b]) >= max(float(net.bus.vn_kv.at[h]) for h in zu.sl_hv) - 1e-6):
            sw_key, cb_key = 'sl_hv_switchgear', 'sl_hv_cb'
        else:
            sw_key, cb_key = 'sl_lv_switchgear', 'sl_lv_cb'
        nsys = systems['sm' if offshore else 'sl_lv' if sw_key == 'sl_lv_switchgear' else 'sl']
        if nsys == 1:
            device(sw_key, kv, 1, bus_outage(b), f'busbar {_bus_label(net, b)}')
        else:
            device(sw_key, kv, 2, None, f'busbar {_bus_label(net, b)}, double busbar: the bays move to the '
                   'healthy busbar system, so a busbar outage does not limit the export', cdf_zero=True)
        for label, gid, par in bays:
            device(cb_key, kv, par, gid, f'{label} bay at {_bus_label(net, b)}', cdf_zero=gid is None)
            if offshore:
                device(sw_key, kv, par, gid, f'{label} bay at {_bus_label(net, b)}', cdf_zero=gid is None)
        substations.append({'bus': _bus_label(net, b), 'cell_id': _cell(net, 'bus', b), 'kv': kv,
                            'role': role, 'bays': [x[0] for x in bays], 'systems': nsys, 'counted': True})

    # ------------------------------------------------------------------ load flows
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            pe.apply_load_flow_dialog_settings(net, params)
        except Exception:  # noqa: BLE001
            pass
    solver = _QSolver(net, zu, in_data, params, unit_p, notes)
    q_mode = solver.mode
    q_rule = {'zero': 'Q = 0 at the connection point', 'value': f'Q = {solver.q_value:g} Mvar at the connection point',
              'psc': solver.psc['label'] if solver.psc else 'Q = 0 at the connection point',
              'none': 'no reactive power control (STATCOMs and turbines as set in the diagram)'}[q_mode]
    legacy = params.get('max_loading_percent')

    def loading_limit(name, default):
        v = params.get(name)
        if v is None or str(v).strip() == '':
            v = legacy if legacy is not None and str(legacy).strip() != '' else default
        return max(1.0, _num(v, default))

    lim_lines, lim_trafos = loading_limit('max_loading_lines', 100.0), loading_limit('max_loading_trafos', 130.0)
    limits = {'loading': lim_lines, 'loading_lines': lim_lines, 'loading_trafos': lim_trafos,
              'vmin': _num(params.get('v_min_pu'), 0.9), 'vmax': _num(params.get('v_max_pu'), 1.1),
              'tol_mw': max(0.5, 0.005 * p_ref), 'relief': _flag(params.get('turbine_q_relief'), True),
              'q_band': max(2.0 * solver.tol_q, _num(params.get('q_band_mvar'), 0.05 * p_ref))}
    ev = _Evaluator(net, zu, solver, unit_p, groups, limits, progress, cancel, own=group_paths(net, zu, group_hv))
    ev.set_pairs(zu.chains, group_hv)

    say('Load flow with all devices in service...')
    intact = _Outage('intact', 'All devices in service', 'intact', [])
    ev.q_hits = 0
    intact.result = ev.evaluate(intact)
    q_relaxed = False
    if intact.result['status'] != 'full' and ev.q_hits and math.isfinite(ev.q_band) and solver.mode != 'none':
        # the reactive power target may be what holds the intact system back: compare without it
        band, ev.q_band, ev.cache = ev.q_band, float('inf'), {}
        free = ev.evaluate(intact)
        if free['p_max_mw'] > intact.result['p_max_mw'] + max(limits['tol_mw'], 0.01 * p_ref):
            q_relaxed = True
            fin = free.get('final') or {}
            q_at = fin.get('q_export')
            q_tg = fin.get('q_target')
            at = f' (it stays at {q_at:.0f} Mvar against {q_tg:.0f} Mvar)' if q_at is not None and q_tg is not None else ''
            warnings.append(
                f'With all devices in service the reactive power at the connection point cannot be held within '
                f'±{band:.1f} Mvar of the target{at}. The study does not use the reactive power target as a condition: the '
                'STATCOMs and turbines hold it as close to the target as they can, and only the loading and voltage '
                'limits decide. Check the reactive power compensation of the design.')
            intact.result = free
        else:
            ev.q_band, ev.cache = band, {}
    p_intact = intact.result['p_max_mw']
    limits['q_condition'] = not q_relaxed
    if intact.result.get('final') and intact.result['final'].get('u') is not None:
        ev.u_hint = intact.result['final']['u']
    ev.t_hint = dict(ev.state.get('t') or {})
    if intact.result['status'] != 'full':
        if basis == 'connection':
            warnings.append(f'With all devices in service the export system carries {p_intact:.1f} MW of {p_ref:.1f} MW '
                            f'({intact.result.get("detail") or ""}). The CDF is measured against the connection capacity, '
                            f'so every outage, even one that costs no export, counts a CDF of at least '
                            f'{max(0.0, 1.0 - p_intact / p_ref):.3f}. Check the ratings and the reactive power at the '
                            'connection point.')
        else:
            warnings.append(f'With all devices in service the export system carries {p_intact:.1f} MW of {p_ref:.1f} MW '
                            f'({intact.result.get("detail") or ""}). Each CDF is the share of that capability an outage '
                            'takes away; check the ratings and the reactive power at the connection point, or measure '
                            'the CDF against the connection capacity (dialog) as the TSO procedure states.')
    used = {d['group'] for d in devices if d['group']}
    todo = [o for gid, o in outages.items() if gid in used]
    for n, o in enumerate(todo, 1):
        say(f'Outage {n} of {len(todo)}: {o.label}...')
        if any(t == 'bus' and idx == zu.poc for t, idx, _h in o.items):
            o.result = {'p_conn_mw': 0.0, 'lost_mw': p_ref, 'p_max_mw': 0.0, 'status': 'lost', 'runs': 0,
                        'detail': 'the connection point is out', 'final': None}
            continue
        o.result = ev.evaluate(o)

    p_cdf = p_ref if basis == 'connection' else p_intact

    def cdf_of(gid):
        # capability: (P with all devices in service - P with the device out) / P with all devices in service.
        # connection: (connection capacity - P with the device out) / connection capacity, the CDF of the TSO
        # procedure. Both are the same when the export system carries the connection capacity.
        # an outage never counts as better than the intact system (the reactive power can settle a little
        # differently with a device out)
        p_out = p_intact if gid is None else min(p_intact, outages[gid].result['p_max_mw'])
        if basis != 'connection' and gid is None:
            return 0.0
        if p_ref <= 0 or p_cdf <= 0:
            return 1.0
        return max(0.0, min(1.0, 1.0 - p_out / p_cdf))

    # ------------------------------------------------------------------ the TSO matrix
    merged = {}
    order = []
    for d in devices:
        cdf = cdf_of(None) if d['cdf_zero'] else cdf_of(d['group'])
        key = (d['key'], str(d['kv']), round(cdf, 6))
        if key not in merged:
            merged[key] = {'key': d['key'], 'kv': d['kv'], 'count': 0.0, 'cdf': cdf, 'groups': [], 'comments': [],
                           'group_counts': {}}
            order.append(key)
        m = merged[key]
        m['count'] += d['count']
        if d['group'] and d['group'] not in m['groups']:
            m['groups'].append(d['group'])
        if d['group']:
            m['group_counts'][d['group']] = m['group_counts'].get(d['group'], 0.0) + d['count']
        m['comments'].append(d['comment'])
    rows = []
    for key in order:
        m = merged[key]
        section, label, unit, export_cable = DEVICE_TYPES[m['key']]
        fr, mttr, src_fr, src_mttr = failure_data(m['key'], str(m['kv']).split('/')[0], data_set)
        tso = TSO_DATA.get(m['key'], NO_DATA)
        row = {
            'key': m['key'], 'kv': m['kv'], 'section': section, 'section_label': SECTIONS[section],
            'device': label.format(kv=m['kv']), 'unit': unit, 'count': round(m['count'], 3),
            'fr': fr, 'mttr': mttr, 'cdf': round(m['cdf'], 6), 'export_cable': export_cable,
            'fr_source': src_fr, 'mttr_source': src_mttr, 'tso_fr': tso[0], 'tso_mttr': tso[1],
            'outages': m['groups'], 'outage_counts': {g: round(c, 3) for g, c in m['group_counts'].items()},
            'comment': '; '.join(m['comments'])[:1200],
        }
        row['mtbf'] = mtbf_years(fr)
        row['aod'] = aod_hours(fr, mttr)
        row['eod'] = row['aod'] * row['cdf']
        row['fcu'] = fcu_percent(row['count'], fr, mttr, row['cdf'])
        rows.append(row)
    sec_order = list(SECTIONS)
    rows.sort(key=lambda r: (sec_order.index(r['section']), -r['fcu']))
    summary = assess(rows, multi)

    # ------------------------------------------------------------------ outage cases
    cases = []
    for gid, o in outages.items():
        if gid not in used or o.result is None:
            continue
        r = o.result
        fin = r.get('final') or {}
        cdf = cdf_of(gid)
        path = []
        for table, i in (fin.get('flows') or []):
            path.append(_el_label(net, table, i))
        devs = [row['device'] for row in rows if gid in row['outages']]
        fcu = sum(fcu_percent(row['outage_counts'].get(gid, 0.0), row['fr'], row['mttr'], row['cdf']) for row in rows)
        in_zu = any(d['count'] > 0 for d in devices if d['group'] == gid)
        tq = fin.get('turbine_q') or {}
        grp = [{'label': group_labels.get(g, 'turbines'), 'connected_mw': _r(a, 2), 'max_mw': _r(b, 2),
                'turbine_q_mvar': _r(tq.get(g), 1)}
               for g, (a, b) in sorted((r.get('group_mw') or {}).items(), key=lambda kv: str(kv[0]))]
        cases.append({
            'id': gid, 'label': o.label, 'kind': o.kind, 'cdf': round(cdf, 6),
            'p_max_mw': _r(r['p_max_mw'], 4), 'p_connected_mw': _r(r['p_conn_mw'], 4), 'lost_mw': _r(r['lost_mw'], 4),
            'delta_p_mw': _r(max(0.0, p_intact - r['p_max_mw']), 4), 'status': r['status'],
            'detail': r.get('detail') or '', 'runs': r.get('runs', 0),
            'max_loading_percent': _r(fin.get('max_loading'), 2), 'worst': fin.get('worst'),
            'vm_min_pu': _r(fin.get('vm_min'), 4), 'vm_max_pu': _r(fin.get('vm_max'), 4),
            'p_poc_mw': _r(fin.get('p_poc_mw'), 2), 'path': path[:30], 'devices': devs, 'cell_ids': o.cells,
            'fcu_percent': fcu, 'in_zu': in_zu, 'groups': grp,
        })
    cases.sort(key=lambda c: (-c['cdf'], c['label']))

    # section 24: the largest loss after a single device outage
    zu_cases = [c for c in cases if c['in_zu']]
    worst = max(zu_cases, key=lambda c: c['delta_p_mw'] or 0.0) if zu_cases else None
    lim = loss_limit_mw(conn, multi)
    over = [c for c in zu_cases if (c['delta_p_mw'] or 0.0) > lim + 1e-6]
    loss = {'limit_mw': _r(lim, 2), 'connections': n_export, 'pass': not over,
            'worst_mw': worst['delta_p_mw'] if worst else 0.0, 'worst_case': worst['label'] if worst else None,
            'over': [{'label': c['label'], 'delta_p_mw': c['delta_p_mw']} for c in over],
            'basis': ('the smaller of 2/3 of the connection capacity and 1100 MW (more than one connection)' if multi
                      else '1100 MW (one connection)')}

    # expected energy availability (section 21.1.2) from a wind speed distribution
    energy = None
    if _flag(params.get('energy_estimate'), True):
        mean = _num(params.get('wind_mean_ms'), 9.5)
        k = _num(params.get('weibull_k'), 2.2)
        e = energy_availability(rows, mean, k, _num(params.get('cut_in_ms'), 3.0), _num(params.get('rated_ms'), 11.0),
                                _num(params.get('cut_out_ms'), 25.0))
        energy = {'mean_ms': mean, 'k': k, 'cut_in_ms': _num(params.get('cut_in_ms'), 3.0),
                  'rated_ms': _num(params.get('rated_ms'), 11.0), 'cut_out_ms': _num(params.get('cut_out_ms'), 25.0),
                  'dp_expected_percent': e['dp_expected_percent'], 'capacity_factor': e['capacity_factor'],
                  'time_at_full_output_percent': e['time_at_full_output_percent'],
                  'time_without_output_percent': e['time_without_output_percent'],
                  'dp_min_percent': DP_BASE[multi], 'dp_low_percent': DP_LOW[multi]}

    fin = intact.result.get('final') or {}
    data_table = {}
    for key in DEVICE_TYPES:
        kv = next((r['kv'] for r in rows if r['key'] == key), None)
        kv_txt = str(kv).split('/')[0] if kv is not None else '275'
        t, c, lo = (failure_data(key, kv_txt, ds_) for ds_ in ('tso', 'cigre', 'lowest'))
        section, label, unit, export_cable = DEVICE_TYPES[key]
        data_table[key] = {'tso': list(t), 'cigre': list(c), 'lowest': list(lo),
                           'label': label.format(kv=kv if kv is not None else '…'),
                           'section': section, 'unit': unit, 'export_cable': export_cable,
                           'in_matrix': kv is not None, 'kv': kv}

    critical = [r for r in rows if r['cdf'] >= CRITICAL_CDF and r['count'] > 0]
    return {
        'study': 'export_availability',
        'summary': dict(summary, **{
            'data_set': data_set, 'data_set_label': DATA_SET_NAMES[data_set], 'multi': multi, 'export_cables': n_export,
            'export_kv': export_kv, 'export_kv_source': 'automatic' if kv_auto else 'entered in the dialog',
            'export_kv_note': export_kv_note, 'cdf_basis': basis, 'p_cdf_mw': _r(p_cdf, 4),
            'poc': _bus_label(net, poc), 'poc_cell_id': _cell(net, 'bus', poc), 'poc_source': poc_source,
            'connection_mw': _r(conn, 3), 'connection_source': conn_source, 'installed_mw': _r(installed, 3),
            'p_ref_mw': _r(p_ref, 4), 'p_intact_mw': _r(p_intact, 4),
            'intact_status': intact.result['status'], 'intact_detail': intact.result.get('detail') or '',
            'intact_max_loading_percent': _r(fin.get('max_loading'), 2), 'intact_worst': fin.get('worst'),
            'intact_vm_min_pu': _r(fin.get('vm_min'), 4), 'intact_vm_max_pu': _r(fin.get('vm_max'), 4),
            'intact_p_poc_mw': _r(fin.get('p_poc_mw'), 2),
            'q_mode': q_mode, 'q_rule': q_rule, 'q_poc_mvar': _num(params.get('q_poc_mvar'), 0.0),
            'q_band_mvar': limits['q_band'], 'q_target_condition': not q_relaxed,
            'turbine_q_relief': bool(limits.get('relief', True)),
            'intact_q_export_mvar': _r(fin.get('q_export'), 2), 'intact_q_target_mvar': _r(fin.get('q_target'), 2),
            'intact_q_reached': fin.get('q_reached'), 'limits': limits,
            'sl_busbar': 'double' if systems['sl'] == 2 else 'single',
            'sm_busbar': 'double' if systems['sm'] == 2 else 'single',
            'load_flows': ev.lfs, 'newton_raphson_runs': ev.runs, 'seconds': _r(time.time() - t_start, 1),
            'critical': [{'device': r['device'], 'count': r['count'], 'mtbf': r['mtbf'], 'mttr': r['mttr'],
                          'cdf': r['cdf']} for r in critical],
        }),
        'loss_check': loss,
        'energy': energy,
        'devices': rows,
        'cases': cases,
        'chains': chain_rows,
        'substations': substations,
        'data_sets': data_table,
        'sections': SECTIONS,
        'assumptions': _assumptions(params, data_set, q_rule, limits, systems, p_ref, conn, basis),
        'inputs': _inputs(net, params, f0, data_set, export_kv, export_kv_note, basis, systems, q_rule, limits, energy,
                          poc, poc_source, conn, conn_source),
        'elements': _elements(net, zu, reactive),
        'warnings': warnings,
        'notes': notes,
    }


def _inputs(net, params, f0, data_set, export_kv, export_kv_note, basis, systems, q_rule, limits, energy, poc,
            poc_source, conn, conn_source):
    """The settings the study ran with, defaults filled in (the Inputs sheet of the Excel export)."""
    onshore = str(params.get('onshore_km') or '').strip()
    band = limits.get('q_band')
    rows = [
        ('poc_bus_id', 'Export system', 'Connection point', _bus_label(net, poc), '', poc_source),
        ('connection_mw', 'Export system', 'Connection capacity', _r(conn, 3), 'MW', conn_source),
        ('cdf_basis', 'Export system', 'CDF measured against',
         'the connection capacity' if basis == 'connection' else 'the export capability with all devices in service', '',
         'TSO procedure: the share of the connection capacity that cannot be exported while the device is out'
         if basis == 'connection' else
         'the same as the connection capacity when the export system carries it with all devices in service'),
        ('export_kv', 'Export system', 'Lowest voltage of the export system', export_kv, 'kV',
         export_kv_note + '; devices at lower voltages belong to the wind farm'),
        ('poc_bays', 'Export system', 'Bays and circuit breakers of the TSO at the connection point', 'not counted', '',
         'they belong to the TSO, not to the export system'),
        ('frequency', 'Export system', 'System frequency', f0, 'Hz', ''),
        ('sl_busbar', 'Export system', 'Onshore substation (SL) busbars', 'double' if systems['sl'] == 2 else 'single',
         '', 'double: a busbar outage moves the bays to the other busbar'),
        ('sm_busbar', 'Export system', 'Offshore substation (SM) busbars', 'double' if systems['sm'] == 2 else 'single',
         '', 'double: a busbar outage moves the bays to the other busbar'),
        ('land_section_km', 'Cable accessories', 'Onshore cable section length',
         max(0.05, _num(params.get('land_section_km'), 1.0)), 'km', 'one joint between two sections'),
        ('sea_section_km', 'Cable accessories', 'Offshore cable section length',
         max(0.5, _num(params.get('sea_section_km'), 50.0)), 'km', 'one joint between two sections'),
        ('onshore_km', 'Cable accessories', 'Onshore part of each export cable',
         _num(onshore, None) if onshore else 'from the diagram', 'km' if onshore else '',
         'entered in the dialog' if onshore else 'from the line names, else the first line of each cable'),
        ('data_set', 'Failure data', 'Failure data (FR, MTTR)', DATA_SET_NAMES[data_set], '',
         'for each device the lower FR of the two sets, with the repair time of the same set' if data_set == 'lowest'
         else ''),
        ('q_mode', 'Load flows', 'Reactive power at the connection point', q_rule, '', ''),
        ('q_band_mvar', 'Load flows', 'Tolerance on that reactive power',
         _r(band, 3) if band is not None and math.isfinite(band) else None, 'Mvar',
         'a condition of every operating point' if limits.get('q_condition', True) else
         'not a condition: the export system cannot hold it even with all devices in service'),
        ('turbine_q_relief', 'Load flows', 'Turbine reactive power support', 'yes' if limits.get('relief', True) else 'no',
         '', 'the turbines behind each offshore substation balance the charging of their export cable'),
        ('max_loading_lines', 'Load flows', 'Maximum loading of lines and cables', limits['loading_lines'], '%', ''),
        ('max_loading_trafos', 'Load flows', 'Maximum loading of transformers', limits['loading_trafos'], '%',
         'the onshore substation transformers'),
        ('v_min_pu', 'Load flows', 'Minimum voltage', limits['vmin'], 'p.u.', ''),
        ('v_max_pu', 'Load flows', 'Maximum voltage', limits['vmax'], 'p.u.', ''),
        ('energy_estimate', 'Energy estimate', 'Expected Dp from a wind speed distribution', 'yes' if energy else 'no',
         '', 'section 21: energy-weighted, not part of the TSO verification'),
    ]
    if energy:
        rows += [
            ('wind_mean_ms', 'Energy estimate', 'Mean wind speed at hub height', energy['mean_ms'], 'm/s', ''),
            ('weibull_k', 'Energy estimate', 'Weibull shape factor k', energy['k'], '', ''),
            ('cut_in_ms', 'Energy estimate', 'Cut-in wind speed', energy['cut_in_ms'], 'm/s', ''),
            ('rated_ms', 'Energy estimate', 'Rated wind speed', energy['rated_ms'], 'm/s', ''),
            ('cut_out_ms', 'Energy estimate', 'Cut-out wind speed', energy['cut_out_ms'], 'm/s', ''),
        ]
    return [{'key': k, 'group': g, 'name': n, 'value': v, 'unit': u, 'note': note} for k, g, n, v, u, note in rows]


def _elements(net, zu, reactive):
    """Lines, transformers and reactive power devices of the export system with their data (Excel export)."""
    out = []

    def col(table, idx, name, default=None):
        df = net[table]
        return df.at[idx, name] if name in df.columns else default

    for ch in zu.chains:
        for i in ch['lines']:
            fb, tb = int(net.line.at[i, 'from_bus']), int(net.line.at[i, 'to_bus'])
            par = int(_num(col('line', i, 'parallel', 1), 1))
            kv = float(net.bus.at[fb, 'vn_kv'])
            imax = _num(col('line', i, 'max_i_ka', 0.0), 0.0)
            out.append({
                'type': 'Line', 'name': _el_label(net, 'line', i), 'connection': ch.get('label') or '',
                'between': f'{_bus_label(net, fb)} – {_bus_label(net, tb)}', 'kv': _kv(net, fb),
                'length_km': _r(_num(col('line', i, 'length_km', 0.0), 0.0), 3), 'parallel': par,
                'std_type': str(col('line', i, 'std_type', '') or ''),
                'r_ohm_per_km': _r(col('line', i, 'r_ohm_per_km'), 5), 'x_ohm_per_km': _r(col('line', i, 'x_ohm_per_km'), 5),
                'c_nf_per_km': _r(col('line', i, 'c_nf_per_km'), 3), 'max_i_ka': _r(imax, 4),
                'rating_mva': _r(math.sqrt(3.0) * kv * imax * par, 1), 'cell_id': _cell(net, 'line', i)})
    trafos = [(t, i, 'Onshore transformer') for t, i in zu.sl_trafos] + \
        [(t, i, 'Offshore substation transformer') for t, i, _b in zu.sm_trafos]
    seen = set()
    for table, idx, kind in trafos:
        if (table, idx) in seen:
            continue
        seen.add((table, idx))
        buses = _trafo_buses(net, table, idx)
        par = int(_num(col(table, idx, 'parallel', 1), 1))
        if table == 'trafo':
            sn, vk, vkr = (_num(col(table, idx, c), None) for c in ('sn_mva', 'vk_percent', 'vkr_percent'))
        else:
            sn, vk, vkr = (_num(col(table, idx, c), None) for c in ('sn_hv_mva', 'vk_hv_percent', 'vkr_hv_percent'))
        out.append({
            'type': kind, 'name': _el_label(net, table, idx), 'connection': '',
            'between': ' – '.join(_bus_label(net, b) for b in buses), 'kv': '/'.join(str(_kv(net, b)) for b in buses),
            'parallel': par, 'std_type': str(col(table, idx, 'std_type', '') or ''),
            'sn_mva': _r(sn, 3), 'vk_percent': _r(vk, 4), 'vkr_percent': _r(vkr, 4),
            'rating_mva': _r((sn or 0.0) * par, 1), 'cell_id': _cell(net, table, idx)})
    for table, idx in reactive:
        b = int(net[table].at[idx, 'bus'])
        kind = {'shunt': 'Shunt reactor', 'ssc': 'STATCOM', 'svc': 'SVC'}.get(table, table)
        q = _num(col(table, idx, 'q_mvar'), None) if table == 'shunt' else None
        if table == 'shunt' and q is not None and q < 0:
            kind = 'Shunt capacitor'
        steps = int(_num(col(table, idx, 'max_step', 1), 1)) if table == 'shunt' else None
        step = int(_num(col(table, idx, 'step', 1), 1)) if table == 'shunt' else None
        out.append({
            'type': kind, 'name': _el_label(net, table, idx), 'connection': '', 'between': _bus_label(net, b),
            'kv': _kv(net, b), 'q_mvar': _r(q * step, 3) if q is not None and step is not None else None,
            'q_mvar_per_step': _r(q, 3), 'step': step, 'max_step': steps, 'cell_id': _cell(net, table, idx)})
    return out


def _assumptions(params, data_set, q_rule, limits, systems, p_ref, conn, basis='capability'):
    land = _num(params.get('land_section_km'), 1.0)
    sea = _num(params.get('sea_section_km'), 50.0)
    ds_text = {
        'tso': 'TSO reference values (TSO procedure, July 2022)',
        'cigre': 'latest CIGRE surveys, TSO values where the brochures give nothing newer',
        'lowest': 'for each device the lower failure rate of the TSO and the CIGRE set, with the repair time of the '
                  'same set',
    }[data_set]
    return [
        f'Wind farm output {p_ref:.1f} MW: 100 % of the connection capacity ({conn:.1f} MW), as the TSO procedure requires.',
        f'Failure data: {ds_text}. The STATCOM (FR 0.063/yr, MTTR 0.25 days) and its coupling transformer (FR 0.024/yr, '
        'MTTR 90 days) have Electrisim defaults: the TSO list gives no values for them.',
        'Only failures internal to the devices count: events caused by third parties and force majeure are '
        'excluded (regulation section 21.3), as in the TSO reference data.',
        f'CDF from load flows with the device out: {q_rule}, '
        + (f'within ±{limits["q_band"]:.1f} Mvar. ' if limits.get('q_condition', True) else
           'as close as the devices allow (with all devices in service the target cannot be held, so it is not a '
           'condition). ')
        + ('The STATCOMs hold it within their ratings; the turbines of each export circuit share the charging of their '
           'export cables between its two ends and take the reactive power the STATCOMs cannot, within their '
           'capability and with their terminals inside the voltage limits.'
           if limits.get('relief', True) else
           'The STATCOMs hold it within their ratings and then all turbines at the same share of their capability '
           '(no extra reactive support from the turbines of one circuit).')
        + ' Reactor steps and transformer taps stay as set in the diagram; Park Controllers and step control are '
        'not followed.',
        'Each export circuit (the turbines behind one offshore substation) is curtailed on its own: the CDF is the '
        + ('share of the connection capacity that cannot be exported with the device out (TSO procedure).'
           if basis == 'connection' else 'export lost against the capability with all devices in service.'),
        f'Limits during the outage: loading of the lines and cables of the export system up to {limits["loading_lines"]:g} %, '
        f'of the onshore substation transformers up to {limits["loading_trafos"]:g} %, bus voltages {limits["vmin"]:g} '
        f'to {limits["vmax"]:g} pu.',
        f'Onshore cable sections of {land:g} km: a joint bay with 3 single-core joints at each section boundary; '
        f'offshore delivery length {sea:g} km: one three-core field joint at each boundary; 3 joints in a transition '
        'joint bay at the landfall; 3 single-core terminations at each end of a cable circuit (TB 815 counting).',
        f'Busbars: onshore {"double (bays move to the healthy busbar)" if systems["sl"] == 2 else "single (a busbar outage takes out all its bays)"}, '
        f'offshore {"double" if systems["sm"] == 2 else "single"}. Each busbar system or section counts once; at the offshore '
        'substation each switchgear bay counts too (TSO procedure).',
        'A circuit breaker failure takes out its bay until the repair. The circuit breaker of the MV winding of a '
        'three-winding onshore transformer sits in the transformer\'s protection zone: its failure takes the '
        'transformer out.',
        'The connection point substation belongs to the TSO: its busbar, bays and circuit breakers are not counted.',
    ]


def _json_default(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def export_availability_study(in_data, x, progress=None, cancel=None):
    """Run the study and return the result as a JSON string."""
    try:
        out = _study(in_data, x, progress, cancel)
        return json.dumps(_clean(out), allow_nan=False, separators=(',', ':'), default=_json_default)
    except _StudyError as exc:
        return json.dumps({'error': str(exc)})
    except Exception as exc:  # noqa: BLE001 - always answer with a readable message
        return json.dumps({'error': f'Export system availability failed: {exc}'})
