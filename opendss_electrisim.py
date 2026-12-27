import opendssdirect as dss
from typing import List, Optional
import math
import json
import re
import threading

import opendss_controls
import opendss_day
from storage_q_capability import (
    resolve_storage_pq,
    interp_storage_pq_limits,
    _truthy as _storage_qcap_truthy,
)
from sc_fault_location import (
    collect_fault_bus_refs,
    filter_bus_result_rows,
    normalize_fault_bus_mode,
)

# Output classes for OpenDSS results (similar to pandapower_electrisim.py structure)
class BusbarOut(object):
    def __init__(self, name: str, id: str, vm_pu: float, va_degree: float,
                 p_mw: float = None, q_mvar: float = None, pf: float = None, q_p: float = None,
                 vm_kv: float = None):
        self.name = name
        self.id = id
        self.vm_pu = vm_pu
        self.va_degree = va_degree
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.pf = pf
        self.q_p = q_p
        self.vm_kv = vm_kv
                        
class BusbarsOut(object):
    def __init__(self, busbars: List[BusbarOut]):
        self.busbars = busbars

class BusbarScOut(object):
    """Short circuit bus result - compatible with Pandapower res_bus_sc format for frontend."""
    def __init__(self, name: str, id: str, ikss_ka: float, ip_ka: float, ith_ka: float, rk_ohm: float, xk_ohm: float):
        self.name = name
        self.id = id
        self.ikss_ka = ikss_ka
        self.ip_ka = ip_ka
        self.ith_ka = ith_ka
        self.rk_ohm = rk_ohm
        self.xk_ohm = xk_ohm

class LineOut(object):
    def __init__(self, name: str, id: str, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, i_from_ka: float, i_to_ka: float, loading_percent: float):          
        self.name = name
        self.id = id
        self.p_from_mw = p_from_mw
        self.q_from_mvar = q_from_mvar 
        self.p_to_mw = p_to_mw 
        self.q_to_mvar = q_to_mvar            
        self.i_from_ka = i_from_ka 
        self.i_to_ka = i_to_ka               
        self.loading_percent = loading_percent 
                       
class LinesOut(object):
    def __init__(self, lines: List[LineOut]):
        self.lines = lines

class ExternalGridOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, pf: float, q_p: float):        
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.pf = pf
        self.q_p = q_p
                       
class ExternalGridsOut(object):
    def __init__(self, externalgrids: List[ExternalGridOut]):
        self.externalgrids = externalgrids

class GeneratorOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, va_degree: float, vm_pu: float):          
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar
        self.va_degree = va_degree
        self.vm_pu = vm_pu
                       
class GeneratorsOut(object):
    def __init__(self, generators: List[GeneratorOut]):
        self.generators = generators             

class StaticGeneratorOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float):          
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar
                       
class StaticGeneratorsOut(object):
    def __init__(self, staticgenerators: List[StaticGeneratorOut]):
        self.staticgenerators = staticgenerators

class LoadOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float,
                 p_set_mw: float = None, vm_pu: float = None):
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.p_set_mw = p_set_mw
        self.vm_pu = vm_pu                       
                       
class LoadsOut(object):
    def __init__(self, loads: List[LoadOut]):
        self.loads = loads             

class TransformerOut(object):
    def __init__(self, name: str, id: str, i_hv_ka: float, i_lv_ka: float, loading_percent: float, 
                 p_hv_mw: float = 0.0, q_hv_mvar: float = 0.0, p_lv_mw: float = 0.0, q_lv_mvar: float = 0.0, 
                 pl_mw: float = 0.0, ql_mvar: float = 0.0):          
        self.name = name
        self.id = id           
        self.i_hv_ka = i_hv_ka 
        self.i_lv_ka = i_lv_ka
        self.loading_percent = loading_percent
        self.p_hv_mw = p_hv_mw
        self.q_hv_mvar = q_hv_mvar
        self.p_lv_mw = p_lv_mw
        self.q_lv_mvar = q_lv_mvar
        self.pl_mw = pl_mw
        self.ql_mvar = ql_mvar
                                                             
                       
class TransformersOut(object):
    def __init__(self, transformers: List[TransformerOut]):
        self.transformers = transformers

class Transformer3WOut(object):
    def __init__(self, name: str, id: str, i_hv_ka: float, i_mv_ka: float, i_lv_ka: float,
                 loading_percent: float, p_hv_mw: float = 0.0, q_hv_mvar: float = 0.0,
                 p_mv_mw: float = 0.0, q_mv_mvar: float = 0.0, p_lv_mw: float = 0.0, q_lv_mvar: float = 0.0):
        self.name = name
        self.id = id
        self.i_hv_ka = i_hv_ka
        self.i_mv_ka = i_mv_ka
        self.i_lv_ka = i_lv_ka
        self.loading_percent = loading_percent
        self.p_hv_mw = p_hv_mw
        self.q_hv_mvar = q_hv_mvar
        self.p_mv_mw = p_mv_mw
        self.q_mv_mvar = q_mv_mvar
        self.p_lv_mw = p_lv_mw
        self.q_lv_mvar = q_lv_mvar

class Transformers3WOut(object):
    def __init__(self, transformers3w: List[Transformer3WOut]):
        self.transformers3w = transformers3w

class ShuntOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float):          
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar  
        self.vm_pu = vm_pu                          
                       
class ShuntsOut(object):
    def __init__(self, shunts: List[ShuntOut]):
        self.shunts = shunts              
                
class CapacitorOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float):         
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar  
        self.vm_pu = vm_pu                          
                       
class CapacitorsOut(object):
    def __init__(self, capacitors: List[CapacitorOut]):
        self.capacitors = capacitors              

class StorageOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float,
                 inv_control_mode: str = '', vm_pu: float = None, note: str = ''):
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.inv_control_mode = inv_control_mode
        self.vm_pu = vm_pu
        self.note = note or ''                       
                       
class StoragesOut(object):
    def __init__(self, storages: List[StorageOut]):
        self.storages = storages

class PVSystemOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float, va_degree: float, irradiance: float, temperature: float, inv_control_mode: str = ''):
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.vm_pu = vm_pu
        self.va_degree = va_degree
        self.irradiance = irradiance
        self.temperature = temperature
        self.inv_control_mode = inv_control_mode

class PVSystemsOut(object):
    def __init__(self, pvsystems: List[PVSystemOut]):
        self.pvsystems = pvsystems              

# Helper functions for OpenDSS element creation
# Frontend sends simple mxCell_ names (mxCell_126, mxCell_129, etc.)
# Frontend now sends bus names in the correct format (mxCell_126)
# OpenDSS may convert bus names to 
def _sanitize_opendss_name(name):
    """Replace spaces with underscores so the name is safe in OpenDSS commands.
    OpenDSS uses spaces as parameter delimiters, so any space inside a bus or
    element name breaks the command string."""
    if name is None:
        return name
    return name.replace(' ', '_')


_opendss_warnings = []
# Requested storage dispatch (Electrisim / pandapower sign) for post-solve checks.
_opendss_storage_dispatch = {}
# OpenDSSDirect is process-global and not thread-safe. Flask runs threaded=True.
_opendss_engine_lock = threading.Lock()
# First FaultStudy after a cold build often returns milliamps (Voc≈0). Treat below 1 A as empty.
_ISC_KA_FLOOR = 0.001


def _reset_opendss_warnings():
    global _opendss_warnings, _opendss_storage_dispatch
    _opendss_warnings = []
    _opendss_storage_dispatch = {}


def _opendss_warn(message):
    """Log a warning and collect it for the frontend response."""
    print(f"[OpenDSS] WARNING: {message}")
    if message not in _opendss_warnings:   # a further solution attempt builds the circuit again
        _opendss_warnings.append(message)


def _opendss_send(dss_mod, command, execute_dss_command=None):
    """Send a command through ``execute_dss_command``, which also puts it into the exported script."""
    if execute_dss_command is not None:
        execute_dss_command(command)
    else:
        print(f"[OpenDSS] {command}")
        dss_mod.Text.Command(command)


# Elements that OpenDSS models with several Load elements: result name -> names of those elements
_opendss_load_parts = {}


# Per-shunt metadata (step table, discrete voltage control) filled while creating reactors.
_opendss_shunt_meta = {}
# Split-phase (120/240 V) secondary of center-tapped Transformer 1ph units: bus names
# (lowercase) whose nodes 1 and 2 are the two 120 V legs, and the Line 1ph elements
# that become two-wire (legs 1 and 2) between such buses.
_opendss_split_phase_buses = set()
_opendss_split_phase_lines = set()
_opendss_center_tap_trafos = set()


def _opendss_is_true(val):
    return val in (True, 'true', 'True', '1', 1)


def _opendss_float(val, default=0.0):
    try:
        if val is None or val == '':
            return default
        f = float(val)
        return default if f != f else f
    except (TypeError, ValueError):
        return default


def _opendss_tap_ratio_change(element_data):
    """Per-unit ratio change of an OLTC: (tap_pos - tap_neutral) * tap_step_percent / 100.

    Imported and CIGRE transformers send "null" for unused tap fields; a missing position means
    the neutral tap (as in pandapower_electrisim), and a missing step means no tap effect.
    """
    tap_neutral = _opendss_float(element_data.get('tap_neutral'), 0.0)
    tap_pos = _opendss_float(element_data.get('tap_pos'), tap_neutral)
    tap_step_percent = _opendss_float(element_data.get('tap_step_percent'), 0.0)
    return (tap_pos - tap_neutral) * tap_step_percent / 100.0


def _opendss_tap_side(element_data, default='hv'):
    side = str(element_data.get('tap_side') or '').strip().lower()
    return side if side in ('hv', 'mv', 'lv') else default


# Set while the snapshot load flow builds its circuit (see powerflow()).
_opendss_lf_shift_conns = False


def _vector_group_has_odd_shift(vector_group):
    """Dy / Yd / Yz style groups (30 degree class); Yy, Dd and Dz are 0 degree class."""
    vg = str(vector_group or '').upper().replace(' ', '')
    letters = [c for c in vg if c in 'DYZ']
    if len(letters) < 2:
        return False
    hv, lv = letters[0], letters[1]
    return hv != lv and {hv, lv} != {'D', 'Z'}


def _vector_group_clock(vector_group):
    """Clock number at the end of a vector group (Dyn11 -> 11), or None."""
    m = re.search(r'(\d+)\s*$', str(vector_group or ''))
    return int(m.group(1)) % 12 if m else None


def _opendss_leadlag_suffix(vector_group, conns):
    """OpenDSS LeadLag for a delta-wye transformer.

    OpenDSS builds every delta-wye pair with the ANSI shift: the LV side lags the HV side by 30
    degrees, which is clock 1 (Dyn1, YNd1). Clock 11 (Dyn11, YNd11) has the LV side leading by
    30 degrees and needs LeadLag=Euro; without it the LV angles came out 60 degrees off.
    """
    parts = str(conns or '').split()
    if len(parts) < 2 or {parts[0], parts[1]} != {'wye', 'delta'}:
        return ''
    return ' LeadLag=Euro' if _vector_group_clock(vector_group) == 11 else ''


def _opendss_in_service(element_data):
    val = element_data.get('in_service', True)
    if isinstance(val, str):
        return val.strip().lower() not in ('false', 'no', '0')
    return val not in (False, 0, None)


def _opendss_vector_groups_break_loops(in_data):
    """True when the drawn vector groups give some loop another net phase shift than pandapower.

    OpenDSS shifts every mixed delta/wye pair by 30 degrees (ANSI lag) and ignores clock numbers;
    pandapower uses shift_degree. Only loops matter (a radial transformer just rotates everything
    behind it): around each loop, and between external grids, the OpenDSS shifts must add up to the
    same angle as pandapower's, or circulating currents appear (case14: 4-9 versus 4-7-9 with the
    imported default "Dyn" and shift_degree 0 was 0.04 pu off). When they do add up (CIGRE HV: all
    Dyn, 0 and 330 degrees) the vector groups are kept: there the 0 degree wye-wye replacement
    leaves a circuit OpenDSS's iteration does not converge on.
    """
    if not isinstance(in_data, dict):
        return False

    def key(ref):
        return _sanitize_opendss_name(ref).lower() if ref else None

    vn = {}
    for elem in in_data.values():
        if isinstance(elem, dict) and str(elem.get('typ', '')).startswith('Bus') and elem.get('name'):
            vn[key(elem['name'])] = _opendss_float(elem.get('vn_kv'), 0.0)

    opened = set()
    for elem in in_data.values():
        if isinstance(elem, dict) and elem.get('typ') == 'Switch':
            closed = elem.get('closed', True)
            if isinstance(closed, str):
                closed = closed.strip().lower() not in ('false', 'no', '0', 'open')
            if not closed and str(elem.get('et', 'l')).lower() in ('l', 'line', 't', 'trafo'):
                opened.add(key(elem.get('element')))

    edges = []   # (bus_a, bus_b, OpenDSS shift minus pandapower shift, degrees, a -> b)

    def mixed(c1, c2):
        return 30.0 if {c1, c2} == {'wye', 'delta'} else 0.0

    for elem in in_data.values():
        if not isinstance(elem, dict) or not _opendss_in_service(elem):
            continue
        typ = str(elem.get('typ', ''))
        low = typ.lower()
        name = key(elem.get('name'))
        if name in opened:
            continue
        if typ.startswith('Three Winding'):
            hv, mv, lv = key(elem.get('hv_bus')), key(elem.get('mv_bus')), key(elem.get('lv_bus'))
            if not (hv and mv and lv):
                continue
            vg = elem.get('vector_group') or 'YNdd'
            if str(vg).strip().lower() in ('null', 'none', 'undefined'):
                vg = 'YNdd'
            c_hv, c_mv, c_lv = vector_group_to_opendss_conns_3w(vg).split()
            edges.append((hv, mv, mixed(c_hv, c_mv) - _opendss_float(elem.get('shift_mv_degree'), 0.0)))
            edges.append((hv, lv, mixed(c_hv, c_lv) - _opendss_float(elem.get('shift_lv_degree'), 0.0)))
        elif typ.startswith('Transformer') or typ.startswith('Two Winding'):
            a, c = key(elem.get('busFrom') or elem.get('hv_bus')), key(elem.get('busTo') or elem.get('lv_bus'))
            if not (a and c):
                continue
            if '1ph' in low:
                edges.append((a, c, 0.0))
                continue
            if vn.get(a, 0.0) < vn.get(c, 0.0):
                a, c = c, a
            vg = elem.get('vector_group')
            has_vg = isinstance(vg, str) and vg.strip() and vg.strip().lower() not in ('null', 'none', 'undefined')
            shift_pp = _opendss_float(elem.get('shift_degree'), 0.0)
            if has_vg:
                s_dss = (330.0 if _vector_group_clock(vg) == 11 else 30.0) if _vector_group_has_odd_shift(vg) else 0.0
            else:
                s_dss = 0.0 if abs(shift_pp % 360.0) < 1e-6 else 30.0
            edges.append((a, c, s_dss - shift_pp))
        elif typ == 'Switch':
            if str(elem.get('et', '')).lower() in ('b', 'bus'):
                closed = elem.get('closed', True)
                if isinstance(closed, str):
                    closed = closed.strip().lower() not in ('false', 'no', '0', 'open')
                if closed and elem.get('bus') and elem.get('element'):
                    edges.append((key(elem['bus']), key(elem['element']), 0.0))
        elif typ in ('External Grid', 'Source 1ph') and elem.get('bus'):
            edges.append(('__ground__', key(elem['bus']), 0.0))
        elif elem.get('busFrom') and elem.get('busTo') and 'dc' not in low and 'vsc' not in low:
            edges.append((key(elem['busFrom']), key(elem['busTo']), 0.0))

    adjacency = {}
    for a, c, d in edges:
        if a and c and a != c:
            adjacency.setdefault(a, []).append((c, d))
            adjacency.setdefault(c, []).append((a, -d))
    potential = {}
    for start in adjacency:
        if start in potential:
            continue
        potential[start] = 0.0
        stack = [start]
        while stack:
            u = stack.pop()
            for v, d in adjacency[u]:
                expected = potential[u] + d
                if v not in potential:
                    potential[v] = expected
                    stack.append(v)
                else:
                    gap = (expected - potential[v]) % 360.0
                    if min(gap, 360.0 - gap) > 0.5:
                        return True
    return False


def _opendss_trafo_vector_group(element_data):
    """Vector group for the OpenDSS winding connections.

    When the diagram gives none, a 0 degree phase shift means wye-wye: every transformer used to be
    built as Dyn, which adds a 30 degree shift that pandapower (shift_degree 0) does not have.
    In a load flow whose vector groups break a loop (_opendss_vector_groups_break_loops) the phase
    shift decides: imported transformers carry the default "Dyn" with shift_degree 0, and in meshed
    grids (case14: 4-7-9 versus 4-9) the extra 30 degree shifts drove circulating currents
    (voltages 0.04 pu off). Zero-sequence studies keep the vector group.
    """
    vg = element_data.get('vector_group')
    has_vg = isinstance(vg, str) and vg.strip() and vg.strip().lower() not in ('null', 'none', 'undefined')
    shift_raw = element_data.get('shift_degree')
    shift = _opendss_float(shift_raw, None) if shift_raw not in (None, '') else None
    # A winding connection shifts by 0 or 30 degrees. The few degrees of a phase shifter are nearer to
    # 0: as Dyn, the 2 degree units of the GB network turned the flow of their ring around.
    away = abs(((shift or 0.0) + 180.0) % 360.0 - 180.0)
    if has_vg:
        wye = _opendss_lf_shift_conns and shift is not None and away < 15.0 and _vector_group_has_odd_shift(vg)
    else:
        wye = away < 15.0
    if 1e-6 < away < 15.0 and (wye or not _vector_group_has_odd_shift(vg)):
        _opendss_warn(
            f"Transformer '{element_data.get('userFriendlyName') or element_data.get('name')}': its phase shift of "
            f"{shift:g} degrees is not part of the OpenDSS calculation; the power flow in a ring can differ.")
    turned = _opendss_float(element_data.get('tap_step_degree'), 0.0) * (
        _opendss_float(element_data.get('tap_pos'), 0.0) - _opendss_float(element_data.get('tap_neutral'), 0.0))
    if abs(turned) > 1e-6:
        _opendss_warn(
            f"Transformer '{element_data.get('userFriendlyName') or element_data.get('name')}': the {turned:g} degrees of its "
            "phase-shifting tap are not part of the OpenDSS calculation; the power flow in a ring can differ.")
    if has_vg:
        return 'YNyn' if wye else vg.strip()
    return 'YNyn' if wye else 'Dyn'


def _opendss_storage_fixed_pf_suffix(element_data, storage_state):
    """Map Electrisim lagging/leading PF to OpenDSS Storage pf=.

    Electrisim: lagging = absorb Q, leading = inject Q.
    OpenDSS (generator convention): +pf produces vars, -pf absorbs vars while discharging.
    While charging, kW is negative so the sign is reversed to keep the same Q direction.
    """
    charging = storage_state == 'CHARGING'
    mag_raw = element_data.get('pf_charge') if charging else element_data.get('pf')
    if mag_raw is None or str(mag_raw).strip() == '':
        mag_raw = element_data.get('pf', 1.0)
    mode = element_data.get('pf_charge_q_mode') if charging else element_data.get('pf_q_mode')
    if not mode:
        mode = element_data.get('pf_q_mode') or 'lagging'
    try:
        pf_val = float(mag_raw)
    except (TypeError, ValueError):
        return ''
    if pf_val < 0:
        mode = 'leading'
        pf_mag = abs(pf_val)
    else:
        pf_mag = abs(pf_val)
    if not (0.5 <= pf_mag <= 1.0):
        return ''
    leading = str(mode).lower() == 'leading'
    if storage_state == 'DISCHARGING':
        pf_opendss = pf_mag if leading else -pf_mag
    elif storage_state == 'CHARGING':
        pf_opendss = -pf_mag if leading else pf_mag
    else:
        pf_opendss = pf_val
    return f' pf={pf_opendss}'


def _opendss_parse_shunt_characteristic_rows(raw_json):
    """Parse Electrisim [{'step','p_mw','q_mvar'}, ...] JSON the same way as pandapower."""
    if raw_json is None:
        return []
    try:
        if isinstance(raw_json, list):
            data = raw_json
        elif isinstance(raw_json, str):
            data = json.loads(raw_json.strip() or '[]')
        else:
            return []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    by_step = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        try:
            st = int(round(float(row.get('step', 0))))
            pm = float(row.get('p_mw', 0.0))
            qv = float(row.get('q_mvar', 0.0))
        except (TypeError, ValueError):
            continue
        by_step[st] = {'step': st, 'p_mw': pm, 'q_mvar': qv}
    return sorted(by_step.values(), key=lambda r: r['step'])


def _opendss_shunt_uses_zero_based(electrisim_step, characteristic_rows, line_flow_bands=None):
    """Mirrors pandapower's _electrisim_shunt_uses_zero_based so both solvers pick the same step.

    Only used when the characteristic table is on. With the table off, step 0 stays off.
    """
    try:
        if int(round(float(electrisim_step))) == 0:
            return True
    except (TypeError, ValueError):
        pass
    for r in characteristic_rows or []:
        try:
            if int(r.get('step', -1)) == 0:
                return True
        except (TypeError, ValueError):
            continue
    for b in line_flow_bands or []:
        try:
            if int(b.get('step', -1)) == 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _opendss_shunt_step_to_pp(step_val, zero_based):
    try:
        s = int(round(float(step_val)))
    except (TypeError, ValueError):
        s = 1
    if zero_based:
        return max(1, s + 1)
    return max(0, s)


def _opendss_shunt_max_step_to_pp(max_step, zero_based):
    try:
        m = int(round(float(max_step)))
    except (TypeError, ValueError):
        m = 1
    return max(1, m + 1) if zero_based else max(0, m)


def _opendss_shunt_nominals_for_step(rows, step_val, p_fallback, q_fallback):
    try:
        si = int(round(float(step_val)))
    except (TypeError, ValueError):
        si = 1
    for r in rows or []:
        if int(r['step']) == si:
            return float(r['p_mw']), float(r['q_mvar'])
    return p_fallback, q_fallback


def _opendss_shunt_pq_at_pp_step(spec, step_pp):
    """Nominal P [MW], Q [MVAr] at 1.0 pu for a pandapower-style step index."""
    p_fb = spec.get('p_fallback', 0.0)
    q_fb = spec.get('q_fallback', 0.0)
    rows = spec.get('characteristic_rows') or []
    if spec.get('use_characteristic') and rows:
        el_step = (step_pp - 1) if spec.get('zero_based') else step_pp
        return _opendss_shunt_nominals_for_step(rows, el_step, p_fb, q_fb)
    return p_fb * float(step_pp), q_fb * float(step_pp)


def _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name):
    if not bus_name or not BusbarsDictVoltage:
        return None
    if bus_name in BusbarsDictVoltage:
        return BusbarsDictVoltage[bus_name]
    lower = str(bus_name).lower()
    for key, val in BusbarsDictVoltage.items():
        if str(key).lower() == lower:
            return val
    return None


def _opendss_pu_base_kv_ll(dss_mod, user_vn_kv):
    """Line-to-line base kV for per-unit voltages of the active bus.

    pandapower divides by the bus vn_kv, so the diagram value is used. calcv picks each bus's
    base by rounding a no-load solution to the nearest listed voltage: case14's 12 kV bus 8,
    next to the 14 kV bus 7, got 14 kV, read 0.93 pu instead of 1.09 and the generator voltage
    control held the wrong voltage. The calcv base is kept only when the diagram has no value or
    one far from it (a bus imported at another voltage level).
    """
    try:
        user = float(user_vn_kv)
    except (TypeError, ValueError):
        user = 0.0
    if user != user:
        user = 0.0
    try:
        calc = float(dss_mod.Bus.kVBase()) * math.sqrt(3)
    except (TypeError, ValueError):
        calc = 0.0
    if calc != calc:
        calc = 0.0
    if user > 0 and (calc <= 0 or 2.0 / 3.0 <= user / calc <= 1.5):
        return user
    if calc > 0:
        return calc
    return None


def _opendss_phase_voltages(Va, Vb, Vc):
    """Per-phase results of a three-phase bus (phasors in kV): line-to-neutral and line-to-line.

    The bus result itself is the positive-sequence voltage; on an unbalanced network (single-phase
    loads and laterals) the phases differ, and benchmarks such as CIGRE TB 575 publish them per phase.
    """
    def mag_ang(v):
        return round(abs(v), 6), round(math.degrees(math.atan2(v.imag, v.real)), 4)
    ln = [mag_ang(v) for v in (Va, Vb, Vc)]
    ll = [mag_ang(v) for v in (Va - Vb, Vb - Vc, Vc - Va)]
    return {
        'v_ph_kv': [m for m, _ in ln], 'va_ph_degree': [a for _, a in ln],
        'v_ll_kv': [m for m, _ in ll], 'va_ll_degree': [a for _, a in ll],
    }


def _opendss_single_phase_bus_voltage(dss_mod, user_vn_kv):
    """Solved voltage for a bus that has one node.

    The reported kV is the actual voltage on that node. Per-unit is that
    voltage divided by the bus vn_kv typed on the diagram (3 kV at 1.05 pu
    is 3.150 kV). OpenDSS puVmagAngle is not used: after calcv its base is
    vn_kv/sqrt(3), which is not this voltage.
    """
    try:
        if _opendss_is_split_phase_bus(dss_mod.Bus.Name()):
            sp = _opendss_split_phase_bus_voltages(dss_mod, user_vn_kv)
            if sp:
                return sp['vm_pu'], sp['vm_kv'], sp['va_degree']
    except Exception:
        pass
    try:
        voltages = dss_mod.Bus.Voltages()
    except Exception:
        return None
    if not voltages or len(voltages) < 2:
        return None
    best = -1.0
    best_re = best_im = 0.0
    for i in range(0, len(voltages) - 1, 2):
        try:
            re = float(voltages[i])
            im = float(voltages[i + 1])
        except (TypeError, ValueError):
            continue
        mag = math.hypot(re, im)
        if mag > best:
            best = mag
            best_re, best_im = re, im
    if best < 0:
        return None
    vm_kv = best / 1000.0
    va_degree = math.degrees(math.atan2(best_im, best_re)) if best > 0 else 0.0
    try:
        vn = float(user_vn_kv)
    except (TypeError, ValueError):
        vn = 0.0
    if vn > 0:
        vm_pu = vm_kv / vn
    else:
        try:
            base_ln = float(dss_mod.Bus.kVBase())
        except (TypeError, ValueError):
            base_ln = 0.0
        vm_pu = (vm_kv / base_ln) if base_ln > 0 else 1.0
    return vm_pu, vm_kv, va_degree


def _opendss_read_bus_vm_pu(dss_mod, bus_name, BusbarsDictVoltage):
    """Positive-sequence L-L voltage in pu after a solve. Single-phase buses use the phase pu."""
    if not bus_name:
        return None
    try:
        dss_mod.Circuit.SetActiveBus(str(bus_name))
        voltages = dss_mod.Bus.Voltages()
        if voltages is not None and len(voltages) < 6:
            solved = _opendss_single_phase_bus_voltage(
                dss_mod, _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name))
            return solved[0] if solved else None
        if voltages is None or len(voltages) < 6:
            return None
        va = complex(voltages[0] / 1000.0, voltages[1] / 1000.0)
        vb = complex(voltages[2] / 1000.0, voltages[3] / 1000.0)
        vc = complex(voltages[4] / 1000.0, voltages[5] / 1000.0)
        a = complex(-0.5, math.sqrt(3) / 2.0)
        a2 = complex(-0.5, -math.sqrt(3) / 2.0)
        v1 = (va + a * vb + a2 * vc) / 3.0
        v1_ll_kv = abs(v1) * math.sqrt(3)
        base_kv = _opendss_pu_base_kv_ll(dss_mod, _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name))
        if base_kv:
            return v1_ll_kv / base_kv
    except Exception:
        return None
    return None


def _opendss_shunt_rp_ohms(bus_voltage_kv, p_mw):
    if bus_voltage_kv is None or p_mw is None or p_mw <= 0:
        return None
    v_volts = float(bus_voltage_kv) * 1000.0
    p_watts = float(p_mw) * 1e6
    if p_watts <= 0:
        return None
    return (v_volts ** 2) / p_watts


def _opendss_activate(dss_mod, *names):
    """Make the first element that exists the active one. OpenDSS only answers -1 to an unknown name and keeps the
    element before active, whose power was then reported as that of the missing one."""
    for name in names:
        try:
            if dss_mod.Circuit.SetActiveElement(name) >= 0:
                return True
        except Exception:
            continue
    return False


def _opendss_apply_shunt_rating(execute_dss_command, spec, p_mw, q_mvar):
    """Update an existing Reactor/Capacitor to the nominal P/Q at 1.0 pu."""
    reactor_name = spec.get('reactor_name')
    bus_voltage = spec.get('bus_voltage')
    if not reactor_name:
        return
    q_kvar = float(q_mvar) * 1000.0
    prefix = spec.get('dss_class', 'Reactor')
    if abs(q_kvar) < 1.0:
        execute_dss_command(f'{prefix}.{reactor_name}.enabled=no')
        return
    execute_dss_command(f'{prefix}.{reactor_name}.enabled=yes')
    rp = _opendss_shunt_rp_ohms(bus_voltage, p_mw)
    if q_kvar >= 0:
        cmd = f'Edit Reactor.{reactor_name} kvar={q_kvar:.0f}'
        if rp is not None:
            cmd += f' Rp={rp:.2f}'
        execute_dss_command(cmd)
    else:
        execute_dss_command(f'Edit Capacitor.{reactor_name} kvar={abs(q_kvar):.0f}')


def _opendss_apply_discrete_shunt_control(dss_mod, execute_dss_command, BusbarsDictVoltage, max_iters=20):
    """
    Approximate pandapower DiscreteShuntController: step shunt Q to drive bus voltage
    toward vm_set_pu. Positive q_mvar is inductive (higher step lowers voltage).
    """
    specs = [m for m in _opendss_shunt_meta.values() if m.get('discrete_shunt_control')]
    if not specs:
        return
    for _ in range(max_iters):
        changed = False
        for spec in specs:
            vm = _opendss_read_bus_vm_pu(dss_mod, spec.get('bus_name'), BusbarsDictVoltage)
            if vm is None:
                continue
            vm_set = float(spec.get('vm_set_pu', 1.0))
            tol = float(spec.get('tol', 1e-3))
            increment = int(spec.get('increment', 1) or 1)
            if increment < 1:
                increment = 1
            step = int(spec.get('step', 1))
            max_step = int(spec.get('max_step', 1) or 1)
            min_step = 1
            p_now, q_now = _opendss_shunt_pq_at_pp_step(spec, step)
            q_sign = 1.0 if q_now >= 0 else -1.0
            if vm > vm_set + tol:
                new_step = step + increment if q_sign >= 0 else step - increment
            elif vm < vm_set - tol:
                new_step = step - increment if q_sign >= 0 else step + increment
            else:
                continue
            new_step = max(min_step, min(max_step, new_step))
            if new_step == step:
                continue
            spec['step'] = new_step
            p_mw, q_mvar = _opendss_shunt_pq_at_pp_step(spec, new_step)
            _opendss_apply_shunt_rating(execute_dss_command, spec, p_mw, q_mvar)
            changed = True
        if not changed:
            break
        execute_dss_command('solve')


def _opendss_circuit_has_usable_solution(dss_mod):
    """Finite slack power and finite voltages (Newton can miss Converged() at MaxIterations)."""
    try:
        total = dss_mod.Circuit.TotalPower()
        if not total or not math.isfinite(float(total[0])):
            return False
        buses = dss_mod.Circuit.AllBusNames() or []
        for bname in buses[:3]:
            dss_mod.Circuit.SetActiveBus(bname)
            v = dss_mod.Bus.Voltages()
            if not v:
                return False
            if not math.isfinite(float(v[0])):
                return False
        return True
    except Exception:
        return False


def _opendss_circuit_converged(dss_mod):
    """
    Whether the snapshot result can be reported. OpenDSS can stop at MaxIterations with
    Converged()=False on an operating point that is already valid, so finite voltages and
    slack power decide here; a diverged solve leaves NaN behind and is rejected. So is one that
    stopped on its way out: case300 was reported with 12.8 pu at a bus.
    """
    if not _opendss_circuit_has_usable_solution(dss_mod):
        return False
    try:
        return bool(dss_mod.Solution.Converged()) or max(dss_mod.Circuit.AllBusMagPu(), default=0.0) < 2.0
    except Exception:
        return True


def _opendss_set_all_generator_vminpu(execute_dss_command, generators_dict, vminpu):
    for gen_name in (generators_dict or {}):
        if not gen_name:
            continue
        execute_dss_command(f'Edit Generator.{gen_name} Vminpu={float(vminpu):.3f}')


def _opendss_snapshot_solve_plans(algorithm, max_iterations):
    """
    Ordered snapshot attempts. A diverged solve leaves NaN in the node voltages and
    OpenDSS has no executive command to clear them, so every fallback here is applied
    to a freshly rebuilt circuit rather than to the failed one.
    """
    try:
        requested_iters = int(float(max_iterations))
    except (TypeError, ValueError):
        requested_iters = 100
    retry_iters = max(200, requested_iters)
    requested = str(algorithm or 'Normal')
    candidates = [
        (requested, requested_iters, None),
        # Newton at the requested iteration count first: a longer run can walk a
        # marginal case away from the finite iterate this one stops at.
        ('Newton', requested_iters, None),
        ('Newton', retry_iters, None),
        ('Newton', retry_iters, 0.90),
    ]
    plans = []
    seen = set()
    for algo, iters, vminpu in candidates:
        key = (algo.lower(), iters, vminpu)
        if key in seen:
            continue
        seen.add(key)
        label = f'{algo}, MaxIterations={iters}'
        if vminpu is not None:
            label += f', generator Vminpu={vminpu:.2f}'
        plans.append({'label': label, 'algorithm': algo,
                      'max_iterations': iters, 'gen_vminpu': vminpu})
    return plans


# Synchronous generators (PV buses) of the circuit being built: name -> bus, vset (pu), q0 and qmax (kvar).
_opendss_pv_generators = {}


def _opendss_generator_kvar(dss_mod, generators):
    """kvar each generator injects in the present solution (generator convention)."""
    out = {}
    for name in generators:
        try:
            dss_mod.Circuit.SetActiveElement(f'Generator.{name}')
            powers = dss_mod.CktElement.Powers()
            phases = int(dss_mod.CktElement.NumPhases() or 3)
            kvar = -sum(powers[1:2 * phases:2])
            if math.isfinite(kvar):
                out[name] = float(kvar)
        except Exception:
            pass
    return out


def _opendss_pv_setpoints_missed(dss_mod, BusbarsDictVoltage, source_bus=None, tol_pu=1e-3):
    """True when the solve did not converge or a generator bus is off its voltage set point."""
    try:
        if not dss_mod.Solution.Converged():
            return True
    except Exception:
        return True
    slack = str(source_bus or '').lower()
    for g in _opendss_pv_generators.values():
        bus = str(g['bus'])
        if bus.lower() == slack:
            continue
        v = _opendss_read_bus_vm_pu(dss_mod, bus, BusbarsDictVoltage)
        if v is None or not math.isfinite(v) or abs(v - float(g['vset'])) > tol_pu:
            return True
    return False


def _opendss_regulate_pv_generators(dss_mod, BusbarsDictVoltage, source_bus=None, max_iter=40, tol_pu=1e-5,
                                    start_kvar=None):
    """Hold every generator bus at its voltage set point, like a pandapower gen (PV bus).

    OpenDSS's Generator Model=3 adjusts kvar with a fixed gain: with a wide Q range it oscillates
    and never converges (meshed grids, 0 MW condensers in case14), with a narrow one it is just a
    PQ injection, so transmission cases came out 0.05-0.15 pu low. Here the units run as Model=1
    and their kvar is corrected together with Newton steps on a measured dV/dQ matrix (one
    perturbation solve per controlled bus, measured again when progress stalls) and step halving
    when the error grows. Units on the source bus are not regulated (the source fixes that
    voltage). Returns (ok, message, kvar per unit); on failure the caller restores Model=3.
    """
    import numpy as np

    _opendss_generators_by_source.clear()
    gens = dict(_opendss_pv_generators)
    if not gens:
        return True, None, {}
    groups = {}
    for name, g in gens.items():
        groups.setdefault(str(g['bus']).lower(), []).append(name)
    slack = str(source_bus or '').lower()
    controlled = [bus for bus in groups if bus != slack]
    if len(controlled) > 250:
        return False, f'{len(controlled)} generator buses is too many for PV control', None

    def run(cmd):
        dss_mod.Text.Command(cmd)

    start_kvar = start_kvar or {}
    q = {bus: sum(start_kvar.get(n, gens[n]['q0']) for n in names) for bus, names in groups.items()}
    qmax = {bus: sum(gens[n]['qmax'] for n in names) for bus, names in groups.items()}
    vset = {bus: float(gens[names[0]]['vset']) for bus, names in groups.items()}

    def apply(bus):
        names = groups[bus]
        for n in names:
            run(f'Edit Generator.{n} Model=1 kvar={q[bus] / len(names):.6f}')

    def solve():
        run('solve')
        return _opendss_circuit_has_usable_solution(dss_mod)

    def final():
        return {n: q[bus] / len(names) for bus, names in groups.items() for n in names}

    def measure():
        out = []
        for bus in controlled:
            v = _opendss_read_bus_vm_pu(dss_mod, bus, BusbarsDictVoltage)
            if v is None or not math.isfinite(v):
                return None
            out.append(v)
        return np.array(out)

    def sensitivity(v_base):
        sens = np.zeros((len(controlled), len(controlled)))
        for j, bus in enumerate(controlled):
            dq = max(1000.0, 0.01 * qmax[bus])
            q[bus] += dq
            apply(bus)
            vj = measure() if solve() else None
            q[bus] -= dq
            apply(bus)
            if vj is None:
                return None
            sens[:, j] = (vj - v_base) / dq
        return sens

    for bus in groups:
        apply(bus)
    if not solve():
        return False, 'the load flow with fixed generator Q did not solve', None
    if not controlled:
        return True, None, final()
    v = measure()
    if v is None:
        return False, 'generator bus voltages could not be read', None
    target = np.array([vset[bus] for bus in controlled])
    sens = sensitivity(v)
    if sens is None or not solve():
        return False, 'the voltage sensitivity solve failed', None
    v = measure()
    if v is None:
        return False, 'generator bus voltages could not be read', None
    active = [i for i in range(len(controlled)) if abs(sens[i, i]) > 1e-12]
    remeasures = 8
    prev_norm = None
    for _ in range(max_iter):
        err = target - v
        norm = max((abs(err[i]) for i in active), default=0.0)
        if norm < tol_pu:
            return True, None, final()
        if prev_norm is not None and norm > 0.5 * prev_norm and remeasures > 0:
            # Slow progress: the operating point moved away from where dV/dQ was measured.
            remeasures -= 1
            new_sens = sensitivity(v)
            if new_sens is None or not solve():
                return False, 'the voltage sensitivity solve failed', None
            sens = new_sens
            v = measure()
            if v is None:
                return False, 'generator bus voltages could not be read', None
            err = target - v
            norm = max((abs(err[i]) for i in active), default=0.0)
        step = np.linalg.lstsq(sens[np.ix_(active, active)], err[active], rcond=None)[0]
        q_start = dict(q)
        alpha = 1.0
        v_new = None
        for _halving in range(6):
            for k, i in enumerate(active):
                bus = controlled[i]
                value = q_start[bus] + alpha * float(step[k])
                q[bus] = max(-qmax[bus], min(qmax[bus], value))
                apply(bus)
            v_new = measure() if solve() else None
            if v_new is not None and max(abs(target[i] - v_new[i]) for i in active) < norm:
                break
            alpha *= 0.5
        if v_new is None:
            return False, 'the load flow diverged while regulating generator voltages', None
        active = [i for i in active if abs(q[controlled[i]]) < qmax[controlled[i]] - 1e-6]
        prev_norm = norm
        v = v_new
    worst = max((abs(target[i] - v[i]) for i in active), default=0.0)
    if worst < 1e-3:
        return True, None, final()
    return False, f'generator voltages did not reach their set points (off by {worst:.4f} pu)', None


def _opendss_element_exists(dss_mod, full_name):
    try:
        return full_name.lower() in {str(n).lower() for n in dss_mod.Circuit.AllElementNames()}
    except Exception:
        return False


# Generators whose bus is held by a voltage source in the final solution: name -> (P in kW, Q in kvar)
_opendss_generators_by_source = {}


def _opendss_regulate_pv_with_sources(dss_mod, BusbarsDictVoltage, source_bus=None, max_iter=45, replay=None,
                                      may_keep_sources=False):
    """Hold generator buses at their set points with temporary voltage sources, then hand back.

    OpenDSS injects generator power as a current at every iteration. On meshed transmission grids
    with large units (case39: 0.25-1 GW at 345 kV) that iteration diverges even when the units are
    given pandapower's own P and Q, so neither Model=3 nor the kvar loop can work there. A stiff
    Vsource on each controlled bus makes every solve converge in a few iterations: its angle is
    corrected with Newton steps on a measured dP/dangle matrix until it delivers the units' kW,
    and its EMF until the bus sits on the set point. The units then take over with Model=1 and
    the sources' kvar; from that solved state OpenDSS converges in a couple of iterations.
    With ``may_keep_sources`` (load flow only) the sources stay where the units cannot take over:
    their P and voltage are the set ones, so that solution is the load flow.
    Returns (ok, message, kvar per unit). ``replay`` (a list) receives the commands that lead a
    new circuit to the same starting state, for the exported script.
    """
    import numpy as np

    _opendss_generators_by_source.clear()
    gens = dict(_opendss_pv_generators)
    groups = {}
    for name, g in gens.items():
        groups.setdefault(str(g['bus']).lower(), []).append(name)
    slack = str(source_bus or '').lower()
    controlled = [bus for bus in groups if bus != slack]
    if not controlled:
        return True, None, {}
    if len(controlled) > 250:
        return False, f'{len(controlled)} generator buses is too many for PV control', None

    def run(cmd):
        dss_mod.Text.Command(cmd)

    def finite(*vals):
        return all(v is not None and math.isfinite(v) for v in vals)

    # Starting point: the present (Model=3) solution, or the no-load angles (which calcv leaves
    # behind) where that did not converge: from its angles the Newton steps can end on the unstable
    # side, with a generator 146 degrees ahead and 0.3 pu at its bus. Buses left unsupplied are
    # islands without a source; a voltage source there would energise them, so the method is not used.
    try:
        if not dss_mod.Solution.Converged():
            run('calcv')
    except Exception:
        pass
    angle0, base_kv = [], []
    for bus in controlled:
        try:
            dss_mod.Circuit.SetActiveBus(bus)
            if int(dss_mod.Bus.NumNodes() or 0) < 3:
                return False, 'a generator bus is not three-phase', None
            mag_ang = dss_mod.Bus.VMagAngle()
            vm = _opendss_read_bus_vm_pu(dss_mod, bus, BusbarsDictVoltage)
            dss_mod.Circuit.SetActiveBus(bus)
            kv = _opendss_pu_base_kv_ll(dss_mod, _opendss_busbar_vn_kv(BusbarsDictVoltage, bus))
        except Exception:
            return False, 'generator bus voltages could not be read', None
        if not mag_ang or not finite(vm, float(mag_ang[1])) or vm < 0.3 or not kv:
            return False, 'a generator bus has no usable starting voltage', None
        angle0.append(float(mag_ang[1]))
        base_kv.append(float(kv))

    n = len(controlled)
    start_angle = np.array(angle0)
    names = [f'pvctl_{k}' for k in range(n)]
    target = np.array([sum(gens[u].get('p_kw', 0.0) for u in groups[bus]) for bus in controlled])
    vset = np.array([float(gens[groups[bus][0]]['vset']) for bus in controlled])
    angle = np.array(angle0)
    emf = vset.copy()
    tol_kw = max(0.05, 1e-7 * float(np.sum(np.abs(target))))
    try:
        tolerance0 = float(dss_mod.Solution.Tolerance())
    except Exception:
        tolerance0 = None

    def apply(k):
        run(f'Edit Vsource.{names[k]} pu={emf[k]:.10f} angle={angle[k]:.10f}')

    def measure():
        if not _opendss_circuit_has_usable_solution(dss_mod):
            return None
        p, q, v = [], [], []
        for k, bus in enumerate(controlled):
            dss_mod.Circuit.SetActiveElement(f'Vsource.{names[k]}')
            powers = dss_mod.CktElement.Powers()
            phases = int(dss_mod.CktElement.NumPhases() or 3)
            pk = -sum(powers[0:2 * phases:2])
            qk = -sum(powers[1:2 * phases:2])
            vk = _opendss_read_bus_vm_pu(dss_mod, bus, BusbarsDictVoltage)
            if not finite(pk, qk, vk):
                return None
            p.append(pk)
            q.append(qk)
            v.append(vk)
        return np.array(p), np.array(q), np.array(v)

    def solve_measure():
        run('solve')
        return measure()

    def restore(enable_units=True):
        for k in range(n):
            try:
                run(f'Vsource.{names[k]}.enabled=no')
            except Exception:
                pass
        if enable_units:
            for bus in controlled:
                for u in groups[bus]:
                    run(f'Generator.{u}.enabled=yes')
        if tolerance0 is not None:
            run(f'set tolerance={tolerance0}')

    def sensitivity(p_base):
        jac = np.zeros((n, n))
        step = 0.05
        for j in range(n):
            angle[j] += step
            apply(j)
            m = solve_measure()
            angle[j] -= step
            apply(j)
            if m is None:
                return None
            jac[:, j] = (m[0] - p_base) / step
        return jac

    try:
        if tolerance0 is not None:
            run(f'set tolerance={min(tolerance0, 1e-8)}')
        for k, bus in enumerate(controlled):
            for u in groups[bus]:
                run(f'Generator.{u}.enabled=no')
            verb = 'Edit' if _opendss_element_exists(dss_mod, f'Vsource.{names[k]}') else 'New'
            run(f'{verb} Vsource.{names[k]} bus1={bus} basekv={base_kv[k]:.6f} pu={emf[k]:.10f} '
                f'angle={angle[k]:.10f} MVAsc3=1e7 MVAsc1=1e7 enabled=yes')
        m = solve_measure()
        if m is None:
            restore()
            return False, 'the load flow with voltage sources at the generator buses did not solve', None
        p, q, v = m
        jac = sensitivity(p)
        m = solve_measure() if jac is not None else None
        if m is None:
            restore()
            return False, 'the generator power sensitivity solve failed', None
        p, q, v = m
        remeasures = 2
        converged = False
        # OpenDSS changes its load model at 0.95 and 1.05 pu, so in a large network the mismatch
        # stops falling at some kW: the best point counts then, if it is within 1e-5 of the power.
        good_enough = 1e-5 * float(np.sum(np.abs(target)))
        best, best_at = None, 0
        for step_no in range(max_iter):
            dp = target - p
            dv = vset - v
            err = float(np.max(np.abs(dp)))
            if float(np.max(np.abs(dv))) < 1e-5 and (best is None or err < best[0]):
                best, best_at = (err, angle.copy(), emf.copy()), step_no
            elif best is not None and best[0] < good_enough and step_no - best_at >= 3:
                break
            if err < tol_kw and float(np.max(np.abs(dv))) < 1e-7:
                converged = True
                break
            # The Broyden updates below are better than a new measurement (OpenDSS stops its solve
            # early after so small a step), so there is one only when they make no progress.
            if best is not None and step_no - best_at >= 6 and remeasures > 0:
                remeasures -= 1
                best_at = step_no
                new_jac = sensitivity(p)
                m = solve_measure() if new_jac is not None else None
                if m is None:
                    restore()
                    return False, 'the generator power sensitivity solve failed', None
                jac = new_jac
                p, q, v = m
                dp = target - p
                dv = vset - v
                err = float(np.max(np.abs(dp)))
            d_angle = np.linalg.lstsq(jac, dp, rcond=None)[0]
            # One factor for all angles keeps the direction of a step that is too long
            longest = float(np.max(np.abs(d_angle)))
            step = d_angle * min(1.0, 30.0 / longest if longest > 0 else 1.0)
            angle = angle + step
            p_before = p
            emf = emf + dv
            for k in range(n):
                apply(k)
            m = solve_measure()
            if m is None:
                restore()
                return False, 'the load flow diverged while matching generator power', None
            p, q, v = m
            # Broyden: what the step really did corrects the sensitivity, without further solves
            length = float(step @ step)
            if length > 1e-12:
                jac = jac + np.outer(p - p_before - jac @ step, step) / length
        if not converged and best is not None and best[0] < good_enough:
            angle, emf = best[1].copy(), best[2].copy()
            for k in range(n):
                apply(k)
            m = solve_measure()
            if m is not None:
                p, q, v = m
                converged = float(np.max(np.abs(target - p))) < 3 * good_enough
        if not converged:
            restore()
            worst = float(np.max(np.abs(target - p))) / 1000.0
            return False, f'generator power was not matched (off by {worst:.3f} MW)', None
        if float(np.max(np.abs(angle - start_angle))) > 120.0:
            restore()
            return False, 'only a solution beyond the stability limit was found', None

        if replay is not None:
            for k, bus in enumerate(controlled):
                replay.extend(f'Generator.{u}.enabled=no' for u in groups[bus])
                replay.append(f'New Vsource.{names[k]} bus1={bus} basekv={base_kv[k]:.6f} pu={emf[k]:.10f} '
                              f'angle={angle[k]:.10f} MVAsc3=1e7 MVAsc1=1e7')
            replay.append('solve')

        # Hand back to the units: Model=1 with the sources' kvar, shared equally on a bus.
        restore(enable_units=False)
        kvars = {}
        for k, bus in enumerate(controlled):
            share = float(q[k]) / len(groups[bus])
            for u in groups[bus]:
                kvars[u] = share
                run(f'Edit Generator.{u} enabled=yes Model=1 kvar={share:.6f}')
        # Twice: near its limit the iteration can hold once and run away at the next solve
        run('solve')
        run('solve')
        failure = None
        if not _opendss_circuit_has_usable_solution(dss_mod) or not dss_mod.Solution.Converged():
            failure = 'the load flow did not settle after the generators took over'
        else:
            for k, bus in enumerate(controlled):
                vk = _opendss_read_bus_vm_pu(dss_mod, bus, BusbarsDictVoltage)
                if not finite(vk) or abs(vk - vset[k]) > 1e-3:
                    failure = 'generator voltages moved after the generators took over'
                    break
        if failure is None:
            if replay is not None:
                replay.extend(f'Vsource.{name}.enabled=no' for name in names)
            return True, None, kvars
        if may_keep_sources:
            for k, bus in enumerate(controlled):
                for u in groups[bus]:
                    run(f'Generator.{u}.enabled=no')
                run(f'Vsource.{names[k]}.enabled=yes')
                apply(k)
            run('calcv')   # away from the voltages the failed solve left behind
            m = solve_measure()
            if (m is not None and dss_mod.Solution.Converged()
                    and float(np.max(np.abs(target - m[0]))) < max(1.0, 3 * good_enough)
                    and float(np.max(np.abs(vset - m[2]))) < 1e-4):
                for k, bus in enumerate(controlled):
                    for u in groups[bus]:
                        _opendss_generators_by_source[u] = (float(gens[u].get('p_kw', 0.0)),
                                                            float(m[1][k]) / len(groups[bus]))
                return True, None, {}
            restore()
        return False, failure, None
    except Exception as exc:
        try:
            restore()
        except Exception:
            pass
        return False, f'voltage source control failed: {exc}', None


def _opendss_limit_statcoms(execute_dss_command, supplied):
    """A STATCOM beyond its rating supplies its limit and lets the voltage go. True if there was one.

    ``supplied``: kvar per generator name, positive when supplied.
    """
    beyond = {name: min(max(supplied[name], low), high) for name, (low, high) in _opendss_statcoms.items()
              if name in supplied and name in _opendss_pv_generators
              and not low - 1.0 <= supplied[name] <= high + 1.0}
    for name, limit in beyond.items():
        del _opendss_pv_generators[name]
        execute_dss_command(f'Edit Generator.{name} enabled=yes Model=1 kvar={limit:.3f}')
    return bool(beyond)


def _opendss_solve_snapshot_plan(dss_mod, execute_dss_command, plan, generators_dict=None, pv_context=None):
    """Solve a freshly built circuit for one plan; Vminpu plans relax then restore PQ behaviour.

    With pv_context (snapshot load flow) synchronous generators are held at their set points
    (_opendss_regulate_pv_with_sources, then _opendss_regulate_pv_generators); if both fail,
    OpenDSS's own Model=3 is used as before and a warning says so.
    """
    vminpu = plan.get('gen_vminpu')
    if vminpu is not None and generators_dict:
        _opendss_set_all_generator_vminpu(execute_dss_command, generators_dict, vminpu)
    try:
        execute_dss_command('solve')
    except Exception as error:
        if 'Control Iterations' not in str(error):
            raise
        _opendss_warn('A controller (tap changer or capacitor) keeps switching to and fro; the result is one of its states. '
                      'Widen its band or set ON and OFF further apart.')
    if _opendss_statcoms and pv_context is not None and dss_mod.Solution.Converged() and _opendss_limit_statcoms(
            execute_dss_command, _opendss_generator_kvar(dss_mod, _opendss_statcoms)):
        execute_dss_command('solve')
    try:
        first_solve_converged = bool(dss_mod.Solution.Converged())
    except Exception:
        first_solve_converged = False
    if pv_context is not None and _opendss_pv_generators and _opendss_pv_setpoints_missed(
            dss_mod, pv_context.get('bus_voltages') or {}, pv_context.get('source_bus')):
        model3_kvar = _opendss_generator_kvar(dss_mod, _opendss_pv_generators)
        bus_voltages = pv_context.get('bus_voltages') or {}
        replay = []
        for _ in range(4):
            replay.clear()
            ok, note, kvars = _opendss_regulate_pv_with_sources(
                dss_mod, bus_voltages, pv_context.get('source_bus'), replay=replay,
                may_keep_sources=bool(pv_context.get('may_keep_sources')))
            controlled = len(_opendss_pv_generators)
            supplied = {**{n: v[1] for n, v in _opendss_generators_by_source.items()}, **(kvars or {})}
            if not ok or not _opendss_limit_statcoms(execute_dss_command, supplied):
                break
            for k in range(controlled):
                try:
                    dss_mod.Text.Command(f'Vsource.pvctl_{k}.enabled=no')
                except Exception:
                    break
            _opendss_generators_by_source.clear()
            dss_mod.Text.Command('solve')
            kvars = {}   # those of the round before the limit
            if not _opendss_pv_generators:
                replay.clear()
                break
        if not ok:
            print(f"[OpenDSS] PV control with voltage sources failed ({note}); trying kvar control")
            for name in _opendss_pv_generators:
                dss_mod.Text.Command(
                    f'Edit Generator.{name} enabled=yes Model=3 kvar={model3_kvar.get(name, 0.0):.6f}')
            dss_mod.Text.Command('solve')
            if _opendss_circuit_has_usable_solution(dss_mod):
                ok, note2, kvars = _opendss_regulate_pv_generators(
                    dss_mod, bus_voltages, pv_context.get('source_bus'), start_kvar=model3_kvar)
                note = note if ok else (note2 or note)
        if ok:
            # Logged (and exported) as plain commands, so the script reproduces the solved state.
            # Where OpenDSS does not get there from a flat start, the script takes the same way as
            # the study: first with voltage sources at the generator buses.
            script = pv_context.get('script')
            by_sources = script is not None and bool(replay) and (
                not first_solve_converged or bool(_opendss_generators_by_source))
            if by_sources:
                script.append('! Voltage sources at the generator buses hold the set P and voltage'
                              + ('' if _opendss_generators_by_source else '; then the generators take over'))
                script.extend(replay)
            for name, kvar in kvars.items():
                enabled = 'enabled=yes ' if by_sources else ''
                execute_dss_command(f'Edit Generator.{name} {enabled}Model=1 kvar={kvar:.6f}')
            execute_dss_command('solve')
        else:
            print(f"[OpenDSS] PV control failed ({note}); keeping Generator Model=3")
            pv_context['note'] = note
            message = (f"Generator voltage set points could not be held ({note}); the generators use "
                       f"OpenDSS's own voltage control (Model 3), so their bus voltages can differ "
                       f"from vm_pu.")
            if message not in _opendss_warnings:
                _opendss_warn(message)
            for name, g in _opendss_pv_generators.items():
                kvar = model3_kvar.get(name, g['q0'])
                execute_dss_command(f"Edit Generator.{name} Model=3 kvar={kvar:.6f}")
            execute_dss_command('solve')
    if vminpu is not None and generators_dict and _opendss_circuit_has_usable_solution(dss_mod):
        _opendss_set_all_generator_vminpu(execute_dss_command, generators_dict, 0.50)
        execute_dss_command('solve')
    return _opendss_circuit_converged(dss_mod)


def _opendss_parse_line_flow_step_table(raw_json):
    """[{p_mw_min, p_mw_max, step}, ...] — same rules as pandapower line-flow bands."""
    if raw_json is None:
        return []
    try:
        if isinstance(raw_json, list):
            data = raw_json
        elif isinstance(raw_json, str):
            data = json.loads(raw_json.strip() or '[]')
        else:
            return []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    out = []
    for row in data:
        if not isinstance(row, dict):
            continue
        try:
            out.append({
                'p_mw_min': float(row.get('p_mw_min', 0)),
                'p_mw_max': float(row.get('p_mw_max', 0)),
                'step': int(row.get('step', 0)),
            })
        except (TypeError, ValueError):
            continue
    out.sort(key=lambda r: (r['p_mw_min'], r['p_mw_max']))
    return out


def _opendss_line_flow_pick_step(bands, p_mw):
    if not bands:
        return 0
    try:
        pv = float(p_mw)
    except (TypeError, ValueError):
        pv = 0.0
    if pv < float(bands[0]['p_mw_min']):
        return int(bands[0]['step'])
    if pv > float(bands[-1]['p_mw_max']):
        return int(bands[-1]['step'])
    n = len(bands)
    for i, b in enumerate(bands):
        lo = float(b['p_mw_min'])
        hi = float(b['p_mw_max'])
        st = int(b['step'])
        if i == n - 1:
            if lo <= pv <= hi:
                return st
        elif lo <= pv < hi:
            return st
    return int(bands[-1]['step'])


def _opendss_find_line_name(ref, LinesDict, LinesDictId):
    if not ref:
        return None
    ref_s = str(ref).strip()
    if not ref_s:
        return None
    if LinesDict and ref_s in LinesDict:
        return LinesDict[ref_s]
    san = _sanitize_opendss_name(ref_s)
    if LinesDict and san in LinesDict:
        return LinesDict[san]
    for name, lid in (LinesDictId or {}).items():
        if str(lid) == ref_s or _sanitize_opendss_name(str(lid)) == san:
            return (LinesDict or {}).get(name, name)
    return None


def _opendss_line_p_mw(dss_mod, line_name, p_reference='p_from_mw', use_abs=True):
    dss_mod.Circuit.SetActiveElement(f'Line.{line_name}')
    powers = dss_mod.CktElement.Powers() or []
    n_cond = dss_mod.CktElement.NumConductors()
    n_ph = dss_mod.CktElement.NumPhases()
    term = 1 if str(p_reference or '').lower() == 'p_to_mw' else 0
    p_kw, _q = _opendss_terminal_pq_kw(powers, term, n_cond, n_ph)
    p_mw = p_kw / 1000.0
    if use_abs:
        p_mw = abs(p_mw)
    return p_mw


def _opendss_apply_line_flow_shunt_control(dss_mod, execute_dss_command, LinesDict, LinesDictId, max_iters=3):
    """
    Match pandapower line_flow_step_control: map monitored line P to shunt step.
    Exclusive with discrete voltage control, same as pandapower.
    """
    specs = [
        m for m in _opendss_shunt_meta.values()
        if m.get('line_flow_step_control') and not m.get('discrete_shunt_control')
    ]
    if not specs:
        return
    for _ in range(max_iters):
        changed = False
        for spec in specs:
            line_name = _opendss_find_line_name(
                spec.get('line_flow_reference_line_id'), LinesDict, LinesDictId)
            bands = spec.get('line_flow_bands') or []
            if not line_name or not bands:
                continue
            try:
                p_mw = _opendss_line_p_mw(
                    dss_mod, line_name,
                    spec.get('line_flow_p_reference') or 'p_from_mw',
                    spec.get('line_flow_p_use_abs', True),
                )
            except Exception as ex:
                print(f"[OpenDSS] Line-flow shunt: could not read line '{line_name}': {ex}")
                continue
            el_step = _opendss_line_flow_pick_step(bands, p_mw)
            step_pp = _opendss_shunt_step_to_pp(el_step, spec.get('zero_based'))
            if int(step_pp) == int(spec.get('step') or 0):
                continue
            spec['step'] = int(step_pp)
            p_now, q_now = _opendss_shunt_pq_at_pp_step(spec, step_pp)
            print(
                f"[OpenDSS] Line-flow shunt {spec.get('reactor_name')}: "
                f"|P|={p_mw:.2f} MW -> step {el_step} (Q={q_now} MVAr)"
            )
            _opendss_apply_shunt_rating(execute_dss_command, spec, p_now, q_now)
            changed = True
        if not changed:
            break
        execute_dss_command('solve')


def _format_opendss_bus_terminal(bus_name, phase=1, conn='wye'):
    """Return OpenDSS bus string with node notation, e.g. 'Bus5.1' or 'Bus5.1.2'."""
    try:
        p = int(phase)
    except (TypeError, ValueError):
        p = 1
    if p < 1 or p > 3:
        p = 1
    c = (conn or 'wye').strip().lower()
    if c == 'delta':
        p2 = 1 if p >= 3 else p + 1
        return f"{bus_name}.{p}.{p2}"
    return f"{bus_name}.{p}"


def _resolve_1ph_kv(bus_voltage_ll, conn='wye', explicit_kv=None):
    """Rated kV across a single-phase element.

    The bus vn_kv is the voltage between the two conductors, which is what
    OpenDSS uses as basekV for phases=1. It is not a three-phase line voltage,
    so it is not divided by sqrt(3).
    """
    if explicit_kv not in (None, '', '0'):
        try:
            return float(explicit_kv)
        except (TypeError, ValueError):
            pass
    try:
        v = float(bus_voltage_ll)
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 else 0.0


def _opendss_truthy(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('true', '1', 'yes', 'on')


def _opendss_center_tap_impedances(vk_percent, vkr_percent, vk_half_percent=None, vkr_half_percent=None):
    """Split the short-circuit impedance of a center-tapped transformer between its windings.

    vk/vkr are measured across the full secondary (X1-X3, 240 V). The half-winding values
    (X1-X2 or X2-X3, 120 V) are on the same kVA base; left blank they take the ANSI ratio
    R_half = 1.5 R_full, X_half = 1.2 X_full (OpenDSS and Kersting center-tap example).
    With a star model of the primary (zH) and each 120 V half (zL):
        full winding:  Z_full = zH + zL/2      half winding:  Z_half = zH + zL
    so zL = 2 (Z_half - Z_full) and zH = 2 Z_full - Z_half.
    Returns (%R_H, %R_L, %X_H, %X_L, warnings).
    """
    warnings = []
    r_full = max(float(vkr_percent), 0.0)
    x_full = math.sqrt(vk_percent ** 2 - vkr_percent ** 2) if vk_percent > vkr_percent else float(vk_percent)
    try:
        vkh = float(vk_half_percent) if vk_half_percent not in (None, '') else 0.0
    except (TypeError, ValueError):
        vkh = 0.0
    try:
        vkrh = float(vkr_half_percent) if vkr_half_percent not in (None, '') else 0.0
    except (TypeError, ValueError):
        vkrh = 0.0
    if vkh > 0:
        r_half = vkrh if vkrh > 0 else 1.5 * r_full
        x_half = math.sqrt(vkh ** 2 - r_half ** 2) if vkh > r_half else vkh
    else:
        r_half, x_half = 1.5 * r_full, 1.2 * x_full
    # Physical range: the half winding is at least as impedant as the full one and at most twice.
    r_half_c = min(max(r_half, r_full), 2.0 * r_full)
    x_half_c = min(max(x_half, 1.001 * x_full), 2.0 * x_full)
    if abs(r_half_c - r_half) > 1e-9 or abs(x_half_c - x_half) > 1e-6 * max(x_full, 1.0):
        warnings.append(
            'half-winding impedance outside [1, 2] x full-winding impedance; clamped to that range')
    r_l = 2.0 * (r_half_c - r_full)
    r_h = 2.0 * r_full - r_half_c
    x_l = 2.0 * (x_half_c - x_full)
    x_h = 2.0 * x_full - x_half_c
    return r_h, r_l, x_h, x_l, warnings


def _opendss_scan_split_phase(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName):
    """Find center-tapped Transformer 1ph secondaries and the Line 1ph network they feed."""
    global _opendss_split_phase_buses, _opendss_split_phase_lines, _opendss_center_tap_trafos
    _opendss_split_phase_buses = set()
    _opendss_split_phase_lines = set()
    _opendss_center_tap_trafos = set()

    def bus_name(ref):
        return BusbarsDictConnectionToName.get(ref) or _sanitize_opendss_name(ref)

    lines = []
    for el in (in_data or {}).values():
        if not isinstance(el, dict):
            continue
        typ = el.get('typ', '') or ''
        if typ.startswith('Transformer 1ph') and _opendss_truthy(el.get('center_tap', False)):
            a = el.get('busFrom') or el.get('hv_bus')
            b = el.get('busTo') or el.get('lv_bus')
            if not a or not b:
                continue
            na, nb = bus_name(a), bus_name(b)
            va = float(BusbarsDictVoltage.get(na) or 0)
            vb = float(BusbarsDictVoltage.get(nb) or 0)
            lv = nb if va >= vb else na
            _opendss_split_phase_buses.add(lv.lower())
            _opendss_center_tap_trafos.add(_sanitize_opendss_name(el.get('name', '')))
        elif typ.startswith('Line 1ph'):
            a, b = el.get('busFrom'), el.get('busTo')
            if a and b:
                lines.append((_sanitize_opendss_name(el.get('name', '')), bus_name(a), bus_name(b)))
    changed = True
    while changed:
        changed = False
        for name, a, b in lines:
            if name in _opendss_split_phase_lines:
                continue
            if a.lower() in _opendss_split_phase_buses or b.lower() in _opendss_split_phase_buses:
                _opendss_split_phase_lines.add(name)
                _opendss_split_phase_buses.update((a.lower(), b.lower()))
                changed = True


def _opendss_is_split_phase_bus(bus_name):
    return bool(bus_name) and str(bus_name).split('.')[0].lower() in _opendss_split_phase_buses


def _opendss_split_phase_terminal(bus_name, bus_voltage, phase, conn, explicit_kv=None):
    """Terminal and rated kV of a 1ph load or generator on a 120/240 V split-phase bus.

    The bus vn_kv is the full 240 V (leg to leg). Wye on phase 1 or 2 connects one leg to
    the neutral at vn/2; delta connects leg 1 to leg 2 at vn.
    """
    if conn == 'delta':
        kv = _resolve_1ph_kv(bus_voltage, 'delta', explicit_kv)
        return f"{bus_name}.1.2", kv, 'delta'
    leg = 2 if int(phase) == 2 else 1
    kv = _resolve_1ph_kv(float(bus_voltage or 0) / 2.0, 'wye', explicit_kv)
    return f"{bus_name}.{leg}", kv, 'wye'


def _opendss_split_phase_bus_voltages(dss_mod, user_vn_kv):
    """Leg voltages of a split-phase bus: V1N, V2N and V12 (kV, degrees), or None."""
    try:
        nodes = list(dss_mod.Bus.Nodes())
        volts = dss_mod.Bus.Voltages()
    except Exception:
        return None
    if 1 not in nodes or 2 not in nodes:
        return None
    ph = {}
    for k, n in enumerate(nodes):
        if 2 * k + 1 < len(volts):
            ph[n] = complex(volts[2 * k], volts[2 * k + 1]) / 1000.0
    v1, v2 = ph[1], ph[2]
    v12 = v1 - v2

    def mag_ang(v):
        return round(abs(v), 6), round(math.degrees(math.atan2(v.imag, v.real)), 4)
    (m1, a1), (m2, a2), (m12, a12) = mag_ang(v1), mag_ang(v2), mag_ang(v12)
    try:
        vn = float(user_vn_kv)
    except (TypeError, ValueError):
        vn = 0.0
    return {
        'vm_pu': (m12 / vn) if vn > 0 else 1.0, 'vm_kv': m12, 'va_degree': a12,
        'split_phase': True,
        'v_ph_kv': [m1, m2], 'va_ph_degree': [a1, a2],
        'v_ll_kv': [m12], 'va_ll_degree': [a12],
    }


def _element_phase_conn(element_data):
    try:
        phase = int(element_data.get('phase', 1) or 1)
    except (TypeError, ValueError):
        phase = 1
    if phase < 1 or phase > 3:
        phase = 1
    conn = (element_data.get('conn') or 'wye').strip().lower()
    if conn not in ('wye', 'delta'):
        conn = 'wye'
    return phase, conn

def _resolve_load_1ph_kv(bus_voltage_ll, conn, explicit_kv=None):
    """Rated kV for OpenDSS Load (phases=1): the voltage across the load."""
    if explicit_kv not in (None, '', '0'):
        try:
            return float(explicit_kv)
        except (TypeError, ValueError):
            return _resolve_1ph_kv(bus_voltage_ll, conn, None)
    return _resolve_1ph_kv(bus_voltage_ll, conn, None)


def _opendss_ckt_pq_mw(powers, terminal_index=0):
    """Extract P/Q in MW/MVAr for any element terminal (1ph or 3ph)."""
    if not powers or len(powers) < 2:
        return 0.0, 0.0
    try:
        n_conductors = dss.CktElement.NumConductors()
        n_phases = dss.CktElement.NumPhases()
    except Exception:
        n_conductors = 0
        n_phases = 3
    p_kw, q_kvar = _opendss_terminal_pq_kw(powers, terminal_index, n_conductors, n_phases)
    p_mw = p_kw / 1000.0 if not math.isnan(p_kw) else 0.0
    q_mvar = q_kvar / 1000.0 if not math.isnan(q_kvar) else 0.0
    return p_mw, q_mvar


# DC-side elements (DC buses, DC loads/sources, converters and DC cables) have no OpenDSS
# model. Their type names contain "Bus" / "Line" / "Load", which the builders below would
# otherwise read as AC buses, lines and loads, so they are removed before building.
_DC_ONLY_PREFIXES = ("DC Bus", "DC Line", "Load DC", "Source DC", "VSC", "B2B VSC")


def _opendss_merge_parallel(elem):
    """A line or transformer with n parallel systems as the single element OpenDSS has for it.

    Impedances are divided by n; capacitance, rated current, rated power and iron losses are
    multiplied by n. The relative values of a transformer (vk, vkr, i0) stay as they are. The
    derating factor of a line goes into its rated current, as pandapower's loading has it.
    """
    typ = str(elem.get('typ') or '')
    is_line = typ.startswith('Line')
    if not is_line and not typ.startswith(('Transformer', 'Two Winding Transformer', 'Three Winding Transformer')):
        return elem
    n = _opendss_float(elem.get('parallel'), 1.0)
    n = n if n >= 1 else 1.0
    derating = _opendss_float(elem.get('df'), 1.0) if is_line else 1.0
    derating = derating if derating > 0 else 1.0
    if n == 1.0 and derating == 1.0:
        return elem
    merged = dict(elem, parallel=1)
    factors = {}
    if is_line:
        merged['df'] = 1
        for key in ('r_ohm_per_km', 'x_ohm_per_km', 'r0_ohm_per_km', 'x0_ohm_per_km'):
            factors[key] = 1.0 / n
        for key in ('c_nf_per_km', 'c0_nf_per_km', 'g_us_per_km', 'g0_us_per_km'):
            factors[key] = n
        factors['max_i_ka'] = n * derating
    else:
        for key in ('sn_mva', 'sn_kva', 'sn_hv_mva', 'sn_mv_mva', 'sn_lv_mva', 'pfe_kw'):
            factors[key] = n
        for key in ('xn_ohm', 'rn_ohm'):
            factors[key] = 1.0 / n
    for key, factor in factors.items():
        try:
            merged[key] = float(elem[key]) * factor
        except (KeyError, TypeError, ValueError):
            pass   # not there or not a number: as it was
    return merged


def _opendss_reference_generator_as_source(in_data):
    """An island without external grid: its reference generator is the voltage source of the circuit.

    OpenDSS needs a source to calculate anything. pandapower takes the generator marked as
    reference; here the same one (or the largest) goes in as a stiff source under its own name, so
    that its P and Q are what the rest of the island needs. Returns (elements, message or None).
    """
    if not isinstance(in_data, dict):
        return in_data, None
    generators = {}
    for key, elem in in_data.items():
        typ = str(elem.get('typ') or '') if isinstance(elem, dict) else ''
        if typ.startswith(('External Grid', 'Source 1ph')) and _opendss_in_service(elem):
            return in_data, None
        if re.fullmatch(r'Generator\d*', typ) and elem.get('bus') and _opendss_in_service(elem):
            generators[key] = elem
    if not generators:
        return in_data, None
    marked = [k for k, g in generators.items() if _opendss_is_true(g.get('slack'))]
    key = max(marked or generators, key=lambda k: _opendss_float(generators[k].get('sn_mva'), 0.0))
    gen = generators[key]
    source = {'typ': 'External Grid0', 'name': gen.get('name'), 'id': gen.get('id'), 'bus': gen['bus'],
              'userFriendlyName': gen.get('userFriendlyName'), 'vm_pu': gen.get('vm_pu') or 1.0, 'va_degree': 0,
              's_sc_max_mva': 1e6, 's_sc_min_mva': 1e6, 'rx_max': 0.1, 'rx_min': 0.1, 'r0x0_max': 0.1, 'x0x_max': 1.0,
              'in_service': True}
    label = gen.get('userFriendlyName') or gen.get('name')
    return ({**{k: v for k, v in in_data.items() if k != key}, key: source},
            f"No external grid: generator '{label}' holds the voltage and supplies what the island needs.")


# STATCOMs that hold their bus voltage in the present load flow: generator name -> (min, max) kvar
_opendss_statcoms = {}
# Load flow option: loads keep their set power at any voltage, as in pandapower
_opendss_loads_keep_power = False


def _opendss_controlled_operating_point(in_data, network, frequency):
    """What the park and plant controllers of the diagram set, from the pandapower load flow.

    OpenDSS has no such controllers. As in the harmonic study, the reactive power of the turbines
    and STATCOMs, the reactor steps and the taps of the controlled load flow go in as fixed values.
    Returns (elements, messages).
    """
    import harmonic_operating_point as hop

    names = [f"'{e.get('userFriendlyName') or e.get('name')}'" for e in in_data.values()
             if isinstance(e, dict) and re.sub(r'\d+$', '', str(e.get('typ') or '')) in _OPENDSS_TYPE_LABELS]
    op = hop.controlled_operating_point(network, frequency)
    if not op.get('ok'):
        return in_data, [f"The controllers {', '.join(names)} are left out: the pandapower load flow that "
                         f"would give their set points did not solve ({op.get('error')})."]
    fixed = {key: e for key, e in hop.apply_operating_point(in_data, op).items()
             if not isinstance(e, dict) or re.sub(r'\d+$', '', str(e.get('typ') or '')) not in _OPENDSS_TYPE_LABELS}
    return fixed, [f"OpenDSS has no model for {', '.join(names)}: the reactive power, reactor steps and taps "
                   "they set come from the pandapower load flow of this diagram."] if names else []


def _opendss_statcoms_hold_voltage(in_data):
    """Mark the STATCOMs that hold set_vm_pu on their own.

    A Plant Supervisory Controller sets the reactive power of its STATCOMs itself, and OpenDSS has
    no such controller: with one in the diagram they stay out, and a warning says so.
    """
    if not isinstance(in_data, dict):
        return in_data
    if any(str(e.get('typ') or '').startswith('PlantSupervisoryController') and _opendss_in_service(e)
           for e in in_data.values() if isinstance(e, dict)):
        return in_data
    return {key: dict(e, _hold_vm_pu=_opendss_float(e.get('set_vm_pu'), 1.0))
            if isinstance(e, dict) and re.fullmatch(r'SSC\d*', str(e.get('typ') or ''))
            and e.get('q_inject_mvar') is None and e.get('set_vm_pu') not in (None, '') else e
            for key, e in in_data.items()}


# Names of the DC elements left out of the present study, for the message to the user
_opendss_dc_left_out = []


def _without_dc_elements(in_data):
    """The elements an OpenDSS study works with: AC only, parallel systems merged into one."""
    if not isinstance(in_data, dict):
        return in_data
    kept = {}
    dropped = _opendss_dc_left_out
    dropped.clear()
    dc_buses = {elem.get('name') for elem in in_data.values()
                if isinstance(elem, dict) and str(elem.get('typ', '')).startswith('DC Bus')}
    for key, elem in in_data.items():
        typ = elem.get('typ', '') if isinstance(elem, dict) else ''
        if isinstance(typ, str) and typ.startswith('DC Bus'):
            continue        # says nothing that its converters, loads and cables do not
        dc_cable = typ == 'Line' and (elem.get('busFrom') in dc_buses or elem.get('busTo') in dc_buses)
        if isinstance(typ, str) and typ.startswith(_DC_ONLY_PREFIXES) or dc_cable:
            dropped.append(elem.get('userFriendlyName') or elem.get('name') or typ)
            continue
        kept[key] = _opendss_merge_parallel(elem) if isinstance(elem, dict) else elem
    if dropped:
        print(f"OpenDSS: DC elements are not modelled and were left out: {', '.join(map(str, dropped))}")
    return kept


def _collect_voltage_bases_from_in_data(in_data, BusbarsDictVoltage):
    """Build OpenDSS voltagebases list from buses and equipment rated voltages."""
    levels = set()
    for v in (BusbarsDictVoltage or {}).values():
        try:
            fv = float(v)
            if fv > 0:
                levels.add(fv)
        except (TypeError, ValueError):
            pass
    for elem in in_data.values():
        typ = elem.get('typ', '')
        for key in ('vn_kv', 'vn_hv_kv', 'vn_lv_kv', 'vn_mv_kv', 'kV', 'kv'):
            raw = elem.get(key)
            if raw in (None, '', '0'):
                continue
            try:
                fv = float(raw)
                if fv > 0:
                    levels.add(fv)
            except (TypeError, ValueError):
                pass
    return sorted(levels, reverse=True)

def _resolve_external_grid_basekv(in_data, bus_basekv, bus_ref=None):
    """Use transformer HV rating when slack bus vn_kv was imported at LV level.

    Only transformers whose HV side is the slack bus count: a grid on a 22 kV generator bus in a
    network that also has 380 kV transformers (CIGRE HV) is not mislabelled.
    """
    try:
        bus_kv = float(bus_basekv)
    except (TypeError, ValueError):
        bus_kv = 110.0
    slack = _sanitize_opendss_name(bus_ref).lower() if bus_ref else None
    hv_levels = []
    for elem in in_data.values():
        if not isinstance(elem, dict):
            continue
        typ = elem.get('typ', '')
        if not (typ.startswith('Transformer') or typ.startswith('Two Winding')):
            continue
        if slack is not None:
            hv_ref = elem.get('busFrom') or elem.get('hv_bus')
            if not hv_ref or _sanitize_opendss_name(hv_ref).lower() != slack:
                continue
        try:
            hv = float(elem.get('vn_hv_kv') or 0)
            if hv > 0:
                hv_levels.append(hv)
        except (TypeError, ValueError):
            pass
    if hv_levels and bus_kv < max(hv_levels):
        return max(hv_levels)
    return bus_kv


def _thevenin_impedance_ohm(vn_kv_ll, s_sc_mva, rx, r0x0=None, s_sc_min_mva=None):
    """Pandapower-compatible Thevenin R/X in Ohm (|Z| = vn_kv^2 / s_sc_mva, rx = R/X)."""
    import math
    vn = float(vn_kv_ll)
    s_sc = float(s_sc_mva)
    rx = float(rx)
    if vn <= 0 or s_sc <= 0.1 or rx <= 0:
        return None
    z = (vn ** 2) / s_sc
    x = z / math.sqrt(1.0 + rx * rx)
    r = rx * x
    if r0x0 and float(r0x0) > 0 and s_sc_min_mva and float(s_sc_min_mva) > 0.1:
        z0 = (vn ** 2) / float(s_sc_min_mva)
        r0x0f = float(r0x0)
        x0 = z0 / math.sqrt(1.0 + r0x0f * r0x0f)
        r0 = r0x0f * x0
    else:
        r0, x0 = r, x
    return r, x, r0, x0


def _ext_grid_vsource_impedance(element_data, bus_voltage_ll):
    """Build OpenDSS Vsource impedance clause from external grid SC parameters.

    Always includes Mvasc3 (Electrisim s_sc_max_mva) so exported DSS scripts show
    short-circuit power. When R/X is known, Thevenin ohms follow so they govern.
    """
    try:
        s_sc_max = float(element_data.get('s_sc_max_mva') or 10000.0)
    except (TypeError, ValueError):
        s_sc_max = 10000.0
    try:
        rx_max = float(element_data.get('rx_max') or 0)
    except (TypeError, ValueError):
        rx_max = 0.0
    try:
        s_sc_min = float(element_data.get('s_sc_min_mva') or 0)
    except (TypeError, ValueError):
        s_sc_min = 0.0
    try:
        r0x0_max = float(element_data.get('r0x0_max') or 0)
    except (TypeError, ValueError):
        r0x0_max = 0.0

    if s_sc_max <= 0.1:
        s_sc_max = 10000.0

    thev = _thevenin_impedance_ohm(
        bus_voltage_ll, s_sc_max, rx_max, r0x0_max,
        s_sc_min if s_sc_min > 0.1 else None,
    )
    mvasc_part = f" Mvasc3={s_sc_max:g}"
    if s_sc_min > 0.1:
        mvasc_part += f" Mvasc1={s_sc_min:g}"
    if rx_max > 0:
        mvasc_part += f" x1r1={1.0 / rx_max:g}"
    if thev is not None:
        r, x, r0, x0 = thev
        return (
            'thevenin',
            f"{mvasc_part} R1={r:.9g} X1={x:.9g} R0={r0:.9g} X0={x0:.9g}",
            s_sc_max,
        )
    return 'mvasc3', mvasc_part, s_sc_max


def _prescan_external_grid(in_data):
    """Read first External Grid or Source 1ph element for New Circuit / Vsource.source setup."""
    for _elem in in_data.values():
        typ = _elem.get('typ', '')
        if not (typ.startswith('External Grid') or typ.startswith('Source 1ph')):
            continue
        bus_ref = _elem.get('bus', '')
        ext_bus = _sanitize_opendss_name(bus_ref)
        try:
            ext_pu = float(_elem.get('vm_pu', 1.0) or 1.0)
        except (TypeError, ValueError):
            ext_pu = 1.0
        try:
            ext_angle = float(_elem.get('va_degree', 0) or 0)
        except (TypeError, ValueError):
            ext_angle = 0.0
        if ext_pu == 0:
            ext_pu = 1.0
        ext_basekv = None
        for _belem in in_data.values():
            if 'Bus' in _belem.get('typ', '') and _sanitize_opendss_name(_belem.get('name', '')) == ext_bus:
                ext_basekv = _resolve_external_grid_basekv(in_data, _belem.get('vn_kv', 110), bus_ref)
                break
        if ext_basekv is None:
            ext_basekv = 110.0
        mode, imp_suffix, mvasc3 = _ext_grid_vsource_impedance(_elem, ext_basekv)
        phases = 1 if typ.startswith('Source 1ph') else 3
        phase, conn = _element_phase_conn(_elem)
        bus_terminal = _format_opendss_bus_terminal(ext_bus, phase, conn)
        if phases == 1:
            ext_basekv = _resolve_1ph_kv(ext_basekv, conn, _elem.get('kv'))
        return {
            'bus': ext_bus,
            'bus_terminal': bus_terminal,
            'basekv': ext_basekv,
            'pu': ext_pu,
            'angle': ext_angle,
            'mode': mode,
            'impedance_suffix': imp_suffix,
            'mvasc3': mvasc3,
            'phases': phases,
            'element': _elem,
            'typ': typ,
        }
    return None


def _new_circuit_command(ext_scan):
    """OpenDSS New Circuit line including Mvasc3 (s_sc_max_mva) when known."""
    if not ext_scan:
        return 'New Circuit.OpenDSS_Circuit'
    parts = [
        f"New Circuit.OpenDSS_Circuit bus1={ext_scan.get('bus_terminal', ext_scan['bus'])}",
        f"basekv={ext_scan['basekv']}",
        f"pu={ext_scan['pu']}",
        f"phases={ext_scan.get('phases', 3)}",
        f"angle={ext_scan['angle']}",
    ]
    if ext_scan.get('mvasc3'):
        # Mvasc1 too: OpenDSS keeps its 2100 MVA default otherwise, and with a weak grid
        # (CIGRE LV, 100 MVA) Mvasc1 > 1.5 * Mvasc3 has no real R0 and New Circuit fails (error 303).
        # The Vsource edit that follows sets the real sequence impedances.
        parts.append(f"Mvasc3={ext_scan['mvasc3']} Mvasc1={ext_scan['mvasc3']}")
    return ' '.join(parts)

def _bus_vm_pu_from_opendss(V1_mag_ll_kv, BusbarsDictVoltage, matched_bus_id):
    """Per-unit L-L voltage of the active bus on the diagram vn_kv (see _opendss_pu_base_kv_ll)."""
    if V1_mag_ll_kv != V1_mag_ll_kv:
        return 1.0
    base_kv = _opendss_pu_base_kv_ll(dss, BusbarsDictVoltage.get(matched_bus_id))
    return V1_mag_ll_kv / base_kv if base_kv else 1.0


def _apply_equipment_bus_voltages(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName):
    """Override bus vn_kv using transformer LV rating, PV kV, and external grid context."""
    def bus_key(ref):
        if not ref:
            return None
        name = _sanitize_opendss_name(ref)
        return BusbarsDictConnectionToName.get(name, name)

    for elem in in_data.values():
        typ = elem.get('typ', '')
        if typ.startswith('Transformer') or typ.startswith('Two Winding'):
            bt = bus_key(elem.get('busTo') or elem.get('lv_bus'))
            try:
                vn_lv = float(elem.get('vn_lv_kv') or 0)
            except (TypeError, ValueError):
                continue
            # HV bus keeps network vn_kv (e.g. 10.6 kV); vn_hv_kv is transformer nameplate only.
            # So does the LV bus: per-unit voltages refer to the bus, and a 0.69 kV bus behind a
            # 0.65 kV winding read 1.12 instead of 1.06 pu. Only a bus without a voltage, or with
            # one of another level, takes that of the winding.
            if vn_lv > 0 and bt in BusbarsDictVoltage:
                own = _opendss_float(BusbarsDictVoltage[bt], 0.0)
                if typ.startswith('Transformer 1ph') or not own > 0 or not 0.8 <= own / vn_lv <= 1.25:
                    BusbarsDictVoltage[bt] = vn_lv
        elif typ.startswith('PVSystem'):
            b = bus_key(elem.get('bus'))
            try:
                kv = float(elem.get('kv') or elem.get('kV') or 0)
            except (TypeError, ValueError):
                kv = 0
            if kv > 0 and b in BusbarsDictVoltage:
                BusbarsDictVoltage[b] = kv
        elif typ.startswith('External Grid'):
            b = bus_key(elem.get('bus'))
            if b in BusbarsDictVoltage:
                BusbarsDictVoltage[b] = _resolve_external_grid_basekv(
                    in_data, BusbarsDictVoltage[b], elem.get('bus'))

def create_busbars(in_data, dss, export_commands=False, opendss_commands=None):
    """Create busbars in OpenDSS circuit - Let OpenDSS handle bus creation automatically  when elements are connected"""
    _opendss_pv_generators.clear()
    _opendss_generators_by_source.clear()
    _opendss_statcoms.clear()
    BusbarsDictVoltage = {}  
    BusbarsDictConnectionToName = {}
    if opendss_commands is None:
        opendss_commands = []  
   
    
        # Collect bus information from input data for reference
    bus_elements = {}
    for x in in_data:         
        if "Bus" in in_data[x]['typ']:
            bus_name_raw = in_data[x]['name']
            bus_name = _sanitize_opendss_name(bus_name_raw)
            bus_id = in_data[x].get('id', bus_name_raw)  # Get ID for error messages
            bus_voltage_raw = in_data[x].get('vn_kv', None)
            
            # Validate bus voltage
            if bus_voltage_raw is None:
                error_msg = (
                    f"Bus '{bus_name_raw}' (ID: {bus_id}) is missing the 'vn_kv' (nominal voltage) attribute.\n\n"
                    f"Please set the nominal voltage in kV for this bus element.\n"
                    f"Common values: 110, 30, 20, 10, etc."
                )
                raise ValueError(error_msg)
            
            # Convert to float and validate it's a positive number
            try:
                bus_voltage = float(bus_voltage_raw)
            except (ValueError, TypeError):
                error_msg = (
                    f"Bus '{bus_name_raw}' (ID: {bus_id}) has an invalid 'vn_kv' value: '{bus_voltage_raw}'.\n\n"
                    f"The voltage must be a positive number in kV.\n"
                    f"Common values: 110, 30, 20, 10, etc."
                )
                raise ValueError(error_msg)
            
            # Check if voltage is zero or negative
            if bus_voltage <= 0:
                error_msg = (
                    f"Bus '{bus_name_raw}' (ID: {bus_id}) has an invalid voltage: {bus_voltage} kV.\n\n"
                    f"The nominal voltage must be a positive number greater than 0.\n"
                    f"Common values: 110, 30, 20, 10, etc.\n\n"
                    f"Please correct the 'vn_kv' attribute for this bus element."
                )
                raise ValueError(error_msg)
            
            bus_elements[bus_name] = bus_name
            BusbarsDictVoltage[bus_name] = bus_voltage
    
    # Map both bus name and bus id (cell id) to the sanitized bus name for OpenDSS.
    # This ensures that any reference (original name with spaces, sanitized name,
    # cell id with # or _) resolves to the same space-free OpenDSS bus name.
    for bus_name in bus_elements.keys():
        BusbarsDictConnectionToName[bus_name] = bus_name
    for x in in_data:
        if "Bus" in in_data[x].get('typ', ''):
            bus_name_raw = in_data[x].get('name', '')
            bus_name = _sanitize_opendss_name(bus_name_raw)
            bus_id = in_data[x].get('id', '')
            # Map original name (with spaces) to sanitized name
            if bus_name_raw and bus_name_raw != bus_name:
                BusbarsDictConnectionToName[bus_name_raw] = bus_name
            if bus_name and bus_id and bus_id != bus_name:
                BusbarsDictConnectionToName[bus_id] = bus_name
                BusbarsDictConnectionToName[bus_id.replace('#', '_')] = bus_name
                BusbarsDictConnectionToName[bus_id.replace('_', '#')] = bus_name  

    _apply_equipment_bus_voltages(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName)
    
    return BusbarsDictVoltage, BusbarsDictConnectionToName

def create_other_elements(in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName, export_commands=False, opendss_commands=None, execute_dss_command=None):
    """Create other elements in OpenDSS circuit"""
    global _opendss_shunt_meta
    _opendss_shunt_meta = {}
    _opendss_load_parts.clear()
    if opendss_commands is None:
        opendss_commands = []
    
    # If execute_dss_command is not provided, create a default one
    if execute_dss_command is None:
        def execute_dss_command(command):
            """Execute DSS command and optionally collect it for export"""
            print(f"[OpenDSS] {command}")  # Log all commands
            dss.Text.Command(command)  # Use Text.Command (run_command is deprecated)
            if export_commands:
                opendss_commands.append(command)
    
    # Initialize tracking dictionaries
    LinesDict = {}
    LinesDictId = {}
    LoadsDict = {}
    LoadsDictId = {}
    TransformersDict = {}
    TransformersDictId = {}
    Transformers3WDict = {}
    Transformers3WDictId = {}
    ShuntsDict = {}
    ShuntsDictId = {}
    CapacitorsDict = {}
    CapacitorsDictId = {}
    GeneratorsDict = {}
    GeneratorsDictId = {}
    StoragesDict = {}
    StoragesDictId = {}
    PVSystemsDict = {}
    PVSystemsDictId = {}
    ExternalGridsDict = {}
    ExternalGridsDictId = {}
    
    # Track which elements have already been created to prevent duplicates
    created_elements = set()


    
    # First pass: create External Grid / Source 1ph (Vsource) so the slack bus is defined before other elements
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if "Bus" in element_type or element_type == "PowerFlowOpenDss Parameters":
                continue
            if element_type.startswith("Source 1ph"):
                if 'bus' not in element_data or element_data['bus'] not in BusbarsDictConnectionToName:
                    continue
                create_source_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command)
                ExternalGridsDict[element_name] = element_name
                ExternalGridsDictId[element_name] = element_id
                continue
            if not element_type.startswith("External Grid"):
                continue
            if 'bus' not in element_data or element_data['bus'] not in BusbarsDictConnectionToName:
                continue
            create_external_grid_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command)
            ExternalGridsDict[element_name] = element_name
            ExternalGridsDictId[element_name] = element_id
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Extract the circuit source element name (first ext grid mapped to Vsource.source)
    circuit_source_element_name = None
    for item in created_elements:
        if isinstance(item, str) and item.startswith('circuit_source_element:'):
            circuit_source_element_name = item.split(':', 1)[1]
            break

    # Second pass: create Lines and Impedances (establish bus connectivity at same voltage level)
    _opendss_scan_split_phase(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName)

    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Line 1ph"):
                create_line_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command)
            elif "Line" in element_type:
                create_line_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Impedance"):
                create_impedance_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Third pass: create 2-winding Transformers (exclude Three Winding Transformer)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Transformer 1ph"):
                create_transformer_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command)
            elif (element_type.startswith("Transformer") or element_type.startswith("Two Winding Transformer")) and not element_type.startswith("Three Winding Transformer"):
                create_transformer_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Third-b pass: create 3-winding Transformers
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Three Winding Transformer"):
                create_transformer3w_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, Transformers3WDict, Transformers3WDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Fourth pass: create Shunt elements (Reactors, Capacitors) - constant impedance elements
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Shunt Reactor"):
                create_shunt_reactor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, ShuntsDict, ShuntsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Capacitor"):
                create_capacitor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, CapacitorsDict, CapacitorsDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Fifth pass: create power injection elements (Generators, Loads, Storage, PVSystems)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if "Bus" in element_type or element_type == "PowerFlowOpenDss Parameters":
                continue
            if element_type.startswith("External Grid") or element_type.startswith("Source 1ph") or "Line" in element_type or element_type.startswith("Transformer") or element_type.startswith("Two Winding Transformer") or element_type.startswith("Three Winding") or element_type.startswith("Shunt Reactor") or element_type.startswith("Capacitor"):
                continue
            if element_type.startswith("Load 1ph"):
                create_load_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith(("Asymmetric Load", "Ward", "Extended Ward")):
                create_split_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Load"):
                create_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Motor"):
                # Motors are modeled as Loads in OpenDSS
                create_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Static Generator") or element_type.startswith("Wind Turbine"):
                create_static_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Asymmetric Static Generator"):
                create_static_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Generator 1ph"):
                create_generator_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Generator"):
                create_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Storage"):
                create_storage_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, StoragesDict, StoragesDictId, created_elements, execute_dss_command)
            elif element_type.startswith("PVSystem"):
                create_pvsystem_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, PVSystemsDict, PVSystemsDictId, created_elements, execute_dss_command)
            elif re.fullmatch(r'SSC\d*', element_type):
                create_ssc_element(dss, element_data, element_name, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command, GeneratorsDict, GeneratorsDictId)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Sixth pass: create Switch elements (OpenDSS: open/close Lines, disable Transformers, or Reactor for bus-bus)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            if not element_type.startswith("Switch"):
                continue
            create_switch_element(dss, element_data, LinesDict, TransformersDict, BusbarsDictConnectionToName, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Seventh pass: create OpenDSS control elements after their controlled equipment exists.
    # These are not electrical terminals, so their canvas attachment is a reference rather
    # than a bus connection.
    controls = None
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if opendss_controls.is_control(element_data):
                if controls is None:
                    controls = opendss_controls.Controls(
                        dss, in_data, execute_dss_command or dss.Text.Command, _opendss_warn, _resolve_controlled_element,
                        _sanitize_opendss_name, _opendss_in_service, LinesDict, TransformersDict, Transformers3WDict,
                        CapacitorsDict, StoragesDict)
                    (execute_dss_command or dss.Text.Command)('set MaxControlIter=100')
                {'R': controls.reg_control, 'C': controls.cap_control, 'S': controls.storage_controller}[element_type[0]](
                    element_name, element_data)
            elif element_type.startswith('WindTurbineController'):
                # Pref applied to linked Wind Turbine on the frontend for snapshot studies.
                pass
        except ValueError:
            raise
        except Exception as e:
            print(f'[OpenDSS] Control element creation failed: {e}')
            continue

    _opendss_warn_left_out(in_data, created_elements)

    # After all elements: set voltage bases and run calcv so OpenDSS assigns correct base kV
    # to every bus (including those with PVSystems/Loads). Running calcv before power
    # injection elements can leave the first solve at zero power until the circuit is rebuilt.
    try:
        vb_list = _collect_voltage_bases_from_in_data(in_data, BusbarsDictVoltage)
        if vb_list:
            execute_dss_command('set voltagebases=[' + ','.join(str(v) for v in vb_list) + ']')
        execute_dss_command('calcv')
    except Exception:
        pass

    return (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
            Transformers3WDict, Transformers3WDictId,
            ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
            StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
            circuit_source_element_name)

# Individual element creation functions - OpenDSS single-phase elements
def create_load_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        return
    phase, conn = _element_phase_conn(element_data)
    if _opendss_is_split_phase_bus(bus_name):
        # 120/240 V service: wye = one leg to neutral (120 V), delta = leg to leg (240 V).
        bus_terminal, kv, conn = _opendss_split_phase_terminal(
            bus_name, bus_voltage, phase, conn, element_data.get('kv'))
    else:
        # Delta 1ph loads need two energized nodes; radial Line 1ph (wye) only energizes one.
        if conn == 'delta':
            _opendss_warn(
                f"Load '{element_name}' conn=delta on single-phase radial feeder; using wye (L-N) on phase {phase}"
            )
            conn = 'wye'
        bus_terminal = _format_opendss_bus_terminal(bus_name, phase, conn)
        kv = _resolve_load_1ph_kv(bus_voltage, conn, element_data.get('kv'))
    if element_data.get('p_kw') not in (None, ''):
        p_kw = float(element_data.get('p_kw') or 0)
    else:
        p_kw = float(element_data.get('p_mw', 0) or 0) * 1000
    if element_data.get('q_kvar') not in (None, ''):
        q_kvar = float(element_data.get('q_kvar') or 0)
    else:
        q_kvar = float(element_data.get('q_mvar', 0) or 0) * 1000
    load_name = element_name.replace(' ', '_')
    try:
        load_cmd = f"New Load.{load_name} phases=1 Bus1={bus_terminal} kV={kv} kW={p_kw} kvar={q_kvar} conn={conn}"
        spectrum = element_data.get('spectrum', 'defaultload')
        if spectrum and str(spectrum).lower() != 'none':
            load_cmd += f" spectrum={spectrum}"
        pct_series_rl = element_data.get('pctSeriesRL', '')
        if pct_series_rl not in ('', None):
            load_cmd += f" %SeriesRL={float(pct_series_rl)}"
        execute_dss_command(load_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Load.{load_name}.enabled=no')
        LoadsDict[element_name] = load_name
        LoadsDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


def create_generator_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        return
    phase, conn = _element_phase_conn(element_data)
    if _opendss_is_split_phase_bus(bus_name):
        bus_terminal, kv, conn = _opendss_split_phase_terminal(
            bus_name, bus_voltage, phase, conn, element_data.get('kv'))
    else:
        if conn == 'delta':
            _opendss_warn(
                f"Generator '{element_name}' conn=delta on single-phase radial feeder; using wye (L-N) on phase {phase}"
            )
            conn = 'wye'
        bus_terminal = _format_opendss_bus_terminal(bus_name, phase, conn)
        kv = _resolve_load_1ph_kv(bus_voltage, conn, element_data.get('kv'))
    if element_data.get('p_kw') not in (None, ''):
        p_kw = float(element_data.get('p_kw') or 0)
    else:
        p_kw = float(element_data.get('p_mw', 0) or 0) * 1000
    if element_data.get('q_kvar') not in (None, ''):
        q_kvar = float(element_data.get('q_kvar') or 0)
    else:
        q_kvar = float(element_data.get('q_mvar', 0) or 0) * 1000
    try:
        model = int(element_data.get('model', 1) or 1)
    except (TypeError, ValueError):
        model = 1
    gen_name = element_name.replace(' ', '_')
    try:
        gen_cmd = (
            f"New Generator.{gen_name} phases=1 Bus1={bus_terminal} kV={kv} "
            f"kW={p_kw} kvar={q_kvar} Model={model} conn={conn}"
        )
        sn_kva = element_data.get('sn_kva')
        if sn_kva not in (None, '', '0', 0):
            gen_cmd += f" kVA={float(sn_kva)}"
        spectrum = element_data.get('spectrum', 'defaultgen')
        if spectrum and str(spectrum).lower() != 'none':
            gen_cmd += f" spectrum={spectrum}"
        execute_dss_command(gen_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Generator.{gen_name}.enabled=no')
        GeneratorsDict[element_name] = gen_name
        GeneratorsDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


def create_line_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_from_ref = element_data.get('busFrom')
    bus_to_ref = element_data.get('busTo')
    if not bus_from_ref or not bus_to_ref:
        return
    bus_from_name = BusbarsDictConnectionToName.get(bus_from_ref) or _sanitize_opendss_name(bus_from_ref)
    bus_to_name = BusbarsDictConnectionToName.get(bus_to_ref) or _sanitize_opendss_name(bus_to_ref)
    phase, conn = _element_phase_conn(element_data)
    t1 = _format_opendss_bus_terminal(bus_from_name, phase, conn)
    t2 = _format_opendss_bus_terminal(bus_to_name, phase, conn)
    r_ohm_per_km = float(element_data.get('r_ohm_per_km', 0.122) or 0.122)
    x_ohm_per_km = float(element_data.get('x_ohm_per_km', 0.112) or 0.112)
    length_km = float(element_data.get('length_km', 1) or 1)
    c_nf_per_km = element_data.get('c_nf_per_km')
    try:
        if element_name in _opendss_split_phase_lines:
            # Triplex service drop / secondary: legs 1 and 2, self (r, x) and mutual (rm, xm)
            # impedance per conductor; the neutral is Kron-reduced (ideal return).
            rm = _opendss_float(element_data.get('rm_ohm_per_km'), 0.0)
            xm = _opendss_float(element_data.get('xm_ohm_per_km'), 0.0)
            line_cmd = (
                f'New Line.{element_name} phases=2 Bus1={bus_from_name}.1.2 Bus2={bus_to_name}.1.2 '
                f'rmatrix=[{r_ohm_per_km} | {rm} {r_ohm_per_km}] '
                f'xmatrix=[{x_ohm_per_km} | {xm} {x_ohm_per_km}] '
                f'Length={length_km} units=km'
            )
            if c_nf_per_km not in (None, '', '0', 0):
                c = float(c_nf_per_km)
                line_cmd += f' cmatrix=[{c} | 0 {c}]'
            else:
                line_cmd += ' cmatrix=[0 | 0 0]'
        else:
            line_cmd = f'New Line.{element_name} phases=1 Bus1={t1} Bus2={t2} R1={r_ohm_per_km} X1={x_ohm_per_km} Length={length_km} units=km'
            if c_nf_per_km not in (None, '', '0', 0):
                line_cmd += f' C1={float(c_nf_per_km)}'
        execute_dss_command(line_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Line.{element_name}.enabled=no')
        LinesDict[element_name] = element_name
        LinesDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


def create_source_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        raise ValueError(f"Missing voltage for bus '{bus_name}' connected to Source 1ph '{element_name}'.")
    phase, conn = _element_phase_conn(element_data)
    bus_terminal = _format_opendss_bus_terminal(bus_name, phase, conn)
    basekv = _resolve_1ph_kv(bus_voltage, conn, element_data.get('kv'))
    vm_pu = float(element_data.get('vm_pu', 1.0) or 1.0)
    if vm_pu == 0:
        vm_pu = 1.0
    try:
        angle = float(element_data.get('va_degree', 0) or 0)
    except (TypeError, ValueError):
        angle = 0.0
    mode, imp_suffix, mvasc3 = _ext_grid_vsource_impedance(element_data, bus_voltage)
    imp_part = imp_suffix if imp_suffix else (f" mvasc3={mvasc3}" if mvasc3 else '')
    if 'circuit_source_configured' not in created_elements:
        edit_cmd = (f"Edit Vsource.source Bus1={bus_terminal} basekv={basekv} "
                    f"pu={vm_pu} Phases=1 angle={angle}{imp_part}")
        execute_dss_command(edit_cmd)
        created_elements.add('circuit_source_configured')
        created_elements.add(f'circuit_source_element:{element_name}')
    else:
        execute_dss_command(
            f"New Vsource.{element_name} Bus1={bus_terminal} basekv={basekv} "
            f"pu={vm_pu} Phases=1 angle={angle}{imp_part}"
        )
    in_service = element_data.get('in_service', True)
    is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
    if not is_in_service:
        target = 'Vsource.source' if f'circuit_source_element:{element_name}' in created_elements else f'Vsource.{element_name}'
        execute_dss_command(f'{target}.enabled=no')
    created_elements.add(element_name)


def create_transformer_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_from_ref = element_data.get('busFrom') or element_data.get('hv_bus')
    bus_to_ref = element_data.get('busTo') or element_data.get('lv_bus')
    if not bus_from_ref or not bus_to_ref:
        return
    bus_from_name = BusbarsDictConnectionToName.get(bus_from_ref) or _sanitize_opendss_name(bus_from_ref)
    bus_to_name = BusbarsDictConnectionToName.get(bus_to_ref) or _sanitize_opendss_name(bus_to_ref)
    phase, conn = _element_phase_conn(element_data)
    try:
        sn_kva = float(element_data.get('sn_kva', 25) or 25)
        vk_percent = float(element_data.get('vk_percent', 2.0) or 2.0)
        vkr_percent = float(element_data.get('vkr_percent', 0.6) or 0.6)
        kv_hv = float(element_data.get('vn_hv_kv', BusbarsDictVoltage.get(bus_from_name) or 7.2) or 7.2)
        kv_lv = float(element_data.get('vn_lv_kv', BusbarsDictVoltage.get(bus_to_name) or 0.12) or 0.12)
        tap_pos = _opendss_float(element_data.get('tap_pos'), _opendss_float(element_data.get('tap_neutral'), 0.0))
    except (TypeError, ValueError):
        _opendss_warn(f"Transformer 1ph '{element_data.get('userFriendlyName') or element_name}' was left out: invalid rating data.")
        return
    if float(BusbarsDictVoltage.get(bus_from_name) or 0) >= float(BusbarsDictVoltage.get(bus_to_name) or 0):
        hv_name, lv_name = bus_from_name, bus_to_name
    else:
        hv_name, lv_name = bus_to_name, bus_from_name
        kv_hv, kv_lv = kv_lv, kv_hv
    hv_term = _format_opendss_bus_terminal(hv_name, phase, conn)
    lv_term = _format_opendss_bus_terminal(lv_name, phase, 'wye')
    pri_conn = 'delta' if conn == 'delta' else 'wye'
    # vk_percent is |Z|; OpenDSS XHL is the reactance only (as for 3-phase transformers).
    xhl = math.sqrt(vk_percent ** 2 - vkr_percent ** 2) if vk_percent > vkr_percent else vk_percent
    rs_hv = vkr_percent / 2.0
    rs_lv = vkr_percent / 2.0
    if _opendss_truthy(element_data.get('center_tap', False)):
        # Center-tapped secondary (120/240 V split phase): OpenDSS 3-winding model, one
        # 120 V half winding per leg, X2 terminal (center tap) grounded as neutral.
        r_h, r_l, x_h, x_l, ct_warn = _opendss_center_tap_impedances(
            vk_percent, vkr_percent, element_data.get('vk_half_percent'),
            element_data.get('vkr_half_percent'))
        for w in ct_warn:
            _opendss_warn(f"Transformer 1ph '{element_data.get('userFriendlyName') or element_name}': {w}")
        tap = 1 + tap_pos * 0.00625
        try:
            execute_dss_command(
                f"New Transformer.{element_name} phases=1 Windings=3 "
                f"Buses=[{hv_term} {lv_name}.1.0 {lv_name}.0.2] Conns=[{pri_conn} wye wye] "
                f"kVs=[{kv_hv} {kv_lv / 2.0} {kv_lv / 2.0}] kVAs=[{sn_kva} {sn_kva} {sn_kva}] "
                f"%Rs=[{r_h} {r_l} {r_l}] XHL={x_h + x_l} XHT={x_h + x_l} XLT={2.0 * x_l} "
                f"Taps=[{tap} 1 1]"
            )
            in_service = element_data.get('in_service', True)
            is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
            if not is_in_service:
                execute_dss_command(f'Transformer.{element_name}.enabled=no')
            TransformersDict[element_name] = element_name
            TransformersDictId[element_name] = element_id
            created_elements.add(element_name)
        except Exception:
            pass
        return
    try:
        cmd = (
            f"New Transformer.{element_name} phases=1 Windings=2 "
            f"Buses=[{hv_term} {lv_term}] Conns=[{pri_conn} wye] "
            f"kVs=[{kv_hv} {kv_lv}] kVAs=[{sn_kva} {sn_kva}] "
            f"XHL={xhl} %Rs=[{rs_hv} {rs_lv}] Taps=[{1 + tap_pos * 0.00625} 1]"
        )
        execute_dss_command(cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Transformer.{element_name}.enabled=no')
        TransformersDict[element_name] = element_name
        TransformersDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


# Individual element creation functions
def create_line_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command=None):
    """Create a line element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    # Get bus connections
    bus_from_ref = element_data.get('busFrom')
    bus_to_ref = element_data.get('busTo')
    
    if bus_from_ref and bus_to_ref:
        
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_from_ref_backend = bus_from_ref
        bus_to_ref_backend = bus_to_ref
        
        # Get bus names from connection mapping
        if bus_from_ref_backend in BusbarsDictConnectionToName:
            bus_from_name = BusbarsDictConnectionToName[bus_from_ref_backend]
        else:
            bus_from_name = _sanitize_opendss_name(bus_from_ref_backend)
            
        if bus_to_ref_backend in BusbarsDictConnectionToName:
            bus_to_name = BusbarsDictConnectionToName[bus_to_ref_backend]
        else:
            bus_to_name = _sanitize_opendss_name(bus_to_ref_backend)        
        
        # Extract line parameters from input data (like the previous version)
        r_ohm_per_km = element_data.get('r_ohm_per_km')
        x_ohm_per_km = element_data.get('x_ohm_per_km')
        c_nf_per_km = element_data.get('c_nf_per_km')
        length_km = element_data.get('length_km')
        r0_ohm_per_km = element_data.get('r0_ohm_per_km')
        x0_ohm_per_km = element_data.get('x0_ohm_per_km')
        c0_nf_per_km = element_data.get('c0_nf_per_km')

        # Zero-sequence data left at 0 / empty / "null" means "not known" (templates and imports
        # often lack it). Use the positive-sequence value with a warning instead of stopping
        # the whole study.
        _zero_seq_defaulted = []
        for _key, _pos in (('r0_ohm_per_km', r_ohm_per_km), ('x0_ohm_per_km', x_ohm_per_km), ('c0_nf_per_km', c_nf_per_km)):
            _raw = {'r0_ohm_per_km': r0_ohm_per_km, 'x0_ohm_per_km': x0_ohm_per_km, 'c0_nf_per_km': c0_nf_per_km}[_key]
            if _raw is None:
                continue
            _txt = str(_raw).strip().lower()
            try:
                _unset = _txt in ('', 'null', 'none', 'nan') or float(_txt) == 0.0
            except ValueError:
                _unset = False
            if not _unset:
                continue
            try:
                _pos_val = float(_pos)
            except (TypeError, ValueError):
                _pos_val = 0.0
            _new = _pos_val if _pos_val > 0 else None
            if _key == 'r0_ohm_per_km':
                r0_ohm_per_km = _new
            elif _key == 'x0_ohm_per_km':
                x0_ohm_per_km = _new
            else:
                c0_nf_per_km = _new
            _zero_seq_defaulted.append(_key.split('_')[0].upper())
        if _zero_seq_defaulted:
            _opendss_warn(
                f"Line '{element_data.get('userFriendlyName') or element_name}': zero-sequence "
                f"{'/'.join(_zero_seq_defaulted)} not set; positive-sequence values used.")

        # Validate r0_ohm_per_km, x0_ohm_per_km and c0_nf_per_km for OpenDSS - must be greater than 0
        if r0_ohm_per_km is not None:
            try:
                r0_value = float(r0_ohm_per_km)
                if r0_value <= 0:
                    raise ValueError(f"Line '{element_name}': Parameter r0_ohm_per_km must be greater than 0 (current value: {r0_value}). Please update the line parameters.")
            except (TypeError, ValueError) as e:
                if "must be greater than 0" in str(e):
                    raise
                raise ValueError(f"Line '{element_name}': Invalid value for r0_ohm_per_km: {r0_ohm_per_km}")
        
        if x0_ohm_per_km is not None:
            try:
                x0_value = float(x0_ohm_per_km)
                if x0_value <= 0:
                    raise ValueError(f"Line '{element_name}': Parameter x0_ohm_per_km must be greater than 0 (current value: {x0_value}). Please update the line parameters.")
            except (TypeError, ValueError) as e:
                if "must be greater than 0" in str(e):
                    raise
                raise ValueError(f"Line '{element_name}': Invalid value for x0_ohm_per_km: {x0_ohm_per_km}")
        
        if c0_nf_per_km is not None:
            try:
                c0_value = float(c0_nf_per_km)
                if c0_value <= 0:
                    raise ValueError(f"Line '{element_name}': Parameter c0_nf_per_km must be greater than 0 (current value: {c0_value}). Please update the line parameters.")
            except (TypeError, ValueError) as e:
                if "must be greater than 0" in str(e):
                    raise
                raise ValueError(f"Line '{element_name}': Invalid value for c0_nf_per_km: {c0_nf_per_km}")
        
        try:
            # Create line using OpenDSS command with parameters from frontend
            line_cmd = f'New Line.{element_name} phases=3 Bus1={bus_from_name} Bus2={bus_to_name} R1={r_ohm_per_km} X1={x_ohm_per_km} Length={length_km} units=km'
            
            # Add optional parameters only if they exist
            if r0_ohm_per_km is not None:
                line_cmd += f' R0={r0_ohm_per_km}'
            if x0_ohm_per_km is not None:
                line_cmd += f' X0={x0_ohm_per_km}'
            if c_nf_per_km is not None:
                line_cmd += f' C1={c_nf_per_km}'
            if c0_nf_per_km is not None:
                line_cmd += f' C0={c0_nf_per_km}'
                
            execute_dss_command(line_cmd)
            
            # Handle in_service status AFTER creating the element
            # This prevents topology issues during network creation
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                # Disable the line after it's been created
                cmd = f'Line.{element_name}.enabled=no'
                _opendss_send(dss, cmd, execute_dss_command)
            
            # print(f"Command: {line_cmd}")  # Reduced logging
            
            actual_name = dss.Lines.Name()
            LinesDict[element_name] = actual_name
            LinesDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            print(f"Warning: OpenDSS element '{element_name}' not created: {e}")
    else:
        pass


def create_impedance_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command=None):
    """Create an impedance element in OpenDSS (modeled as Line with R1, X1, Length=1)"""
    if element_name in created_elements:
        return
    bus_from_ref = element_data.get('busFrom')
    bus_to_ref = element_data.get('busTo')
    if not bus_from_ref or not bus_to_ref:
        return
    bus_from_name = BusbarsDictConnectionToName.get(bus_from_ref) or _sanitize_opendss_name(bus_from_ref)
    bus_to_name = BusbarsDictConnectionToName.get(bus_to_ref) or _sanitize_opendss_name(bus_to_ref)
    r_ohm = float(element_data.get('r_ohm', 0) or 0)
    x_ohm = float(element_data.get('x_ohm', 0) or 0)
    if element_data.get('rft_pu') not in (None, '') or element_data.get('xft_pu') not in (None, ''):
        # Per unit on its own MVA and the voltage of the from bus, as in pandapower
        kv = _opendss_float(BusbarsDictVoltage.get(bus_from_name), 0.0)
        z_base = kv * kv / (_opendss_float(element_data.get('sn_mva'), 0.0) or 100.0)
        r_ohm = _opendss_float(element_data.get('rft_pu'), 0.0) * z_base
        x_ohm = _opendss_float(element_data.get('xft_pu'), 0.0) * z_base
    # Avoid R1=0 X1=0 (short circuit) - OpenDSS can hang or fail to converge
    MIN_IMPEDANCE_OHM = 0.001
    if r_ohm <= 0 and x_ohm <= 0:
        r_ohm = MIN_IMPEDANCE_OHM
        x_ohm = MIN_IMPEDANCE_OHM
    elif r_ohm <= 0:
        r_ohm = MIN_IMPEDANCE_OHM
    elif x_ohm <= 0:
        x_ohm = MIN_IMPEDANCE_OHM
    try:
        line_cmd = f'New Line.{element_name} phases=3 Bus1={bus_from_name} Bus2={bus_to_name} R1={r_ohm} X1={x_ohm} C1=0 C0=0 Length=1 units=km'
        if execute_dss_command:
            execute_dss_command(line_cmd)
        else:
            dss.Text.Command(line_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = True
        if isinstance(in_service, bool):
            is_in_service = in_service
        elif isinstance(in_service, str):
            is_in_service = in_service.lower() not in ['false', 'no', '0']
        elif in_service in [0, None]:
            is_in_service = False
        if not is_in_service:
            cmd = f'Line.{element_name}.enabled=no'
            if execute_dss_command:
                execute_dss_command(cmd)
            else:
                dss.Text.Command(cmd)
        LinesDict[element_name] = element_name
        LinesDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception as e:
        pass


def _resolve_in_dict(key, d):
    """Resolve element key in dict, trying key and #/_ variants."""
    if not key:
        return None
    k = _sanitize_opendss_name(key)
    if k in d:
        return d[k]
    k_alt = k.replace('_', '#') if '_' in k else k.replace('#', '_')
    if k_alt in d:
        return d[k_alt]
    for dict_key in d:
        if (dict_key or '').replace('#', '_') == (k or '').replace('#', '_'):
            return d[dict_key]
    return None


def create_switch_element(dss, element_data, LinesDict, TransformersDict, BusbarsDictConnectionToName, execute_dss_command=None):
    """Create/open switch in OpenDSS.
    et='l': open/close Line via Bus2=__opened__...; et='t': Transformer.Enabled=no/yes;
    et='b': bus-bus switch as Reactor (R=0.001 closed, R=1e8 open); et='t3' not supported (no 3w in OpenDSS)."""
    def run(cmd):
        if execute_dss_command:
            execute_dss_command(cmd)
        else:
            dss.Text.Command(cmd)
    
    element_name = _sanitize_opendss_name(element_data.get('element', ''))
    switch_name = _sanitize_opendss_name(element_data.get('name', 'Switch'))
    closed = element_data.get('closed', True)
    if isinstance(closed, str):
        closed = closed.lower() not in ('false', 'no', '0', 'open')
    et = str(element_data.get('et', 'l')).lower()
    
    if et in ('l', 'line'):
        line_name = _resolve_in_dict(element_data.get('element', ''), LinesDict)
        if line_name is not None:
            try:
                dss.Circuit.SetActiveElement(f'Line.{line_name}')
                # opendssdirect has no dss.ActiveElement (that AttributeError was swallowed, so open line
                # switches were always ignored); CktElement.Name() is 'Line.<name>' in lower case.
                if str(dss.CktElement.Name() or '').lower() in (str(line_name).lower(), f'line.{line_name}'.lower()):
                    bus2 = dss.CktElement.BusNames()[1] if len(dss.CktElement.BusNames()) > 1 else ''
                    # Lines are built connected, so a closed switch has nothing to do. It used to re-close
                    # the line when the open switch at the other end had been handled first (CIGRE MV
                    # tie lines S1/S3 stayed closed and meshed the feeders).
                    if not closed:
                        if not bus2.startswith('__opened__'):
                            run(f'Line.{line_name}.Bus2=__opened__{bus2}')
            except Exception:
                pass
    elif et in ('t', 'trafo', 'transformer'):
        trafo_name = _resolve_in_dict(element_data.get('element', ''), TransformersDict)
        if trafo_name is not None:
            try:
                # A closed switch must not re-enable a transformer that is out of service.
                if not closed:
                    run(f'Transformer.{trafo_name}.enabled=no')
            except Exception:
                pass
    elif et == 'b':
        bus1_ref = element_data.get('bus')
        bus2_ref = element_data.get('element')
        if bus1_ref and bus2_ref:
            bus1 = (BusbarsDictConnectionToName.get(bus1_ref) or BusbarsDictConnectionToName.get((bus1_ref or '').replace('#', '_')) or
                    BusbarsDictConnectionToName.get((bus1_ref or '').replace('_', '#')) or _sanitize_opendss_name(bus1_ref))
            bus2 = (BusbarsDictConnectionToName.get(bus2_ref) or BusbarsDictConnectionToName.get((bus2_ref or '').replace('#', '_')) or
                    BusbarsDictConnectionToName.get((bus2_ref or '').replace('_', '#')) or _sanitize_opendss_name(bus2_ref))
            r_ohm = 0.001 if closed else 1e8
            try:
                run(f'New Reactor.{switch_name} phases=3 Bus1={bus1} Bus2={bus2} R={r_ohm} X=0')
            except Exception:
                pass


# Built-in harmonic spectra (IEEE benchmark, harmonicscelsorocha)
SPECTRUM_TCR_PU_CSV = """1,100.000000000000000,46.916,
5,7.015117401093600,-124.4,
7,2.504872003481350,-29.867,
11,1.358541615423910,-23.745,
13,0.750004730100467,71.502,
17,0.615726638033792,77.119,
19,0.317862751404840,173.43,
23,0.431460844228331,178.02,
25,0.128550886420828,-83.446,
29,0.399901613910279,-80.445,
"""
SPECTRUM_HVDC_PU_CSV = """1,100.00000000000000,-49.555
5,19.40778541333880,-67.771
7,13.08897155783310,11.903
11,7.57732345594305,-7.1346
13,5.85910781864768,68.571
17,3.79203876625535,46.526
19,3.29191547755610,116.46
23,2.26336610311224,87.465
25,2.41141974977754,159.32
29,1.92737759576316,126.79
"""

# Electrisim UI "Linear" harmonic mode: magnitude ~ 100/h (% of fundamental), angle 0.
# OpenDSS does not provide a built-in Spectrum named "Linear"; passing spectrum=Linear yields
# no harmonic injection and zero harmonic voltages/currents after mode=harmonics.
SPECTRUM_LINEAR_UI_CSV = """3,33.333333,0
5,20.0,0
7,14.285714,0
11,9.090909,0
13,7.692308,0
"""


def _spectrum_dss_from_csv(spectrum_name, csv_text):
    """Parse CSV (harmonic,magnitude,angle per line) and return OpenDSS New Spectrum command string.
    Used for injecting TCR_PU/HVDC_PU into imported DSS files."""
    harmonics, mags, angles = [], [], []
    for line in csv_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',') if p.strip()]
        if len(parts) >= 3:
            try:
                h = int(float(parts[0]))
                m = float(parts[1])
                a = float(parts[2])
                harmonics.append(h)
                mags.append(m)
                angles.append(a)
            except (ValueError, IndexError):
                continue
    if not harmonics:
        return None
    harm_str = ' '.join(str(h) for h in harmonics)
    mag_str = ' '.join(f'{m:.6g}' for m in mags)
    ang_str = ' '.join(f'{a:.6g}' for a in angles)
    return f'New Spectrum.{spectrum_name} NumHarm={len(harmonics)} harmonic=({harm_str}) %mag=({mag_str}) angle=({ang_str})'


def _create_spectrum_from_csv(dss, spectrum_name, csv_text, execute_dss_command):
    """Parse CSV (harmonic,magnitude,angle per line) and create OpenDSS Spectrum object."""
    harmonics, mags, angles = [], [], []
    for line in csv_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',') if p.strip()]
        if len(parts) >= 3:
            try:
                h = int(float(parts[0]))
                m = float(parts[1])
                a = float(parts[2])
                harmonics.append(h)
                mags.append(m)
                angles.append(a)
            except (ValueError, IndexError):
                continue
    if not harmonics:
        return False
    harm_str = ' '.join(str(h) for h in harmonics)
    mag_str = ' '.join(f'{m:.6g}' for m in mags)
    ang_str = ' '.join(f'{a:.6g}' for a in angles)
    cmd = f'New Spectrum.{spectrum_name} NumHarm={len(harmonics)} harmonic=({harm_str}) %mag=({mag_str}) angle=({ang_str})'
    execute_dss_command(cmd)
    return True


def _resolve_named_spectrum_for_element(dss, element_data, default_spectrum, spectrum_object_name, execute_dss_command):
    """
    Resolve spectrum= for Generator, static Generator, PVSystem, Vsource: named spectrum or
    custom CSV (creates New Spectrum.<spectrum_object_name> and references it).
    """
    spectrum = element_data.get('spectrum', default_spectrum)
    if spectrum is None or str(spectrum).strip().lower() == 'none':
        return None
    spectrum = str(spectrum).strip()
    sl = spectrum.lower()
    if sl == 'custom':
        csv_text = element_data.get('spectrum_csv', '') or ''
        if csv_text.strip():
            safe_name = _sanitize_opendss_name(spectrum_object_name)
            if _create_spectrum_from_csv(dss, safe_name, csv_text, execute_dss_command):
                return safe_name
        return default_spectrum
    if sl == 'linear':
        lin_name = _sanitize_opendss_name(f"{spectrum_object_name}_linear")
        if _create_spectrum_from_csv(dss, lin_name, SPECTRUM_LINEAR_UI_CSV, execute_dss_command):
            return lin_name
        return default_spectrum
    return spectrum


# Handled apart from the element passes, or not electrical elements at all
_OPENDSS_NOT_ELEMENTS = ('Bus', 'External Grid', 'Source 1ph', 'Switch', 'RegControl', 'CapControl', 'StorageController',
                         'WindTurbineController', 'Ground', 'Breaker', 'Measurement')
_OPENDSS_TYPE_LABELS = {'ParkController': 'Park Controller', 'PlantSupervisoryController': 'Plant Supervisory Controller'}


def _opendss_warn_left_out(in_data, created_elements):
    """Name the elements of the diagram that are in service and not part of the OpenDSS circuit."""
    left_out = [f"DC element '{name}'" for name in _opendss_dc_left_out]
    for element_data in in_data.values():
        if not isinstance(element_data, dict) or not element_data.get('name'):
            continue
        typ = re.sub(r'\d+$', '', str(element_data.get('typ') or '')).strip()
        if not typ or 'Parameters' in typ or typ.startswith(_OPENDSS_NOT_ELEMENTS) or not _opendss_in_service(element_data):
            continue
        if _sanitize_opendss_name(element_data['name']) not in created_elements and typ != 'SSC':   # has its own warning
            typ = _OPENDSS_TYPE_LABELS.get(typ, typ)
            label = element_data.get('userFriendlyName') or element_data['name']
            left_out.append(f"{typ} '{label}'" if str(label) != typ else typ)
    if left_out:
        shown = ', '.join(left_out[:6]) + (f' and {len(left_out) - 6} more' if len(left_out) > 6 else '')
        _opendss_warn(f'Not part of the OpenDSS calculation: {shown}. Use pandapower for a study with these elements, '
                      'or check their connection.')


def create_split_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command=None):
    """Elements OpenDSS has no single model for, as several Load elements.

    An asymmetric load is one single-phase load per phase. A ward is a constant-power and a
    constant-impedance load; an extended ward also has a voltage source without active power
    behind r + jx, here a generator held at vm_pu.
    """
    if element_name in created_elements or not element_data.get('bus'):
        return
    ref = element_data['bus']
    bus_name = BusbarsDictConnectionToName.get(ref) or _sanitize_opendss_name(ref)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        return

    def number(key, default=0.0):
        return _opendss_float(element_data.get(key), default)

    wide = 'Vminpu=0.5 Vmaxpu=2.0 spectrum=defaultload'
    base = element_name.replace(' ', '_')
    kv = float(bus_voltage)
    parts, commands = [], []
    if element_data.get('typ', '').startswith('Asymmetric Load'):
        delta = str(element_data.get('type') or 'wye').strip().lower() == 'delta'
        scaling = number('scaling', 1.0)
        for phase, node, nodes_delta in (('a', '1', '1.2'), ('b', '2', '2.3'), ('c', '3', '3.1')):
            p_kw = number(f'p_{phase}_mw') * scaling * 1000
            q_kvar = number(f'q_{phase}_mvar') * scaling * 1000
            name = f'{base}_{phase}'
            commands.append(
                f"New Load.{name} phases=1 Bus1={bus_name}.{nodes_delta if delta else node} "
                f"kV={kv if delta else kv / math.sqrt(3)} kW={p_kw} kvar={q_kvar} "
                f"conn={'delta' if delta else 'wye'} Model=1 {wide}")
            parts.append(name)
    else:
        for suffix, model in (('s', 1), ('z', 2)):
            name = f'{base}_p{suffix}'
            commands.append(
                f"New Load.{name} Bus1={bus_name} kV={kv} kW={number(f'p{suffix}_mw') * 1000} "
                f"kvar={number(f'q{suffix}_mvar') * 1000} conn=wye Model={model} {wide}")
            parts.append(name)
    for command in commands:
        _opendss_send(dss, command, execute_dss_command)
    in_service = _opendss_in_service(element_data)
    if not in_service:
        for name in parts:
            _opendss_send(dss, f'Load.{name}.enabled=no', execute_dss_command)
    r_ohm, x_ohm = number('r_ohm'), number('x_ohm')
    if element_data.get('typ', '').startswith('Extended Ward') and in_service and (r_ohm or x_ohm):
        source, vset = f'{base}_vs', number('vm_pu', 1.0)
        _opendss_send(dss, f'New Reactor.{source} Phases=3 Bus1={bus_name} Bus2={source} R={r_ohm} X={x_ohm}',
                      execute_dss_command)
        _opendss_send(dss, f'New Generator.{source} Bus1={source} Phases=3 kV={kv} kW=0 kvar=0 Model=3 '
                           f'Vpu={vset} Vminpu=0.5 Vmaxpu=2.0 Maxkvar=1e6 Minkvar=-1e6', execute_dss_command)
        BusbarsDictVoltage.setdefault(source, kv)
        _opendss_pv_generators[source] = {'bus': source, 'vset': vset, 'q0': 0.0, 'qmax': 1e6, 'p_kw': 0.0}
        parts.append(f'Reactor.{source}')
    LoadsDict[element_name] = parts[0]
    _opendss_load_parts[element_name] = parts
    LoadsDictId[element_name] = element_id
    created_elements.add(element_name)


def _opendss_load_voltage_model(element_data):
    """The voltage dependence set in the diagram (const_z_percent, const_i_percent) as a load model.

    The page sends 100 for a share it does not find, so shares that add up to more than 100 % mean
    that nothing was set: constant power, OpenDSS's own default.
    """
    z = _opendss_float(element_data.get('const_z_percent'), 0.0) / 100.0
    i = _opendss_float(element_data.get('const_i_percent'), 0.0) / 100.0
    if z < 0 or i < 0 or not 0 < z + i <= 1.0 + 1e-9:
        return ''
    if z > 1 - 1e-9:
        return ' Model=2'
    p = max(0.0, 1.0 - z - i)
    return f' Model=8 ZIPV=({z:g} {i:g} {p:g} {z:g} {i:g} {p:g} 0) Vminpu=0.5 Vmaxpu=1.5'


def create_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command=None):
    """Create a load element in OpenDSS (handles both Load and Motor types)"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        # Get voltage from the bus data
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        if bus_voltage is None:
            return                 
        
        # Detect if this is a Motor or regular Load
        element_type = element_data.get('typ', '')
        is_motor = element_type.startswith('Motor')
        
        if is_motor:
            import math
            # Motor: calculate P and Q to match pandapower's motor model
            # P_electric = pn_mech_mw * loading_percent / efficiency_percent * scaling
            pn_mw = float(element_data.get('pn_mech_mw', 0) or element_data.get('pn_mw', 0))
            efficiency_raw = float(element_data.get('efficiency_percent', 0.9))
            loading_raw = float(element_data.get('loading_percent', efficiency_raw))
            scaling = float(element_data.get('scaling', 1.0))
            
            # Detect if values are fractions (<=1) or actual percentages (>1)
            efficiency = efficiency_raw if efficiency_raw > 1 else efficiency_raw * 100
            loading = loading_raw if loading_raw > 1 else loading_raw * 100
            
            # P_elec = P_mech * (loading% / 100) / (efficiency% / 100) * scaling
            if efficiency > 0:
                p_mw = pn_mw * (loading / 100.0) / (efficiency / 100.0) * scaling
            else:
                p_mw = pn_mw * scaling
            
            # Use cos_phi (same as pandapower), fall back to cos_phi_n
            cos_phi = float(element_data.get('cos_phi', 0) or element_data.get('cos_phi_n', 0.85))
            
            # Q = P * tan(acos(cos_phi))
            if cos_phi > 0 and cos_phi < 1.0:
                q_mvar = p_mw * math.tan(math.acos(cos_phi))
            else:
                q_mvar = 0
        else:
            # Regular Load: get P and Q directly
            p_mw_raw = element_data.get('p_mw')
            q_mvar_raw = element_data.get('q_mvar')
            
            # Convert to float
            scaling = _opendss_float(element_data.get('scaling'), 1.0)
            p_mw = float(p_mw_raw) * scaling
            q_mvar = float(q_mvar_raw) * scaling
        
        # Convert to kW and kVar
        p_kw = p_mw * 1000
        q_kvar = q_mvar * 1000             
        
        load_name = element_name.replace(' ', '_')
        
        try:
            # Create load command string
            # Signed Q: abs() turned capacitive loads (case39, case300) inductive.
            load_cmd = f"New Load.{load_name} Bus1={bus_name} kV={bus_voltage} kW={p_kw} kvar={q_kvar}"
            
            # For motors, add model parameter
            if is_motor:
                load_cmd += " model=1"  # Constant P+jQ model for motors
            else:
                load_cmd += _opendss_load_voltage_model(element_data)
            
            # Append harmonic analysis properties if provided
            spectrum = element_data.get('spectrum', 'defaultload')
            if spectrum and spectrum.lower() != 'none':
                spectrum_to_use = spectrum
                # For TCR_PU / HVDC_PU: use built-in IEEE benchmark spectra
                if spectrum.upper() == 'TCR_PU':
                    if _create_spectrum_from_csv(dss, 'TCR_PU', SPECTRUM_TCR_PU_CSV, execute_dss_command):
                        spectrum_to_use = 'TCR_PU'
                    else:
                        spectrum_to_use = 'defaultload'
                elif spectrum.upper() == 'HVDC_PU':
                    if _create_spectrum_from_csv(dss, 'HVDC_PU', SPECTRUM_HVDC_PU_CSV, execute_dss_command):
                        spectrum_to_use = 'HVDC_PU'
                    else:
                        spectrum_to_use = 'defaultload'
                # For custom: create Spectrum object before Load
                elif spectrum.lower() == 'custom':
                    csv_text = element_data.get('spectrum_csv', '') or ''
                    if csv_text.strip():
                        spec_name = f"load_{load_name}"
                        if _create_spectrum_from_csv(dss, spec_name, csv_text, execute_dss_command):
                            spectrum_to_use = spec_name
                        # else: keep spectrum_to_use='custom' which may fail; fallback to defaultload
                    else:
                        spectrum_to_use = 'defaultload'  # no CSV provided
                elif spectrum.lower() == 'linear':
                    spec_name = _sanitize_opendss_name(f"load_linear_{load_name}")
                    if _create_spectrum_from_csv(dss, spec_name, SPECTRUM_LINEAR_UI_CSV, execute_dss_command):
                        spectrum_to_use = spec_name
                    else:
                        spectrum_to_use = 'defaultload'
                load_cmd += f" spectrum={spectrum_to_use}"
            # %SeriesRL: IEEE benchmark uses 100% for harmonic loads (TCR_PU, HVDC_PU)
            spectrum_upper = (spectrum or '').upper()
            if spectrum_upper in ('TCR_PU', 'HVDC_PU'):
                load_cmd += " %SeriesRL=100"  # Force 100% for benchmark alignment
            else:
                pct_series_rl = element_data.get('pctSeriesRL', '')
                if pct_series_rl not in ('', None):
                    try:
                        load_cmd += f" %SeriesRL={float(pct_series_rl)}"
                    except (ValueError, TypeError):
                        load_cmd += " %SeriesRL=100"
                else:
                    load_cmd += " %SeriesRL=100"
            # conn: TCR_PU -> delta, HVDC_PU -> wye (IEEE benchmark harmonics cancelling)
            if spectrum_upper == 'TCR_PU':
                conn_val = 'delta'
            elif spectrum_upper == 'HVDC_PU':
                conn_val = 'wye'
            else:
                conn_val = (element_data.get('conn') or element_data.get('type') or 'wye').strip().lower()
                conn_val = conn_val if conn_val in ('wye', 'delta') else 'wye'
            load_cmd += f" conn={conn_val}"
            if _opendss_loads_keep_power and 'Vminpu' not in load_cmd:
                load_cmd += ' Vminpu=0.5 Vmaxpu=1.5'
            # puXharm: Special reactance for harmonics (default 0.0 means use %SeriesRL calculation)
            pu_xharm = element_data.get('puXharm', '')
            if pu_xharm not in ('', None, '0', '0.0'):
                try:
                    load_cmd += f" puXharm={float(pu_xharm)}"
                except (ValueError, TypeError):
                    pass
            # XRharm: X/R ratio for harmonics (default 6.0, used when puXharm > 0)
            xr_harm = element_data.get('XRharm', '')
            if xr_harm not in ('', None):
                try:
                    load_cmd += f" XRharm={float(xr_harm)}"
                except (ValueError, TypeError):
                    pass
            
            # Create load using OpenDSS command
            execute_dss_command(load_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                cmd = f'Load.{load_name}.enabled=no'
                _opendss_send(dss, cmd, execute_dss_command)
            # print(f"Command: {load_cmd}")  # Reduced logging
            
            LoadsDict[element_name] = load_name
            LoadsDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            print(f"Warning: OpenDSS element '{element_name}' not created: {e}")
    else:
        pass
def create_static_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command=None):
    """Create a static generator element in OpenDSS"""

    # Wind Turbine: derive p_mw from wind speed + power curve when present
    typ = str(element_data.get('typ') or '')
    if typ.startswith('Wind Turbine'):
        raw = element_data.get('wind_power_curve_json')
        if raw is not None and (not isinstance(raw, str) or str(raw).strip()):
            try:
                points = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(points, list) and len(points) >= 2:
                    v = float(element_data.get('wind_speed_ms'))
                    approx = str(element_data.get('wind_curve_approx') or 'linear').strip().lower()
                    knots = sorted(
                        ((float(pt['v_ms']), float(pt['p_mw'])) for pt in points if isinstance(pt, dict)),
                        key=lambda x: x[0]
                    )
                    if len(knots) >= 2:
                        if v <= knots[0][0]:
                            element_data['p_mw'] = knots[0][1]
                        elif v >= knots[-1][0]:
                            element_data['p_mw'] = knots[-1][1]
                        elif approx == 'constant':
                            for i in range(len(knots) - 1):
                                v0, p0 = knots[i]
                                v1, _p1 = knots[i + 1]
                                if v0 <= v < v1:
                                    element_data['p_mw'] = p0
                                    break
                        else:
                            for i in range(len(knots) - 1):
                                v0, p0 = knots[i]
                                v1, p1 = knots[i + 1]
                                if v0 <= v <= v1:
                                    span = v1 - v0
                                    element_data['p_mw'] = p0 if abs(span) < 1e-12 else p0 + (v - v0) / span * (p1 - p0)
                                    break
            except (json.JSONDecodeError, TypeError, ValueError, KeyError):
                pass
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to static generator '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        if bus_voltage is not None:
            # Handle both regular and asymmetric static generators
            if 'p_a_mw' in element_data and 'p_b_mw' in element_data and 'p_c_mw' in element_data:
                # The three phases together, spread evenly (p_a_mw is the power of phase A alone)
                phase_p = [_dss_float(element_data.get(f'p_{ph}_mw')) for ph in 'abc']
                phase_q = [_dss_float(element_data.get(f'q_{ph}_mvar')) for ph in 'abc']
                p_mw_raw, q_mvar_raw = sum(phase_p), sum(phase_q)
                if max(phase_p) - min(phase_p) > 1e-9 or max(phase_q) - min(phase_q) > 1e-9:
                    _opendss_warn(
                        f"Asymmetric static generator '{element_data.get('userFriendlyName') or element_name}': "
                        "its power is spread evenly over the three phases.")
            else:
                # Regular static generator
                p_mw_raw = element_data.get('p_mw')
                q_mvar_raw = element_data.get('q_mvar')

            # Convert to float
            scaling = _opendss_float(element_data.get('scaling'), 1.0)
            p_mw = _dss_float(p_mw_raw) * scaling
            q_mvar = _dss_float(q_mvar_raw) * scaling
            
            # Convert to kW and kVar
            p_kw = p_mw * 1000
            q_kvar = q_mvar * 1000        
            
            gen_name = element_name.replace(' ', '_')
            
            try:
                # Model=1 = constant kW and kvar, the PQ injection a pandapower sgen represents.
                # Model=3 is constant kW / constant kV, which pins the terminal at 1.0 pu and lets
                # Q float, so it must not be used here. Maxkvar/Minkvar only apply to Model=3.
                # Vminpu default 0.90 converts the generator to constant-Z when collector
                # voltage is low, so P collapses (e.g. 15 MW → ~8 MW). Keep PQ over a wide band.
                gen_cmd = (
                    f"New Generator.{gen_name} Bus1={bus_name} Phases=3 kV={bus_voltage} "
                    f"kW={p_kw:.3f} kvar={q_kvar:.3f} Model=1 "
                    f"Vminpu=0.5 Vmaxpu=2.0"
                )
                
                # Append harmonic analysis properties if provided
                spec_name = _sanitize_opendss_name(f"harm_sgen_{gen_name}")
                spectrum_resolved = _resolve_named_spectrum_for_element(
                    dss, element_data, 'defaultgen', spec_name, execute_dss_command)
                if spectrum_resolved:
                    gen_cmd += f" spectrum={spectrum_resolved}"
                xdpp = element_data.get('Xdpp', '')
                if xdpp not in ('', None):
                    try:
                        gen_cmd += f" Xdpp={float(xdpp)}"
                    except (ValueError, TypeError):
                        pass
                xrdp = element_data.get('XRdp', '')
                if xrdp not in ('', None):
                    try:
                        gen_cmd += f" XRdp={float(xrdp)}"
                    except (ValueError, TypeError):
                        pass
                
                execute_dss_command(gen_cmd)
                
                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'Generator.{gen_name}.enabled=no'
                    _opendss_send(dss, cmd, execute_dss_command)
                # print(f"? Command: {gen_cmd}")  # Reduced logging
                
                # Store in GeneratorsDict
                GeneratorsDict[element_name] = gen_name
                GeneratorsDictId[element_name] = element_id
                created_elements.add(element_name)
                
            except Exception as e:
                pass
        else:
            pass
    else:
        pass
_DSS_EMPTY = {'', 'null', 'none', 'undefined', 'nan'}


def _dss_float(value, default=0.0):
    """Number from a diagram field; blank or "null" text (sent for unset fields) gives the default."""
    if value is None:
        return default
    if isinstance(value, str) and value.strip().lower() in _DSS_EMPTY:
        return default
    return float(value)


def create_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command=None):
    """Create a generator element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        # Get voltage from the bus data
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        if bus_voltage is None:
             #  ? Generator {element_name} cannot be created - no voltage information for bus {bus_name})
            return         
        # Get generator parameters with proper null handling
        p_mw_raw = element_data.get('p_mw')
        q_mvar_raw = element_data.get('q_mvar', 0)
        vm_pu_raw = element_data.get('vm_pu', 1.0)
        cos_phi_raw = element_data.get('cos_phi', 0.85)

        # Convert to float
        p_mw = _dss_float(p_mw_raw)
        q_mvar = _dss_float(q_mvar_raw)
        vm_pu = _dss_float(vm_pu_raw, 1.0)
        cos_phi = _dss_float(cos_phi_raw, 0.85)
        
        # Convert to kW and kVar
        p_kw = p_mw * 1000
        
        # If q_mvar is 0, calculate from cos_phi (matching pandapower generator behavior)
        if q_mvar == 0 and p_mw > 0 and cos_phi > 0 and cos_phi < 1.0:
            import math
            q_kvar = p_kw * math.tan(math.acos(cos_phi))
        else:
            q_kvar = q_mvar * 1000

        try:
            # Model=3 = constant kW / constant kV, matching pandapower gen (a PV bus).
            # Vpu is the voltage set point; without it every generator held 1.0 pu, whatever the
            # diagram's vm_pu (case39 generators are set to 0.98-1.06 pu).
            # Q range: pandapower does not limit gen Q unless asked to, and +/-10 Mvar (the old floor)
            # turned 200-800 MW units into PQ injections, so meshed grids (case39, CIGRE HV) sagged.
            q_abs_sync = abs(float(q_kvar))
            sn_kva_sync = _dss_float(element_data.get('sn_mva'), 0.0) * 1000.0
            # OpenDSS's own Model=3 iteration oscillates with a very wide Q range, so the command keeps a
            # range scaled to the unit; where that is not enough (0 MW condensers) the snapshot load
            # flow regulates the unit itself (_opendss_regulate_pv_generators) with pandapower's
            # unlimited Q.
            maxkvar_sync = max(q_abs_sync * 2.0, abs(p_kw) * 2.0, sn_kva_sync, 10000.0)
            pv_qmax_kvar = max(q_abs_sync * 2.0, abs(p_kw) * 2.0, sn_kva_sync, 1.0e6)
            vpu_sync = vm_pu if 0.5 < vm_pu < 1.5 else 1.0
            pf_part = f" PF={cos_phi}" if 0.0 < cos_phi <= 1.0 else ""
            gen_cmd = (
                f"New Generator.{element_name} Bus1={bus_name} kV={bus_voltage} "
                f"kW={p_kw} kvar={q_kvar} Model=3{pf_part} Vpu={vpu_sync} "
                f"Vminpu=0.5 Vmaxpu=2.0 Maxkvar={maxkvar_sync:.3f} Minkvar={-maxkvar_sync:.3f}"
            )
            
            # Add fault study parameters if provided (sub-transient reactance/resistance)
            xdss_pu_raw = element_data.get('xdss_pu')
            rdss_ohm_raw = element_data.get('rdss_ohm')
            sn_mva_raw = element_data.get('sn_mva')
            
            # Convert to float safely
            xdss_pu = _dss_float(xdss_pu_raw, 0.0)
            rdss_ohm = _dss_float(rdss_ohm_raw, 0.0)
            sn_mva = _dss_float(sn_mva_raw, 0.0)
            
            # kVA rating - only add if meaningful (non-zero)
            if sn_mva > 0:
                gen_cmd += f" kva={sn_mva * 1000}"
            
            # Xdp/Xdpp - only add if meaningful (non-zero)
            if xdss_pu > 0:
                gen_cmd += f" Xdp={xdss_pu}"
                gen_cmd += f" Xdpp={xdss_pu}"
            
            # XRdp: X/R ratio for fault studies
            if xdss_pu > 0 and rdss_ohm > 0 and sn_mva > 0:
                bus_kv = float(BusbarsDictVoltage.get(bus_name, 1.0))
                x_ohm = xdss_pu * (bus_kv ** 2) / sn_mva
                xr_ratio = x_ohm / rdss_ohm
                gen_cmd += f" XRdp={xr_ratio}"
            
            # Harmonic analysis properties
            spec_name = _sanitize_opendss_name(f"harm_gen_{element_name}")
            spectrum_resolved = _resolve_named_spectrum_for_element(
                dss, element_data, 'defaultgen', spec_name, execute_dss_command)
            if spectrum_resolved:
                gen_cmd += f" spectrum={spectrum_resolved}"
            # Override Xdpp from harmonic tab if provided (may differ from short-circuit Xdpp)
            harm_xdpp = element_data.get('Xdpp')
            if harm_xdpp not in ('', None) and xdss_pu == 0:
                try:
                    xdpp_val = float(harm_xdpp)
                    if xdpp_val > 0:
                        gen_cmd += f" Xdpp={xdpp_val}"
                except (ValueError, TypeError):
                    pass
            harm_xrdp = element_data.get('XRdp')
            if harm_xrdp not in ('', None) and not (xdss_pu > 0 and rdss_ohm > 0 and sn_mva > 0):
                try:
                    gen_cmd += f" XRdp={float(harm_xrdp)}"
                except (ValueError, TypeError):
                    pass

            # Create generator using OpenDSS command
            execute_dss_command(gen_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                cmd = f'Generator.{element_name}.enabled=no'
                _opendss_send(dss, cmd, execute_dss_command)
            else:
                _opendss_pv_generators[element_name] = {
                    'bus': bus_name, 'vset': vpu_sync, 'q0': float(q_kvar), 'qmax': pv_qmax_kvar,
                    'p_kw': float(p_kw)}

            GeneratorsDict[element_name] = element_name
            GeneratorsDictId[element_name] = element_id
            created_elements.add(element_name)

        except Exception as e:
            print(f"Warning: OpenDSS element '{element_name}' not created: {e}")
    else:
        pass


def _opendss_n_per_terminal(n_conductors, n_phases):
    """P/Q pairs per terminal in CktElement.Powers() / Currents()."""
    if n_conductors:
        return int(n_conductors) * 2
    return int(n_phases or 3) * 2


def _opendss_terminal_pq_kw(powers, terminal_index, n_conductors=0, n_phases=3):
    """Sum active (kW) and reactive (kvar) power for one OpenDSS terminal."""
    n_per_terminal = _opendss_n_per_terminal(n_conductors, n_phases)
    start = terminal_index * n_per_terminal
    p_kw = 0.0
    q_kvar = 0.0
    for i in range(0, min(n_per_terminal, max(0, len(powers) - start)), 2):
        p_kw += float(powers[start + i])
        if start + i + 1 < len(powers):
            q_kvar += float(powers[start + i + 1])
    return p_kw, q_kvar


def _opendss_terminal_i_ka(currents, terminal_index, n_conductors=0, n_phases=3, mag_ang=False):
    """Average phase current magnitude (kA) for one OpenDSS terminal.

    Currents() is real/imag pairs. CurrentsMagAng() is magnitude (A) and angle
    (degrees). mag_ang=True reads the magnitude and ignores the angle.
    Only the phase conductors are averaged: a wye winding also has a neutral
    conductor (~0 A when balanced), which would pull the average down by 25 %.
    """
    n_per_terminal = _opendss_n_per_terminal(n_conductors, n_phases)
    start = terminal_index * n_per_terminal
    n_cond = int(n_conductors) if n_conductors else int(n_phases or 3)
    if n_phases:
        n_cond = min(n_cond, int(n_phases))
    i_sum = 0.0
    count = 0
    for c in range(n_cond):
        idx = start + c * 2
        if mag_ang:
            if idx < len(currents):
                i_sum += abs(float(currents[idx]))
                count += 1
        elif idx + 1 < len(currents):
            i_sum += math.sqrt(float(currents[idx]) ** 2 + float(currents[idx + 1]) ** 2)
            count += 1
    return (i_sum / count / 1000.0) if count else 0.0


def vector_group_to_opendss_conns(vector_group):
    """Convert vector group notation to OpenDSS connection format
    
    Vector group examples:
    - Dyn: Delta (HV) - Wye with neutral (LV)
    - Yy: Wye (HV) - Wye (LV)
    - Yd: Wye (HV) - Delta (LV)
    - Dd: Delta (HV) - Delta (LV)
    - YNd: Wye with neutral (HV) - Delta (LV)
    
    OpenDSS format: (hv_conn lv_conn)
    Connections: wye, delta, zigzag
    """
    if not vector_group:
        return "wye wye"  # Default
    
    # Convert to uppercase for easier parsing
    vg = vector_group.upper()
    
    # Mapping for connection types
    conn_map = {
        'Y': 'wye',
        'D': 'delta',
        'Z': 'zigzag'
    }
    
    # Parse HV connection (first character)
    hv_conn = conn_map.get(vg[0], 'wye')
    
    # Parse LV connection (after 'N' if present, or second character)
    if len(vg) >= 2:
        # Skip 'N' if present (indicates neutral/grounded)
        lv_start = 2 if len(vg) > 2 and vg[1] == 'N' else 1
        if lv_start < len(vg):
            lv_conn = conn_map.get(vg[lv_start], 'wye')
        else:
            lv_conn = 'wye'
    else:
        lv_conn = 'wye'
    
    return f"{hv_conn} {lv_conn}"


def vector_group_to_opendss_conns_3w(vector_group):
    """Convert 3-winding vector group (e.g. YNdd) to OpenDSS conns format: 'wye delta delta'
    Vector group: first char=HV, then MV, then LV. N indicates neutral/grounded (ignored for conn type).
    """
    if not vector_group or not isinstance(vector_group, str):
        return "wye wye wye"
    vg = vector_group.upper().replace(' ', '')
    conn_map = {'Y': 'wye', 'D': 'delta', 'Z': 'zigzag'}
    result = []
    i = 0
    for _ in range(3):
        while i < len(vg) and vg[i] == 'N':
            i += 1
        if i < len(vg):
            result.append(conn_map.get(vg[i], 'wye'))
            i += 1
        else:
            result.append('wye')
    return ' '.join(result[:3])


def create_transformer3w_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, Transformers3WDict, Transformers3WDictId, created_elements, execute_dss_command=None):
    """Create a 3-winding transformer element in OpenDSS.
    OpenDSS syntax: New Transformer.Name Phases=3 Windings=3 XHL=... XHT=... XLT=...
    Buses=(bus1 bus2 bus3) kVs=(kv1 kv2 kv3) kVAs=(kva1 kva2 kva3) conns=(wye delta delta) %Rs=[r1 r2 r3]
    Pandapower mapping: vk_hv_percent (HV-MV) -> XHL; vk_lv_percent (HV-LV) -> XHT; vk_mv_percent (MV-LV) -> XLT
    """
    if element_name in created_elements:
        return

    hv_bus_ref = element_data.get('hv_bus')
    mv_bus_ref = element_data.get('mv_bus')
    lv_bus_ref = element_data.get('lv_bus')

    if not (hv_bus_ref and mv_bus_ref and lv_bus_ref):
        return

    hv_bus_name = BusbarsDictConnectionToName.get(hv_bus_ref) or _sanitize_opendss_name(hv_bus_ref)
    mv_bus_name = BusbarsDictConnectionToName.get(mv_bus_ref) or _sanitize_opendss_name(mv_bus_ref)
    lv_bus_name = BusbarsDictConnectionToName.get(lv_bus_ref) or _sanitize_opendss_name(lv_bus_ref)

    try:
        vn_hv = float(element_data.get('vn_hv_kv', 400))
        vn_mv = float(element_data.get('vn_mv_kv', 33))
        vn_lv = float(element_data.get('vn_lv_kv', 33))
        sn_hv = float(element_data.get('sn_hv_mva', 100)) * 1000  # kVA
        sn_mv = float(element_data.get('sn_mv_mva', 50)) * 1000
        sn_lv = float(element_data.get('sn_lv_mva', 50)) * 1000
        vk_hv = float(element_data.get('vk_hv_percent', 15))
        vk_mv = float(element_data.get('vk_mv_percent', 15))
        vk_lv = float(element_data.get('vk_lv_percent', 15))
        vkr_hv = float(element_data.get('vkr_hv_percent', 1))
        vkr_mv = float(element_data.get('vkr_mv_percent', 1))
        vkr_lv = float(element_data.get('vkr_lv_percent', 1))
        pfe_kw = _opendss_float(element_data.get('pfe_kw'), 0.0)
        i0_percent = _opendss_float(element_data.get('i0_percent'), 0.0)
        vector_group = element_data.get('vector_group') or 'YNdd'
        if str(vector_group).strip().lower() in ('null', 'none', 'undefined'):
            vector_group = 'YNdd'

        # Base conversion - this is the subtle one.
        #
        # Pandapower trafo3w (https://pandapower.readthedocs.io/en/latest/elements/trafo3w.html)
        # defines each per-pair short-circuit voltage on the MIN apparent power of the pair:
        #   vk_hv_percent on min(sn_hv, sn_mv)   (HV-MV pair)
        #   vk_mv_percent on min(sn_mv, sn_lv)   (MV-LV pair)
        #   vk_lv_percent on min(sn_hv, sn_lv)   (HV-LV pair)
        #
        # OpenDSS Transformer with Windings=3 expects XHL/XHT/XLT on the WINDING-1 kVA base
        # (https://opendss.epri.com/Three-WindingTransformers.html and OpenDSS primer). With
        # winding 1 = HV, winding 2 = MV, winding 3 = LV we have XHL = 1-2 (HV-MV),
        # XHT = 1-3 (HV-LV), XLT = 2-3 (MV-LV), all referenced to sn_hv.
        #
        # The conversion factor for each pair is sn_hv / min(sn_x, sn_y). Without it the
        # 500/250/250 and 500/500/15 style transformers get impedances that are off by a
        # factor of 2 to ~33, which drives large voltage and reactive-power differences
        # versus pandapower.
        sn_hv_mva_val = sn_hv / 1000.0  # sn_hv above is already converted to kVA
        sn_mv_mva_val = sn_mv / 1000.0
        sn_lv_mva_val = sn_lv / 1000.0
        base_hm = min(sn_hv_mva_val, sn_mv_mva_val) if min(sn_hv_mva_val, sn_mv_mva_val) > 0 else sn_hv_mva_val
        base_ml = min(sn_mv_mva_val, sn_lv_mva_val) if min(sn_mv_mva_val, sn_lv_mva_val) > 0 else sn_hv_mva_val
        base_lh = min(sn_hv_mva_val, sn_lv_mva_val) if min(sn_hv_mva_val, sn_lv_mva_val) > 0 else sn_hv_mva_val

        vk_hm_snhv = vk_hv * sn_hv_mva_val / base_hm
        vk_ml_snhv = vk_mv * sn_hv_mva_val / base_ml
        vk_lh_snhv = vk_lv * sn_hv_mva_val / base_lh
        vkr_hm_snhv = vkr_hv * sn_hv_mva_val / base_hm
        vkr_ml_snhv = vkr_mv * sn_hv_mva_val / base_ml
        vkr_lh_snhv = vkr_lv * sn_hv_mva_val / base_lh

        xhl = math.sqrt(max(0.0, vk_hm_snhv ** 2 - vkr_hm_snhv ** 2))
        xht = math.sqrt(max(0.0, vk_lh_snhv ** 2 - vkr_lh_snhv ** 2))
        xlt = math.sqrt(max(0.0, vk_ml_snhv ** 2 - vkr_ml_snhv ** 2))

        # Per-winding resistances for OpenDSS %Rs=[r1 r2 r3].
        # OpenDSS treats each %R_i as the resistance of winding i on winding i's own kVA base.
        # Starting from the three per-pair vkr values on sn_hv base, apply the delta-to-star
        # conversion pandapower itself uses (see trafo3w docs "Electric Model"):
        #   R_H = 1/2 (vkr_hm + vkr_lh - vkr_ml)
        #   R_M = 1/2 (vkr_ml + vkr_hm - vkr_lh)
        #   R_L = 1/2 (vkr_ml + vkr_lh - vkr_hm)
        # then rescale R_M and R_L to their own winding bases.
        rH_snhv = 0.5 * (vkr_hm_snhv + vkr_lh_snhv - vkr_ml_snhv)
        rM_snhv = 0.5 * (vkr_ml_snhv + vkr_hm_snhv - vkr_lh_snhv)
        rL_snhv = 0.5 * (vkr_ml_snhv + vkr_lh_snhv - vkr_hm_snhv)
        r1_pct = max(0.0, rH_snhv)
        r2_pct = max(0.0, rM_snhv * (sn_mv_mva_val / sn_hv_mva_val)) if sn_hv_mva_val > 0 else 0.0
        r3_pct = max(0.0, rL_snhv * (sn_lv_mva_val / sn_hv_mva_val)) if sn_hv_mva_val > 0 else 0.0

        conns = vector_group_to_opendss_conns_3w(vector_group)

        # OLTC taps - must match create_transformer_element (2w) and pandapower_electrisim 3w branch.
        # Previously 3w transformers were always exported at Taps=1, which skewed voltages and slack Q.
        tap_side = _opendss_tap_side(element_data)
        tap_change = _opendss_tap_ratio_change(element_data)
        tap_hv, tap_mv, tap_lv = 1.0, 1.0, 1.0
        if tap_side == 'hv':
            tap_hv = 1.0 + tap_change
        elif tap_side == 'mv':
            tap_mv = 1.0 + tap_change
        elif tap_side == 'lv':
            tap_lv = 1.0 + tap_change

        # No-load loss and magnetizing
        noloadloss = (pfe_kw / sn_hv * 100) if sn_hv > 0 else 0

        cmd_parts = [
            f"New Transformer.{element_name} Phases=3 Windings=3",
            f"XHL={xhl} XHT={xht} XLT={xlt}",
            f"Buses=({hv_bus_name} {mv_bus_name} {lv_bus_name})",
            f"kVs=({vn_hv} {vn_mv} {vn_lv})",
            f"kVAs=({sn_hv} {sn_mv} {sn_lv})",
            f"conns=({conns})",
            f"%Rs=[{r1_pct} {r2_pct} {r3_pct}]",
        ]
        # Only pass Taps when off-nominal. Explicit Taps=[1 1 1] on Windings=3 has been observed to
        # yield Converged=True with all bus Voltages() = 0; omit property = default 1.0 per winding.
        # Use Taps=(...) array form (matches conns=(...) in DSS) when taps are non-neutral.
        if max(abs(tap_hv - 1.0), abs(tap_mv - 1.0), abs(tap_lv - 1.0)) > 1e-9:
            cmd_parts.append(f"Taps=({tap_hv} {tap_mv} {tap_lv})")
        if noloadloss > 0:
            cmd_parts.append(f"%noloadloss={noloadloss}")
        if i0_percent:   # negative: the charging of an imported branch
            cmd_parts.append(f"%imag={i0_percent}")

        transformer_cmd = " ".join(cmd_parts)
        execute_dss_command(transformer_cmd)

        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ('false', 'no', '0')
        if not is_in_service:
            execute_dss_command(f'Transformer.{element_name}.enabled=no')

        Transformers3WDict[element_name] = element_name
        Transformers3WDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception as e:
        _opendss_warn(f"Three Winding Transformer '{element_data.get('userFriendlyName') or element_name}' "
                      f"was left out of the OpenDSS model: {e}")


def create_transformer_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command=None):
    """Create a transformer element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_from_ref = element_data.get('busFrom') or element_data.get('hv_bus')
    bus_to_ref = element_data.get('busTo') or element_data.get('lv_bus')

    if bus_from_ref and bus_to_ref:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_from_ref_backend = bus_from_ref
        bus_to_ref_backend = bus_to_ref
        
        # Resolve bus names from references (could be IDs or names)
        if bus_from_ref_backend in BusbarsDictConnectionToName:
            bus_from_name = BusbarsDictConnectionToName[bus_from_ref_backend]
        else:
            bus_from_name = _sanitize_opendss_name(bus_from_ref_backend)
            
        if bus_to_ref_backend in BusbarsDictConnectionToName:
            bus_to_name = BusbarsDictConnectionToName[bus_to_ref_backend]
        else:
            bus_to_name = _sanitize_opendss_name(bus_to_ref_backend)
        
        
        try:
            # Get voltage ratings from the connected buses
            bus_from_voltage = BusbarsDictVoltage.get(bus_from_name)
            bus_to_voltage = BusbarsDictVoltage.get(bus_to_name)
            
            # Get transformer parameters from frontend data - no defaults
            sn_mva_raw = element_data.get('sn_mva')
            vk_percent_raw = element_data.get('vk_percent')
            vkr_percent_raw = element_data.get('vkr_percent')
            vn_hv_kv_raw = element_data.get('vn_hv_kv')
            vn_lv_kv_raw = element_data.get('vn_lv_kv')
            vector_group = _opendss_trafo_vector_group(element_data)

            # Validate that both bus voltages are available
            # No defaults or fallbacks - user must provide proper voltage information
            if bus_from_voltage is None:
                error_msg = (
                    f"Missing voltage information for bus '{bus_from_name}' connected to transformer '{element_name}'.\n\n"
                    f"Please ensure:\n"
                    f"1. The bus element has a 'vn_kv' (nominal voltage) attribute set, OR\n"
                    f"2. The transformer has 'vn_hv_kv' parameter set\n\n"
                    f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
                )
                raise ValueError(error_msg)
            
            if bus_to_voltage is None:
                error_msg = (
                    f"Missing voltage information for bus '{bus_to_name}' connected to transformer '{element_name}'.\n\n"
                    f"Please ensure:\n"
                    f"1. The bus element has a 'vn_kv' (nominal voltage) attribute set, OR\n"
                    f"2. The transformer has 'vn_lv_kv' parameter set\n\n"
                    f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
                )
                raise ValueError(error_msg)
           
            
            # Convert to float
            sn_mva = float(sn_mva_raw)
            vk_percent = float(vk_percent_raw)
            vkr_percent = float(vkr_percent_raw)

            # Prefer explicit transformer rated voltages over bus vn_kv (import may tag all buses as HV)
            if vn_hv_kv_raw not in (None, '', '0') and vn_lv_kv_raw not in (None, '', '0'):
                kv_hv = float(vn_hv_kv_raw)
                kv_lv = float(vn_lv_kv_raw)
            else:
                v_from = float(bus_from_voltage)
                v_to = float(bus_to_voltage)
                if v_from >= v_to:
                    kv_hv, kv_lv = v_from, v_to
                else:
                    kv_hv, kv_lv = v_to, v_from

            if float(bus_from_voltage) >= float(bus_to_voltage):
                bus_hv_name, bus_lv_name = bus_from_name, bus_to_name
            else:
                bus_hv_name, bus_lv_name = bus_to_name, bus_from_name
            
            # Convert MVA to kVA
            sn_kva = sn_mva * 1000
            
            # Convert vector group to OpenDSS connection format
            conns = vector_group_to_opendss_conns(vector_group)
            
            # Get loss parameters from frontend
            # "null" losses/taps (CIGRE and imported transformers) raised here and the transformer was
            # silently left out, so everything behind it had 0 V.
            pfe_kw = _opendss_float(element_data.get('pfe_kw'), 0.0)
            i0_percent = _opendss_float(element_data.get('i0_percent'), 0.0)
            tap_side = _opendss_tap_side(element_data)
            # Tap is a multiplier: 1.0 = neutral position
            tap_change = _opendss_tap_ratio_change(element_data)

            if tap_side == 'hv':
                # Tap on HV side (winding 1)
                tap_hv = 1.0 + tap_change
                tap_lv = 1.0
            else:
                # Tap on LV side (winding 2)
                tap_hv = 1.0
                tap_lv = 1.0 + tap_change
            
            # Calculate no-load loss percentage from iron losses
            # %noloadloss = (total_iron_losses_kw / rated_kVA) * 100
            # This is a scalar property in OpenDSS applied to the transformer core
            if pfe_kw > 0 and sn_kva > 0:
                noloadloss_percent = (pfe_kw / sn_kva) * 100
            else:
                noloadloss_percent = 0
            
            # Split the winding resistance between HV and LV sides
            # Total %Rs should be split approximately 50/50 between windings for typical transformers
            rs_hv = vkr_percent / 2.0
            rs_lv = vkr_percent / 2.0
            
            # CRITICAL: OpenDSS XHL is the REACTANCE component only (not total impedance)
            # pandapower vk_percent = |Z_sc| = sqrt(vkr_percent^2 + vkx_percent^2)
            # OpenDSS XHL = vkx_percent = sqrt(vk_percent^2 - vkr_percent^2)
            if vk_percent > vkr_percent:
                xhl_percent = math.sqrt(vk_percent**2 - vkr_percent**2)
            else:
                xhl_percent = vk_percent  # Fallback: if vkr >= vk (shouldn't happen)
            
            # Create complete OpenDSS transformer command with calculated taps and losses
            # XHL = reactive component, %Rs = resistive components per winding
            transformer_cmd = f"New Transformer.{element_name} Phases=3 Windings=2 Buses=({bus_hv_name} {bus_lv_name}) Conns=({conns}) kVs=({kv_hv} {kv_lv}) kVAs=({sn_kva} {sn_kva}) XHL={xhl_percent} %Rs=[{rs_hv} {rs_lv}] Taps=[{tap_hv} {tap_lv}]{_opendss_leadlag_suffix(vector_group, conns)}"
            
            # Add loss parameters if they are non-zero
            # %noloadloss and %imag are scalar properties in OpenDSS (not per-winding arrays)
            if noloadloss_percent > 0:
                transformer_cmd += f" %noloadloss={noloadloss_percent}"
            
            # %imag is the magnetizing current as % of rated current (scalar property)
            if i0_percent:   # negative: the charging of an imported branch
                transformer_cmd += f" %imag={i0_percent}"
            
            # Harmonic analysis property: XRConst
            # When Yes, X/R ratio is constant for all frequencies (series RL model)
            xr_const = element_data.get('XRConst', 'No')
            if xr_const and str(xr_const).lower() in ('yes', 'true'):
                transformer_cmd += " XRConst=Yes"
            
            execute_dss_command(transformer_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                cmd = f'Transformer.{element_name}.enabled=no'
                _opendss_send(dss, cmd, execute_dss_command)
            # print(f"Command: {transformer_cmd}")  # Reduced logging
            
            # Log loss parameters if they are included
            if noloadloss_percent > 0 or i0_percent > 0:
                pass
            TransformersDict[element_name] = element_name
            TransformersDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            _opendss_warn(f"Transformer '{element_data.get('userFriendlyName') or element_name}' "
                          f"was left out of the OpenDSS model: {e}")
    else:
        _opendss_warn(f"Transformer '{element_data.get('userFriendlyName') or element_name}' "
                      f"is not connected to two buses and was left out of the OpenDSS model.")
def create_ssc_element(dss, element_data, element_name, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements,
                       execute_dss_command=None, GeneratorsDict=None, GeneratorsDictId=None):
    """STATCOM (SSC) as a fixed reactive injection behind its coupling impedance.

    OpenDSS has no voltage-source converter. When the request carries the reactive power the
    STATCOM delivers (``q_inject_mvar``, written by the controlled operating point of the harmonic
    study) it becomes a 0 kW generator with that kvar; in harmonics mode a generator is its
    Xd'' to ground, which is set to the coupling impedance (r_ohm + j x_ohm), with a spectrum that
    injects nothing. In a load flow it holds its set voltage within its rating
    (_opendss_statcoms_hold_voltage). Otherwise it cannot be represented and a warning says so.
    """
    if element_name in created_elements:
        return
    if not _opendss_in_service(element_data):
        return
    if element_data.get('_hold_vm_pu') is not None and GeneratorsDict is not None:
        ref = element_data.get('bus')
        bus_name = BusbarsDictConnectionToName.get(ref) or _sanitize_opendss_name(ref or '')
        bus_kv = _opendss_float(BusbarsDictVoltage.get(bus_name), 0.0)
        if bus_kv <= 0:
            return
        vset, name = element_data['_hold_vm_pu'], f'ssc_{element_name}'
        q_max = _opendss_float(element_data.get('q_max_mvar'), 0.0) * 1000.0 or 1e6
        q_min = _opendss_float(element_data.get('q_min_mvar'), 0.0) * 1000.0 or -abs(q_max)
        execute_dss_command(f'New Generator.{name} Bus1={bus_name} Phases=3 kV={bus_kv} kW=0 kvar=0 Model=3 Vpu={vset} '
                            f'Vminpu=0.5 Vmaxpu=2.0 Maxkvar={q_max:.3f} Minkvar={q_min:.3f}')
        _opendss_pv_generators[name] = {'bus': bus_name, 'vset': vset, 'q0': 0.0, 'qmax': abs(q_max), 'p_kw': 0.0}
        _opendss_statcoms[name] = (q_min, q_max)
        GeneratorsDict[element_name] = name
        GeneratorsDictId[element_name] = element_data.get('id')
        created_elements.add(element_name)
        return
    if element_data.get('q_inject_mvar') is None:
        _opendss_warn(
            f"STATCOM '{element_data.get('userFriendlyName') or element_name}' is not part of the "
            f"OpenDSS load flow (OpenDSS has no STATCOM model), so the voltage it supports can come out low.")
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_kv = _opendss_float(BusbarsDictVoltage.get(bus_name), 0.0)
    if bus_kv <= 0:
        return
    q_kvar = _opendss_float(element_data.get('q_inject_mvar'), 0.0) * 1000.0
    s_mva = max(abs(_opendss_float(element_data.get('q_max_mvar'), 0.0)), abs(q_kvar) / 1000.0, 1.0)
    if 'spectrum:es_none' not in created_elements:
        execute_dss_command('New Spectrum.es_none NumHarm=1 harmonic=(1) %mag=(100) angle=(0)')
        created_elements.add('spectrum:es_none')
    cmd = (f"New Generator.ssc_{element_name} Bus1={bus_name} Phases=3 kV={bus_kv} kW=0 "
           f"kvar={q_kvar:.3f} kVA={s_mva * 1000.0:.1f} Model=1 Vminpu=0.5 Vmaxpu=2.0 spectrum=es_none")
    x_ohm = _opendss_float(element_data.get('x_ohm'), 0.0)
    r_ohm = _opendss_float(element_data.get('r_ohm'), 0.0)
    if x_ohm > 0:
        cmd += f" Xdpp={x_ohm / (bus_kv ** 2 / s_mva):.6f}"
        if r_ohm > 0:
            cmd += f" XRdp={x_ohm / r_ohm:.4f}"
    execute_dss_command(cmd)
    if GeneratorsDict is not None:
        GeneratorsDict[element_name] = f'ssc_{element_name}'
        GeneratorsDictId[element_name] = element_data.get('id')
    created_elements.add(element_name)


def create_shunt_reactor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, ShuntsDict, ShuntsDictId, created_elements, execute_dss_command=None):
    """Create a shunt reactor element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        # Get voltage from the bus data
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to shunt reactor '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        # Nominal P/Q at 1.0 pu — same step / characteristic-table rules as pandapower.
        q_fallback = _opendss_float(element_data.get('q_mvar'), 0.0)
        p_fallback = _opendss_float(element_data.get('p_mw'), 0.0)
        characteristic_rows = _opendss_parse_shunt_characteristic_rows(
            element_data.get('shunt_characteristic_table_json'))
        line_flow_bands = _opendss_parse_line_flow_step_table(
            element_data.get('line_flow_step_table_json'))
        use_characteristic = _opendss_is_true(element_data.get('step_dependency_table')) and bool(characteristic_rows)
        step_electrisim = _opendss_float(element_data.get('step', 1), 1.0)
        max_step_electrisim = _opendss_float(element_data.get('max_step', 1), 1.0)
        zero_based = (
            _opendss_shunt_uses_zero_based(step_electrisim, characteristic_rows, line_flow_bands)
            if use_characteristic else False
        )
        step_pp = _opendss_shunt_step_to_pp(step_electrisim, zero_based)
        max_step_pp = _opendss_shunt_max_step_to_pp(max_step_electrisim, zero_based)
        if use_characteristic:
            p_mw, q_mvar = _opendss_shunt_nominals_for_step(
                characteristic_rows, step_electrisim, p_fallback, q_fallback)
        else:
            p_mw = p_fallback * float(step_pp)
            q_mvar = q_fallback * float(step_pp)

        q_kvar = q_mvar * 1000.0

        # OpenDSS Reactor element: constant impedance (kV + kvar), matches pandapower shunt.
        # Optional Rp = V_LL^2 / P_total for no-load losses when p_mw > 0.
        # Sign convention (aligned with pandapower create_shunt):
        #   q_mvar > 0  -> inductive (absorbs Q)  -> OpenDSS Reactor with kvar > 0
        #   q_mvar < 0  -> capacitive (delivers Q) -> model as OpenDSS Capacitor
        try:
            reactor_name = f"ShuntReactor_{element_name}"
            dss_class = 'Reactor' if q_kvar >= 0 else 'Capacitor'

            # Step 0 (or Q = 0): there, but switched off, so that a controller can bring it in. Without any kvar the
            # impedance would be infinite. Losses alone stay in, with 1 kvar.
            switched_off = abs(q_kvar) < 1.0 and p_mw <= 0
            if abs(q_kvar) < 1.0:
                q_kvar = 1.0 if q_fallback >= 0 else -1.0
                dss_class = 'Reactor' if q_kvar >= 0 else 'Capacitor'

            if q_kvar >= 0:
                cmd_parts = [f"New Reactor.{reactor_name} Bus1={bus_name} Phases=3 kV={bus_voltage} kvar={q_kvar:.0f}"]
                rp_ohms = _opendss_shunt_rp_ohms(bus_voltage, p_mw)
                if rp_ohms is not None:
                    cmd_parts.append(f" Rp={rp_ohms:.2f}")
                execute_dss_command("".join(cmd_parts))
            else:
                cap_cmd = (f"New Capacitor.{reactor_name} Bus1={bus_name} Phases=3 "
                           f"kV={bus_voltage} kvar={abs(q_kvar):.0f}")
                execute_dss_command(cap_cmd)
            
            in_service = element_data.get('in_service', True)
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service or switched_off:
                cmd = f'{dss_class}.{reactor_name}.enabled=no'
                _opendss_send(dss, cmd, execute_dss_command)

            ShuntsDict[element_name] = reactor_name
            ShuntsDictId[element_name] = element_id
            created_elements.add(element_name)

            vm_set = _opendss_float(element_data.get('vm_set_pu'), 1.0)
            if vm_set is None:
                vm_set = 1.0
            try:
                increment = int(_opendss_float(element_data.get('shunt_control_increment', 1), 1))
            except (TypeError, ValueError):
                increment = 1
            if increment < 1:
                increment = 1
            tol = _opendss_float(element_data.get('shunt_control_tol'), 1e-3)
            _opendss_shunt_meta[element_name] = {
                'reactor_name': reactor_name,
                'dss_class': dss_class,
                'bus_name': bus_name,
                'bus_voltage': float(bus_voltage) if bus_voltage is not None else None,
                'p_fallback': p_fallback,
                'q_fallback': q_fallback,
                'step': int(step_pp),
                'max_step': int(max_step_pp),
                'zero_based': bool(zero_based),
                'use_characteristic': bool(use_characteristic),
                'characteristic_rows': characteristic_rows,
                'discrete_shunt_control': _opendss_is_true(element_data.get('discrete_shunt_control')) and is_in_service,
                'vm_set_pu': float(vm_set),
                'increment': increment,
                'tol': float(tol) if tol is not None else 1e-3,
                'line_flow_step_control': (
                    _opendss_is_true(element_data.get('line_flow_step_control')) and is_in_service
                ),
                'line_flow_reference_line_id': element_data.get('line_flow_reference_line_id') or '',
                'line_flow_bands': line_flow_bands,
                'line_flow_p_use_abs': _opendss_is_true(
                    element_data.get('line_flow_p_use_abs', True)),
                'line_flow_p_reference': element_data.get('line_flow_p_reference') or 'p_from_mw',
            }
        except Exception as e:
            pass
    else:
        pass
def create_capacitor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, CapacitorsDict, CapacitorsDictId, created_elements, execute_dss_command=None):
    """Create a capacitor element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to capacitor '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        if bus_voltage is not None:
            # Get capacitor parameters with proper null handling
            q_mvar_raw = element_data.get('q_mvar')
            
            # Check if required parameter is present
            if q_mvar_raw is None:
               # ? Capacitor {element_name} cannot be created - missing q_mvar parameter")
                return
            
            # Convert to float
            q_mvar = float(q_mvar_raw)
            
            # Convert to kVar
            q_kvar = q_mvar * 1000           
            
            
            try:
                # Use bus name directly - OpenDSS will create bus automatically
                simple_cmd = f"New Capacitor.{element_name} Bus1={bus_name} kvar={abs(q_kvar)} kV={bus_voltage}"
                execute_dss_command(simple_cmd)
                # print(f"Command: {simple_cmd}")  # Reduced logging
                
                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'Capacitor.{element_name}.enabled=no'
                    _opendss_send(dss, cmd, execute_dss_command)

                CapacitorsDict[element_name] = element_name
                CapacitorsDictId[element_name] = element_id
                created_elements.add(element_name)
                
            except Exception as e:
                pass
        else:
            pass
    else:
        pass


# --- Inverter control helpers (OpenDSS InvControl + XYCurve) ---
# Reference: https://opendss.epri.com/InvControl.html

_IEEE_1547_VV_X = [0.92, 0.98, 1.02, 1.08]
_IEEE_1547_VV_Y = [0.44, 0.0, -0.44, -0.44]
_IEEE_1547_VW_X = [1.06, 1.1]
_IEEE_1547_VW_Y = [1.0, 0.0]
_DEFAULT_WATTVAR_X = [0.2, 0.5, 1.0]
_DEFAULT_WATTVAR_Y = [0.44, 0.22, 0.0]
_INVCONTROL_TIME_MODES = ('VOLTVAR', 'VOLTWATT', 'WATTPF', 'WATTVAR', 'DYNAMICREACCURR')
_DER_TYP_PREFIXES = ('Storage', 'PVSystem')


def _parse_float_array(value, default=None):
    """Parse space- or comma-separated floats from frontend string."""
    if default is None:
        default = []
    if value is None or value == '':
        return list(default)
    if isinstance(value, (list, tuple)):
        try:
            return [float(v) for v in value]
        except (TypeError, ValueError):
            return list(default)
    try:
        parts = str(value).replace(',', ' ').split()
        return [float(p) for p in parts if p.strip()]
    except (TypeError, ValueError):
        return list(default)


def _element_typ_is_der(typ):
    t = str(typ or '')
    return any(t.startswith(p) for p in _DER_TYP_PREFIXES)


def _opendss_control_mode(in_data, wanted):
    """The ControlMode to solve with (opendss_controls.control_mode)."""
    inverter_controls = any(
        isinstance(e, dict) and _element_typ_is_der(e.get('typ', ''))
        and str(e.get('inv_control_mode', 'NONE')).upper() in _INVCONTROL_TIME_MODES for e in in_data.values())
    return opendss_controls.control_mode(in_data, wanted, inverter_controls)


def _resolve_controlled_element(reference, elements, buses=None):
    """Resolve a canvas name/id (or a bus reference) to an OpenDSS element name."""
    reference = str(reference or '').strip()
    if not reference:
        return None
    resolved = _resolve_in_dict(reference, elements)
    if resolved:
        return resolved
    safe_reference = _sanitize_opendss_name(reference)
    if safe_reference in elements:
        return elements[safe_reference]
    if buses:
        for element_name in elements:
            if str(element_name).lower() == reference.lower():
                return element_name
    return None


def _resolve_voltvar_curve(element_data):
    """Return (xarray, yarray) for Volt-VAR curve from DER parameters."""
    preset = str(element_data.get('vv_curve_preset', 'IEEE_1547')).upper()
    if preset == 'IEEE_1547':
        return list(_IEEE_1547_VV_X), list(_IEEE_1547_VV_Y)
    x_vals = _parse_float_array(element_data.get('vv_xarray'), _IEEE_1547_VV_X)
    y_vals = _parse_float_array(element_data.get('vv_yarray'), _IEEE_1547_VV_Y)
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return list(_IEEE_1547_VV_X), list(_IEEE_1547_VV_Y)
    return x_vals, y_vals


def _resolve_voltwatt_curve(element_data):
    """Return (xarray, yarray) for Volt-Watt curve from DER parameters."""
    preset = str(element_data.get('vw_curve_preset', 'IEEE_1547')).upper()
    if preset == 'IEEE_1547':
        return list(_IEEE_1547_VW_X), list(_IEEE_1547_VW_Y)
    x_vals = _parse_float_array(element_data.get('vw_xarray'), _IEEE_1547_VW_X)
    y_vals = _parse_float_array(element_data.get('vw_yarray'), _IEEE_1547_VW_Y)
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return list(_IEEE_1547_VW_X), list(_IEEE_1547_VW_Y)
    return x_vals, y_vals


def _resolve_wattpf_curve(element_data):
    """Return (xarray, yarray) for Watt-PF curve from DER parameters."""
    x_vals = _parse_float_array(element_data.get('wattpf_xarray'), [0.0, 0.5, 1.0])
    y_vals = _parse_float_array(element_data.get('wattpf_yarray'), [1.0, 0.98, 0.95])
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return [0.0, 0.5, 1.0], [1.0, 0.98, 0.95]
    return x_vals, y_vals


def _resolve_wattvar_curve(element_data):
    """Return (xarray, yarray) for Watt-VAR curve from DER parameters."""
    x_vals = _parse_float_array(element_data.get('wattvar_xarray'), _DEFAULT_WATTVAR_X)
    y_vals = _parse_float_array(element_data.get('wattvar_yarray'), _DEFAULT_WATTVAR_Y)
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return list(_DEFAULT_WATTVAR_X), list(_DEFAULT_WATTVAR_Y)
    return x_vals, y_vals


def create_xycurve_element(dss, curve_name, xarray, yarray, execute_dss_command=None):
    """Create an OpenDSS XYCurve for InvControl volt-var or watt-pf functions."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    safe_name = _sanitize_opendss_name(curve_name)
    npts = len(xarray)
    if npts < 2 or npts != len(yarray):
        return None
    x_str = ' '.join(str(v) for v in xarray)
    y_str = ' '.join(str(v) for v in yarray)
    cmd = f"New XYCurve.{safe_name} npts={npts} xarray=[{x_str}] yarray=[{y_str}]"
    execute_dss_command(cmd)
    return safe_name


def create_invcontrol_for_der(dss, der_class, element_name, element_data, execute_dss_command=None):
    """Create InvControl linked to a Storage or PVSystem. Returns True if created."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    mode = str(element_data.get('inv_control_mode', 'NONE')).upper()
    if mode in ('NONE', '', 'OFF', 'FIXED_Q', 'FIXED_PF'):
        return False
    if not _opendss_in_service(element_data):
        return False        # OpenDSS crashes in Daily mode when a control has a disabled unit

    der_class = str(der_class or 'Storage').strip()
    if der_class not in ('Storage', 'PVSystem'):
        der_class = 'Storage'

    der_name = _sanitize_opendss_name(element_name)
    ctrl_name = _sanitize_opendss_name(f"{element_name}_InvCtrl")
    der_list = f"{der_class}.{der_name}"

    if mode == 'VOLTVAR':
        x_vals, y_vals = _resolve_voltvar_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_VV", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=VOLTVAR DERList=[{der_list}] "
            f"VVC_Curve1={curve_name} RefReactivePower=VARMAX"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'VOLTWATT':
        x_vals, y_vals = _resolve_voltwatt_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_VW", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=VOLTWATT DERList=[{der_list}] "
            f"voltwatt_curve={curve_name}"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'WATTPF':
        x_vals, y_vals = _resolve_wattpf_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_WattPF", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=WATTPF DERList=[{der_list}] "
            f"WattPF_Curve={curve_name}"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'WATTVAR':
        x_vals, y_vals = _resolve_wattvar_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_WattVar", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=WATTVAR DERList=[{der_list}] "
            f"WattVar_Curve={curve_name}"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'DYNAMICREACCURR':
        cmd = (
            f"New InvControl.{ctrl_name} Mode=DYNAMICREACCURR DERList=[{der_list}]"
        )
        execute_dss_command(cmd)
        return True

    return False


def create_invcontrol_for_storage(dss, element_name, element_data, execute_dss_command=None):
    """Backward-compatible wrapper: InvControl for Storage."""
    return create_invcontrol_for_der(
        dss, 'Storage', element_name, element_data, execute_dss_command)


def create_storage_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, StoragesDict, StoragesDictId, created_elements, execute_dss_command=None):
    """Create a storage element in OpenDSS with full BESS/Battery storage support.
    Maps pandapower parameters to OpenDSS and supports OpenDSS-specific properties.
    Reference: https://opendss.epri.com/Properties5.html
    """
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to storage '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        if bus_voltage is not None:
            # Get storage parameters
            p_mw_raw = element_data.get('p_mw')
            q_mvar_raw = element_data.get('q_mvar')           
            # Convert to float
            p_mw = _dss_float(p_mw_raw, 0.0)
            q_mvar = _dss_float(q_mvar_raw, 0.0)

            # P–Q capability curve, setpoint mode, and kVA priority (Electrisim convention)
            try:
                p_mw, q_mvar, _, _ = resolve_storage_pq(element_data)
            except Exception:
                pass
            
            # Convert to kW and kVar (OpenDSS uses kW/kvar)
            p_kw = p_mw * 1000
            q_kvar = q_mvar * 1000

            # Determine OpenDSS State from dispatch power:
            #   pandapower p_mw < 0 → discharging/generating → State=DISCHARGING
            #   pandapower p_mw > 0 → charging/consuming    → State=CHARGING
            #   pandapower p_mw == 0 → idling               → State=IDLING
            # OpenDSS kW is generator convention: positive = discharging, negative = charging.
            if p_kw < 0:
                storage_state = 'DISCHARGING'
                kw_rated = abs(p_kw)
                kw_dispatch = abs(p_kw)
            elif p_kw > 0:
                storage_state = 'CHARGING'
                kw_rated = abs(p_kw)
                kw_dispatch = -abs(p_kw)
            else:
                storage_state = 'IDLING'
                kw_rated = float(element_data.get('sn_mva', 1) or 1) * 1000
                kw_dispatch = 0.0

            # Rated apparent power (kVA) from sn_mva
            sn_mva = float(element_data.get('sn_mva', 0) or 0)
            kva_rated = sn_mva * 1000 if sn_mva > 0 else kw_rated
                        
            try:
                # Negate q_kvar: Pandapower uses load convention (positive=absorbing),
                # OpenDSS Storage uses generator convention (positive=supplying)
                kvar_opendss = -q_kvar
                # Number of phases and connection type
                phases_raw = element_data.get('phases', 3)
                try:
                    phases = int(float(phases_raw)) if phases_raw is not None else 3
                    phases = max(1, min(3, phases))
                except (TypeError, ValueError):
                    phases = 3
                conn_raw = str(element_data.get('conn', 'wye')).lower()
                conn = 'delta' if conn_raw == 'delta' else 'wye'

                inv_mode = str(element_data.get('inv_control_mode', 'NONE')).upper()
                pf_suffix = ''
                if inv_mode == 'FIXED_PF':
                    pf_suffix = _opendss_storage_fixed_pf_suffix(element_data, storage_state)

                # Energy must be on the New command *before* State. OpenDSS default %stored=100;
                # applying kWhrated while full immediately forces CHARGING → IDLING
                # (terminal P = %IdlingkW of kWRated). A later %stored write does not restore charging.
                energy_suffix = ''
                max_e_mwh = element_data.get('max_e_mwh')
                kWhrated = 0.0
                if max_e_mwh is not None:
                    try:
                        kWhrated = float(max_e_mwh) * 1000  # MWh to kWh
                        if kWhrated > 0:
                            energy_suffix += f" kWhrated={kWhrated}"
                    except (TypeError, ValueError):
                        kWhrated = 0.0
                soc_percent = element_data.get('soc_percent')
                soc_for_new = None
                if soc_percent is not None:
                    try:
                        soc_for_new = float(soc_percent)
                        if 0 <= soc_for_new <= 100:
                            energy_suffix += f" %stored={soc_for_new}"
                        else:
                            soc_for_new = None
                    except (TypeError, ValueError):
                        soc_for_new = None

                qcap_suffix = ''
                if _storage_qcap_truthy(element_data.get('reactive_capability_curve')):
                    lim = interp_storage_pq_limits(element_data, p_mw)
                    if lim is not None:
                        q_mi, q_ma = lim
                        # OpenDSS generator convention: kvarMax = max supplying, kvarMaxAbs = max absorbing
                        kvar_max_gen = max(0.0, -float(q_mi)) * 1000.0
                        kvar_max_abs = max(0.0, float(q_ma)) * 1000.0
                        if kvar_max_gen > 0:
                            qcap_suffix += f" kvarMax={kvar_max_gen}"
                        if kvar_max_abs > 0:
                            qcap_suffix += f" kvarMaxAbs={kvar_max_abs}"

                simple_cmd = (
                    f"New Storage.{element_name} phases={phases} Bus1={bus_name} kV={bus_voltage} "
                    f"conn={conn} "
                    f"kWRated={kw_rated} kVA={kva_rated}{energy_suffix} "
                    f"kW={kw_dispatch} kvar={kvar_opendss}{qcap_suffix} "
                    f"State={storage_state}{pf_suffix}"
                )
                
                # Append harmonic analysis spectrum if provided
                spectrum = element_data.get('spectrum', 'default')
                if spectrum and spectrum.lower() not in ('none', ''):
                    sl_sp = str(spectrum).strip().lower()
                    if sl_sp == 'linear':
                        lin_name = _sanitize_opendss_name(f"{element_name}_stor_linear")
                        if _create_spectrum_from_csv(dss, lin_name, SPECTRUM_LINEAR_UI_CSV, execute_dss_command):
                            simple_cmd += f" spectrum={lin_name}"
                        else:
                            simple_cmd += " spectrum=default"
                    else:
                        simple_cmd += f" spectrum={spectrum}"
                
                execute_dss_command(simple_cmd)
                
                # Apply follow-up OpenDSS properties via Text.Command
                follow_up_cmds = []
                
                # soc_percent -> %stored (state of charge)
                soc_percent = element_data.get('soc_percent')
                if soc_percent is not None:
                    try:
                        pct_stored = float(soc_percent)
                        if 0 <= pct_stored <= 100:
                            follow_up_cmds.append(f'Storage.{element_name}.%stored={pct_stored}')
                    except (TypeError, ValueError):
                        pass
                
                # min_e_mwh / max_e_mwh -> %reserve (percent of rated kWh held in reserve)
                # Skip when pct_reserve >= 100% as that would block all discharge
                min_e_mwh = element_data.get('min_e_mwh')
                if min_e_mwh is not None and max_e_mwh is not None:
                    try:
                        min_e = float(min_e_mwh)
                        max_e = float(max_e_mwh)
                        if max_e > 0 and min_e >= 0 and min_e < max_e:
                            pct_reserve = (min_e / max_e) * 100
                            follow_up_cmds.append(f'Storage.{element_name}.%reserve={pct_reserve}')
                    except (TypeError, ValueError):
                        pass
                
                # OpenDSS-specific: %Charge, %Discharge (percent of rated kW)
                pct_charge = element_data.get('pct_charge')
                if pct_charge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%Charge={float(pct_charge)}')
                    except (TypeError, ValueError):
                        pass
                
                pct_discharge = element_data.get('pct_discharge')
                if pct_discharge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%Discharge={float(pct_discharge)}')
                    except (TypeError, ValueError):
                        pass
                
                # OpenDSS-specific: %EffCharge, %EffDischarge
                pct_eff_charge = element_data.get('pct_eff_charge')
                if pct_eff_charge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%EffCharge={float(pct_eff_charge)}')
                    except (TypeError, ValueError):
                        pass
                
                pct_eff_discharge = element_data.get('pct_eff_discharge')
                if pct_eff_discharge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%EffDischarge={float(pct_eff_discharge)}')
                    except (TypeError, ValueError):
                        pass

                # OpenDSS-specific: %IdlingkW, %IdlingkVar (self-depletion + auxiliary loads)
                pct_idling_kw = element_data.get('pct_idling_kw')
                if pct_idling_kw is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%IdlingkW={float(pct_idling_kw)}')
                    except (TypeError, ValueError):
                        pass

                pct_idling_kvar = element_data.get('pct_idling_kvar')
                if pct_idling_kvar is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%Idlingkvar={float(pct_idling_kvar)}')
                    except (TypeError, ValueError):
                        pass

                # OpenDSS-specific: DischargeTrigger, ChargeTrigger
                discharge_trigger = element_data.get('discharge_trigger')
                if discharge_trigger is not None:
                    try:
                        val = float(discharge_trigger)
                        if val != 0.0:
                            follow_up_cmds.append(f'Storage.{element_name}.DischargeTrigger={val}')
                    except (TypeError, ValueError):
                        pass

                charge_trigger = element_data.get('charge_trigger')
                if charge_trigger is not None:
                    try:
                        val = float(charge_trigger)
                        if val != 0.0:
                            follow_up_cmds.append(f'Storage.{element_name}.ChargeTrigger={val}')
                    except (TypeError, ValueError):
                        pass

                # OpenDSS-specific: TimeChargeTrig (fractional hours; -1 disables)
                time_charge_trig = element_data.get('time_charge_trig')
                if time_charge_trig is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.TimeChargeTrig={float(time_charge_trig)}')
                    except (TypeError, ValueError):
                        pass

                # Snapshot dispatch: re-assert State/kW after energy and DispMode writes.
                # OpenDSS default %stored=100; CHARGING a full battery becomes IDLING at
                # %IdlingkW (typically 1% of kWRated). A later %stored write does not restore charging.
                if p_kw == 0:
                    state = element_data.get('state')
                    if state and str(state).upper() in ('IDLING', 'CHARGING', 'DISCHARGING'):
                        follow_up_cmds.append(f'Storage.{element_name}.State={str(state).upper()}')
                
                # OpenDSS-specific: DispMode (DEFAULT, FOLLOW, EXTERNAL, LOADLEVEL, PRICE)
                disp_mode = element_data.get('disp_mode')
                if disp_mode and str(disp_mode).upper() in ('DEFAULT', 'FOLLOW', 'EXTERNAL', 'LOADLEVEL', 'PRICE'):
                    follow_up_cmds.append(f'Storage.{element_name}.DispMode={str(disp_mode).upper()}')
                watt_priority_raw = element_data.get('watt_priority')
                if watt_priority_raw is not None and str(watt_priority_raw).lower() in ('true', '1', 'yes'):
                    follow_up_cmds.append(f'Storage.{element_name}.WattPriority=yes')
                if p_kw != 0:
                    follow_up_cmds.append(f'Storage.{element_name}.State={storage_state}')
                    follow_up_cmds.append(f'Storage.{element_name}.kW={kw_dispatch}')
                
                for cmd in follow_up_cmds:
                    if execute_dss_command:
                        execute_dss_command(cmd)
                    else:
                        dss.Text.Command(cmd)

                _opendss_storage_dispatch[element_name] = {
                    'p_mw': p_mw,
                    'state': storage_state,
                    'kw_rated': kw_rated,
                    'pct_idling_kw': float(element_data.get('pct_idling_kw') or 1),
                    'user_name': str(element_data.get('userFriendlyName') or element_data.get('name') or element_name),
                }
                
                # InvControl for voltage-dependent inverter modes (Q-V droop, Watt-PF, ...)
                try:
                    create_invcontrol_for_der(
                        dss, 'Storage', element_name, element_data, execute_dss_command)
                except Exception as inv_err:
                    print(f"[OpenDSS] InvControl for {element_name} failed: {inv_err}")

                if p_kw != 0:
                    _st_cmd = f'Storage.{element_name}.State={storage_state}'
                    _kw_cmd = f'Storage.{element_name}.kW={kw_dispatch}'
                    if execute_dss_command:
                        execute_dss_command(_st_cmd)
                        execute_dss_command(_kw_cmd)
                    else:
                        dss.Text.Command(_st_cmd)
                        dss.Text.Command(_kw_cmd)
                
                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'Storage.{element_name}.enabled=no'
                    _opendss_send(dss, cmd, execute_dss_command)
       
                
                StoragesDict[element_name] = element_name
                StoragesDictId[element_name] = element_id
                created_elements.add(element_name)
                
            except Exception as e:
                pass
        else:
            pass
    else:
        pass
def create_pvsystem_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, PVSystemsDict, PVSystemsDictId, created_elements, execute_dss_command=None):
    """Create a PVSystem element in OpenDSS with comprehensive parameter support"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)

        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to PV system '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)

        if bus_voltage is not None:
            # Extract ONLY VALIDATED PVSystem parameters from frontend data
            # These parameters are confirmed to work in OpenDSS
            
            # Basic required parameters
            irradiance_raw = element_data.get('irradiance')
            pmpp_raw = element_data.get('pmpp')
            temperature_raw = element_data.get('temperature')
            phases_raw = element_data.get('phases')
            kv_raw = element_data.get('kv')
            
            # Power parameters
            pf_raw = element_data.get('pf')
            kvar_raw = element_data.get('kvar')
            kva_raw = element_data.get('kva')
            
            # Cut-in/Cut-out parameters (frontend sends as per-unit 0.1, needs to be converted to percentage 10%)
            cutin_raw = element_data.get('cutin')
            cutout_raw = element_data.get('cutout')

            # Convert basic parameters with defaults
            irradiance = _dss_float(irradiance_raw, 1.0)
            pmpp = _dss_float(pmpp_raw, 100.0)  # kW
            temperature = _dss_float(temperature_raw, 25.0)
            phases = int(phases_raw) if phases_raw is not None else 3
            kv = _dss_float(kv_raw, float(bus_voltage))
            pf = _dss_float(pf_raw, 1.0)
            kvar = _dss_float(kvar_raw, 0.0)
            kva = _dss_float(kva_raw, pmpp * 1.2)  # Default 20% above Pmpp

            try:
                # Create PVSystem command string with ONLY VALIDATED OpenDSS parameters
                # Based on OpenDSS documentation and user validation
                pv_cmd = f"New PVSystem.{element_name} phases={phases} Bus1={bus_name} kV={kv} irradiance={irradiance} Pmpp={pmpp} Temperature={temperature}"
                
     
                
                # Add power parameters (VALIDATED - these work in OpenDSS)
                if pf_raw is not None:
                    pv_cmd += f" pf={pf}"
                if kvar_raw is not None:
                    pv_cmd += f" kvar={kvar}"
                if kva_raw is not None:
                    pv_cmd += f" kVA={kva}"
                
                # Add cut-in/cut-out (VALIDATED - frontend sends as per-unit, OpenDSS expects percentage)
                if cutin_raw is not None:
                    cutin_percent = float(cutin_raw) * 100  # Convert 0.1 to 10%
                    pv_cmd += f" %Cutin={cutin_percent}"
                if cutout_raw is not None:
                    cutout_percent = float(cutout_raw) * 100  # Convert 0.1 to 10%
                    pv_cmd += f" %Cutout={cutout_percent}"

                # Safe advanced OpenDSS PVSystem parameters
                kvarmax_raw = element_data.get('kvarmax')
                kvarmaxabs_raw = element_data.get('kvarmaxabs')
                pct_pmpp_raw = element_data.get('pmpp_percent')
                if kvarmax_raw is not None:
                    try:
                        pv_cmd += f" kvarMax={float(kvarmax_raw)}"
                    except (TypeError, ValueError):
                        pass
                if kvarmaxabs_raw is not None:
                    try:
                        pv_cmd += f" kvarMaxAbs={float(kvarmaxabs_raw)}"
                    except (TypeError, ValueError):
                        pass
                if pct_pmpp_raw is not None:
                    try:
                        pct_pmpp = float(pct_pmpp_raw)
                        # Frontend may send 0-1 or 0-100
                        if pct_pmpp <= 1.0:
                            pct_pmpp *= 100.0
                        pv_cmd += f" %Pmpp={pct_pmpp}"
                    except (TypeError, ValueError):
                        pass

                # Harmonic analysis property
                spec_name = _sanitize_opendss_name(f"harm_pv_{element_name}")
                spectrum_resolved = _resolve_named_spectrum_for_element(
                    dss, element_data, 'default', spec_name, execute_dss_command)
                if spectrum_resolved:
                    pv_cmd += f" spectrum={spectrum_resolved}"

                execute_dss_command(pv_cmd)

                # InvControl for PVSystem (Volt-VAR / Volt-Watt / Watt-PF / ...)
                try:
                    create_invcontrol_for_der(
                        dss, 'PVSystem', element_name, element_data, execute_dss_command)
                except Exception as inv_err:
                    print(f"[OpenDSS] InvControl for PVSystem {element_name} failed: {inv_err}")

                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'PVSystem.{element_name}.enabled=no'
                    _opendss_send(dss, cmd, execute_dss_command)

                PVSystemsDict[element_name] = element_name
                PVSystemsDictId[element_name] = element_id
                created_elements.add(element_name)

            except Exception as e:
                pass
        else:
            pass
    else:
        pass
def create_external_grid_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command=None):
    """Create an external grid element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)        
     
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to external grid '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
     
        # Get external grid parameters
        vm_pu_raw = element_data.get('vm_pu')
        
        # Convert to float
        vm_pu = float(vm_pu_raw)
        
        # Validate and auto-correct vm_pu (OpenDSS Vsource 'pu' parameter)
        if vm_pu == 0:
            vm_pu = 1.0
            print(f"WARNING: External Grid '{element_name}' had vm_pu=0, auto-corrected to 1.0 p.u.")
        elif vm_pu > 1.5 and bus_voltage is not None and float(bus_voltage) > 0:
            corrected_vm_pu = vm_pu / float(bus_voltage)
            print(f"WARNING: External Grid '{element_name}' has vm_pu={vm_pu}, "
                  f"which is unreasonably high. Auto-correcting to {corrected_vm_pu:.4f} p.u.")
            vm_pu = corrected_vm_pu
        
        mode, imp_suffix, mvasc3 = _ext_grid_vsource_impedance(element_data, bus_voltage)
        
        try:
            # Build spectrum parameter if provided (named spectrum or custom CSV -> New Spectrum.*)
            spec_name = _sanitize_opendss_name(f"harm_vsrc_{element_name}")
            spectrum_resolved = _resolve_named_spectrum_for_element(
                dss, element_data, 'defaultvsource', spec_name, execute_dss_command)
            spectrum_suffix = ''
            if spectrum_resolved:
                spectrum_suffix = f" spectrum={spectrum_resolved}"

            imp_part = imp_suffix if imp_suffix else (f" mvasc3={mvasc3}" if mvasc3 else '')
            
            if 'circuit_source_configured' not in created_elements:
                # First external grid: configure the default Circuit source directly.
                # When 'New Circuit' is called, OpenDSS creates a default Vsource named
                # "source" at bus "sourcebus". Instead of disabling it and creating a
                # separate Vsource, we edit it with the first external grid's parameters.
                # This is cleaner and follows the standard OpenDSS pattern where the
                # Circuit source IS the main grid connection.
                edit_cmd = (f"Edit Vsource.source Bus1={bus_name} basekv={bus_voltage} "
                            f"pu={vm_pu} Phases=3 angle=0{imp_part}{spectrum_suffix}")
                execute_dss_command(edit_cmd)
                created_elements.add('circuit_source_configured')
                # Track which element name maps to the circuit source for result retrieval
                created_elements.add(f'circuit_source_element:{element_name}')
            else:
                # Additional external grids: create a new Vsource element
                external_grid_cmd = (f"New Vsource.{element_name} Bus1={bus_name} basekv={bus_voltage} "
                                     f"pu={vm_pu} Phases=3 angle=0{imp_part}{spectrum_suffix}")
                execute_dss_command(external_grid_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                # For the first external grid (mapped to source), we edit it
                if 'circuit_source_element:' + element_name in created_elements:
                    cmd = 'Vsource.source.enabled=no'
                    _opendss_send(dss, cmd, execute_dss_command)
                else:
                    # For additional external grids
                    cmd = f'Vsource.{element_name}.enabled=no'
                    _opendss_send(dss, cmd, execute_dss_command)
            
            created_elements.add(element_name)
            
        except Exception as e:
            print(f"Warning: OpenDSS element '{element_name}' not created: {e}")
    else:
        pass


def _opendss_seq_mean_abs(arr):
    """Mean magnitude from OpenDSS Isc()/Voc() (flat re/im, complex seq, or numpy)."""
    if arr is None:
        return 0.0
    try:
        seq = list(arr)
    except TypeError:
        return 0.0
    if not seq:
        return 0.0
    mags = []
    first = seq[0]
    if hasattr(first, 'real') and hasattr(first, 'imag') and not isinstance(first, (int, float)):
        for x in seq:
            try:
                mags.append(abs(complex(float(x.real), float(x.imag))))
            except (TypeError, ValueError):
                break
    elif hasattr(first, '__len__') and not isinstance(first, (str, bytes)):
        for x in seq:
            try:
                mags.append(abs(complex(float(x[0]), float(x[1]))))
            except (TypeError, ValueError, IndexError):
                break
    else:
        for i in range(0, len(seq) - 1, 2):
            try:
                mags.append(abs(complex(float(seq[i]), float(seq[i + 1]))))
            except (TypeError, ValueError):
                break
    if not mags:
        return 0.0
    return sum(mags) / len(mags)


def _opendss_parse_zsc1(zsc1):
    rk_ohm, xk_ohm = 0.0, 0.0
    if zsc1 is None:
        return rk_ohm, xk_ohm
    try:
        if hasattr(zsc1, 'real') and hasattr(zsc1, 'imag') and not hasattr(zsc1, '__len__'):
            return float(zsc1.real), float(zsc1.imag)
        if hasattr(zsc1, '__len__') and len(zsc1) >= 1:
            a0 = zsc1[0]
            if hasattr(a0, 'real') and hasattr(a0, 'imag') and not isinstance(a0, (int, float)):
                return float(a0.real), float(a0.imag)
            if len(zsc1) >= 2:
                return float(a0), float(zsc1[1])
        if hasattr(zsc1, 'real') and hasattr(zsc1, 'imag'):
            return float(zsc1.real), float(zsc1.imag)
    except (TypeError, ValueError, IndexError):
        pass
    return rk_ohm, xk_ohm


def _opendss_run_fault_study_solves(execute_dss_command):
    """Snapshot (Normal) then FaultStudy. A second FaultStudy solve is required on many
    OpenDSSDirect builds: the first Solve after Clear / another study leaves Isc/Zsc empty.
    """
    try:
        execute_dss_command('set ControlMode=OFF')
        execute_dss_command('set Algorithm=Normal')
        execute_dss_command('set MaxIterations=100')
        execute_dss_command('set Mode=Snapshot')
        execute_dss_command('solve')
        print(f"[OpenDSS SC] Snapshot Converged={getattr(dss.Solution, 'Converged', lambda: None)()}")
        try:
            execute_dss_command('calcv')
        except Exception:
            pass
    except Exception as e:
        print(f"[OpenDSS SC] Snapshot solve exception: {e}")
    try:
        execute_dss_command('set Mode=FaultStudy')
        execute_dss_command('solve')
        # Second solve: after Clear / another study, the first FaultStudy often
        # leaves Isc()/Zsc1() empty; the next Solve populates them.
        execute_dss_command('solve')
        print(f"[OpenDSS SC] FaultStudy Mode={dss.Solution.Mode()} "
              f"Converged={getattr(dss.Solution, 'Converged', lambda: None)()}")
    except Exception as e1:
        try:
            dss.Solution.Mode(4)
            dss.Solution.Solve()
            dss.Solution.Solve()
        except Exception as e2:
            raise RuntimeError(f"Fault study solve failed: {e1}; {e2}") from e2


def _opendss_read_bus_sc(dss_mod, kappa=1.8, vn_kv_ll=None):
    """ikss_ka, ip_ka, ith_ka, rk_ohm, xk_ohm for the active bus.

    Cold OpenDSS FaultStudy often returns Isc≈0 (Voc≈0) and the wrong kVBase on
    LV buses. Prefer Isc when it is at least 1 A; otherwise Ikss = Vln / |Zsc1|
    using the diagram Un when OpenDSS kVBase is missing or on the wrong winding.
    """
    ikss_ka = 0.0
    try:
        ikss_ka = _opendss_seq_mean_abs(dss_mod.Bus.Isc()) / 1000.0
    except Exception:
        pass
    if not math.isfinite(ikss_ka) or ikss_ka < _ISC_KA_FLOOR:
        ikss_ka = 0.0
        if hasattr(dss_mod.Bus, 'ZscRefresh'):
            try:
                dss_mod.Bus.ZscRefresh()
                ikss_ka = _opendss_seq_mean_abs(dss_mod.Bus.Isc()) / 1000.0
            except Exception:
                ikss_ka = 0.0
        if not math.isfinite(ikss_ka) or ikss_ka < _ISC_KA_FLOOR:
            ikss_ka = 0.0

    rk_ohm, xk_ohm = 0.0, 0.0
    try:
        rk_ohm, xk_ohm = _opendss_parse_zsc1(dss_mod.Bus.Zsc1())
    except Exception:
        pass
    if not math.isfinite(rk_ohm):
        rk_ohm = 0.0
    if not math.isfinite(xk_ohm):
        xk_ohm = 0.0

    kv_ln = 0.0
    try:
        kv_ln = float(dss_mod.Bus.kVBase() or 0)
    except Exception:
        kv_ln = 0.0
    if not math.isfinite(kv_ln):
        kv_ln = 0.0
    expected_ln = 0.0
    try:
        if vn_kv_ll is not None and float(vn_kv_ll) > 0:
            expected_ln = float(vn_kv_ll) / math.sqrt(3.0)
    except (TypeError, ValueError):
        expected_ln = 0.0
    if expected_ln > 0 and (kv_ln <= 0 or abs(kv_ln - expected_ln) / expected_ln > 0.25):
        kv_ln = expected_ln

    z_mag = math.sqrt(rk_ohm * rk_ohm + xk_ohm * xk_ohm)
    if ikss_ka < _ISC_KA_FLOOR and z_mag > 0:
        v_ln = 0.0
        try:
            v_ln = _opendss_seq_mean_abs(dss_mod.Bus.Voc())
        except Exception:
            pass
        if not math.isfinite(v_ln) or v_ln < 1.0:
            v_ln = kv_ln * 1000.0 if kv_ln > 0 else 0.0
        if v_ln > 0:
            ikss_ka = (v_ln / z_mag) / 1000.0
            if not math.isfinite(ikss_ka):
                ikss_ka = 0.0

    ip_ka = kappa * math.sqrt(2) * ikss_ka if ikss_ka else 0.0
    return ikss_ka, ip_ka, ikss_ka, rk_ohm, xk_ohm


def _opendss_any_bus_isc_ready(dss_mod, min_amp=1.0):
    """True when FaultStudy actually filled Isc (not milliamps from Voc≈0)."""
    try:
        names = dss_mod.Circuit.AllBusNames() or []
    except Exception:
        return False
    for name in names:
        if str(name).lower() in ('sourcebus', 'source'):
            continue
        try:
            dss_mod.Circuit.SetActiveBus(name)
            mag = _opendss_seq_mean_abs(dss_mod.Bus.Isc())
            if math.isfinite(mag) and mag >= min_amp:
                return True
        except Exception:
            continue
    return False


def _opendss_flag(value):
    if value is True or value == 1:
        return True
    if isinstance(value, str) and value.strip().lower() in ('true', '1', 'yes', 'on'):
        return True
    return False


def _opendss_error_response(message, opendss_commands=None, export_commands=False, **extra):
    """Error JSON that still carries the OpenDSS script when export was requested."""
    text = " ".join(str(message).split())
    payload = {"error": text}
    payload.update(extra)
    if _opendss_flag(export_commands) and opendss_commands:
        note = (
            "! Electrisim study did not finish successfully.\n"
            "! " + text + "\n"
            "! The commands below rebuild the circuit so it can be debugged in OpenDSS.\n\n"
        )
        payload["opendss_commands"] = note + "\n".join(opendss_commands)
        payload["error"] = text + " OpenDSS commands were exported anyway."
    return json.dumps(payload)


def shortcircuit(in_data, frequency=50, fault_type='3ph', export_open_dss_results=False, export_commands=False,
                 fault_bus_mode='all', fault_bus_ids=None, fault_bus_names=None):
    """OpenDSS fault study / short circuit analysis.

    Builds the circuit from in_data (same as powerflow), sets Solution.Mode to FaultStudy,
    solves, and returns bus short circuit results in the same format as Pandapower
    (busbars with ikss_ka, ip_ka, ith_ka, rk_ohm, xk_ohm) for frontend compatibility.

    Reference: https://opendss.epri.com/OpenDSSFaultStudyMode.html
    OpenDSSDirect.py: dss.Solution.Mode(4) for FaultStudy, dss.Bus.Isc(), dss.Bus.Zsc1()
    """
    # A fault study takes no control actions (ControlMode=OFF), and a StorageController makes OpenDSS crash in it
    in_data = {key: element for key, element in _without_dc_elements(in_data).items() if not opendss_controls.is_control(element)}
    # So does an empty storage, and a new one starts with 0 %. The fault current does not depend on the state of charge
    in_data = {key: {**element, 'soc_percent': '1'} if isinstance(element, dict) and str(element.get('typ') or '').startswith('Storage')
               and 0 <= _opendss_float(element.get('soc_percent'), 100.0) < 1 else element for key, element in in_data.items()}
    opendss_commands = []

    def execute_dss_command(command):
        print(f"[OpenDSS] {command}")  # Log all commands
        dss.Text.Command(command)
        if export_open_dss_results or export_commands:
            opendss_commands.append(command)

    f = int(frequency) if frequency else 50
    ext_scan = _prescan_external_grid(in_data)
    kappa = 1.8  # Peak current factor for ip_ka = kappa * sqrt(2) * ikss_ka

    bus_name_to_graph_id = {}
    for key in in_data:
        try:
            elem = in_data[key]
            if elem and isinstance(elem, dict) and 'Bus' in str(elem.get('typ', '')) and elem.get('name') and elem.get('id') is not None:
                bus_name_to_graph_id[str(elem.get('name')).replace('#', '_')] = str(elem.get('id'))
        except (TypeError, AttributeError):
            continue

    BusbarsDict = {}
    BusbarsDictVoltage = {}
    BusbarsDictConnectionToName = {}

    def _collect_bus_sc():
        collected = []
        processed_buses = set()
        try:
            all_bus_names = dss.Circuit.AllBusNames()
            print(f"[OpenDSS SC] Total buses in circuit: {len(all_bus_names) if all_bus_names else 0}")
            for bus_name_from_list in all_bus_names or []:
                dss.Circuit.SetActiveBus(bus_name_from_list)
                actual_bus_name = dss.Bus.Name()
                if actual_bus_name.lower() in ['sourcebus', 'source'] or bus_name_from_list.lower() in ['sourcebus', 'source']:
                    continue

                matched_bus_id = None
                bus_number = None
                for key, value in BusbarsDict.items():
                    if key.lower() == actual_bus_name.lower():
                        matched_bus_id = key
                        bus_number = value
                        break
                if not matched_bus_id or bus_number in processed_buses:
                    continue
                processed_buses.add(bus_number)

                frontend_bus_id = bus_name_to_graph_id.get(matched_bus_id) or matched_bus_id.replace('_', '#')
                frontend_bus_name = BusbarsDictConnectionToName.get(matched_bus_id, matched_bus_id).replace('_', '#')
                try:
                    vn_kv_ll = BusbarsDictVoltage.get(matched_bus_id)
                    ikss_ka, ip_ka, ith_ka, rk_ohm, xk_ohm = _opendss_read_bus_sc(
                        dss, kappa, vn_kv_ll)
                    print(f"[OpenDSS SC] Bus {actual_bus_name}: ikss_ka={ikss_ka:.6f} "
                          f"rk={rk_ohm:.6f} xk={xk_ohm:.6f}")
                    collected.append(BusbarScOut(
                        name=frontend_bus_name,
                        id=frontend_bus_id,
                        ikss_ka=round(ikss_ka, 6),
                        ip_ka=round(ip_ka, 6),
                        ith_ka=round(ith_ka, 6),
                        rk_ohm=round(rk_ohm, 6),
                        xk_ohm=round(xk_ohm, 6)
                    ))
                except Exception as e:
                    print(f"[OpenDSS SC] Bus {actual_bus_name} read failed: {e}")
                    collected.append(BusbarScOut(
                        name=frontend_bus_name,
                        id=frontend_bus_id,
                        ikss_ka=0.0,
                        ip_ka=0.0,
                        ith_ka=0.0,
                        rk_ohm=0.0,
                        xk_ohm=0.0
                    ))
        except Exception as e:
            print(f"[OpenDSS SC] Bus collection failed: {e}")
            for bus_name in BusbarsDictConnectionToName.keys():
                frontend_bus_name = bus_name.replace('_', '#')
                frontend_bus_id = bus_name_to_graph_id.get(bus_name) or bus_name.replace('_', '#')
                collected.append(BusbarScOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    ikss_ka=0.0,
                    ip_ka=0.0,
                    ith_ka=0.0,
                    rk_ohm=0.0,
                    xk_ohm=0.0
                ))
        return collected

    with _opendss_engine_lock:
        busbarList = []
        for attempt in (1, 2):
            opendss_commands.clear()
            try:
                dss.Basic.ClearAll()
            except Exception:
                pass
            execute_dss_command('clear')
            # Base frequency must be set before New Circuit, or the source is created at 60 Hz.
            execute_dss_command(f'set DefaultBaseFrequency={f}')
            execute_dss_command(_new_circuit_command(ext_scan))

            try:
                BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(
                    in_data, dss, export_commands, opendss_commands)
                (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
                 Transformers3WDict, Transformers3WDictId,
                 ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
                 StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
                 _circuit_source) = create_other_elements(
                    in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName,
                    export_commands, opendss_commands, execute_dss_command)
            except ValueError as ve:
                return _opendss_error_response(str(ve), opendss_commands, export_commands)
            except Exception as e:
                return _opendss_error_response(
                    f"Error creating network elements: {str(e)}", opendss_commands, export_commands)

            try:
                vb_list = _collect_voltage_bases_from_in_data(in_data, BusbarsDictVoltage)
                if vb_list:
                    execute_dss_command('set voltagebases=[' + ','.join(str(v) for v in vb_list) + ']')
                print("[OpenDSS] calcv")
                dss.Text.Command('calcv')
            except Exception:
                pass

            # OpenDSS FaultStudy crashes ("Access violation") on a Storage element in
            # CHARGING or IDLING state. The fault contribution does not depend on the
            # dispatch state, so put every Storage in DISCHARGING for the fault study.
            for storage_name in (StoragesDict or {}).values():
                try:
                    execute_dss_command(f'Storage.{storage_name}.State=DISCHARGING')
                except Exception:
                    pass

            # Snapshot then FaultStudy twice. A cold multi-winding circuit still leaves
            # Voc=0 / Isc≈0; the next full rebuild in this process fills them.
            try:
                _opendss_run_fault_study_solves(execute_dss_command)
            except RuntimeError as e:
                return _opendss_error_response(str(e), opendss_commands, export_commands)

            BusbarsDict = {}
            nBusbar = 0
            for bus_id in BusbarsDictConnectionToName.keys():
                BusbarsDict[bus_id] = nBusbar
                nBusbar += 1

            isc_ready = _opendss_any_bus_isc_ready(dss)
            print(f"[OpenDSS SC] attempt {attempt} Isc populated={isc_ready}")
            if not isc_ready and attempt == 1:
                print("[OpenDSS SC] Cold FaultStudy left Voc/Isc empty — rebuilding circuit")
                continue

            busbarList = _collect_bus_sc()
            break

    sc_params = {
        "fault_bus_mode": fault_bus_mode,
        "fault_bus_ids": fault_bus_ids or [],
        "fault_bus_names": fault_bus_names or [],
    }
    mode = normalize_fault_bus_mode(sc_params)
    bus_rows = [vars(b) for b in busbarList]
    if mode == "selection":
        if not collect_fault_bus_refs(sc_params):
            return _opendss_error_response(
                "Fault location is User Selection, but no busbars were selected. "
                "Select one or more busbars on the diagram or in the Short Circuit dialog.",
                opendss_commands, export_commands,
            )
        bus_rows = filter_bus_result_rows(bus_rows, sc_params)
        if not bus_rows:
            return _opendss_error_response(
                "Fault location is User Selection, but none of the selected busbars "
                "could be matched to the OpenDSS circuit.",
                opendss_commands, export_commands,
            )

    result = {
        "busbars": bus_rows,
        "study": "shortcircuit",
        "engine": "opendss",
        "study_params": {
            "fault_type": fault_type,
            "fault_bus_mode": mode,
            "fault_bus_ids": collect_fault_bus_refs(sc_params) if mode == "selection" else [],
            "fault_bus_names": list(sc_params.get("fault_bus_names") or []) if mode == "selection" else [],
            "frequency_hz": f,
            "standard": "opendss_fault_study",
        },
    }
    if export_commands and opendss_commands:
        result["opendss_commands"] = '\n'.join(opendss_commands)
    return json.dumps(result, separators=(',', ':'))


def _opendss_has_power_injections(LoadsDict, GeneratorsDict, StoragesDict, PVSystemsDict):
    """Return True when the model has loads, generators, storage, or PV that should draw/inject power."""
    return bool(LoadsDict or GeneratorsDict or StoragesDict or PVSystemsDict)


def _opendss_total_power_is_zero(total_power, threshold_kw=0.01):
    """Return True when circuit total power is effectively zero (OpenDSS first-solve quirk)."""
    try:
        p_kw = float(total_power[0])
        q_kvar = float(total_power[1])
    except (TypeError, IndexError, ValueError):
        return True
    return abs(p_kw) < threshold_kw and abs(q_kvar) < threshold_kw


def _monte_carlo_percentile(values, percentile):
    """Return a linear-interpolated percentile without adding a NumPy dependency."""
    values = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _capture_monte_carlo_sample(BusbarsDictConnectionToName, LinesDict, LinesDictId, in_data):
    """Capture one native OpenDSS Monte Carlo solve result."""
    buses = {}
    lines = {}
    try:
        for bus_name in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(bus_name)
            actual_name = dss.Bus.Name()
            bus_id = next((key for key in BusbarsDictConnectionToName
                           if key.lower() == actual_name.lower()), None)
            if not bus_id:
                continue
            pu_values = dss.Bus.puVmagAngle()
            magnitudes = [float(pu_values[index]) for index in range(0, len(pu_values), 2)
                          if math.isfinite(float(pu_values[index]))]
            if magnitudes:
                buses[bus_id] = {
                    'id': bus_id,
                    'name': BusbarsDictConnectionToName[bus_id],
                    'vm_pu': sum(magnitudes) / len(magnitudes),
                }
    except Exception as error:
        print(f"[OpenDSS] Monte Carlo bus capture failed: {error}")

    line_ratings = {}
    for element in in_data.values():
        if isinstance(element, dict) and 'Line' in str(element.get('typ', '')):
            line_ratings[_sanitize_opendss_name(element.get('name', ''))] = element.get('max_i_ka')
    for key, line_name in LinesDict.items():
        try:
            dss.Circuit.SetActiveElement(f"Line.{line_name}")
            currents = dss.CktElement.CurrentsMagAng()
            n_conductors = dss.CktElement.NumConductors()
            n_phases = dss.CktElement.NumPhases()
            current_ka = max(_opendss_terminal_i_ka(currents, 0, n_conductors, n_phases, mag_ang=True),
                             _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases, mag_ang=True)) if currents else 0.0
            rating_ka = float(line_ratings.get(key) or 0)
            lines[key] = {
                'id': LinesDictId.get(key, key),
                'name': key,
                'loading_percent': (current_ka / rating_ka * 100.0) if rating_ka > 0 else 0.0,
                'current_ka': current_ka,
            }
        except Exception:
            continue
    return buses, lines


def _build_monte_carlo_result(mode, number, random_distribution, bus_samples, line_samples, converged_count, labels=None):
    """Aggregate captured Monte Carlo samples into the frontend response schema.

    ``labels``: name on the diagram per technical name. Shares are in percent of the samples.
    """
    labels = labels or {}

    def share(values, beyond):
        return 100.0 * sum(map(beyond, values)) / len(values)

    bus_stats = []
    for bus_id, entry in bus_samples.items():
        values = entry['values']
        bus_stats.append({
            'id': bus_id, 'name': labels.get(_sanitize_opendss_name(bus_id)) or entry['name'],
            'pct_below': share(values, lambda v: v < 0.95), 'pct_above': share(values, lambda v: v > 1.05),
            'vmin': min(values), 'vmean': sum(values) / len(values),
            'vmax': max(values), 'p5': _monte_carlo_percentile(values, 5),
            'p50': _monte_carlo_percentile(values, 50), 'p95': _monte_carlo_percentile(values, 95),
        })
    line_stats = []
    for line_id, entry in line_samples.items():
        values = entry['values']
        line_stats.append({
            'id': entry['id'], 'name': labels.get(_sanitize_opendss_name(entry['name'])) or entry['name'],
            'pct_overloaded': share(values, lambda v: v > 100), 'loading_mean': sum(values) / len(values),
            'loading_max': max(values), 'p95': _monte_carlo_percentile(values, 95),
        })
    histogram_buses = [
        {'id': bus_id, 'name': entry['name'], 'values': entry['values']}
        for bus_id, entry in list(bus_samples.items())[:20]
    ]
    return {
        'mode': mode, 'number': number, 'random': random_distribution,
        'bus_stats': bus_stats, 'line_stats': line_stats,
        'samples': {'bus_voltage_pu': histogram_buses},
        'summary': {'n_samples': number, 'converged_count': converged_count,
                    'failed_count': number - converged_count},
    }


def powerflow(*args, **kwargs):
    """OpenDSS load flow (see _powerflow_impl).

    When the drawn vector groups would give a loop a different net phase shift than pandapower's
    shift_degree, 0 degree transformers are built wye-wye (_opendss_vector_groups_break_loops).
    """
    global _opendss_lf_shift_conns, _opendss_loads_keep_power
    in_data = args[0] if args else kwargs.get('in_data')
    try:
        _opendss_lf_shift_conns = _opendss_vector_groups_break_loops(in_data)
    except Exception as exc:
        print(f"[OpenDSS] Phase-shift loop check failed: {exc}")
        _opendss_lf_shift_conns = False
    if _opendss_lf_shift_conns:
        print("[OpenDSS] Vector groups disagree with shift_degree around a loop; "
              "0 degree transformers are built wye-wye")
    try:
        return _powerflow_impl(*args, **kwargs)
    finally:
        _opendss_lf_shift_conns = False
        _opendss_loads_keep_power = False


def _powerflow_impl(in_data, frequency, mode, algorithm, loadmodel, max_iterations, tolerance, controlmode,
              export_commands=False, monte_carlo_number=100, monte_carlo_random='Uniform',
              monte_carlo_hour=None):
    """Main powerflow function for OpenDSS
    
    Parameters based on OpenDSS documentation: https://opendss.epri.com/PowerFlow.html
    
    Args:
        in_data: Network element data
        frequency: Base frequency in Hz (e.g. 50, 60, 75)
        mode: Solution mode (Snapshot, Daily, Dutycycle, Yearly, etc.)
        algorithm: Solution algorithm (Normal, Newton, NCIM)
        loadmodel: Load model (Powerflow=iterative with power injections, Admittance=direct solution)
        export_commands: Boolean flag to export OpenDSS commands to file
        max_iterations: Maximum number of iterations
        tolerance: Convergence tolerance
        controlmode: Control mode (Static, Event, Time)
    """
    global _opendss_loads_keep_power
    _opendss_loads_keep_power = any(
        str(e.get('loadVoltageRange') or '') == 'constant' for e in in_data.values()
        if isinstance(e, dict) and 'Parameters' in str(e.get('typ') or ''))
    in_data = _without_dc_elements(in_data)
    controller_notes = []
    network = next((e['operatingPointNetwork'] for e in in_data.values() if isinstance(e, dict)
                    and 'Parameters' in str(e.get('typ') or '') and e.get('operatingPointNetwork')), None)
    if network:
        in_data, controller_notes = _opendss_controlled_operating_point(in_data, network, frequency)
    in_data, island_note = _opendss_reference_generator_as_source(in_data)
    in_data = _opendss_statcoms_hold_voltage(in_data)
    
    # OpenDSSDirect.py is already imported as dss at the module level

    # Initialize list to collect OpenDSS commands if export is requested
    opendss_commands = []
    _reset_opendss_warnings()
    for note in controller_notes + ([island_note] if island_note else []):
        _opendss_warn(note)
    
    def execute_dss_command(command):
        """Execute DSS command and optionally collect it for export"""
        print(f"[OpenDSS] {command}")  # Log all commands
        dss.Text.Command(command)
        try:
            err = dss.Error.Description()
            if err:
                print(f"[OpenDSS ERROR] after '{command}': {err}")
        except Exception:
            pass
        if export_commands:
            opendss_commands.append(command)
    
    # Native OpenDSS Monte Carlo modes.  The individual Solve calls below are
    # intentional: OpenDSS exposes only the last solution after `Solve Number=N`,
    # so collecting sample-level statistics requires one native M1/M2/M3 solve per sample.
    mode = str(mode or 'Snapshot')
    monte_carlo_mode = mode.upper() in ('M1', 'M2', 'M3')
    day_mode = mode.lower() == 'daily'
    day_result = None
    monte_carlo_unsolved = False
    try:
        monte_carlo_number = max(1, int(monte_carlo_number or 100))
    except (TypeError, ValueError):
        monte_carlo_number = 100
    monte_carlo_random = str(monte_carlo_random or 'Uniform').capitalize()
    if monte_carlo_random not in ('Uniform', 'Gaussian'):
        monte_carlo_random = 'Uniform'
    monte_carlo_bus_samples = {}
    monte_carlo_line_samples = {}
    monte_carlo_converged_count = 0

    # Set OpenDSS circuit parameters
    f = frequency
    
    # Auto-enable Time control when Storage uses InvControl (Volt-VAR, Watt-PF, etc.)
    effective_controlmode = _opendss_control_mode(in_data, controlmode)
    if (str(effective_controlmode).lower() == 'time' and str(mode).lower() in ('snapshot', 'snap', '')
            and any(opendss_controls.is_control(e) for e in in_data.values())):
        _opendss_warn('Control mode Time: a snapshot ends before the delay of tap changers, capacitor and storage controllers, '
                      'so they do nothing. Choose Static to see their effect.')

    # Pre-scan in_data for the first External Grid to embed its Vsource parameters
    # directly into "New Circuit". This avoids relying on "Edit Vsource.source" which
    # can silently fail in some opendssdirect versions, leaving zero voltage everywhere.
    ext_scan = _prescan_external_grid(in_data)
    
    element_dicts = None
    if monte_carlo_mode:
        plan_queue = [{'label': str(mode), 'algorithm': algorithm,
                       'max_iterations': max_iterations, 'gen_vminpu': None}]
    else:
        plan_queue = _opendss_snapshot_solve_plans(algorithm, max_iterations)
    build_attempt = 0
    zero_power_rebuild_done = False
    usable_plan = None
    usable_plan_replayed = False

    while build_attempt < len(plan_queue):
        plan = plan_queue[build_attempt]
        if build_attempt > 0:
            print(f"[OpenDSS] Rebuilding circuit and solving again: {plan['label']}")
            if monte_carlo_mode:
                monte_carlo_bus_samples.clear()
                monte_carlo_line_samples.clear()
                monte_carlo_converged_count = 0

        execute_dss_command('clear')
        # Base frequency must be set before New Circuit: otherwise OpenDSS creates the
        # source at its 60 Hz default, a 50 Hz solve sees 0 V everywhere, and the
        # exported script cannot be run on its own.
        execute_dss_command(f'set DefaultBaseFrequency={f}')
        execute_dss_command(_new_circuit_command(ext_scan))
        # A day starts from a solved snapshot (opendss_day.py)
        execute_dss_command(f"set Mode={'Snapshot' if day_mode else mode}")
        execute_dss_command(f"set Algorithm={plan['algorithm']}")
        execute_dss_command(f'set LoadModel={loadmodel}')
        execute_dss_command(f'set ControlMode={effective_controlmode}')
        execute_dss_command(f"set MaxIterations={plan['max_iterations']}")
        execute_dss_command(f'set Tolerance={tolerance}')
        if monte_carlo_mode:
            execute_dss_command(f'set Number={monte_carlo_number}')
            execute_dss_command(f'set Random={monte_carlo_random}')
            if mode.upper() == 'M3' and monte_carlo_hour not in (None, ''):
                execute_dss_command(f'set Hour={monte_carlo_hour}')

        # Create busbars and other elements using helper functions
        # Wrap in try-except to catch validation errors and return them to frontend
        try:
            BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(
                in_data, dss, export_commands, opendss_commands)

            element_dicts = create_other_elements(
                in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName,
                export_commands, opendss_commands, execute_dss_command)
        except ValueError as ve:
            return _opendss_error_response(str(ve), opendss_commands, export_commands)
        except Exception as e:
            return _opendss_error_response(
                f"Error creating network elements: {str(e)}", opendss_commands, export_commands)

        try:
            print("[OpenDSS] solve")
            gens_for_solve = element_dicts[12] if element_dicts and len(element_dicts) > 12 else {}
            if monte_carlo_mode:
                # Retain the requested Number setting in the exported model, then
                # use one solve at a time to preserve each random realization.
                execute_dss_command('set Number=1')
                # A snapshot first: OpenDSS crashes in these modes when the circuit cannot be solved
                monte_carlo_unsolved = True
                dss.Text.Command('set Mode=Snapshot')
                dss.Text.Command('solve')
                monte_carlo_unsolved = not _opendss_circuit_converged(dss) or not _opendss_circuit_has_usable_solution(dss)
                for command in (f'set Mode={mode}', f'set ControlMode={effective_controlmode}', 'set Number=1',
                                f'set Random={monte_carlo_random}',
                                *([f'set Hour={monte_carlo_hour}'] if mode.upper() == 'M3' and monte_carlo_hour not in (None, '') else [])):
                    dss.Text.Command(command)
                for sample_index in range(0 if monte_carlo_unsolved else monte_carlo_number):
                    dss.Text.Command('solve')
                    if not dss.Solution.Converged():
                        print(f"[OpenDSS] Monte Carlo sample {sample_index + 1} did not converge")
                        continue
                    monte_carlo_converged_count += 1
                    sample_buses, sample_lines = _capture_monte_carlo_sample(
                        BusbarsDictConnectionToName, element_dicts[0], element_dicts[1], in_data)
                    for bus_id, sample in sample_buses.items():
                        entry = monte_carlo_bus_samples.setdefault(
                            bus_id, {'name': sample['name'], 'values': []})
                        entry['values'].append(sample['vm_pu'])
                    for line_key, sample in sample_lines.items():
                        entry = monte_carlo_line_samples.setdefault(
                            line_key, {'id': sample['id'], 'name': sample['name'], 'values': []})
                        entry['values'].append(sample['loading_percent'])
            else:
                pv_context = None
                if str(mode).strip().lower() in ('snapshot', 'snap', ''):
                    pv_context = {'bus_voltages': BusbarsDictVoltage,
                                  'source_bus': (ext_scan or {}).get('bus'),
                                  'script': opendss_commands if export_commands else None,
                                  'may_keep_sources': True}
                _opendss_solve_snapshot_plan(dss, execute_dss_command, plan, gens_for_solve, pv_context)
        except Exception as e:
            print(f"[OpenDSS] Solve EXCEPTION: {e}")

        try:
            converged = dss.Solution.Converged()
            iterations = dss.Solution.Iterations()
            print(f"[OpenDSS] Converged: {converged}, Iterations: {iterations}")
            all_buses = dss.Circuit.AllBusNames()
            print(f"[OpenDSS] AllBusNames: {all_buses}")
            total_power = dss.Circuit.TotalPower()
            print(f"[OpenDSS] TotalPower (kW, kvar): {total_power}")
            for bname in all_buses[:6]:
                dss.Circuit.SetActiveBus(bname)
                v = dss.Bus.Voltages()
                print(f"[OpenDSS] Bus '{bname}' voltages (V): {v[:6] if len(v) >= 6 else v}")

            (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
             Transformers3WDict, Transformers3WDictId,
             ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
             StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
             circuit_source_element_name) = element_dicts

            if (not zero_power_rebuild_done
                    and _opendss_has_power_injections(LoadsDict, GeneratorsDict, StoragesDict, PVSystemsDict)
                    and _opendss_total_power_is_zero(total_power)):
                print("[OpenDSS] Zero-power solve with active injections; rebuilding circuit")
                zero_power_rebuild_done = True
                plan_queue.insert(build_attempt + 1, dict(plan))
                build_attempt += 1
                continue

            if monte_carlo_mode:
                break

            solution_usable = _opendss_circuit_has_usable_solution(dss)
            if converged and solution_usable:
                break
            if solution_usable and usable_plan is None:
                usable_plan = dict(plan)

            build_attempt += 1
            if (build_attempt >= len(plan_queue) and usable_plan is not None
                    and not solution_usable and not usable_plan_replayed):
                # Every later plan diverged; go back to the one that produced real voltages.
                usable_plan_replayed = True
                plan_queue.append(usable_plan)
        except Exception as e:
            print(f"[OpenDSS] Post-solve diagnostics EXCEPTION: {e}")
            if element_dicts is not None:
                (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
                 Transformers3WDict, Transformers3WDictId,
                 ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
                 StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
                 circuit_source_element_name) = element_dicts
            break

    if element_dicts is None:
        return _opendss_error_response(
            "Error creating network elements: circuit build failed",
            opendss_commands, export_commands)
    (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
     Transformers3WDict, Transformers3WDictId,
     ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
     StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
     circuit_source_element_name) = element_dicts

    storage_controlled = any(opendss_controls.is_control(e) and str(e['typ']).startswith('StorageController')
                             and opendss_controls.enabled(e) for e in in_data.values())
    if day_mode and _opendss_circuit_converged(dss):
        parameters = next((e for e in in_data.values() if isinstance(e, dict) and 'Parameters' in str(e.get('typ') or '')), {})
        sources = {key: ('source' if key == circuit_source_element_name else value) for key, value in ExternalGridsDict.items()}
        try:
            day_result = opendss_day.Day(
                dss, in_data,
                {'loads': LoadsDict, 'load_ids': LoadsDictId, 'generators': GeneratorsDict, 'generator_ids': GeneratorsDictId,
                 'pvsystems': PVSystemsDict, 'pvsystem_ids': PVSystemsDictId, 'storages': StoragesDict, 'storage_ids': StoragesDictId,
                 'sources': sources, 'source_ids': ExternalGridsDictId, 'lines': LinesDict, 'line_ids': LinesDictId,
                 'trafos': TransformersDict, 'trafo_ids': TransformersDictId, 'trafos3w': Transformers3WDict,
                 'trafo3w_ids': Transformers3WDictId},
                {key: name for key, name in BusbarsDictConnectionToName.items()},
                {'sanitize': _sanitize_opendss_name, 'power': _opendss_ckt_pq_mw, 'current': _opendss_terminal_i_ka,
                 'load_parts': _opendss_load_parts, 'warn': _opendss_warn,
                 'voltage': lambda d, bus: _opendss_read_bus_vm_pu(d, bus, BusbarsDictVoltage)},
                parameters.get('dayLoadProfile')).run(execute_dss_command)
            _opendss_warn('The values on the diagram are those of the last hour of the day (24:00); the window shows all 24 hours.')
        except Exception as e:
            print(f'[OpenDSS] Daily run failed: {type(e).__name__}: {e}')
            _opendss_warn(f'The day could not be calculated ({e}); the result is the snapshot.')
    elif monte_carlo_mode:
        _opendss_warn('The values on the diagram are those of the last sample; the window shows the statistics of all of them.')
    elif mode.lower() in ('yearly', 'dutycycle'):
        _opendss_warn(f'{mode} mode: the elements of the diagram have no load shapes for it, so the result is the snapshot. '
                      'Daily calculates 24 hours, and Time Series Simulation any profile.')

    if not monte_carlo_mode or monte_carlo_unsolved:
        if monte_carlo_unsolved or not _opendss_circuit_converged(dss):
            iters = 0
            try:
                iters = dss.Solution.Iterations()
            except Exception:
                pass
            return _opendss_error_response(
                "OpenDSS load flow did not converge "
                f"(iterations={iters}). Check generator P/Q, transformer ratings, "
                "and slack short-circuit power. Try Algorithm=Newton in the OpenDSS "
                "load-flow dialog, or compare with pandapower on the same case.",
                opendss_commands, export_commands,
            )
        try:
            if not dss.Solution.Converged():
                print(
                    f"[OpenDSS] Solution.Converged()=False after {dss.Solution.Iterations()} "
                    "iteration(s), but voltages and total power are finite; reporting result"
                )
        except Exception:
            pass
        try:
            _opendss_apply_discrete_shunt_control(dss, execute_dss_command, BusbarsDictVoltage)
        except Exception as e:
            print(f"[OpenDSS] Discrete shunt control failed: {e}")
        try:
            _opendss_apply_line_flow_shunt_control(dss, execute_dss_command, LinesDict, LinesDictId)
        except Exception as e:
            print(f"[OpenDSS] Line-flow shunt control failed: {e}")
        if not _opendss_circuit_converged(dss):
            iters = 0
            try:
                iters = dss.Solution.Iterations()
            except Exception:
                pass
            return _opendss_error_response(
                "OpenDSS load flow lost convergence after shunt control "
                f"(iterations={iters}).",
                opendss_commands, export_commands,
            )

    # Process results using the new output classes
    
    # Initialize result lists
    busbarList = []
    linesList = []
    loadsList = []
    transformersList = []
    transformers3wList = []
    shuntsList = []
    capacitorsList = []
    generatorsList = []
    storagesList = []
    pvsystemsList = []
    externalGridsList = []

    # Lookup inv_control_mode per Storage / PVSystem id from input data
    storage_inv_mode_by_id = {}
    pv_inv_mode_by_id = {}
    for _k, _elem in in_data.items():
        try:
            typ = str(_elem.get('typ', ''))
            eid = _elem.get('id')
            if not eid:
                continue
            inverter_mode = str(_elem.get('inv_control_mode', 'NONE')).upper()
            if typ.startswith('Storage'):
                storage_inv_mode_by_id[str(eid)] = inverter_mode
            elif typ.startswith('PVSystem'):
                pv_inv_mode_by_id[str(eid)] = inverter_mode
        except Exception:
            pass
    
    # Aggregate P and Q per bus from CktElement powers
    bus_pq_kw = {}  # bus_name_lower -> (p_kw, q_kvar)
    try:
        for is_pc in [False, True]:  # PDElements then PCElements
            idx = dss.Circuit.FirstPCElement() if is_pc else dss.Circuit.FirstPDElement()
            while idx > 0:
                try:
                    bus_names = dss.CktElement.BusNames()
                    powers = dss.CktElement.Powers()
                    if not bus_names or not powers:
                        idx = dss.Circuit.NextPCElement() if is_pc else dss.Circuit.NextPDElement()
                        continue
                    n_phases = dss.CktElement.NumPhases()
                    n_conductors = dss.CktElement.NumConductors()
                    n_terminals = dss.CktElement.NumTerminals()
                    # Powers() is [P1, Q1, P2, Q2, ...] per conductor (kW, kvar)
                    n_per_terminal = (n_conductors * 2) if n_conductors else (n_phases * 2)
                    for t in range(min(n_terminals, len(bus_names))):
                        bus_ref = bus_names[t]
                        bus_name_lower = bus_ref.split('.')[0].lower() if bus_ref else ''
                        if not bus_name_lower:
                            continue
                        p_kw = 0.0
                        q_kvar = 0.0
                        start = t * n_per_terminal
                        for i in range(0, min(n_per_terminal, len(powers) - start), 2):
                            p_kw += float(powers[start + i]) if start + i < len(powers) else 0.0
                            q_kvar += float(powers[start + i + 1]) if start + i + 1 < len(powers) else 0.0
                        if bus_name_lower not in bus_pq_kw:
                            bus_pq_kw[bus_name_lower] = [0.0, 0.0]
                        bus_pq_kw[bus_name_lower][0] += p_kw
                        bus_pq_kw[bus_name_lower][1] += q_kvar
                except Exception:
                    pass
                idx = dss.Circuit.NextPCElement() if is_pc else dss.Circuit.NextPDElement()
    except Exception:
        pass

    # Process bus results using actual OpenDSS data with proper symmetrical component calculation
    
    # Build a mapping from OpenDSS bus numbers to our bus IDs
    # OpenDSS internally uses numeric bus IDs, we need to map them back
    BusbarsDict = {}
    nBusbar = 0
    for bus_id in BusbarsDictConnectionToName.keys():
        BusbarsDict[bus_id] = nBusbar
        nBusbar += 1
    
    
    
    # Track which buses have been processed to avoid duplicates
    processed_buses = set()
    
    try:
        all_bus_names = dss.Circuit.AllBusNames()

        
        # Process all buses from OpenDSS circuit
        for bus_name_from_list in all_bus_names:
            # Set active bus using the name from the list
            dss.Circuit.SetActiveBus(bus_name_from_list)
            
            # Get the actual bus name (might be different from list name)
            actual_bus_name = dss.Bus.Name()
            
            # Debug: Print bus names to identify source buses (commented out for less verbose logging)
            # print(f"  Processing bus from list: '{bus_name_from_list}', actual name: '{actual_bus_name}'")
            
            # Skip sourcebus and source - OpenDSS's internal voltage source buses created by "New Circuit"
            # These are NOT the user's buses where External Grid VSources connect
            if (actual_bus_name.lower() in ['sourcebus', 'source'] or 
                bus_name_from_list.lower() in ['sourcebus', 'source']):
                continue
            
            # OpenDSS converts names to lowercase, so try to match against our expected buses (case-insensitive)
            matched_bus_id = None
            matched_bus_name = None
            
            # Try case-insensitive matching against our bus IDs
            for key, value in BusbarsDict.items():
                # OpenDSS lowercases names, so compare lowercase versions
                if key.lower() == actual_bus_name.lower():
                    matched_bus_id = key
                    matched_bus_name = BusbarsDictConnectionToName[key]
                    bus_number = value
                    # print(f"    ? Matched to user bus: {matched_bus_name}")  # Reduced logging
                    break
            
            if not matched_bus_id:
                continue
            
            # Skip if we've already processed this bus number
            if bus_number in processed_buses:
                continue
            
            processed_buses.add(bus_number)
            
            try:
                # 1-phase buses return one node (2 numbers). The 3-phase formula
                # indexes Vb/Vc and then the result box falls back to the rated voltage.
                voltages = dss.Bus.Voltages()
                user_vn = BusbarsDictVoltage.get(matched_bus_id)
                phase_voltages = None
                if voltages is None or len(voltages) < 6:
                    solved = _opendss_single_phase_bus_voltage(dss, user_vn)
                    if not solved:
                        raise ValueError(f"No solved voltage for single-phase bus {actual_bus_name}")
                    vm_pu, V1_mag_ll_kv, va_degree = solved
                    if _opendss_is_split_phase_bus(actual_bus_name):
                        sp = _opendss_split_phase_bus_voltages(dss, user_vn)
                        if sp:
                            phase_voltages = {k: v for k, v in sp.items()
                                              if k not in ('vm_pu', 'vm_kv', 'va_degree')}
                else:
                    # Positive sequence voltage. Matches the notebook approach.
                    Va = complex(voltages[0]/1000, voltages[1]/1000)
                    Vb = complex(voltages[2]/1000, voltages[3]/1000)
                    Vc = complex(voltages[4]/1000, voltages[5]/1000)
                    a = complex(-0.5, math.sqrt(3)/2)
                    a2 = complex(-0.5, -math.sqrt(3)/2)
                    V1 = (Va + a * Vb + a2 * Vc) / 3
                    V1_mag_ln_kv = abs(V1)
                    V1_mag_ll_kv = V1_mag_ln_kv * math.sqrt(3)
                    vm_pu = _bus_vm_pu_from_opendss(V1_mag_ll_kv, BusbarsDictVoltage, matched_bus_id)
                    va_degree = dss.Bus.puVmagAngle()[1] if len(dss.Bus.puVmagAngle()) > 1 else 0.0
                    phase_voltages = _opendss_phase_voltages(Va, Vb, Vc)
                
                # P, Q, PF, Q/P for bus result box (from aggregated bus power)
                p_mw = None
                q_mvar = None
                pf = None
                q_p = None
                pq = bus_pq_kw.get(matched_bus_id.lower())
                if pq is not None:
                    p_kw, q_kvar = pq[0], pq[1]
                    p_mw = p_kw / 1000.0
                    q_mvar = q_kvar / 1000.0
                    s = math.sqrt(p_kw * p_kw + q_kvar * q_kvar)
                    pf = (p_kw / s) if s > 0 else None
                    q_p = (q_kvar / p_kw) if p_kw != 0 else None
                
                # Use name/id as stored (underscore format to match pandapower/frontend)
                frontend_bus_id = matched_bus_id
                frontend_bus_name = matched_bus_name
                busbar = BusbarOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    vm_pu=vm_pu,
                    va_degree=va_degree,
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    pf=pf,
                    q_p=q_p,
                    vm_kv=V1_mag_ll_kv if V1_mag_ll_kv == V1_mag_ll_kv else None,
                )
                if phase_voltages:
                    busbar.__dict__.update(phase_voltages)
                busbarList.append(busbar)
                # print(f"    ? Added to results: {frontend_bus_name} (vm_pu={vm_pu:.6f}, va_degree={va_degree:.6f})")  # Reduced logging
                
            except Exception as e:
                # Add with default values - use name/id as stored
                frontend_bus_id = matched_bus_id
                frontend_bus_name = matched_bus_name
                busbar = BusbarOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    vm_pu=None,   # unknown: it used to be reported as 1.0
                    va_degree=0.0,
                    p_mw=None,
                    q_mvar=None,
                    pf=None,
                    q_p=None,
                    vm_kv=None,
                )
                busbarList.append(busbar)
                
    except Exception as e:
        # Fallback to default processing if OpenDSS bus access fails
        for bus_name in BusbarsDictConnectionToName.keys():
            try:
                vm_pu = 1.0
                va_degree = 0.0
                pq = bus_pq_kw.get(bus_name.lower()) if bus_pq_kw else None
                p_mw = (pq[0] / 1000.0) if pq else None
                q_mvar = (pq[1] / 1000.0) if pq else None
                pf = None
                q_p = None
                if pq and (pq[0] != 0 or pq[1] != 0):
                    s = math.sqrt(pq[0] * pq[0] + pq[1] * pq[1])
                    pf = (pq[0] / s) if s > 0 else None
                    q_p = (pq[1] / pq[0]) if pq[0] != 0 else None
                # Use name/id as stored (underscore format to match pandapower/frontend)
                frontend_bus_name = bus_name
                frontend_bus_id = bus_name
                _fb_vn = float(BusbarsDictVoltage.get(bus_name, 0) or 0)
                busbar = BusbarOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    vm_pu=vm_pu,
                    va_degree=va_degree,
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    pf=pf,
                    q_p=q_p,
                    vm_kv=_fb_vn if _fb_vn > 0 else None,
                )
                busbarList.append(busbar)
                
            except Exception as e2:
                continue

    # Busbars that OpenDSS does not know, because nothing in service is connected: they are dead, not forgotten
    reported = {str(b.name) for b in busbarList}
    for bus_id, bus_name in BusbarsDictConnectionToName.items():
        if str(bus_name) not in reported:
            busbarList.append(BusbarOut(name=bus_name, id=bus_id, vm_pu=0.0, va_degree=0.0, p_mw=0.0, q_mvar=0.0, vm_kv=0.0))
    
    # Process line results - iterate through ALL lines we created (not just OpenDSS's active ones)
    # This ensures we get results for disabled lines too (with zero values)
    
    for key, line_name in LinesDict.items():
        try:
            # Set the active element
            found = _opendss_activate(dss, f"Line.{line_name}")
            
            # Check if the line is enabled
            is_enabled = found and dss.CktElement.Enabled()
            
            if is_enabled:
                powers = dss.CktElement.Powers()
                if len(powers) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    p_from_kw, q_from_kvar = _opendss_terminal_pq_kw(powers, 0, n_conductors, n_phases)
                    p_to_kw, q_to_kvar = _opendss_terminal_pq_kw(powers, 1, n_conductors, n_phases)
                    p_from_mw = p_from_kw / 1000.0
                    q_from_mvar = q_from_kvar / 1000.0
                    p_to_mw = p_to_kw / 1000.0
                    q_to_mvar = q_to_kvar / 1000.0
                else:
                    p_from_mw = p_to_mw = q_from_mvar = q_to_mvar = 0.0

                # Get currents (in A) - use magnitude from currents_mag_ang
                currents = dss.CktElement.CurrentsMagAng()
                if len(currents) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    i_from_ka = _opendss_terminal_i_ka(currents, 0, n_conductors, n_phases, mag_ang=True)
                    i_to_ka = _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases, mag_ang=True)
                    if line_name in _opendss_split_phase_lines:
                        # Split-phase legs carry different currents: report the larger leg.
                        legs = [abs(float(currents[2 * c])) for c in range(len(currents) // 2)]
                        if len(legs) >= 4:
                            i_from_ka = max(legs[0:2]) / 1000.0
                            i_to_ka = max(legs[2:4]) / 1000.0
                else:
                    i_from_ka = i_to_ka = 0.0
            else:
                # Line is disabled - report zero values
                p_from_mw = p_to_mw = q_from_mvar = q_to_mvar = 0.0
                i_from_ka = i_to_ka = 0.0

            # Calculate loading percentage using max_i_ka from input data
            loading_percent = 0.0
            # Find the line in input data to get max_i_ka
            max_i_ka = None
            for data_key, data_value in in_data.items():
                if _sanitize_opendss_name(data_value.get('name', '')) == key and 'Line' in data_value.get('typ', ''):
                    max_i_ka_raw = data_value.get('max_i_ka')
                    if max_i_ka_raw is not None:
                        max_i_ka = float(max_i_ka_raw)
                    break
            
            if max_i_ka and max_i_ka > 0 and is_enabled:
                # The larger end current, as in pandapower: on long or cable lines the charging
                # current makes the two ends differ (case39 Line_14: 4.6 % from the sending end
                # against 10.9 % at the receiving end).
                loading_percent = (max(i_from_ka, i_to_ka) / max_i_ka) * 100
            else:
                # Fallback if max_i_ka not available or line is disabled
                loading_percent = 0.0

            # Convert IDs back to hash format for frontend
            frontend_name = key
            frontend_id = LinesDictId[key]
            
            line = LineOut(
                name=frontend_name, 
                id=frontend_id, 
                p_from_mw=p_from_mw, 
                q_from_mvar=q_from_mvar, 
                p_to_mw=p_to_mw, 
                q_to_mvar=q_to_mvar, 
                i_from_ka=i_from_ka, 
                i_to_ka=i_to_ka, 
                loading_percent=loading_percent
            )
            linesList.append(line)
            
        except Exception as e:
            # Still add the line to results with zero values
            try:
                frontend_name = key
                frontend_id = LinesDictId[key]
                line = LineOut(
                    name=frontend_name, 
                    id=frontend_id, 
                    p_from_mw=0.0, 
                    q_from_mvar=0.0, 
                    p_to_mw=0.0, 
                    q_to_mvar=0.0, 
                    i_from_ka=0.0, 
                    i_to_ka=0.0, 
                    loading_percent=0.0
                )
                linesList.append(line)
            except Exception:
                pass
    
    
    # Process load results - iterate through ALL loads we created
    # Warnings name loads the way the user labelled them, not by their mxCell id.
    load_labels = {}
    for _el in (in_data.values() if isinstance(in_data, dict) else []):
        if isinstance(_el, dict) and _el.get('name') and _el.get('userFriendlyName'):
            load_labels[_sanitize_opendss_name(_el['name'])] = str(_el['userFriendlyName'])
    for key, load_name in LoadsDict.items():
        try:
            # Set the active element
            found = _opendss_activate(dss, f"Load.{load_name}")
            
            # Check if the load is enabled
            is_enabled = found and dss.CktElement.Enabled()
            
            if is_enabled:
                p_mw = q_mvar = 0.0
                for part in _opendss_load_parts.get(key) or [load_name]:
                    dss.Circuit.SetActiveElement(part if '.' in part else f"Load.{part}")
                    part_p, part_q = _opendss_ckt_pq_mw(dss.CktElement.Powers(), 0)
                    p_mw += part_p
                    q_mvar += part_q
            else:
                # Load is disabled - report zero values
                p_mw = q_mvar = 0.0

            p_set_mw = None
            vm_pu = None
            if in_data:
                for elem in in_data.values():
                    if not isinstance(elem, dict):
                        continue
                    if not elem.get('typ', '').startswith('Load'):
                        continue
                    if _sanitize_opendss_name(elem.get('name', '')) != key:
                        continue
                    if _opendss_load_voltage_model(elem):
                        break   # it is meant to follow the voltage
                    if elem.get('p_kw') not in (None, ''):
                        p_set_mw = float(elem.get('p_kw') or 0) / 1000.0
                    else:
                        p_set_mw = float(elem.get('p_mw', 0) or 0) * _opendss_float(elem.get('scaling'), 1.0)
                    break
            try:
                bus_names = dss.CktElement.BusNames()
                load_bus = bus_names[0].split('.')[0] if bus_names else None
                if load_bus:
                    for bname in dss.Circuit.AllBusNames():
                        if bname.lower() == load_bus.lower():
                            dss.Circuit.SetActiveBus(bname)
                            volts = dss.Bus.Voltages()
                            if volts is not None and len(volts) < 6:
                                solved = _opendss_single_phase_bus_voltage(
                                    dss, _opendss_busbar_vn_kv(BusbarsDictVoltage, bname))
                                if solved:
                                    vm_pu = solved[0]
                            else:
                                bus_pu = dss.Bus.puVmagAngle()
                                if bus_pu and len(bus_pu) >= 1 and not math.isnan(bus_pu[0]):
                                    vm_pu = float(bus_pu[0])
                            break
            except Exception:
                pass
            if (
                p_set_mw is not None and p_set_mw > 0.001
                and not monte_carlo_mode and not day_result      # there the load is meant to vary
                and is_enabled and abs(p_mw) < 0.9 * abs(p_set_mw)
            ):
                vm_txt = f'{vm_pu:.3f} pu' if vm_pu is not None else 'low'
                _opendss_warn(
                    f"Load '{load_labels.get(key, key)}' draws {abs(p_mw) * 1000:.1f} kW vs {abs(p_set_mw) * 1000:.1f} kW set - "
                    f"bus voltage {vm_txt}. Below 0.95 pu OpenDSS calculates loads as constant impedance; pandapower keeps "
                    "the set power, and so does OpenDSS with the load flow setting 'Constant power as set'."
                )

            # Convert IDs back to hash format
            frontend_name = key
            frontend_id = LoadsDictId[key]

            load = LoadOut(
                name=frontend_name, id=frontend_id, p_mw=p_mw, q_mvar=q_mvar,
                p_set_mw=p_set_mw, vm_pu=vm_pu,
            )
            loadsList.append(load)
                            
        except Exception as e:
            # Still add the load to results with zero values
            try:
                frontend_name = key
                frontend_id = LoadsDictId[key]
                load = LoadOut(name=frontend_name, id=frontend_id, p_mw=0.0, q_mvar=0.0)
                loadsList.append(load)
            except Exception:
                pass
    
    
    # Process static generators (created as Generator elements) - iterate through ALL generators we created
    
    for key, gen_name in GeneratorsDict.items():
        try:
            # Set this Generator as the active circuit element (static generators are created as Generator, not PVSystem)
            found = _opendss_activate(dss, f"Generator.{gen_name}")
            
            # Check if the generator is enabled
            by_source = _opendss_generators_by_source.get(gen_name)
            is_enabled = (found and dss.CktElement.Enabled()) or by_source is not None
            
            if is_enabled:
                # Get generator powers (solution values; Model 1 = constant P,Q so these match setpoint)
                powers = [-by_source[0] / 3, -by_source[1] / 3] * 3 if by_source else dss.CktElement.Powers()
                if len(powers) >= 6:
                    # Sum all three phases (powers come in pairs: P1,Q1,P2,Q2,P3,Q3)
                    p_raw = powers[0] + powers[2] + powers[4]
                    q_raw = powers[1] + powers[3] + powers[5]
                else:
                    p_mw_raw, q_mvar_raw = _opendss_ckt_pq_mw(powers, 0)
                    p_raw = p_mw_raw * 1000.0
                    q_raw = q_mvar_raw * 1000.0
                # Generator reports power flowing OUT as NEGATIVE (generation into grid)
                # Negate to show positive generation in results
                p_mw = -(p_raw / 1000.0) if not math.isnan(p_raw) else 0.0
                q_mvar = -(q_raw / 1000.0) if not math.isnan(q_raw) else 0.0

                # Get voltage from bus (use CktElement so it works for Generator)
                vm_pu = 1.0
                va_degree = 0.0
                try:
                    bus_names = dss.CktElement.BusNames()
                    gen_bus_name = bus_names[0].split('.')[0] if bus_names else None
                    bus_index = None
                    if gen_bus_name:
                        for i in range(dss.Circuit.NumBuses()):
                            dss.Circuit.SetActiveBus(i)
                            if dss.Bus.Name().lower() == gen_bus_name.lower():
                                bus_index = i
                                break
                    if bus_index is not None:
                        dss.Circuit.SetActiveBus(bus_index)
                        volts = dss.Bus.Voltages()
                        if volts is not None and len(volts) < 6:
                            solved = _opendss_single_phase_bus_voltage(
                                dss, _opendss_busbar_vn_kv(BusbarsDictVoltage, gen_bus_name))
                            if solved:
                                vm_pu, _, va_degree = solved
                        else:
                            bus_angles = dss.Bus.puVmagAngle()
                            if len(bus_angles) >= 2:
                                vm_pu = bus_angles[0] if not math.isnan(bus_angles[0]) else 1.0
                                va_degree = bus_angles[1] if not math.isnan(bus_angles[1]) else 0.0
                except Exception as e:
                    pass
            else:
                # Generator is disabled - report zero values
                p_mw = q_mvar = 0.0
                vm_pu = 1.0
                va_degree = 0.0

            # Convert IDs back to hash format
            frontend_name = key
            frontend_id = GeneratorsDictId[key]
            
            generator = GeneratorOut(
                name=frontend_name, 
                id=frontend_id, 
                p_mw=p_mw, 
                q_mvar=q_mvar, 
                va_degree=va_degree, 
                vm_pu=vm_pu
            )
            generatorsList.append(generator)
            # print(f"    ? Added Generator (static generator): {frontend_name}, P={p_mw:.3f} MW, Q={q_mvar:.3f} MVAr, V={vm_pu:.3f} pu")  # Reduced logging
                        
        except Exception as e:
            # Still add the generator to results with zero values
            try:
                frontend_name = key
                frontend_id = GeneratorsDictId[key]
                generator = GeneratorOut(
                    name=frontend_name, 
                    id=frontend_id, 
                    p_mw=0.0, 
                    q_mvar=0.0, 
                    va_degree=0.0, 
                    vm_pu=1.0
                )
                generatorsList.append(generator)
            except Exception:
                pass
    
    
    # Process transformer results - iterate through ALL transformers we created
   
    
    for key, trafo_name in TransformersDict.items():
        try:
            # Set the active element
            found = _opendss_activate(dss, f"Transformer.{trafo_name}")
            
            # Check if the transformer is enabled
            is_enabled = found and dss.CktElement.Enabled()
            
            if is_enabled:
                # Get powers (in kW and kvar) for transformer
                powers = dss.CktElement.Powers()
                # Initialize power values
                p_hv_mw = q_hv_mvar = p_lv_mw = q_lv_mvar = pl_mw = ql_mvar = 0.0
                
                if len(powers) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    p_hv_kw, q_hv_kvar = _opendss_terminal_pq_kw(powers, 0, n_conductors, n_phases)
                    p_lv_kw, q_lv_kvar = _opendss_terminal_pq_kw(powers, 1, n_conductors, n_phases)
                    if trafo_name in _opendss_center_tap_trafos:
                        # Secondary = both 120 V half windings (terminals 2 and 3).
                        p3, q3 = _opendss_terminal_pq_kw(powers, 2, n_conductors, n_phases)
                        p_lv_kw += p3
                        q_lv_kvar += q3
                    
                    # Convert to MW/MVAr
                    p_hv_mw = p_hv_kw / 1000.0 if not math.isnan(p_hv_kw) else 0.0
                    q_hv_mvar = q_hv_kvar / 1000.0 if not math.isnan(q_hv_kvar) else 0.0
                    p_lv_mw = p_lv_kw / 1000.0 if not math.isnan(p_lv_kw) else 0.0
                    q_lv_mvar = q_lv_kvar / 1000.0 if not math.isnan(q_lv_kvar) else 0.0
                    
                    # Try to get losses directly from OpenDSS
                    try:
                        losses_direct = dss.CktElement.Losses()
                        if len(losses_direct) >= 2:
                            # OpenDSS returns losses in Watts (W), not kW
                            pl_direct_w = losses_direct[0]
                            ql_direct_var = losses_direct[1]
                       
                            # Convert from Watts to MW (divide by 1,000,000)
                            pl_mw = pl_direct_w / 1e6
                            ql_mvar = ql_direct_var / 1e6
                         
                        else:
                            raise ValueError("Losses array too short")
                    except Exception as e:
                        # Fallback: Calculate losses using power balance
                        # With OpenDSS convention: positive = into terminal, negative = out of terminal
                        # Losses = P_terminal1 + P_terminal2 (algebraic sum)
                        pl_mw = p_hv_mw + p_lv_mw
                        ql_mvar = q_hv_mvar + q_lv_mvar
                    
                
                # Get complex currents [I1_real, I1_imag, I2_real, I2_imag, I3_real, I3_imag, ...] in Amperes
                currents = dss.CktElement.Currents()
                
                if len(currents) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    i_hv_ka = _opendss_terminal_i_ka(currents, 0, n_conductors, n_phases)
                    i_lv_ka = _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases)
                    if trafo_name in _opendss_center_tap_trafos:
                        # Larger leg current. Both legs carry the full-winding rated current
                        # Sn / 240 V, so with vn_lv_kv = 240 V the loading uses the worse leg.
                        i_lv_ka = max(i_lv_ka, _opendss_terminal_i_ka(currents, 2, n_conductors, n_phases))
                else:
                    i_hv_ka = i_lv_ka = 0.0

                # Calculate loading percentage based on rated current
                # Get transformer rating - prefer original input data over OpenDSS reported value
                try:
                    # First, try to get the original rating from input data (most reliable)
                    sn_mva = None
                    if in_data:
                        element_data = None
                        # Search through all elements in in_data
                        # in_data structure: keys are arbitrary, elements have 'typ' and 'name' fields
                        for elem_key, elem_data in in_data.items():
                            if isinstance(elem_data, dict):
                                elem_type = elem_data.get('typ', '')  # Note: 'typ' not 'element_type'
                                elem_name = elem_data.get('name', '')
                                elem_id = elem_data.get('id', '')
                                
                                # Match transformer by type and name/id (typ is usually "Transformer0", etc.)
                                if (elem_type.startswith("Transformer") or elem_type.startswith("Two Winding Transformer")) and not elem_type.startswith("Three Winding Transformer"):
                                    # Match by name (most reliable) - sanitize for comparison
                                    if _sanitize_opendss_name(elem_name) == trafo_name or _sanitize_opendss_name(elem_name) == key:
                                        element_data = elem_data
                                        break
                                    # Also try matching by ID
                                    elif elem_id == TransformersDictId.get(key, ''):
                                        element_data = elem_data
                                        break
                        
                        if element_data:
                            sn_mva_raw = element_data.get('sn_mva')
                            if sn_mva_raw is not None:
                                sn_mva = float(sn_mva_raw)
                            else:
                                sn_kva_raw = element_data.get('sn_kva')
                                if sn_kva_raw is not None:
                                    sn_mva = float(sn_kva_raw) / 1000.0
                        else:
                            # Debug: show what transformers ARE in in_data
                            transformer_keys_found = []
                            for elem_key, elem_data in in_data.items():
                                if isinstance(elem_data, dict) and (elem_data.get('typ', '').startswith("Transformer") or elem_data.get('typ', '').startswith("Two Winding Transformer")) and not elem_data.get('typ', '').startswith("Three Winding Transformer"):
                                    transformer_keys_found.append(f"{elem_key}: name={elem_data.get('name', 'N/A')}, id={elem_data.get('id', 'N/A')}")
                            if transformer_keys_found:
                                pass
                    # Fallback to OpenDSS reported value if original not available
                    if sn_mva is None:
                        sn_kva_reported = dss.Transformers.kVA()
                        sn_mva = sn_kva_reported / 1000.0
                    
                    # Get HV voltage from first winding
                    dss.Transformers.Wdg(1)
                    vn_hv_kv = dss.Transformers.kV()
                    
                    
                    # Number of phases of the active transformer. opendssdirect has no
                    # Transformers.Phases(); calling it raised, the fallback of 3 applied sqrt(3)
                    # to single-phase units and showed them 73 % more loaded than they are.
                    try:
                        num_phases = int(dss.CktElement.NumPhases())
                    except Exception:
                        num_phases = 3

                    
                    # Loading as pandapower defines it (trafo_loading="current"): the larger winding
                    # current against that winding's rated current, I * Vn * sqrt(3) / Sn. The HV
                    # terminal MVA used before scales with the actual voltage, so a transformer at
                    # 1.05 pu read 5 % more loaded than in pandapower, and LV-side current was ignored.
                    trafo_data = element_data if in_data else None
                    if trafo_data:
                        vn_hv_kv = _opendss_float(trafo_data.get('vn_hv_kv'), 0.0) or vn_hv_kv
                        vn_lv_kv = _opendss_float(trafo_data.get('vn_lv_kv'), 0.0)
                    else:
                        vn_lv_kv = 0.0
                    if not vn_lv_kv:
                        dss.Transformers.Wdg(2)
                        vn_lv_kv = dss.Transformers.kV()
                    k_phase = math.sqrt(3) if num_phases == 3 else 1.0
                    s_winding_mva = max(i_hv_ka * vn_hv_kv, i_lv_ka * vn_lv_kv) * k_phase
                    loading_percent = (s_winding_mva / sn_mva * 100.0) if sn_mva > 0 else 0.0
                except Exception as e:
                    loading_percent = 0.0
            else:
                # Transformer is disabled - report zero values
                p_hv_mw = q_hv_mvar = p_lv_mw = q_lv_mvar = pl_mw = ql_mvar = 0.0
                i_hv_ka = i_lv_ka = 0.0
                loading_percent = 0.0

            # Convert IDs back to hash format for frontend
            frontend_name = key
            frontend_id = TransformersDictId[key]
            
            transformer = TransformerOut(
                name=frontend_name, 
                id=frontend_id, 
                i_hv_ka=i_hv_ka, 
                i_lv_ka=i_lv_ka, 
                loading_percent=loading_percent,
                p_hv_mw=p_hv_mw,
                q_hv_mvar=q_hv_mvar,
                p_lv_mw=p_lv_mw,
                q_lv_mvar=q_lv_mvar,
                pl_mw=pl_mw,
                ql_mvar=ql_mvar
            )
            transformersList.append(transformer)
                        
        except Exception as e:
            # Still add the transformer to results with zero values
            try:
                frontend_name = key
                frontend_id = TransformersDictId[key]
                transformer = TransformerOut(
                    name=frontend_name, 
                    id=frontend_id, 
                    i_hv_ka=0.0, 
                    i_lv_ka=0.0, 
                    loading_percent=0.0,
                    p_hv_mw=0.0,
                    q_hv_mvar=0.0,
                    p_lv_mw=0.0,
                    q_lv_mvar=0.0,
                    pl_mw=0.0,
                    ql_mvar=0.0
                )
                transformersList.append(transformer)
            except Exception:
                pass

    # Process 3-winding transformer results
    for key, trafo_name in Transformers3WDict.items():
        try:
            found = _opendss_activate(dss, f"Transformer.{trafo_name}")
            is_enabled = found and dss.CktElement.Enabled()
            p_hv_mw = q_hv_mvar = p_mv_mw = q_mv_mvar = p_lv_mw = q_lv_mvar = 0.0
            i_hv_ka = i_mv_ka = i_lv_ka = 0.0
            loading_percent = 0.0
            if is_enabled:
                powers = dss.CktElement.Powers()
                currents = dss.CktElement.Currents()
                n_conductors = dss.CktElement.NumConductors()
                n_phases = dss.CktElement.NumPhases()
                n_terminals = dss.CktElement.NumTerminals()
                if len(powers) >= 6 and n_terminals >= 3:
                    p_hv_kw, q_hv_kvar = _opendss_terminal_pq_kw(powers, 0, n_conductors, n_phases)
                    p_mv_kw, q_mv_kvar = _opendss_terminal_pq_kw(powers, 1, n_conductors, n_phases)
                    p_lv_kw, q_lv_kvar = _opendss_terminal_pq_kw(powers, 2, n_conductors, n_phases)
                    p_hv_mw = p_hv_kw / 1000.0
                    q_hv_mvar = q_hv_kvar / 1000.0
                    p_mv_mw = p_mv_kw / 1000.0
                    q_mv_mvar = q_mv_kvar / 1000.0
                    p_lv_mw = p_lv_kw / 1000.0
                    q_lv_mvar = q_lv_kvar / 1000.0
                if len(currents) >= 6 and n_terminals >= 3:
                    i_hv_ka = _opendss_terminal_i_ka(currents, 0, n_conductors, n_phases)
                    i_mv_ka = _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases)
                    i_lv_ka = _opendss_terminal_i_ka(currents, 2, n_conductors, n_phases)
                sn_hv = 100.0  # default
                rating = None
                for elem_key, elem_data in in_data.items():
                    if isinstance(elem_data, dict) and elem_data.get('typ', '').startswith('Three Winding'):
                        if _sanitize_opendss_name(elem_data.get('name', '')) == trafo_name:
                            sn_hv = float(elem_data.get('sn_hv_mva', 100))
                            rating = [(_opendss_float(elem_data.get(f'vn_{w}_kv'), 0.0),
                                       _opendss_float(elem_data.get(f'sn_{w}_mva'), 0.0)) for w in ('hv', 'mv', 'lv')]
                            break
                if rating and all(vn > 0 and sn > 0 for vn, sn in rating):
                    # As pandapower: the largest winding current against that winding's rating.
                    currents_ka = (i_hv_ka, i_mv_ka, i_lv_ka)
                    loading_percent = max(i * vn * math.sqrt(3) / sn
                                          for i, (vn, sn) in zip(currents_ka, rating)) * 100.0
                else:
                    s_actual = math.sqrt(abs(p_hv_mw)**2 + abs(q_hv_mvar)**2)
                    loading_percent = (s_actual / sn_hv * 100.0) if sn_hv > 0 else 0.0
            frontend_id = Transformers3WDictId.get(key, key)
            t3w = Transformer3WOut(name=key, id=frontend_id, i_hv_ka=i_hv_ka, i_mv_ka=i_mv_ka, i_lv_ka=i_lv_ka,
                                   loading_percent=loading_percent, p_hv_mw=p_hv_mw, q_hv_mvar=q_hv_mvar,
                                   p_mv_mw=p_mv_mw, q_mv_mvar=q_mv_mvar, p_lv_mw=p_lv_mw, q_lv_mvar=q_lv_mvar)
            transformers3wList.append(t3w)
        except Exception:
            try:
                transformers3wList.append(Transformer3WOut(name=key, id=Transformers3WDictId.get(key, key),
                                                         i_hv_ka=0.0, i_mv_ka=0.0, i_lv_ka=0.0, loading_percent=0.0))
            except Exception:
                pass

    # Process capacitor results
    if dss.Capacitors.Count() > 0:
        dss.Capacitors.First()
        for _ in range(dss.Capacitors.Count()):
            try:
                cap_name = dss.Capacitors.Name()
                for key, value in CapacitorsDict.items():
                    # OpenDSS lowercases names, so compare case-insensitively
                    if value.lower() == cap_name.lower() or key.lower() == cap_name.lower():
                        try:
                            powers = dss.CktElement.Powers()
                            if len(powers) >= 6:
                                p_raw = powers[0] + powers[2] + powers[4]
                                q_raw = powers[1] + powers[3] + powers[5]
                                p_mw = p_raw / 1000.0 if not math.isnan(p_raw) else 0.0
                                q_mvar = q_raw / 1000.0 if not math.isnan(q_raw) else 0.0
                            else:
                                p_mw = q_mvar = 0.0

                            # Get voltage value from the capacitor's bus
                            vm_pu = 1.0
                            try:
                                # Set the active bus to the capacitor's bus to get voltage value
                                # Note: We need to find the bus index for this capacitor
                                # For now, using default value until we can map capacitor to bus
                                bus_angles = dss.Bus.puVmagAngle()
                                if len(bus_angles) >= 1:
                                    vm_pu = bus_angles[0] if not math.isnan(bus_angles[0]) else 1.0
                            except Exception as e:
                                pass
                            # Convert IDs back to hash format for frontend
                            frontend_name = key
                            frontend_id = CapacitorsDictId[key]
                            
                            capacitor = CapacitorOut(
                                name=frontend_name, 
                                id=frontend_id, 
                                p_mw=p_mw, 
                                q_mvar=q_mvar, 
                                vm_pu=vm_pu
                            )
                            capacitorsList.append(capacitor)
                            break
                        except Exception as e:
                            continue
            except Exception as e:
                pass
            dss.Capacitors.Next()
    
    # Process shunt results (reactors in OpenDSS)
    # Use alternative method if dss.reactors is not available
    
    try:
        # Process each expected shunt directly by setting it as active element
        if ShuntsDict:
            for key, value in ShuntsDict.items():
                # value is OpenDSS element name (ShuntReactor_xxx for Reactor element)
                dss_elem_name = value
                try:
                    # with negative Q it is a Capacitor; at step 0 and out of service it is there, but switched off
                    found = _opendss_activate(dss, f"Reactor.{dss_elem_name}", f"Capacitor.{dss_elem_name}")
                    powers = dss.CktElement.Powers() if found and dss.CktElement.Enabled() else []

                    # Reactors can be single-phase or three-phase
                    if len(powers) >= 6:
                        # Three-phase reactor
                        p_raw = powers[0] + powers[2] + powers[4]
                        q_raw = powers[1] + powers[3] + powers[5]
                    elif len(powers) >= 2:
                        # Single-phase reactor
                        p_raw = powers[0]
                        q_raw = powers[1]
                    else:
                        p_raw = 0.0
                        q_raw = 0.0
                    
                    # Convert to MW/MVar and handle NaN
                    p_mw = (p_raw / 1000.0) if (not math.isnan(p_raw) and not math.isinf(p_raw)) else 0.0
                    q_mvar = (q_raw / 1000.0) if (not math.isnan(q_raw) and not math.isinf(q_raw)) else 0.0
                    

                    # Get voltage value from the shunt's bus using user-specified base voltage
                    vm_pu = 1.0
                    try:
                        # Get the bus that this shunt is connected to
                        bus_names = dss.CktElement.BusNames()
                        if len(bus_names) > 0:
                            bus_name = bus_names[0].split('.')[0]  # Remove phase info
                            dss.Circuit.SetActiveBus(bus_name)
                            # Get actual voltage in kV (line-to-line)
                            voltages = dss.Bus.Voltages()  # in Volts
                            if voltages is not None and len(voltages) < 6:
                                solved = _opendss_single_phase_bus_voltage(
                                    dss, _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name))
                                if solved:
                                    vm_pu = solved[0]
                            elif len(voltages) >= 6:
                                Va = complex(voltages[0]/1000, voltages[1]/1000)
                                Vb = complex(voltages[2]/1000, voltages[3]/1000)
                                Vc = complex(voltages[4]/1000, voltages[5]/1000)
                                # Positive sequence L-L voltage
                                a = complex(-0.5, math.sqrt(3)/2)
                                a2 = complex(-0.5, -math.sqrt(3)/2)
                                V1 = (Va + a * Vb + a2 * Vc) / 3
                                V1_ll_kv = abs(V1) * math.sqrt(3)
                                base_kv = _opendss_pu_base_kv_ll(
                                    dss, _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name))
                                if base_kv:
                                    vm_pu = V1_ll_kv / base_kv
                    except Exception as e:
                        pass

                    # Convert IDs back to hash format for frontend
                    frontend_name = key
                    frontend_id = ShuntsDictId[key]
                    
                    shunt = ShuntOut(
                        name=frontend_name, 
                        id=frontend_id, 
                        p_mw=p_mw, 
                        q_mvar=q_mvar, 
                        vm_pu=vm_pu
                    )
                    shuntsList.append(shunt)
                    
                except Exception as e:
                    continue
        else:
            pass
    except Exception as e:
        pass
    # Process storage results
    if hasattr(dss, 'Storages') and dss.Storages.Count() > 0:
        dss.Storages.First()
        for _ in range(dss.Storages.Count()):
            try:
                storage_name = dss.Storages.Name()
                for key, value in StoragesDict.items():
                    # OpenDSS lowercases names, so compare case-insensitively
                    if value.lower() == storage_name.lower() or key.lower() == storage_name.lower():
                        try:
                            powers = dss.CktElement.Powers()
                            if len(powers) >= 6:
                                p_raw = powers[0] + powers[2] + powers[4]
                                q_raw = powers[1] + powers[3] + powers[5]
                                p_mw = p_raw / 1000.0 if not math.isnan(p_raw) else 0.0
                                q_mvar = q_raw / 1000.0 if not math.isnan(q_raw) else 0.0
                            else:
                                p_mw = q_mvar = 0.0

                            # Convert IDs back to hash format for frontend
                            frontend_name = key
                            frontend_id = StoragesDictId[key]
                            
                            inv_mode = storage_inv_mode_by_id.get(str(frontend_id), '')
                            vm_pu_val = None
                            try:
                                dss.Circuit.SetActiveElement(f'Storage.{storage_name}')
                                bus_names = dss.CktElement.BusNames()
                                if bus_names:
                                    dss.Circuit.SetActiveBus(bus_names[0].split('.')[0])
                                    v_mag = dss.Bus.puVmagAngle()
                                    if v_mag and len(v_mag) >= 1:
                                        vm_pu_val = float(v_mag[0])
                            except Exception:
                                pass

                            storage_note = ''
                            req = None
                            # what a StorageController or the hour of a day does is not a missed set point
                            for _dname, _dreq in ({} if day_result or storage_controlled else _opendss_storage_dispatch).items():
                                if str(_dname).lower() == str(storage_name).lower() or str(_dname).lower() == str(key).lower():
                                    req = _dreq
                                    break
                            if req is not None:
                                req_p = float(req.get('p_mw') or 0.0)
                                if abs(req_p) > 0.05 and abs(p_mw) < 0.15 * abs(req_p):
                                    idling_pct = float(req.get('pct_idling_kw') or 1)
                                    uf = req.get('user_name') or storage_name
                                    storage_note = (
                                        f'Idling at {p_mw:.3f} MW instead of requested '
                                        f'{"charging" if req_p > 0 else "discharging"} {abs(req_p):g} MW. '
                                        f'OpenDSS blocks charge at 100% SOC and discharge at reserve; '
                                        f'idling load is {idling_pct:g}% of kWRated.'
                                    )
                                    _opendss_warn(f"Storage '{uf}': {storage_note}")

                            storage = StorageOut(
                                name=frontend_name, 
                                id=frontend_id, 
                                p_mw=p_mw, 
                                q_mvar=q_mvar,
                                inv_control_mode=inv_mode,
                                vm_pu=vm_pu_val,
                                note=storage_note
                            )
                            storagesList.append(storage)
                            break
                        except Exception as e:
                            continue
                    else:
                        pass
            except Exception as e:
                pass
            dss.Storages.Next()

    # Process PVSystem results (matching notebook approach)
    if hasattr(dss, 'PVsystems'):
        if dss.PVsystems.Count() > 0:
            dss.PVsystems.First()
            for _ in range(dss.PVsystems.Count()):
                try:
                    pvsystem_name = dss.PVsystems.Name()
                    
                    for key, value in PVSystemsDict.items():
                        # OpenDSS lowercases names, so compare case-insensitively
                        if value.lower() == pvsystem_name.lower() or key.lower() == pvsystem_name.lower():
                            try:
                                # Get powers (in kW and kvar) - sum all three phases
                                powers = dss.CktElement.Powers()
                                if len(powers) >= 6:
                                    p_raw = powers[0] + powers[2] + powers[4]
                                    q_raw = powers[1] + powers[3] + powers[5]
                                    # PVSystem reports generation as negative (power OUT of element).
                                    # Negate to match Electrisim/pandapower convention (+ = injection).
                                    p_mw = -(p_raw / 1000.0) if not math.isnan(p_raw) else 0.0
                                    q_mvar = -(q_raw / 1000.0) if not math.isnan(q_raw) else 0.0
                                else:
                                    p_mw = q_mvar = 0.0

                                # Get voltage value from the PVSystem's bus
                                vm_pu = 1.0
                                va_degree = 0.0
                                irradiance = 1.0
                                temperature = 25.0
                                
                                try:
                                    # Get irradiance and temperature from PVSystem properties
                                    if hasattr(dss.PVsystems, 'Irradiance'):
                                        irradiance = dss.PVsystems.Irradiance()
                                    if hasattr(dss.PVsystems, 'Pmpp'):
                                        temperature = 25  # Default temperature if not available

                                    # Get voltage from current bus using bus voltage array
                                    bus_angles = dss.Bus.puVmagAngle()
                                    if len(bus_angles) >= 1:
                                        vm_pu = bus_angles[0] if not math.isnan(bus_angles[0]) else 1.0
                                        va_degree = bus_angles[1] if len(bus_angles) > 1 else 0.0
                                except Exception as e:
                                    pass

                                # Convert IDs back to hash format for frontend
                                frontend_name = key
                                frontend_id = PVSystemsDictId[key]
                                inv_mode = pv_inv_mode_by_id.get(str(frontend_id), '')

                                pvsystem = PVSystemOut(
                                    name=frontend_name,
                                    id=frontend_id,
                                    p_mw=p_mw,
                                    q_mvar=q_mvar,
                                    vm_pu=vm_pu,
                                    va_degree=va_degree,
                                    irradiance=irradiance,
                                    temperature=temperature,
                                    inv_control_mode=inv_mode
                                )
                                pvsystemsList.append(pvsystem)
                                break
                            except Exception as e:
                                continue
                except Exception as e:
                    pass
                dss.PVsystems.Next()
        
    else:
        pass
    # Process external grid results (deduplicate by matched_key so each grid appears once)
    added_external_grid_keys = set()
    if hasattr(dss, 'Vsources') and dss.Vsources.Count() > 0:
        dss.Vsources.First()
        for _ in range(dss.Vsources.Count()):
            try:
                vsource_name = dss.Vsources.Name()

                matched_key = None
                if vsource_name.lower() in ['source', 'sourcebus']:
                    # The default circuit source was configured with the first external
                    # grid's parameters via "Edit Vsource.source". Map it back.
                    if circuit_source_element_name:
                        matched_key = circuit_source_element_name
                    else:
                        # No external grid mapped to circuit source; skip
                        dss.Vsources.Next()
                        continue
                else:
                    # Try to find matching external grid by checking various name formats (case-insensitive)
                    for key, value in ExternalGridsDict.items():
                        # OpenDSS lowercases names, so compare case-insensitively
                        if (value.lower() == vsource_name.lower() or key.lower() == vsource_name.lower()):
                            matched_key = key
                            break

                if matched_key and matched_key not in added_external_grid_keys:
                    added_external_grid_keys.add(matched_key)
                    try:
                        dss.Circuit.SetActiveElement(f"Vsource.{vsource_name}")
                        powers = dss.CktElement.Powers()
                        p_raw, q_raw = _opendss_ckt_pq_mw(powers, 0)
                        # OpenDSS: positive = power INTO source; frontend: positive = supply FROM source
                        p_mw = -p_raw if not math.isnan(p_raw) else 0.0
                        q_mvar = -q_raw if not math.isnan(q_raw) else 0.0

                        # Calculate power factor (use absolute values for magnitude)
                        pf = 1.0
                        if p_mw != 0 or q_mvar != 0:
                            s_mva = math.sqrt(p_mw**2 + q_mvar**2)
                            if s_mva > 0:
                                pf = abs(p_mw) / s_mva

                        # Calculate Q/P ratio
                        q_p = 0.0
                        if p_mw != 0:
                            q_p = q_mvar / p_mw

                        # Use name/id as stored (underscore format to match pandapower/frontend)
                        frontend_name = matched_key
                        frontend_id = ExternalGridsDictId[matched_key]
                        
                        externalGrid = ExternalGridOut(
                            name=frontend_name,
                            id=frontend_id,
                            p_mw=p_mw,
                            q_mvar=q_mvar,
                            pf=pf,
                            q_p=q_p
                        )
                        externalGridsList.append(externalGrid)
                    except Exception as e:
                        pass
            except Exception as e:
                pass
            dss.Vsources.Next()
    
    # Build final result using simplified structure (no output classes)
    result = {}
    
    if busbarList:
        result['busbars'] = busbarList
    if linesList:
        result['lines'] = linesList
    if loadsList:
        result['loads'] = loadsList
    if transformersList:
        result['transformers'] = transformersList
    if transformers3wList:
        result['transformers3w'] = transformers3wList
    if shuntsList:
        result['shunts'] = shuntsList
    if capacitorsList:
        result['capacitors'] = capacitorsList
    if generatorsList:
        result['generators'] = generatorsList
    if storagesList:
        result['storages'] = storagesList
    if pvsystemsList:
        result['pvsystems'] = pvsystemsList
    if externalGridsList:
        result['externalgrids'] = externalGridsList
    if _opendss_warnings:
        result['warnings'] = list(_opendss_warnings)
    if day_result:
        result['time_series'] = day_result
    if monte_carlo_mode:
        result['monte_carlo'] = _build_monte_carlo_result(
            mode.upper(), monte_carlo_number, monte_carlo_random, monte_carlo_bus_samples,
            monte_carlo_line_samples, monte_carlo_converged_count,
            {_sanitize_opendss_name(e.get(key) or ''): str(e['userFriendlyName']) for e in in_data.values()
             if isinstance(e, dict) and e.get('userFriendlyName') for key in ('name', 'id')})

    # Add OpenDSS commands to result if export was requested
    if export_commands and opendss_commands:
        commands_text = '\n'.join(opendss_commands)
        result['opendss_commands'] = commands_text

    # Custom JSON encoder to handle NaN values
    def safe_json_serializer(obj):
        if hasattr(obj, '__dict__'):
            result_dict = {}
            for key, value in obj.__dict__.items():
                if isinstance(value, float) and math.isnan(value):
                    result_dict[key] = 0.0
                elif isinstance(value, list):
                    result_dict[key] = [safe_json_serializer(item) for item in value]
                else:
                    result_dict[key] = safe_json_serializer(value) if hasattr(value, '__dict__') else value
            return result_dict
        elif isinstance(obj, float) and math.isnan(obj):
            return 0.0
        elif isinstance(obj, list):
            return [safe_json_serializer(item) for item in obj]
        else:
            return obj

    try:
        # Optimized: Remove indent=4 to reduce payload size by ~40%
        response = json.dumps(result, default=safe_json_serializer, separators=(',', ':'))
        
        return response
    except Exception as json_error:
        return _opendss_error_response(
            "JSON serialization failed", opendss_commands, export_commands, message=str(json_error))
        
        #U[pu],angle[degree]
        #print(dss.Bus.puVmagAngle())    
        #dss.Circuit.SetActiveElement(dss.bus.name)
        #print(dss.CktElement.Powers())
        #print(dss.circuit.total_power)
    #P[MW]
    #Q[MVar]
    #PF
        
        
def harmonic_analysis(in_data, frequency, mode, algorithm, loadmodel, max_iterations,
                      tolerance, controlmode, harmonics, neglect_load_y=False,
                      export_commands=False, operating_point_network=None, scan=None):
    """
    OpenDSS harmonic analysis with per-bus / per-branch results and an optional frequency scan.

    1. Operating point. With ``operating_point_network`` (the pandapower load-flow request) the
       pandapower load flow runs first with its controllers (park controller, STATCOM, tap and
       shunt control) and its result is fixed in the OpenDSS data; OpenDSS alone has none of them.
    2. The circuit is built and solved at the fundamental, like the OpenDSS load flow.
    3. ``set mode=harmonics``; every requested order is solved on its own and the voltage of every
       bus and the current of every line and transformer are read from the solution.
    4. Frequency scan (``scan``: bus ids, max order, step): a 1 A positive-sequence current source
       at the bus, all other harmonic sources off; V/I over the scanned orders is the driving-point
       impedance, whose maxima are the parallel resonances.
    5. The load-flow result envelope (busbars, lines, transformers...) is returned with the
       harmonic fields added and a ``harmonic_analysis`` block of metadata.
    """
    import harmonic_operating_point as hop

    # Harmonics belong to one operating point. The dialog used to offer Daily, which gave those of midnight (no sun, small
    # loads), and Yearly and Dutycycle, which gave the snapshot but without its fallbacks for difficult networks.
    mode = 'Snapshot'
    in_data = _without_dc_elements(in_data)
    harmonic_orders = hop.parse_harmonic_orders(harmonics)
    study_warnings = []

    # ---- Step 0: operating point from the controlled (pandapower) load flow ------------------
    op = None
    op_meta = {'source': 'opendss'}
    if isinstance(operating_point_network, dict) and operating_point_network:
        op = hop.controlled_operating_point(operating_point_network, frequency)
        if op.get('ok'):
            in_data = hop.apply_operating_point(in_data, op)
            op_meta = {'source': 'pandapower', **op.get('summary', {})}
            for w in op.get('warnings') or []:
                study_warnings.append(f"Load flow: {w}")
        else:
            study_warnings.append(
                f"The controlled load flow could not be used ({op.get('error')}); "
                f"the operating point is the plain OpenDSS load flow.")
            op = None

    def _control_hint():
        """Which devices of this network OpenDSS cannot control on its own."""
        if op is not None:
            return ''
        has_ssc = any(isinstance(e, dict) and str(e.get('typ', '')) == 'SSC' for e in in_data.values())
        hint = (" Choose 'Controlled load flow' as the operating point in the Harmonic Analysis "
                "dialog: OpenDSS alone has no park controller, STATCOM or tap control")
        if has_ssc:
            hint += " (this network has a STATCOM, which the OpenDSS load flow leaves out)"
        return hint + "."

    if _opendss_reference_generator_as_source(in_data)[1]:
        return json.dumps({"error": "The harmonic study needs an External Grid in service: this network is an island "
                                    "fed by its generators."}, separators=(',', ':'))

    # ---- Step 1: fundamental power flow for the base results --------------------------------
    base_result_json = powerflow(
        in_data, frequency, mode, algorithm, loadmodel,
        max_iterations, tolerance, controlmode, export_commands
    )
    try:
        base_result = json.loads(base_result_json)
    except Exception:
        return base_result_json
    if "error" in base_result:
        if isinstance(base_result.get('error'), str) and op is None:
            base_result['error'] += _control_hint()
            return json.dumps(base_result, separators=(',', ':'))
        return base_result_json

    # A STATCOM holds its voltage in the load flow above; from here on its reactive power is fixed.
    supplied = {str(g.get('name')): g.get('q_mvar') for g in base_result.get('generators') or []}
    in_data = {key: dict(e, q_inject_mvar=supplied[_sanitize_opendss_name(e.get('name', ''))])
               if isinstance(e, dict) and re.fullmatch(r'SSC\d*', str(e.get('typ') or ''))
               and e.get('q_inject_mvar') is None and supplied.get(_sanitize_opendss_name(e.get('name', ''))) is not None
               else e for key, e in in_data.items()}

    # ---- Step 2: rebuild the circuit for harmonics -------------------------------------------
    # The rebuild must be the same circuit, solved the same way, as the load flow that just
    # succeeded: the same source (New Circuit with the External Grid data), the same
    # transformer connections, the same fallback solve plans and the same generator voltage
    # control. It used to be a plain "solve" on a differently built circuit, which diverged
    # on meshed networks with generators (e.g. case39) and ended in OpenDSS error #487.
    global _opendss_lf_shift_conns
    opendss_commands = []

    def execute_dss_command(command):
        dss.Text.Command(command)
        if export_commands:
            opendss_commands.append(command)

    # Frequency-scan request: buses by diagram id (or OpenDSS name), order range and step.
    scan = scan if isinstance(scan, dict) else {}
    scan_ids = [str(b) for b in (scan.get('bus_ids') or []) if b][:6]
    try:
        scan_max = min(max(float(scan.get('max_order') or 50), 2.0), 100.0)
    except (TypeError, ValueError):
        scan_max = 50.0
    try:
        scan_step = min(max(float(scan.get('step') or 0.1), 0.02), 1.0)
    except (TypeError, ValueError):
        scan_step = 0.1
    bus_elements = [e for e in in_data.values()
                    if isinstance(e, dict) and str(e.get('typ', '')).startswith('Bus')]
    scan_buses = []
    for ref in scan_ids:
        for e in bus_elements:
            if ref in (str(e.get('id', '')), str(e.get('name', ''))):
                scan_buses.append({'id': str(e.get('id', '')), 'name': str(e.get('name', '')),
                                   'label': str(e.get('userFriendlyName') or e.get('name') or ''),
                                   'vn_kv': _opendss_float(e.get('vn_kv'), 0.0)})
                break

    f = frequency
    effective_controlmode = _opendss_control_mode(in_data, controlmode)
    ext_scan = _prescan_external_grid(in_data)
    try:
        shift_conns = _opendss_vector_groups_break_loops(in_data)
    except Exception as exc:
        print(f"[OpenDSS][HARMONICS] Phase-shift loop check failed: {exc}")
        shift_conns = False

    snapshot_mode = str(mode).strip().lower() in ('snapshot', 'snap', '')
    if snapshot_mode:
        plans = _opendss_snapshot_solve_plans(algorithm, max_iterations)
    else:
        plans = [{'label': str(mode), 'algorithm': algorithm,
                  'max_iterations': max_iterations, 'gen_vminpu': None}]
    converged = False
    fallback_plan = None       # finite voltages, but OpenDSS did not flag convergence
    plan_index = 0
    while plan_index < len(plans):
        plan = plans[plan_index]
        plan_index += 1
        del opendss_commands[:]
        execute_dss_command('clear')
        # Base frequency must be set before New Circuit, or the source is created at 60 Hz.
        execute_dss_command(f'set DefaultBaseFrequency={f}')
        execute_dss_command(_new_circuit_command(ext_scan))
        execute_dss_command(f'set Mode={mode}')
        execute_dss_command(f"set Algorithm={plan['algorithm']}")
        execute_dss_command(f'set LoadModel={loadmodel}')
        execute_dss_command(f'set ControlMode={effective_controlmode}')
        execute_dss_command(f"set MaxIterations={plan['max_iterations']}")
        execute_dss_command(f'set Tolerance={tolerance}')

        _opendss_lf_shift_conns = shift_conns
        try:
            BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(
                in_data, dss, export_commands, opendss_commands)

            (LinesDict, LinesDictId, LoadsDict, LoadsDictId,
             TransformersDict, TransformersDictId,
             Transformers3WDict, Transformers3WDictId,
             ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId,
             GeneratorsDict, GeneratorsDictId,
             StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId,
             ExternalGridsDict, ExternalGridsDictId,
             circuit_source_element_name) = create_other_elements(
                in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName,
                export_commands, opendss_commands, execute_dss_command)
        except Exception as e:
            return _opendss_error_response(
                f"Error creating harmonic circuit: {str(e)}", opendss_commands, export_commands)
        finally:
            _opendss_lf_shift_conns = False

        # Frequency-scan sources are part of the circuit from the start (a milliamp that injects
        # nothing at harmonic orders until its spectrum is switched to the scan spectrum).
        if scan_buses:
            execute_dss_command('New Spectrum.es_scan_off NumHarm=1 harmonic=(1) %mag=(100) angle=(0)')
            for k, sb in enumerate(scan_buses):
                dss_bus = BusbarsDictConnectionToName.get(sb['name'], sb['name'])
                execute_dss_command(
                    f'New Isource.es_scan_{k} bus1={dss_bus} phases=3 amps=0.001 angle=0 '
                    f'scantype=pos spectrum=es_scan_off')

        # ---- Step 3: Solve fundamental power flow on the fresh circuit --------
        if neglect_load_y:
            execute_dss_command('set NeglectLoadY=Yes')

        pv_context = None
        if snapshot_mode:
            pv_context = {'bus_voltages': BusbarsDictVoltage,
                          'source_bus': (ext_scan or {}).get('bus')}
        try:
            _opendss_solve_snapshot_plan(dss, execute_dss_command, plan, GeneratorsDict, pv_context)
            if snapshot_mode and _opendss_circuit_has_usable_solution(dss):
                # Reactor steps follow the voltage / the monitored line, as in the load flow.
                _opendss_apply_discrete_shunt_control(dss, execute_dss_command, BusbarsDictVoltage)
                _opendss_apply_line_flow_shunt_control(dss, execute_dss_command, LinesDict, LinesDictId)
        except Exception as e:
            print(f"[OpenDSS][HARMONICS] Fundamental solve failed ({plan['label']}): {e}")

        try:
            converged = bool(dss.Solution.Converged())
        except Exception:
            converged = False
        usable = _opendss_circuit_has_usable_solution(dss)
        print(f"[OpenDSS][HARMONICS] Fresh circuit solve ({plan['label']}) converged: {converged}, usable: {usable}")
        if converged and usable:
            break
        converged = False
        if usable and fallback_plan is None:
            fallback_plan = plan
        if plan_index >= len(plans) and fallback_plan is not None and plan is not fallback_plan:
            # No plan converged cleanly: go back to the first one that gave real voltages.
            plans.append(fallback_plan)

    user_bus_names = list(set(BusbarsDictConnectionToName.values()))

    def _lowest_voltage_note():
        worst = None
        for bus_key in user_bus_names:
            v = _opendss_read_bus_vm_pu(dss, bus_key, BusbarsDictVoltage)
            if v is not None and math.isfinite(v) and (worst is None or v < worst[0]):
                worst = (v, bus_key)
        if worst is None:
            return ''
        label = next((str(e.get('userFriendlyName') or e.get('name'))
                      for e in bus_elements
                      if str(BusbarsDictConnectionToName.get(e.get('name'), e.get('name'))).lower()
                      == str(worst[1]).lower()), worst[1])
        return f" The lowest voltage of the last attempt is {worst[0]:.2f} pu at '{label}'."

    if not converged or not _opendss_circuit_has_usable_solution(dss):
        note = _lowest_voltage_note() if _opendss_circuit_has_usable_solution(dss) else ''
        return _opendss_error_response(
            "Harmonic analysis could not start: the fundamental-frequency load flow of the "
            "harmonic circuit did not converge." + note + (_control_hint() or
            " Check generator P/Q, transformer ratings and the External Grid short-circuit power."),
            opendss_commands, export_commands)

    def _bus_v_ll_kv(positive_sequence):
        """bus_key(lower) -> line-to-line kV of the present solution, for user buses."""
        result_map = {}
        a_op = complex(-0.5, math.sqrt(3) / 2)
        a2 = complex(-0.5, -math.sqrt(3) / 2)
        for bus_key in user_bus_names:
            val = 0.0
            try:
                dss.Circuit.SetActiveBus(bus_key)
                voltages = dss.Bus.Voltages()
                if len(voltages) >= 2:
                    Va = complex(voltages[0], voltages[1]) / 1000.0
                    if positive_sequence and len(voltages) >= 6:
                        Vb = complex(voltages[2], voltages[3]) / 1000.0
                        Vc = complex(voltages[4], voltages[5]) / 1000.0
                        val = abs((Va + a_op * Vb + a2 * Vc) / 3.0) * math.sqrt(3)
                    else:
                        val = abs(Va) * math.sqrt(3)
            except Exception:
                val = 0.0
            result_map[bus_key.lower()] = val if math.isfinite(val) else 0.0
        return result_map

    def _branch_currents_a(dss_class, name_map):
        """key -> phase-1 current (A) at terminal 1 of each element."""
        result_map = {}
        for key, dss_name in name_map.items():
            val = 0.0
            try:
                dss.Circuit.SetActiveElement(f"{dss_class}.{dss_name}")
                currents = dss.CktElement.CurrentsMagAng()
                if len(currents) >= 2:
                    val = float(currents[0])
            except Exception:
                val = 0.0
            result_map[key] = val if math.isfinite(val) else 0.0
        return result_map

    trafo_names = dict(TransformersDict)
    trafo_names.update(Transformers3WDict)

    fund_bus_v = _bus_v_ll_kv(True)
    fund_line_i = _branch_currents_a('Line', LinesDict)
    fund_trafo_i = _branch_currents_a('Transformer', trafo_names)

    # ---- Step 4: Enter harmonics mode ----------------------------------------
    try:
        execute_dss_command(f'set harmonics=[{harmonic_orders[0]}]')
        execute_dss_command('set mode=harmonics')
    except Exception as e:
        return _opendss_error_response(
            "Harmonic analysis could not start: OpenDSS did not accept the fundamental-frequency "
            f"solution ({e})." + _control_hint(),
            opendss_commands, export_commands)

    # ---- Step 5: Apply harmonic-specific modifications and solve harmonics ----
    # Transformers keep OpenDSS's default ppm_antifloat (1 ppm to ground per winding). Setting it
    # to 0, as this study once did, leaves delta windings floating: the system matrix is then
    # singular at isolated frequencies, which shows as stray spikes in a frequency scan.

    def _bus_num(s):
        if not s:
            return None
        m = re.match(r'^(\d+)_', str(s))
        return int(m.group(1)) if m else None

    hvdc_trafos = {}
    for x_key in in_data:
        ed = in_data[x_key]
        if ed.get('typ') != 'Transformer':
            continue
        bf = BusbarsDictConnectionToName.get(ed.get('busFrom', ''), ed.get('busFrom', ''))
        bt = BusbarsDictConnectionToName.get(ed.get('busTo', ''), ed.get('busTo', ''))
        bf_num = _bus_num(bf)
        bt_num = _bus_num(bt)
        if bf_num != 3 or bt_num not in (301, 302):
            continue
        trafo_name = TransformersDict.get(ed.get('name', '')) or ed.get('name', '')
        if trafo_name:
            hvdc_trafos[bt_num] = trafo_name

    if 301 in hvdc_trafos and 302 in hvdc_trafos:
        execute_dss_command(f"Edit Transformer.{hvdc_trafos[301]} conns=[wye wye]")
        execute_dss_command(f"Edit Transformer.{hvdc_trafos[302]} conns=[wye delta] leadlag=lead")
        print("[OpenDSS][HARMONICS] Applied HVDC harmonics cancelling: 3->301 wye-wye, 3->302 wye-delta leadlag=lead")

    # One solve per order: afterwards the circuit holds that order's solution, so the voltage of
    # every bus and the current of every branch can be read (monitors only cover their element).
    bus_harmonic_v = {bk.lower(): {} for bk in user_bus_names}
    line_harmonic_i = {lk: {} for lk in LinesDict}
    trafo_harmonic_i = {tk: {} for tk in trafo_names}
    try:
        for h in harmonic_orders:
            execute_dss_command(f'set harmonics=[{h}]')
            execute_dss_command('solve')
            for bk, v in _bus_v_ll_kv(False).items():
                bus_harmonic_v.setdefault(bk, {})[h] = v
            for lk, i in _branch_currents_a('Line', LinesDict).items():
                line_harmonic_i[lk][h] = i
            for tk, i in _branch_currents_a('Transformer', trafo_names).items():
                trafo_harmonic_i[tk][h] = i
    except Exception as e:
        return _opendss_error_response(
            f"Harmonic solution failed in OpenDSS: {e}", opendss_commands, export_commands)

    # ---- Step 6: frequency scan (driving-point impedance) ---------------------
    scan_result = None
    if scan_buses:
        n_points = int(round((scan_max - 1.0) / scan_step))
        scan_orders = [round(1.0 + scan_step * (i + 1), 6) for i in range(n_points)]
        scan_orders = [h for h in scan_orders if h <= scan_max + 1e-9][:2000]
        try:
            h_list = ' '.join(f'{h:g}' for h in scan_orders)
            # 0.001 A at the fundamental x 1e7 % = 1 A at every scanned order
            execute_dss_command(
                f"New Spectrum.es_scan NumHarm={len(scan_orders) + 1} harmonic=(1 {h_list}) "
                f"%mag=(100 {' '.join(['10000000'] * len(scan_orders))}) "
                f"angle=(0 {' '.join(['0'] * len(scan_orders))})")
            for dss_class in ('Load', 'Generator', 'PVSystem', 'Storage', 'Vsource'):
                try:
                    execute_dss_command(f'batchedit {dss_class}..* spectrum=es_scan_off')
                except Exception:
                    pass
            scan_result = {'step': scan_step, 'max_order': scan_max, 'orders': scan_orders, 'buses': []}
            for k, sb in enumerate(scan_buses):
                # One solve per frequency, read at the source terminals. (Monitor samples of a
                # multi-frequency solve come back shifted by one with stray points.)
                dss.Text.Command(f'Edit Isource.es_scan_{k} spectrum=es_scan')
                z_mag, z_ang = [], []
                for h in scan_orders:
                    dss.Text.Command(f'set harmonics=[{h:g}]')
                    dss.Text.Command('solve')
                    dss.Circuit.SetActiveElement(f'Isource.es_scan_{k}')
                    v = dss.CktElement.VoltagesMagAng()
                    i = dss.CktElement.CurrentsMagAng()
                    amps = abs(float(i[0])) if len(i) >= 2 else 0.0
                    z = abs(float(v[0])) / amps if amps > 1e-9 else float('nan')
                    # the element current flows into the source terminal: turn it round
                    ang = (float(v[1]) - float(i[1]) + 360.0) % 360.0 - 180.0 if amps > 1e-9 else float('nan')
                    z_mag.append(round(z, 5) if math.isfinite(z) else None)
                    z_ang.append(round(ang, 3) if math.isfinite(ang) else None)
                dss.Text.Command(f'Edit Isource.es_scan_{k} spectrum=es_scan_off')
                n = len(z_mag)
                if export_commands:
                    opendss_commands.append(
                        f'! frequency scan at {sb["label"]}: Edit Isource.es_scan_{k} spectrum=es_scan, '
                        f'then "set harmonics=[h]" + "solve" for h = {scan_orders[0]:g} ... {scan_orders[-1]:g}')
                parallel, series = hop.find_resonances(
                    scan_orders[:n], [z if z is not None else 0.0 for z in z_mag])
                scan_result['buses'].append({
                    'id': sb['id'], 'name': sb['name'], 'label': sb['label'], 'vn_kv': sb['vn_kv'],
                    'z_ohm': z_mag, 'angle_deg': z_ang,
                    'parallel_resonances': parallel, 'series_resonances': series})
        except Exception as e:
            print(f"[OpenDSS][HARMONICS] Frequency scan failed: {e}")
            study_warnings.append(f"The frequency scan could not be computed ({e}).")
            scan_result = None

    # ---- Step 7: compute THD --------------------------------------------------
    # Minimum fundamental voltage (kV) to avoid division-by-near-zero inflating THD to 100%
    V1_MIN_KV = 0.001

    def _thd(per_h, fundamental, minimum):
        if fundamental is None or fundamental < minimum:
            return 0.0
        return math.sqrt(sum(per_h.get(h, 0.0) ** 2 for h in harmonic_orders)) / fundamental * 100.0

    bus_thd = {bk: _thd(bus_harmonic_v[bk], fund_bus_v.get(bk, 0.0), V1_MIN_KV) for bk in bus_harmonic_v}
    line_thd = {lk: _thd(line_harmonic_i[lk], fund_line_i.get(lk, 0.0), 1e-9) for lk in line_harmonic_i}
    trafo_thd = {tk: _thd(trafo_harmonic_i[tk], fund_trafo_i.get(tk, 0.0), 1e-9) for tk in trafo_harmonic_i}

    # ---- Step 8: enrich base_result with harmonic data -------------------------
    max_dv_pu = None
    if "busbars" in base_result:
        for bus_entry in base_result["busbars"]:
            raw_id = bus_entry.get("id") or bus_entry.get("name", "")
            bus_key = BusbarsDictConnectionToName.get(raw_id, raw_id)
            if not bus_key or str(bus_key).lower() not in bus_thd:
                raw_name = bus_entry.get("name", "")
                bus_key = BusbarsDictConnectionToName.get(raw_name, raw_name) or raw_id
            bus_key = (bus_key or "").lower()
            bus_entry["vthd_percent"] = round(bus_thd.get(bus_key, 0.0), 3)
            v1 = fund_bus_v.get(bus_key, 0.0)
            vn = _opendss_float(_opendss_busbar_vn_kv(BusbarsDictVoltage, bus_key), 0.0)
            if vn > 0:
                bus_entry["vn_kv"] = vn
            if v1 > 0:
                bus_entry["fundamental_voltage_kv"] = round(v1, 6)
                if op is not None and vn > 0:
                    v_pp = op['bus_vm_pu'].get(str(bus_entry.get("name", "")))
                    if v_pp is not None:
                        dv = abs(v1 / vn - v_pp)
                        max_dv_pu = dv if max_dv_pu is None else max(max_dv_pu, dv)
            bus_entry["harmonic_voltages_kv"] = {
                str(h): round(bus_harmonic_v.get(bus_key, {}).get(h, 0.0), 6) for h in harmonic_orders}

    def _add_currents(entries, thd, fundamental, per_h):
        for entry in entries or []:
            key = entry.get("name", "")
            if key not in per_h:
                continue
            entry["ithd_percent"] = round(thd.get(key, 0.0), 3)
            i1 = fundamental.get(key, 0.0)
            if i1 > 0:
                entry["fundamental_current_a"] = round(i1, 6)
            entry["harmonic_currents_a"] = {
                str(h): round(per_h.get(key, {}).get(h, 0.0), 6) for h in harmonic_orders}

    _add_currents(base_result.get("lines"), line_thd, fund_line_i, line_harmonic_i)
    for trafo_list in ("transformers", "transformers3w", "transformers3W"):
        _add_currents(base_result.get(trafo_list), trafo_thd, fund_trafo_i, trafo_harmonic_i)

    if max_dv_pu is not None:
        op_meta['max_voltage_difference_pu'] = round(max_dv_pu, 4)
        if max_dv_pu > 0.03:
            study_warnings.append(
                f"The OpenDSS fundamental voltages differ from the controlled load flow by up to "
                f"{max_dv_pu:.3f} pu; the two engines model part of this network differently.")
    for w in base_result.get("warnings") or []:
        if w not in study_warnings:
            study_warnings.append(str(w))

    # Overall metadata
    base_result["harmonic_analysis"] = {
        "executed": True,
        "frequency_hz": frequency,
        "harmonic_orders": harmonic_orders,
        "neglectLoadY": bool(neglect_load_y),
        "operating_point": op_meta,
        "warnings": study_warnings,
    }
    if scan_result is not None:
        base_result["harmonic_analysis"]["frequency_scan"] = scan_result
    if export_commands:
        existing_text = base_result.get("opendss_commands", "")
        harmonic_text = "\n".join(["# --- HARMONIC ANALYSIS ---"] + opendss_commands) if opendss_commands else ""
        if existing_text and harmonic_text:
            base_result["opendss_commands"] = existing_text + "\n" + harmonic_text
        elif harmonic_text:
            base_result["opendss_commands"] = harmonic_text

    def _to_native_json(obj):
        """Convert numpy types to native Python for JSON serialization."""
        try:
            import numpy as np
            if isinstance(obj, (np.floating, np.float32, np.float64, np.float16)):
                return float(obj)
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except ImportError:
            pass
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def _sanitize_nan(obj):
        """Replace NaN/Inf with null so JSON is parseable by strict parsers (e.g. JSON.parse)."""
        if isinstance(obj, dict):
            return {k: _sanitize_nan(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_nan(v) for v in obj]
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        try:
            import numpy as np
            if isinstance(obj, (np.floating, np.float32, np.float64, np.float16)):
                v = float(obj)
                return None if (math.isnan(v) or math.isinf(v)) else v
        except ImportError:
            pass
        return obj

    try:
        sanitized = _sanitize_nan(base_result)
        return json.dumps(sanitized, default=_to_native_json, allow_nan=False, separators=(',', ':'))
    except Exception as json_error:
        return json.dumps(
            {
                "error": "Harmonic JSON serialization failed",
                "message": str(json_error),
            },
            separators=(',', ':'),
        )


# --- DG Interconnection Screening (OpenDSS) ---------------------------------

def _dg_label_metrics(in_data, bus_metrics, line_metrics):
    """Show buses and lines by the names users gave them (OpenDSS reports mxcell_263)."""
    friendly = {}
    for el in (in_data or {}).values():
        if not isinstance(el, dict):
            continue
        name, label = el.get('name'), el.get('userFriendlyName')
        if name and label and str(label).strip() and str(label) != str(name):
            friendly[_sanitize_opendss_name(str(name)).lower()] = (' '.join(str(label).split()), str(name))
    counts = {}
    for label, _name in friendly.values():
        counts[label] = counts.get(label, 0) + 1
    # A name shared by several elements ("Bus") gets its id so the location is unambiguous.
    friendly = {k: (lab if counts[lab] == 1 else f'{lab} ({nm})') for k, (lab, nm) in friendly.items()}
    for m in list(bus_metrics or []) + list(line_metrics or []):
        label = friendly.get(str(m.get('name', '')).lower())
        if label:
            m['name'] = label


def _dg_collect_metrics(dss, BusbarsDictConnectionToName, LinesDict, LinesDictId, ExternalGridsDict):
    """Collect bus voltages (pu), line loadings (%), and source P after a solve."""
    bus_metrics = []
    try:
        for bus_name in dss.Circuit.AllBusNames():
            try:
                dss.Circuit.SetActiveBus(bus_name)
                vmag = dss.Bus.VMagAngle()
                if not vmag:
                    continue
                kv_base = dss.Bus.kVBase()
                if not kv_base or kv_base <= 0:
                    continue
                phases = max(1, int(len(vmag) / 2))
                mags = [vmag[i * 2] for i in range(phases) if i * 2 < len(vmag)]
                if not mags:
                    continue
                v_pu = (sum(mags) / len(mags)) / (kv_base * 1000.0)
                bus_metrics.append({'name': bus_name, 'vm_pu': float(v_pu)})
            except Exception:
                continue
    except Exception:
        pass

    line_metrics = []
    try:
        for line_name, line_id in (LinesDictId or {}).items():
            try:
                dss.Circuit.SetActiveElement(f'Line.{line_name}')
                norms = dss.CktElement.NormalAmps()
                currents = dss.CktElement.CurrentsMagAng()
                if not currents:
                    continue
                i_mags = [currents[i] for i in range(0, len(currents), 2)]
                i_max = max(i_mags) if i_mags else 0.0
                norm = float(norms) if norms not in (None, 0, 0.0) else 0.0
                if isinstance(norms, (list, tuple)) and norms:
                    norm = float(norms[0] or 0.0)
                loading = (i_max / norm * 100.0) if norm > 0 else 0.0
                line_metrics.append({
                    'name': line_name,
                    'id': line_id,
                    'loading_percent': float(loading),
                    'i_a': float(i_max),
                })
            except Exception:
                continue
    except Exception:
        pass

    source_p_kw = 0.0
    try:
        for src_name in (ExternalGridsDict or {}):
            try:
                dss.Circuit.SetActiveElement(f'Vsource.{src_name}')
                powers = dss.CktElement.Powers()
                if powers:
                    # Sum P across phases at terminal 1
                    n = max(1, int(len(powers) / 2))
                    source_p_kw += sum(powers[i * 2] for i in range(min(n, 3)))
            except Exception:
                continue
        if not ExternalGridsDict:
            total = dss.Circuit.TotalPower()
            if total:
                source_p_kw = float(total[0])
    except Exception:
        pass

    return bus_metrics, line_metrics, float(source_p_kw)


def _dg_evaluate_checks(bus_metrics, line_metrics, source_p_kw, vmin_pu, vmax_pu, max_loading_percent):
    """Return pass/fail checks and limiting constraint description."""
    checks = []
    limiting = None

    vmax_bus = max(bus_metrics, key=lambda b: b['vm_pu']) if bus_metrics else None
    vmin_bus = min(bus_metrics, key=lambda b: b['vm_pu']) if bus_metrics else None
    if vmax_bus is not None:
        ok = vmax_bus['vm_pu'] <= vmax_pu + 1e-9
        checks.append({
            'id': 'voltage_max',
            'name': 'Maximum voltage',
            'status': 'pass' if ok else 'fail',
            'value': round(vmax_bus['vm_pu'], 4),
            'limit': vmax_pu,
            'location': vmax_bus['name'],
            'unit': 'pu',
        })
        if not ok and limiting is None:
            limiting = f"Voltage rise at {vmax_bus['name']} ({vmax_bus['vm_pu']:.3f} pu > {vmax_pu} pu)"
    if vmin_bus is not None:
        ok = vmin_bus['vm_pu'] >= vmin_pu - 1e-9
        checks.append({
            'id': 'voltage_min',
            'name': 'Minimum voltage',
            'status': 'pass' if ok else 'fail',
            'value': round(vmin_bus['vm_pu'], 4),
            'limit': vmin_pu,
            'location': vmin_bus['name'],
            'unit': 'pu',
        })
        if not ok and limiting is None:
            limiting = f"Low voltage at {vmin_bus['name']} ({vmin_bus['vm_pu']:.3f} pu < {vmin_pu} pu)"

    worst_line = max(line_metrics, key=lambda L: L['loading_percent']) if line_metrics else None
    if worst_line is not None:
        ok = worst_line['loading_percent'] <= max_loading_percent + 1e-9
        checks.append({
            'id': 'thermal',
            'name': 'Thermal loading',
            'status': 'pass' if ok else 'fail',
            'value': round(worst_line['loading_percent'], 2),
            'limit': max_loading_percent,
            'location': worst_line['name'],
            'unit': '%',
        })
        if not ok and limiting is None:
            limiting = (
                f"Thermal overload on {worst_line['name']} "
                f"({worst_line['loading_percent']:.1f}% > {max_loading_percent}%)"
            )

    # Reverse power at source: OpenDSS Vsource P > 0 means power into the grid from the circuit
    # Convention varies; treat large negative circuit TotalPower export as reverse through source.
    reverse = source_p_kw < -1.0  # kW into grid / reverse through POC source
    checks.append({
        'id': 'reverse_power',
        'name': 'Reverse power at source',
        'status': 'fail' if reverse else 'pass',
        'value': round(source_p_kw, 3),
        'limit': 0.0,
        'location': 'source',
        'unit': 'kW',
        'note': 'Negative source P indicates export / reverse power through the grid source',
    })
    if reverse and limiting is None:
        limiting = f"Reverse power at source ({source_p_kw:.1f} kW)"

    overall = 'pass' if all(c['status'] == 'pass' for c in checks if c['id'] != 'reverse_power') else 'fail'
    # Reverse power is informational for DG interconnection unless strict mode - flag but do not alone fail hosting
    hard_fail = any(c['status'] == 'fail' and c['id'] != 'reverse_power' for c in checks)
    overall = 'fail' if hard_fail else 'pass'
    return checks, overall, limiting


def _dg_id_key(value):
    return _sanitize_opendss_name(str(value or '')).replace('#', '_')


def _dg_find_der_element(in_data, der_id, der_type):
    """Locate DER element dict by id or name."""
    der_type = str(der_type or '').lower()
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ', ''))
        eid = str(el.get('id', ''))
        ename = str(el.get('name', ''))
        # The app's DER picker sends the cell id (mxCell#277); payload names use mxCell_277.
        if der_id and not ({_dg_id_key(eid), _dg_id_key(ename)} & {_dg_id_key(der_id)}):
            continue
        if der_type in ('pvsystem', 'pv') and typ.startswith('PVSystem'):
            return el
        if der_type in ('storage', 'bess') and typ.startswith('Storage'):
            return el
        if der_type in ('generator', 'static', 'staticgenerator', 'wind', 'windturbine') and (
            typ.startswith('Generator') or typ.startswith('Static Generator') or typ.startswith('Wind Turbine')
        ):
            return el
        if not der_type and der_id and (eid == str(der_id) or ename == str(der_id)):
            return el
    return None


def _dg_scale_der(el, kw, kva=None):
    """Scale a DER element's power rating in-place for screening."""
    typ = str(el.get('typ', ''))
    kw = float(kw)
    if typ.startswith('PVSystem'):
        el['pmpp'] = kw
        el['kva'] = float(kva) if kva is not None else max(kw * 1.1, kw)
    elif typ.startswith('Storage'):
        # Electrisim Storage uses MW; negative = discharging/export
        el['p_mw'] = -abs(kw) / 1000.0
        if kva is not None:
            el['sn_mva'] = abs(float(kva)) / 1000.0
    elif typ.startswith('Generator') or typ.startswith('Static Generator') or typ.startswith('Wind Turbine'):
        el['p_mw'] = abs(kw) / 1000.0
        if kva is not None:
            el['sn_mva'] = abs(float(kva)) / 1000.0
    return el


def _dg_build_and_solve(in_data, frequency, controlmode='Time'):
    """Build OpenDSS circuit from in_data and solve Snapshot. Returns metrics tuple or error dict."""
    import copy
    work = copy.deepcopy(in_data)
    opendss_commands = []
    _reset_opendss_warnings()

    def execute_dss_command(command):
        print(f"[OpenDSS DG] {command}")
        dss.Text.Command(command)
        opendss_commands.append(command)

    try:
        dss.Basic.ClearAll()
    except Exception:
        pass

    f = float(frequency or 50)
    # _new_circuit_command needs the pre-scanned source (bus, basekv, pu, ...), not the
    # raw External Grid element (that raised KeyError 'basekv').
    ext_scan = _prescan_external_grid(work)
    try:
        # Base frequency must be set before New Circuit, or the source is created at 60 Hz.
        execute_dss_command(f'set DefaultBaseFrequency={f}')
        execute_dss_command(_new_circuit_command(ext_scan) if ext_scan else 'New Circuit.ElectrisimDG basefreq={}'.format(f))
        BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(work, dss, False, opendss_commands)
        element_dicts = create_other_elements(
            work, dss, BusbarsDictVoltage, BusbarsDictConnectionToName, False, opendss_commands, execute_dss_command)
        (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
         Transformers3WDict, Transformers3WDictId,
         ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
         StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
         circuit_source_element_name) = element_dicts
        execute_dss_command('set Mode=Snapshot')
        execute_dss_command('set Algorithm=Normal')
        ctrl = _opendss_control_mode(work, str(controlmode or 'Static'))
        execute_dss_command(f'set ControlMode={ctrl}')
        execute_dss_command('set MaxIterations=100')
        execute_dss_command('set tolerance=0.0001')
        execute_dss_command('solve')
        converged = bool(dss.Solution.Converged())
        bus_metrics, line_metrics, source_p_kw = _dg_collect_metrics(
            dss, BusbarsDictConnectionToName, LinesDict, LinesDictId, ExternalGridsDict)
        _dg_label_metrics(work, bus_metrics, line_metrics)
        return {
            'ok': True,
            'converged': converged,
            'bus_metrics': bus_metrics,
            'line_metrics': line_metrics,
            'source_p_kw': source_p_kw,
            'work': work,
        }
    except Exception as e:
        return {'ok': False, 'error': str(e)}


def dg_interconnection_screening(in_data, params):
    """OpenDSS DG interconnection screening + optional hosting-capacity binary search.

    params keys:
      poc_bus_id, der_id, der_type (PVSystem|Storage|Generator),
      proposed_kw, proposed_kva, frequency,
      vmin_pu, vmax_pu, max_loading_percent,
      run_hosting_capacity (bool), hc_max_kw, hc_tol_kw,
      compare_invcontrol (bool)
    """
    in_data = _without_dc_elements(in_data)
    import copy

    poc_bus_id = params.get('poc_bus_id') or params.get('pocBusId') or ''
    der_id = params.get('der_id') or params.get('derId') or ''
    der_type = params.get('der_type') or params.get('derType') or 'PVSystem'
    try:
        proposed_kw = float(params.get('proposed_kw') or params.get('proposedKw') or 100.0)
    except (TypeError, ValueError):
        proposed_kw = 100.0
    proposed_kva = params.get('proposed_kva') or params.get('proposedKva')
    try:
        proposed_kva = float(proposed_kva) if proposed_kva not in (None, '') else None
    except (TypeError, ValueError):
        proposed_kva = None
    frequency = float(params.get('frequency') or 50)
    vmin_pu = float(params.get('vmin_pu') or params.get('vminPu') or 0.95)
    vmax_pu = float(params.get('vmax_pu') or params.get('vmaxPu') or 1.05)
    max_loading = float(params.get('max_loading_percent') or params.get('maxLoadingPercent') or 100.0)
    run_hc = str(params.get('run_hosting_capacity', params.get('runHostingCapacity', False))).lower() in ('1', 'true', 'yes')
    compare_inv = str(params.get('compare_invcontrol', params.get('compareInvControl', True))).lower() in ('1', 'true', 'yes')
    try:
        hc_max_kw = float(params.get('hc_max_kw') or params.get('hcMaxKw') or max(proposed_kw * 5, 1000.0))
    except (TypeError, ValueError):
        hc_max_kw = max(proposed_kw * 5, 1000.0)
    try:
        hc_tol_kw = float(params.get('hc_tol_kw') or params.get('hcTolKw') or max(proposed_kw * 0.02, 1.0))
    except (TypeError, ValueError):
        hc_tol_kw = max(proposed_kw * 0.02, 1.0)

    base_data = copy.deepcopy(in_data)
    # Strip study param entries from network payload
    clean = {}
    for k, v in base_data.items():
        if isinstance(v, dict) and 'DgInterconnection' in str(v.get('typ', '')):
            continue
        clean[k] = v

    der = _dg_find_der_element(clean, der_id, der_type)
    if der is None:
        return json.dumps({
            'error': True,
            'message': f'DER element not found (id={der_id}, type={der_type}). Select an existing PVSystem, Storage, or Generator on the canvas.',
        })

    # Baseline proposed size
    _dg_scale_der(der, proposed_kw, proposed_kva)
    # Optionally disable InvControl for baseline
    original_inv = der.get('inv_control_mode', 'NONE')
    der['inv_control_mode'] = 'NONE'

    result_base = _dg_build_and_solve(clean, frequency, controlmode='Static')
    if not result_base.get('ok'):
        return json.dumps({'error': True, 'message': result_base.get('error', 'Circuit build failed')})

    checks, overall, limiting = _dg_evaluate_checks(
        result_base['bus_metrics'], result_base['line_metrics'], result_base['source_p_kw'],
        vmin_pu, vmax_pu, max_loading)

    mitigations = []
    inv_compare = None
    if compare_inv:
        clean_inv = copy.deepcopy(clean)
        der_inv = _dg_find_der_element(clean_inv, der_id, der_type)
        if der_inv is not None:
            _dg_scale_der(der_inv, proposed_kw, proposed_kva)
            der_inv['inv_control_mode'] = 'VOLTVAR'
            der_inv['vv_curve_preset'] = der_inv.get('vv_curve_preset') or 'IEEE_1547'
            res_inv = _dg_build_and_solve(clean_inv, frequency, controlmode='Time')
            if res_inv.get('ok'):
                c2, o2, lim2 = _dg_evaluate_checks(
                    res_inv['bus_metrics'], res_inv['line_metrics'], res_inv['source_p_kw'],
                    vmin_pu, vmax_pu, max_loading)
                inv_compare = {
                    'overall': o2,
                    'checks': c2,
                    'limiting_constraint': lim2,
                    'inv_control_mode': 'VOLTVAR',
                }
                if overall == 'fail' and o2 == 'pass':
                    mitigations.append('Enable Volt-VAR InvControl on the DER (IEEE 1547-style Q-V droop).')
                elif overall == 'fail' and o2 == 'fail':
                    mitigations.append('Volt-VAR alone may be insufficient; reduce DER size or add RegControl/CapControl.')

    if overall == 'fail':
        mitigations.append('Reduce proposed DER kW until voltage/thermal limits are satisfied (use hosting capacity search).')
        mitigations.append('Consider feeder RegControl or CapControl near the POC.')
    if not mitigations and overall == 'pass':
        mitigations.append('Proposed interconnection passes screening limits at the selected size.')

    hosting = None
    if run_hc:
        lo, hi = 0.0, max(hc_max_kw, proposed_kw)
        best = 0.0
        iters = 0
        last_lim = None
        while (hi - lo) > hc_tol_kw and iters < 24:
            mid = 0.5 * (lo + hi)
            clean_hc = copy.deepcopy(clean)
            der_hc = _dg_find_der_element(clean_hc, der_id, der_type)
            if der_hc is None:
                break
            _dg_scale_der(der_hc, mid, proposed_kva)
            # Prefer InvControl if it helped
            if inv_compare and inv_compare.get('overall') == 'pass':
                der_hc['inv_control_mode'] = 'VOLTVAR'
                ctrl = 'Time'
            else:
                der_hc['inv_control_mode'] = 'NONE'
                ctrl = 'Static'
            res_hc = _dg_build_and_solve(clean_hc, frequency, controlmode=ctrl)
            iters += 1
            if not res_hc.get('ok') or not res_hc.get('converged'):
                hi = mid
                last_lim = 'Did not converge'
                continue
            _c, o_hc, lim_hc = _dg_evaluate_checks(
                res_hc['bus_metrics'], res_hc['line_metrics'], res_hc['source_p_kw'],
                vmin_pu, vmax_pu, max_loading)
            last_lim = lim_hc
            if o_hc == 'pass':
                best = mid
                lo = mid
            else:
                hi = mid
        hosting = {
            'hosting_capacity_kw': round(best, 2),
            'iterations': iters,
            'search_max_kw': hc_max_kw,
            'tolerance_kw': hc_tol_kw,
            'limiting_constraint_at_upper': last_lim,
        }

    # Restore note about original inv mode
    out = {
        'error': False,
        'summary': {
            'overall': overall,
            'proposed_kw': proposed_kw,
            'der_id': der_id,
            'der_type': der_type,
            'der_name': ' '.join(str(der.get('userFriendlyName') or der.get('name') or der_id).split()),
            'poc_bus_id': poc_bus_id,
            'converged': result_base.get('converged'),
            'limiting_constraint': limiting,
            'original_inv_control_mode': original_inv,
        },
        'checks': checks,
        'invcontrol_compare': inv_compare,
        'mitigations': mitigations,
        'hosting_capacity': hosting,
        'related': {
            'bess_sizing': 'Pandapower BESS sizing study can size storage to POC P/Q targets.',
            'rpc': 'Pandapower Grid Code Compliance (P-Q & U-Q) checks reactive capability envelopes.',
        },
    }
    return json.dumps(out, default=str, separators=(',', ':'))
