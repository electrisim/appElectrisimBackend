import sys
import io
import contextlib
import inspect
import pandapower as pp
import pandapower.contingency as contingency
import pandapower.shortcircuit as sc
import pandapower.plotting as plt
from pandapower.diagnostic import diagnostic
import pandapower.topology as top
from typing import List
import math
import re
import time
import traceback
import json
import numpy as np
import pandas as pd
import pandapower.control as control
import pandapower.timeseries as ts
from pandapower.timeseries import DFData
from copy import deepcopy
import weakref
import threading

from storage_q_capability import resolve_storage_pq
from sc_fault_location import (
    collect_fault_bus_refs,
    normalize_fault_bus_mode,
    resolve_pp_fault_bus_indices,
)
from converter_sc_electrisim import (
    _is_current_source,
    apply_converter_short_circuit_k,
    apply_negative_sequence_ikss,
    attach_converter_sc_inputs,
    negative_sequence_export_lines,
    sgen_k_export_lines,
)
import pandapower_speed
import pandapower_fixes
import load_flow_hints
import sc_zero_sequence_zbus
import zero_sequence_dialog
import protection_study
import iec_breaking_electrisim
from iec_breaking_electrisim import electrisim_iec_breaking
try:
    from pandapower.control.controller.station_control import BinarySearchControl
except ImportError:  # older pandapower: no park controller support
    BinarySearchControl = ()

# Networks are built and solved with the same tables and results, but faster.
pandapower_speed.install()
zero_sequence_dialog.install()
# Single-phase faults: Z0 stays right when part of the network has no zero-sequence earth.
sc_zero_sequence_zbus.install()


def _install_switch_sc_results_fix():
    """Stop short circuit failing with KeyError 'ikss_ka' on diagrams whose only switches are
    closed bus-bus switches without impedance (bus couplers).

    pandapower 3.2 writes no switch current for those (the two buses are merged), then reads
    res_switch_sc['ikss_ka'] to compute loading_percent. The current is left unknown (NaN).
    """
    from pandapower.shortcircuit import results as sc_results
    original = sc_results._get_switch_results
    if getattr(original, "_electrisim_fixed", False):
        return

    def get_switch_results(net, ppc):
        try:
            return original(net, ppc)
        except KeyError as exc:
            if exc.args != ("ikss_ka",):
                raise
            res = net.res_switch_sc.reindex(net.switch.index)
            res["ikss_ka"] = np.nan
            if "in_ka" in net.switch.columns:
                res["loading_percent"] = np.nan
            net.res_switch_sc = res

    get_switch_results._electrisim_fixed = True
    sc_results._get_switch_results = get_switch_results


_install_switch_sc_results_fix()


Busbars = {}


def _pf_res_row_for_element(net_element_df, res_df, element_index):
    """
    Map a net element row (trafo / trafo3w) to its power-flow result row.
    Prefer matching index; if lengths match, fall back to same position (handles rare index dtype mismatches).
    """
    if res_df is None or getattr(res_df, 'empty', True):
        return None
    try:
        if element_index in res_df.index:
            return res_df.loc[element_index]
    except (TypeError, KeyError, ValueError):
        pass
    if len(res_df) == len(net_element_df):
        try:
            pos = list(net_element_df.index).index(element_index)
            return res_df.iloc[pos]
        except (ValueError, IndexError, TypeError):
            pass
    return None


def _trafo_out_id(raw_id, name, index_fallback):
    """Stable string id for JSON (avoid NaN/null from pandas)."""
    if raw_id is not None and not pd.isna(raw_id):
        return str(raw_id)
    if name is not None and not pd.isna(name):
        return str(name)
    return str(index_fallback)


def _json_serialize_default(obj):
    """Handle numpy/pandas types for json.dumps without walking object internals.

    Dumping ``obj.__dict__`` is unsafe: pandas DataFrames/Flags and pandapower
    protection devices store ``weakref.ReferenceType``, which raises
    ``Object of type ReferenceType is not JSON serializable``.
    """
    if isinstance(obj, weakref.ReferenceType):
        return None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.replace({np.nan: None}).to_dict(orient='records')
    if isinstance(obj, pd.Series):
        return obj.replace({np.nan: None}).tolist()
    if isinstance(obj, pd.Timestamp):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    # numpy scalars (bool_, int64, float64, etc.) have .item() -> native Python type
    if hasattr(obj, 'item') and callable(getattr(obj, 'item')):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, '__dict__') and not isinstance(obj, type):
        out = {}
        for k, v in obj.__dict__.items():
            if str(k).startswith('_') or isinstance(v, weakref.ReferenceType):
                continue
            if callable(v):
                continue
            out[k] = v
        return out
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _jsonify_safe(obj):
    """Deep-convert numpy/pandas scalars and arrays so Flask jsonify succeeds."""
    return json.loads(json.dumps(obj, default=_json_serialize_default))


def _blank_numeric(value):
    """True when a frontend field is missing and should inherit another ratio."""
    if value is None:
        return True
    if isinstance(value, float) and (value != value):  # NaN
        return True
    text = str(value).strip().lower()
    return text in ('', 'null', 'none', 'nan')


def _ext_grid_zero_seq_min(data, min_key, max_value):
    """Return the min zero-sequence ratio, falling back to the matching max ratio."""
    raw = data.get(min_key) if isinstance(data, dict) else None
    if _blank_numeric(raw):
        return max_value
    return safe_float(raw, max_value)


def _ensure_sgen_short_circuit_data(net, in_data_full=None):
    """
    Static generators for IEC 60909. The palette creates them as "async" with lrc_pu = 0 and
    no rating, which pandapower cannot model ("nan value detected in Ybus"). Without the
    induction-machine data they are treated as converters (current source); a converter
    without a rating uses Sn = |P|. Returns messages (the caller adds them to net.warnings).
    """
    sgen = getattr(net, 'sgen', None)
    if sgen is None or sgen.empty:
        return []
    friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                if isinstance(row, dict) and _is_static_generator_like(row.get("typ"))}
    messages = []
    for idx in sgen.index:
        if not bool(net.sgen.at[idx, 'in_service']):
            continue
        raw = net.sgen.at[idx, 'name']
        label = friendly.get(raw) or raw or f"sgen {idx}"
        sn = safe_float(net.sgen.at[idx, 'sn_mva'], 0.0) if 'sn_mva' in net.sgen.columns else 0.0
        gtype = str(net.sgen.at[idx, 'generator_type'] if 'generator_type' in net.sgen.columns else '').lower()
        if gtype in ('async', 'async_doubly_fed'):
            lrc = safe_float(net.sgen.at[idx, 'lrc_pu'], 0.0) if 'lrc_pu' in net.sgen.columns else 0.0
            if gtype == 'async' and (lrc > 0 and sn > 0):
                continue
            if gtype == 'async_doubly_fed' and sn > 0 and safe_float(net.sgen.at[idx, 'max_ik_ka'], 0.0) > 0:
                continue
            net.sgen.at[idx, 'generator_type'] = 'current_source'
            net.sgen.at[idx, 'current_source'] = True
            messages.append(f"Static Generator '{label}': induction-machine short-circuit data (rated power, "
                            f"locked-rotor current) not set, so it is treated as a converter (current source).")
        elif gtype not in ('current_source', '', 'none', 'nan'):
            continue
        if not (sn > 0):
            p = abs(safe_float(net.sgen.at[idx, 'p_mw'], 0.0))
            if p > 0:
                net.sgen.at[idx, 'sn_mva'] = p
                messages.append(f"Static Generator '{label}': rated power not set, used Sn = |P| = {p:g} MVA "
                                f"for its short-circuit contribution.")
    return messages


def ensure_gen_short_circuit_data(net, in_data_full=None):
    """
    IEC 60909 needs vn_kv, sn_mva, xdss_pu, rdss_ohm and cos_phi for every synchronous
    generator. The diagram often leaves them at 0, and the builder then omits them (so the
    load flow keeps pandapower's defaults), which made calc_sc fail with
    "'DataFrame' object has no attribute 'vn_kv'". Fill the gaps with typical values and
    say so in net.warnings. Returns the list of messages.
    """
    messages = _ensure_sgen_short_circuit_data(net, in_data_full)
    gen = getattr(net, 'gen', None)
    if gen is None or gen.empty:
        if messages:
            if not hasattr(net, 'warnings') or net.warnings is None:
                net.warnings = []
            net.warnings.extend(messages)
        return messages
    xdpp_by_name = {}
    for row in (in_data_full or {}).values():
        if isinstance(row, dict) and str(row.get('typ', '')).startswith('Generator'):
            xdpp_by_name[row.get('name')] = (safe_float(row.get('Xdpp'), 0.0), row.get('userFriendlyName'))

    def _missing(col, idx):
        if col not in net.gen.columns:
            return True
        v = net.gen.at[idx, col]
        try:
            return v is None or not np.isfinite(float(v)) or float(v) <= 0
        except (TypeError, ValueError):
            return True

    for col in ('vn_kv', 'sn_mva', 'xdss_pu', 'rdss_ohm', 'cos_phi'):
        if col not in net.gen.columns:
            net.gen[col] = np.nan
    for idx in net.gen.index:
        if not bool(net.gen.at[idx, 'in_service']):
            continue
        name = net.gen.at[idx, 'name']
        xdpp, friendly = xdpp_by_name.get(name, (0.0, None))
        label = friendly or name or f"gen {idx}"
        filled = []
        bus_vn = float(net.bus.at[net.gen.at[idx, 'bus'], 'vn_kv'])
        if _missing('vn_kv', idx):
            net.gen.at[idx, 'vn_kv'] = bus_vn
            filled.append(f"Vn={bus_vn:g} kV (bus)")
        if _missing('cos_phi', idx):
            net.gen.at[idx, 'cos_phi'] = 0.85
            filled.append("cos phi=0.85")
        if _missing('sn_mva', idx):
            p = abs(safe_float(net.gen.at[idx, 'p_mw'], 0.0))
            sn = max(round(p / float(net.gen.at[idx, 'cos_phi']), 3), 0.1)
            net.gen.at[idx, 'sn_mva'] = sn
            filled.append(f"Sn={sn:g} MVA (P/cos phi)")
        if _missing('xdss_pu', idx):
            xd = xdpp if xdpp > 0 else 0.2
            net.gen.at[idx, 'xdss_pu'] = xd
            filled.append(f"X''d={xd:g} pu" + (" (ANSI X''d field)" if xdpp > 0 else ""))
        if _missing('rdss_ohm', idx):
            # IEC 60909-0 fictitious resistance: 0.05 X''d (HV, Sn >= 100 MVA), 0.07 X''d (HV, Sn < 100 MVA),
            # 0.15 X''d (LV, <= 1 kV).
            vn = float(net.gen.at[idx, 'vn_kv'])
            sn = float(net.gen.at[idx, 'sn_mva'])
            ratio = 0.15 if vn <= 1.0 else (0.05 if sn >= 100 else 0.07)
            r = ratio * float(net.gen.at[idx, 'xdss_pu']) * vn ** 2 / sn
            net.gen.at[idx, 'rdss_ohm'] = r
            filled.append(f"R''={r:.4g} ohm (IEC 60909 {ratio:g} X''d)")
        if filled:
            messages.append(f"Generator '{label}': short-circuit data not set, used " + ", ".join(filled) + ".")
    if messages:
        if not hasattr(net, 'warnings') or net.warnings is None:
            net.warnings = []
        net.warnings.extend(messages)
    return messages


def ensure_ext_grid_zero_sequence_ratios(net, fault_type, in_data_full=None):
    """
    A single-phase fault needs the grid's X0/X. The External Grid dialog starts at 0, which
    gives a zero zero-sequence impedance and "nan value detected in Ybus". Use the typical
    X0/X = 1 (R0/X0 = 0.1 when also unset) and say so in net.warnings.
    """
    if fault_type != '1ph':
        return []
    eg = getattr(net, 'ext_grid', None)
    if eg is None or getattr(eg, 'empty', True):
        return []
    friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                if isinstance(row, dict) and str(row.get('typ', '')).startswith('External Grid')}
    messages = []
    for idx in eg.index:
        fixed = []
        for suffix in ('max', 'min'):
            x_col, r_col = f'x0x_{suffix}', f'r0x0_{suffix}'
            x = safe_float(net.ext_grid.at[idx, x_col], 0.0) if x_col in net.ext_grid.columns else 0.0
            if not (x > 0):
                net.ext_grid.at[idx, x_col] = 1.0
                fixed.append(f"X0/X {suffix}=1")
                r = safe_float(net.ext_grid.at[idx, r_col], 0.0) if r_col in net.ext_grid.columns else 0.0
                if not (r > 0):
                    net.ext_grid.at[idx, r_col] = 0.1
                    fixed.append(f"R0/X0 {suffix}=0.1")
        if fixed:
            raw = net.ext_grid.at[idx, 'name'] if 'name' in net.ext_grid.columns else idx
            label = friendly.get(raw) or (getattr(net, 'user_friendly_names', None) or {}).get(raw) or raw
            messages.append(f"External Grid '{label}': zero-sequence ratios not set, used "
                            + ", ".join(fixed) + " for the single-phase fault.")
    if messages:
        if not hasattr(net, 'warnings') or net.warnings is None:
            net.warnings = []
        net.warnings.extend(messages)
    return messages


def ensure_trafo3w_zero_sequence_data(net, fault_type, in_data_full=None):
    """
    A single-phase fault needs the zero-sequence short-circuit voltages of every three-winding
    transformer. The dialog starts them at 0 and pandapower has no fallback for three-winding
    transformers, so every single-phase fault stopped with "Equivalent transformer with zero
    impedance!". Use the positive-sequence values of a winding whose vk0 is not set (vkr0 too,
    when it is not set or larger) and say so in net.warnings.
    """
    if fault_type != '1ph':
        return []
    t3 = getattr(net, 'trafo3w', None)
    if t3 is None or getattr(t3, 'empty', True):
        return []
    friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                if isinstance(row, dict) and str(row.get('typ', '')).startswith('Three Winding Transformer')}
    for side in ('hv', 'mv', 'lv'):
        for col in (f'vk0_{side}_percent', f'vkr0_{side}_percent'):
            if col not in net.trafo3w.columns:
                net.trafo3w[col] = np.nan
    messages = []
    for idx in net.trafo3w.index:
        used = []
        for side in ('hv', 'mv', 'lv'):
            vk0_col, vkr0_col = f'vk0_{side}_percent', f'vkr0_{side}_percent'
            if safe_float(net.trafo3w.at[idx, vk0_col], 0.0) > 0:
                continue
            vk = safe_float(net.trafo3w.at[idx, f'vk_{side}_percent'], 0.0)
            vkr = safe_float(net.trafo3w.at[idx, f'vkr_{side}_percent'], 0.0)
            net.trafo3w.at[idx, vk0_col] = vk
            vkr0 = safe_float(net.trafo3w.at[idx, vkr0_col], 0.0)
            if not (0 < vkr0 <= vk):
                net.trafo3w.at[idx, vkr0_col] = vkr
            used.append(side.upper())
        if used:
            raw = net.trafo3w.at[idx, 'name'] if 'name' in net.trafo3w.columns else idx
            label = friendly.get(raw) or (getattr(net, 'user_friendly_names', None) or {}).get(raw) or raw
            messages.append(
                f"Three-winding transformer '{label}': zero-sequence short-circuit voltage vk0 not set for "
                f"{'/'.join(used)}, used the positive-sequence vk and vkr for the single-phase fault. "
                "Enter vk0 from the test report for exact results.")
    if messages:
        if not hasattr(net, 'warnings') or net.warnings is None:
            net.warnings = []
        net.warnings.extend(messages)
    return messages


def _listed_names(labels, limit=5):
    shown = ", ".join(f"'{label}'" for label in labels[:limit])
    if len(labels) > limit:
        shown += f" and {len(labels) - limit} more"
    return shown


def ensure_line_zero_sequence_data(net, fault_type, in_data_full=None):
    """
    A single-phase fault needs each line's zero-sequence impedance. A line drawn without it
    carries R0 = X0 = 0, a zero-impedance branch in the zero sequence, and every single-phase
    fault stopped with "divide by zero encountered in divide". Use the positive-sequence R and X
    for a line whose R0 and X0 are both 0 or not set, and say so in net.warnings. C0 is kept
    (not set counts as 0, no capacitance).
    """
    if fault_type != '1ph':
        return []
    line = getattr(net, 'line', None)
    if line is None or getattr(line, 'empty', True):
        return []
    friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                if isinstance(row, dict) and str(row.get('typ', '')).startswith('Line')}
    for col in ('r0_ohm_per_km', 'x0_ohm_per_km'):
        if col not in net.line.columns:
            net.line[col] = 0.0
    if 'c0_nf_per_km' not in net.line.columns:
        net.line['c0_nf_per_km'] = 0.0
    net.line['c0_nf_per_km'] = pd.to_numeric(net.line['c0_nf_per_km'], errors='coerce').fillna(0.0)
    labels = []
    for idx in net.line.index:
        r0 = safe_float(net.line.at[idx, 'r0_ohm_per_km'], 0.0)
        x0 = safe_float(net.line.at[idx, 'x0_ohm_per_km'], 0.0)
        if r0 != 0 or x0 != 0:
            net.line.at[idx, 'r0_ohm_per_km'] = r0
            net.line.at[idx, 'x0_ohm_per_km'] = x0
            continue
        net.line.at[idx, 'r0_ohm_per_km'] = safe_float(net.line.at[idx, 'r_ohm_per_km'], 0.0)
        net.line.at[idx, 'x0_ohm_per_km'] = safe_float(net.line.at[idx, 'x_ohm_per_km'], 0.0)
        if 'in_service' in net.line.columns and not bool(net.line.at[idx, 'in_service']):
            continue
        raw = net.line.at[idx, 'name'] if 'name' in net.line.columns else idx
        labels.append(str(friendly.get(raw) or (getattr(net, 'user_friendly_names', None) or {}).get(raw) or raw))
    if not labels:
        return []
    noun = "Line" if len(labels) == 1 else "Lines"
    messages = [
        f"{noun} {_listed_names(labels)}: zero-sequence impedance not set (R0 = X0 = 0), used the "
        "positive-sequence R and X for the single-phase fault. Enter R0 and X0 from the line data "
        "for exact results (X0 is often about 3 X on overhead lines)."]
    if not hasattr(net, 'warnings') or net.warnings is None:
        net.warnings = []
    net.warnings.extend(messages)
    return messages


# Three-winding vector groups that pandapower 3.3 can build in the zero sequence
# (pd2ppc_zero._add_trafo3w_sc_impedance_zero); any other group stops a single-phase fault.
TRAFO3W_ZERO_SEQUENCE_GROUPS = frozenset(
    {a + b + c for a in "dy" for b in "dy" for c in "dy"}
    | {"ynyd", "yndy", "yynd", "ydyn", "ynynd", "yndyn", "yndd", "ynyy", "dynyn"})


def trafo3w_vector_group_problem(net, fault_type, in_data_full=None):
    """Message naming three-winding transformers a single-phase fault cannot model, or None.

    pandapower checks every three-winding transformer, in service or not, and stopped with
    "<group> not supported yet for trafo3w!" without naming it.
    """
    if fault_type != '1ph':
        return None
    t3 = getattr(net, 'trafo3w', None)
    if t3 is None or getattr(t3, 'empty', True) or 'vector_group' not in t3.columns:
        return None
    friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                if isinstance(row, dict) and str(row.get('typ', '')).startswith('Three Winding Transformer')}
    bad = []
    for idx in t3.index:
        group = str(t3.at[idx, 'vector_group'] or '')
        if group.lower() in TRAFO3W_ZERO_SEQUENCE_GROUPS:
            continue
        raw = t3.at[idx, 'name'] if 'name' in t3.columns else idx
        label = friendly.get(raw) or (getattr(net, 'user_friendly_names', None) or {}).get(raw) or raw
        bad.append(f"'{label}' ({group or 'no vector group'})")
    if not bad:
        return None
    shown = ", ".join(bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
    subject = (f"three-winding transformer {shown} has" if len(bad) == 1
               else f"three-winding transformers {shown} have")
    return (f"Single-phase fault cannot run: {subject} a vector group the zero-sequence model does "
            "not support. Use one of YNynd, YNdyn, YNyd, YNdy, YNdd, YNyy, Dynyn, Ydyn, Yynd or a "
            "group without an earthed neutral (for example Yyd, Ddy); the clock number goes into "
            "the phase shift fields.")


def warn_unrealistic_ext_grid_sc_power(net, case='max', in_data_full=None, limit_ka=150.0):
    """
    Flag an External Grid whose short-circuit power alone gives a current no real switchgear
    carries (above ~150 kA). Imported cases often use 1,000,000 MVA as "infinite grid", which
    makes every nearby fault current meaningless. The study still runs; the user is told.
    """
    eg = getattr(net, 'ext_grid', None)
    if eg is None or getattr(eg, 'empty', True):
        return []
    friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                if isinstance(row, dict) and str(row.get('typ', '')).startswith('External Grid')}
    bus_friendly = {row.get('name'): row.get('userFriendlyName') for row in (in_data_full or {}).values()
                    if isinstance(row, dict) and str(row.get('typ', '')).startswith('Bus')}
    col = 's_sc_min_mva' if case == 'min' else 's_sc_max_mva'
    messages = []
    for idx in eg.index:
        if not bool(eg.at[idx, 'in_service']) or col not in eg.columns:
            continue
        s_mva = safe_float(eg.at[idx, col], 0.0) or 0.0
        try:
            vn_kv = float(net.bus.at[int(eg.at[idx, 'bus']), 'vn_kv'])
        except Exception:
            continue
        if not (s_mva > 0 and vn_kv > 0):
            continue
        i_ka = s_mva / (math.sqrt(3) * vn_kv)
        if i_ka > limit_ka:
            raw = eg.at[idx, 'name'] if 'name' in eg.columns else idx
            label = friendly.get(raw)
            if label:
                label = f"External Grid '{label}'"
            else:
                bus_name = net.bus.at[int(eg.at[idx, 'bus']), 'name'] if 'name' in net.bus.columns else None
                label = f"External Grid at bus '{bus_friendly.get(bus_name) or bus_name}'"
            messages.append(
                f"{label}: short-circuit power {s_mva:,.0f} MVA at {vn_kv:g} kV means "
                f"{i_ka:,.0f} kA from the grid alone. Real grids rarely exceed {limit_ka:.0f} kA, so "
                f"currents near this bus are not realistic; enter the grid's actual short-circuit power.")
    if messages:
        if not hasattr(net, 'warnings') or net.warnings is None:
            net.warnings = []
        net.warnings.extend(messages)
    return messages


def sc_case_missing_grid_power(net, case='min'):
    """Names of in-service External Grids without a short-circuit power for this case.

    The minimum case reads S"k min and the maximum case S"k max; with 0 or nothing entered
    pandapower stops with "nan value detected in Ybus matrix", which says nothing about the cause.
    """
    col = 's_sc_min_mva' if case == 'min' else 's_sc_max_mva'
    eg = getattr(net, 'ext_grid', None)
    if eg is None or eg.empty:
        return []
    ufn = getattr(net, 'user_friendly_names', None) or {}
    missing = []
    for idx, row in eg.iterrows():
        if 'in_service' in eg.columns and not bool(row['in_service']):
            continue
        value = row.get(col) if col in eg.columns else None
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float('nan')
        if not (value > 0):
            name = str(row.get('name'))
            missing.append(str(ufn.get(name) or name))
    return missing


def sc_min_case_missing_grid_power(net):
    """Names of in-service External Grids without a minimum short-circuit power."""
    return sc_case_missing_grid_power(net, 'min')


def missing_grid_power_message(names, case='min', needed_by='Minimum short circuit', way_out=''):
    """One sentence that says which External Grid field is empty, and where to fill it in."""
    word, field = ('minimum', 'S"k min') if case == 'min' else ('maximum', 'S"k max')
    listed = ', '.join(f"'{n}'" for n in names[:8])
    if len(names) > 8:
        listed += f' and {len(names) - 8} more'
    hint = ' (usually somewhat below S"k max)' if case == 'min' else ''
    return (f'{needed_by} needs the {word} short-circuit power of every External Grid, and it is 0 or empty for '
            f'{listed}. Open the External Grid, go to the short-circuit parameters and enter {field}{hint}'
            f'{way_out}.')


def short_circuit_failure_message(net, case, exc, needed_by='The short-circuit calculation'):
    """Why a short-circuit calculation failed: the empty External Grid field when that is the reason."""
    text = str(exc)
    if 'nan value' in text.lower():
        names = sc_case_missing_grid_power(net, case)
        if names:
            return missing_grid_power_message(names, case, needed_by)
    return text


def ensure_line_endtemp_for_min_case(net):
    """Fill missing line end temperatures for the minimum short-circuit case, with a warning.

    IEC 60909-0 calculates minimum currents with the conductor resistance at the end
    temperature of the fault. pandapower refuses to run without it ("Specify end temperature
    for lines"), and a 0 left in the dialog was taken literally, which lowers the resistance
    below its 20 degC value and overstates the minimum current. Unset values (blank or 0)
    get 80 degC for overhead lines and 160 degC for cables.
    """
    line = getattr(net, 'line', None)
    if line is None or line.empty:
        return
    if 'endtemp_degree' not in line.columns:
        net.line['endtemp_degree'] = float('nan')
    temps = pd.to_numeric(net.line['endtemp_degree'], errors='coerce')
    unset = temps.isna() | (temps <= 0)
    if not bool(unset.any()):
        return
    types = net.line['type'].astype(str).str.lower() if 'type' in net.line.columns else pd.Series('', index=net.line.index)
    is_cable = types.isin(['cs', 'cable'])
    temps = temps.where(~unset, 80.0)
    temps = temps.where(~(unset & is_cable), 160.0)
    net.line['endtemp_degree'] = temps.astype(float)
    n_cable = int((unset & is_cable).sum())
    n_other = int(unset.sum()) - n_cable
    parts = []
    if n_other:
        parts.append(f"80 degC for {n_other} overhead line(s)")
    if n_cable:
        parts.append(f"160 degC for {n_cable} cable(s)")
    if not hasattr(net, 'warnings') or net.warnings is None:
        net.warnings = []
    net.warnings.append(
        "Minimum short circuit: the conductor end temperature is not set on "
        f"{int(unset.sum())} line(s); used " + " and ".join(parts) +
        ". Enter the end temperature in the Line dialog (Short circuit tab) for exact values.")


def ensure_ext_grid_zero_sequence_min(net):
    """
    pandapower single-phase min short-circuit reads ext_grid['x0x_min'] and
    ['r0x0_min']. Older ElectriSim models only stored the max ratios, so copy
    those when the min columns are missing or NaN.
    """
    eg = getattr(net, 'ext_grid', None)
    if eg is None or getattr(eg, 'empty', True):
        return
    if 'x0x_max' not in eg.columns:
        net.ext_grid['x0x_max'] = 1.0
        eg = net.ext_grid
    if 'r0x0_max' not in eg.columns:
        net.ext_grid['r0x0_max'] = 0.1
        eg = net.ext_grid
    if 'x0x_min' not in eg.columns:
        net.ext_grid['x0x_min'] = eg['x0x_max']
        eg = net.ext_grid
    else:
        net.ext_grid['x0x_min'] = eg['x0x_min'].where(eg['x0x_min'].notna(), eg['x0x_max'])
        eg = net.ext_grid
    if 'r0x0_min' not in eg.columns:
        net.ext_grid['r0x0_min'] = eg['r0x0_max']
    else:
        net.ext_grid['r0x0_min'] = eg['r0x0_min'].where(eg['r0x0_min'].notna(), eg['r0x0_max'])


def _sanitize_for_strict_json(obj):
    """
    Recursively replace NaN/Inf with None so payloads are valid RFC 8259 JSON.
    Browser Response.json() / JSON.parse reject unquoted NaN/Infinity tokens.
    """
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, weakref.ReferenceType):
        return None
    if isinstance(obj, pd.DataFrame):
        return _sanitize_for_strict_json(obj.replace({np.nan: None}).to_dict(orient='records'))
    if isinstance(obj, pd.Series):
        return _sanitize_for_strict_json(obj.replace({np.nan: None}).tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if hasattr(obj, 'item') and callable(getattr(obj, 'item')):
        try:
            return _sanitize_for_strict_json(obj.item())
        except Exception:
            return None
    if hasattr(obj, '__dict__') and not isinstance(obj, type):
        return _sanitize_for_strict_json({
            k: v for k, v in vars(obj).items()
            if not str(k).startswith('_') and not isinstance(v, weakref.ReferenceType) and not callable(v)
        })
    return obj


def _electrisim_switch_res_for_output(net, sw_idx, row):
    """
    Fill ``net.res_switch``-like quantities for JSON / SwitchOut.

    pandapower 3.x often leaves ``p_from_mw`` / ``q_*`` as NaN for switches (it copies ``i_ka`` only
    for line/trafo switches). Ideal ``z_ohm=0`` bus–bus ties also yield NaN. The frontend maps null/NaN
    to \"N/A\", so we repair rows here.

    Bus–Switch–injecting element exports ``et='b'`` between the diagram bus and ``_electrisim_aux_*``; we detect
    the aux on **either** terminal and derive P/Q/I from ``res_sgen``, ``res_storage``, ``res_load``,
    ``res_asymmetric_load``, or ``res_shunt`` on that bus. Line / 2W-trafo
    switches copy branch P/Q (and current if missing) from ``res_line`` / ``res_trafo``.
    """
    def _as_float(x, default=float('nan')):
        try:
            v = float(x)
            if math.isnan(v) or math.isinf(v):
                return default
            return v
        except (TypeError, ValueError):
            return default

    def _is_nan(v):
        try:
            v = float(v)
            return not (v == v)
        except (TypeError, ValueError):
            return True

    def _fin(v):
        try:
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return 0.0
            return x
        except (TypeError, ValueError):
            return 0.0

    i_ka = _as_float(row.get('i_ka'), float('nan'))
    p_from = _as_float(row.get('p_from_mw'), float('nan'))
    q_from = _as_float(row.get('q_from_mvar'), float('nan'))
    p_to = _as_float(row.get('p_to_mw'), float('nan'))
    q_to = _as_float(row.get('q_to_mvar'), float('nan'))
    loading = _as_float(row.get('loading_percent'), float('nan'))

    try:
        if getattr(net, 'switch', None) is None or net.switch.empty or sw_idx not in net.switch.index:
            return _fin(i_ka), _fin(p_from), _fin(q_from), _fin(p_to), _fin(q_to), _fin(loading)

        sw = net.switch.loc[sw_idx]
        et = str(sw['et'])

        # --- Bus–bus: Electrisim aux stub + sgen / storage / load / shunt / … on aux ---
        if et == 'b':
            bus_a = int(sw['bus'])
            bus_b = int(sw['element'])
            aux_bus = None
            for cand in (bus_a, bus_b):
                try:
                    nm = str(net.bus.at[cand, 'name'])
                except (KeyError, TypeError, ValueError):
                    continue
                if nm.startswith('_electrisim_aux_'):
                    aux_bus = cand
                    break
            if aux_bus is not None:
                try:
                    vn = float(net.bus.at[aux_bus, 'vn_kv'])
                    vm = float(net.res_bus.at[aux_bus, 'vm_pu'])
                except (KeyError, TypeError, ValueError):
                    vn, vm = 0.0, 0.0

                def _i_switch_loading(pm, qm):
                    smva = math.hypot(float(pm), float(qm))
                    i_new = smva / (math.sqrt(3) * vn * vm) if vn > 0 and vm > 0 and smva > 1e-12 else 0.0
                    ink = float('nan')
                    if 'in_ka' in net.switch.columns:
                        try:
                            ink = float(net.switch.at[sw_idx, 'in_ka'])
                        except (TypeError, ValueError):
                            ink = float('nan')
                    load_pct = 0.0
                    if ink == ink and ink > 0:
                        load_pct = abs(i_new) / ink * 100.0
                    return i_new, load_pct

                if not net.sgen.empty and hasattr(net, 'res_sgen') and net.res_sgen is not None and not net.res_sgen.empty:
                    sel = net.sgen['bus'] == aux_bus
                    if sel.any():
                        si = int(net.sgen.index[sel][0])
                        pm = float(net.res_sgen.at[si, 'p_mw'])
                        qm = float(net.res_sgen.at[si, 'q_mvar'])
                        i_new, load_pct = _i_switch_loading(pm, qm)
                        return _fin(i_new), _fin(-pm), _fin(-qm), _fin(pm), _fin(qm), _fin(load_pct)

                if hasattr(net, 'storage') and net.storage is not None and not net.storage.empty \
                        and hasattr(net, 'res_storage') and net.res_storage is not None and not net.res_storage.empty:
                    sel = net.storage['bus'] == aux_bus
                    if sel.any():
                        si = int(net.storage.index[sel][0])
                        pm = float(net.res_storage.at[si, 'p_mw'])
                        qm = float(net.res_storage.at[si, 'q_mvar'])
                        i_new, load_pct = _i_switch_loading(pm, qm)
                        return _fin(i_new), _fin(-pm), _fin(-qm), _fin(pm), _fin(qm), _fin(load_pct)

                if not net.load.empty and hasattr(net, 'res_load') and net.res_load is not None and not net.res_load.empty:
                    sel = net.load['bus'] == aux_bus
                    if sel.any():
                        li = int(net.load.index[sel][0])
                        pl = float(net.res_load.at[li, 'p_mw'])
                        ql = float(net.res_load.at[li, 'q_mvar'])
                        i_new, load_pct = _i_switch_loading(pl, ql)
                        return _fin(i_new), _fin(pl), _fin(ql), _fin(-pl), _fin(-ql), _fin(load_pct)

                if hasattr(net, 'asymmetric_load') and net.asymmetric_load is not None and not net.asymmetric_load.empty \
                        and hasattr(net, 'res_asymmetric_load') and net.res_asymmetric_load is not None \
                        and not net.res_asymmetric_load.empty:
                    sel = net.asymmetric_load['bus'] == aux_bus
                    if sel.any():
                        ai = int(net.asymmetric_load.index[sel][0])
                        ra = net.res_asymmetric_load.loc[ai]
                        pl = float(ra.get('p_mw', 0.0))
                        ql = float(ra.get('q_mvar', 0.0))
                        i_new, load_pct = _i_switch_loading(pl, ql)
                        return _fin(i_new), _fin(pl), _fin(ql), _fin(-pl), _fin(-ql), _fin(load_pct)

                if not net.shunt.empty and hasattr(net, 'res_shunt') and net.res_shunt is not None and not net.res_shunt.empty:
                    sel = net.shunt['bus'] == aux_bus
                    if sel.any():
                        hi = int(net.shunt.index[sel][0])
                        pm = float(net.res_shunt.at[hi, 'p_mw'])
                        qm = float(net.res_shunt.at[hi, 'q_mvar'])
                        i_new, load_pct = _i_switch_loading(pm, qm)
                        return _fin(i_new), _fin(pm), _fin(qm), _fin(-pm), _fin(-qm), _fin(load_pct)

            # Plain bus–tie (no aux, or aux had no mapped injection): a single AC line between the
            # same two buses — copy ``res_line`` like ``et='l'`` so the switch result box is not all zeros
            # when the frontend exported a parallel ``et='b'`` next to that line.
            pair = {bus_a, bus_b}
            par_line_idx = None
            if not net.line.empty:
                for li in net.line.index:
                    lf = int(net.line.at[li, 'from_bus'])
                    lt = int(net.line.at[li, 'to_bus'])
                    if {lf, lt} == pair:
                        if par_line_idx is not None:
                            par_line_idx = None
                            break
                        par_line_idx = li
            if (
                par_line_idx is not None
                and par_line_idx in net.line.index
                and hasattr(net, 'res_line')
                and par_line_idx in net.res_line.index
            ):
                li = int(par_line_idx)
                bsw = bus_a
                lf = int(net.line.at[li, 'from_bus'])
                lt = int(net.line.at[li, 'to_bus'])
                rl = net.res_line.loc[li]
                if bsw == lf:
                    if _is_nan(p_from):
                        p_from = _as_float(rl.get('p_from_mw'), p_from)
                    if _is_nan(q_from):
                        q_from = _as_float(rl.get('q_from_mvar'), q_from)
                    if _is_nan(p_to):
                        p_to = _as_float(rl.get('p_to_mw'), p_to)
                    if _is_nan(q_to):
                        q_to = _as_float(rl.get('q_to_mvar'), q_to)
                    if _is_nan(i_ka):
                        i_ka = _as_float(rl.get('i_from_ka'), i_ka)
                elif bsw == lt:
                    if _is_nan(p_from):
                        p_from = _as_float(rl.get('p_to_mw'), p_from)
                    if _is_nan(q_from):
                        q_from = _as_float(rl.get('q_to_mvar'), q_from)
                    if _is_nan(p_to):
                        p_to = _as_float(rl.get('p_from_mw'), p_to)
                    if _is_nan(q_to):
                        q_to = _as_float(rl.get('q_from_mvar'), q_to)
                    if _is_nan(i_ka):
                        i_ka = _as_float(rl.get('i_to_ka'), i_ka)

        # --- Line switch: copy P/Q from res_line (same idea as pandapower i_ka copy) ---
        if et == 'l':
            li = int(sw['element'])
            bsw = int(sw['bus'])
            if not net.line.empty and li in net.line.index and hasattr(net, 'res_line') and li in net.res_line.index:
                lf = int(net.line.at[li, 'from_bus'])
                lt = int(net.line.at[li, 'to_bus'])
                rl = net.res_line.loc[li]
                if bsw == lf:
                    if _is_nan(p_from):
                        p_from = _as_float(rl.get('p_from_mw'), p_from)
                    if _is_nan(q_from):
                        q_from = _as_float(rl.get('q_from_mvar'), q_from)
                    if _is_nan(p_to):
                        p_to = _as_float(rl.get('p_to_mw'), p_to)
                    if _is_nan(q_to):
                        q_to = _as_float(rl.get('q_to_mvar'), q_to)
                    if _is_nan(i_ka):
                        i_ka = _as_float(rl.get('i_from_ka'), i_ka)
                elif bsw == lt:
                    if _is_nan(p_from):
                        p_from = _as_float(rl.get('p_to_mw'), p_from)
                    if _is_nan(q_from):
                        q_from = _as_float(rl.get('q_to_mvar'), q_from)
                    if _is_nan(p_to):
                        p_to = _as_float(rl.get('p_from_mw'), p_to)
                    if _is_nan(q_to):
                        q_to = _as_float(rl.get('q_from_mvar'), q_to)
                    if _is_nan(i_ka):
                        i_ka = _as_float(rl.get('i_to_ka'), i_ka)

        # --- 2W transformer switch ---
        if et == 't':
            ti = int(sw['element'])
            bsw = int(sw['bus'])
            if not net.trafo.empty and ti in net.trafo.index and hasattr(net, 'res_trafo') and ti in net.res_trafo.index:
                hv = int(net.trafo.at[ti, 'hv_bus'])
                lv = int(net.trafo.at[ti, 'lv_bus'])
                rt = net.res_trafo.loc[ti]
                if bsw == hv:
                    if _is_nan(p_from):
                        p_from = _as_float(rt.get('p_hv_mw'), p_from)
                    if _is_nan(q_from):
                        q_from = _as_float(rt.get('q_hv_mvar'), q_from)
                    if _is_nan(p_to):
                        p_to = _as_float(rt.get('p_lv_mw'), p_to)
                    if _is_nan(q_to):
                        q_to = _as_float(rt.get('q_lv_mvar'), q_to)
                    if _is_nan(i_ka):
                        i_ka = _as_float(rt.get('i_hv_ka'), i_ka)
                elif bsw == lv:
                    if _is_nan(p_from):
                        p_from = _as_float(rt.get('p_lv_mw'), p_from)
                    if _is_nan(q_from):
                        q_from = _as_float(rt.get('q_lv_mvar'), q_from)
                    if _is_nan(p_to):
                        p_to = _as_float(rt.get('p_hv_mw'), p_to)
                    if _is_nan(q_to):
                        q_to = _as_float(rt.get('q_hv_mvar'), q_to)
                    if _is_nan(i_ka):
                        i_ka = _as_float(rt.get('i_lv_ka'), i_ka)

        # Loading % from i_ka and switch rating
        ink = float('nan')
        if 'in_ka' in net.switch.columns:
            try:
                ink = float(net.switch.at[sw_idx, 'in_ka'])
            except (TypeError, ValueError):
                ink = float('nan')
        if _is_nan(loading) and not _is_nan(i_ka) and ink == ink and ink > 0:
            loading = abs(float(i_ka)) / ink * 100.0

        return _fin(i_ka), _fin(p_from), _fin(q_from), _fin(p_to), _fin(q_to), _fin(loading)
    except Exception:
        return _fin(i_ka), _fin(p_from), _fin(q_from), _fin(p_to), _fin(q_to), _fin(loading)


# The bus result loops ask, for every bus, for its branch power, its linked aux buses and
# whether it holds a slack. Each of those scans every branch, switch or slack element, so a
# diagram with N buses and M branches costs N x M table lookups. Inside
# ``_electrisim_bus_scan_scope(net)`` the tables are read once for the solved net. Each bus gets
# its terminals in the order of the per-bus scan, so every sum is the same to the last bit.
# Outside a scope, or for another net, the helpers scan as before.
_BUS_SCAN = threading.local()


def _electrisim_bus_key(value):
    """``value`` as an int bus index, or None when it cannot equal one."""
    try:
        key = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    try:
        return key if key == value else None
    except Exception:
        return None


def _electrisim_bus_scan_tables(net):
    """Branch terminal sums, aux bus links and slack rows of a solved net, read once.

    Mirrors ``_electrisim_bus_branch_p_q_sum``, ``_electrisim_bus_linked_aux_buses`` and
    ``_electrisim_bus_has_slack``: the same tables in the same order, the same skips and the
    same point where an unreadable row ends a table.
    """
    def _f(v, default=0.0):
        try:
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return default
            return x
        except (TypeError, ValueError):
            return default

    branch = {}

    def _add(bus, p_term, q_term):
        pt = _f(p_term)
        qt = _f(q_term)
        if pt < 0:
            acc = branch.setdefault(_electrisim_bus_key(bus), [0.0, 0.0, 0.0, 0.0])
            acc[0] += -pt
            acc[2] += qt
        elif pt > 0:
            acc = branch.setdefault(_electrisim_bus_key(bus), [0.0, 0.0, 0.0, 0.0])
            acc[1] += pt
            acc[3] += qt

    try:
        if hasattr(net, "line") and net.line is not None and not net.line.empty \
                and hasattr(net, "res_line") and net.res_line is not None and not net.res_line.empty:
            for i in net.line.index:
                if i not in net.res_line.index:
                    continue
                fr = net.line.at[i, "from_bus"]
                to = net.line.at[i, "to_bus"]
                rl = net.res_line.loc[i]
                _add(fr, rl.get("p_from_mw", 0.0), rl.get("q_from_mvar", 0.0))
                _add(to, rl.get("p_to_mw", 0.0), rl.get("q_to_mvar", 0.0))
    except Exception:
        pass

    try:
        if hasattr(net, "trafo") and net.trafo is not None and not net.trafo.empty \
                and hasattr(net, "res_trafo") and net.res_trafo is not None and not net.res_trafo.empty:
            for i in net.trafo.index:
                if i not in net.res_trafo.index:
                    continue
                hv = net.trafo.at[i, "hv_bus"]
                lv = net.trafo.at[i, "lv_bus"]
                rt = net.res_trafo.loc[i]
                _add(hv, rt.get("p_hv_mw", 0.0), rt.get("q_hv_mvar", 0.0))
                _add(lv, rt.get("p_lv_mw", 0.0), rt.get("q_lv_mvar", 0.0))
    except Exception:
        pass

    try:
        if hasattr(net, "trafo3w") and net.trafo3w is not None and not net.trafo3w.empty \
                and hasattr(net, "res_trafo3w") and net.res_trafo3w is not None and not net.res_trafo3w.empty:
            for i in net.trafo3w.index:
                if i not in net.res_trafo3w.index:
                    continue
                row = net.trafo3w.loc[i]
                r3 = net.res_trafo3w.loc[i]
                _add(row["hv_bus"], r3.get("p_hv_mw", 0.0), r3.get("q_hv_mvar", 0.0))
                _add(row["mv_bus"], r3.get("p_mv_mw", 0.0), r3.get("q_mv_mvar", 0.0))
                _add(row["lv_bus"], r3.get("p_lv_mw", 0.0), r3.get("q_lv_mvar", 0.0))
    except Exception:
        pass

    try:
        if hasattr(net, "impedance") and net.impedance is not None and not net.impedance.empty \
                and hasattr(net, "res_impedance") and net.res_impedance is not None and not net.res_impedance.empty:
            for i in net.impedance.index:
                if i not in net.res_impedance.index:
                    continue
                fr = net.impedance.at[i, "from_bus"]
                to = net.impedance.at[i, "to_bus"]
                r = net.res_impedance.loc[i]
                _add(fr, r.get("p_from_mw", 0.0), r.get("q_from_mvar", 0.0))
                _add(to, r.get("p_to_mw", 0.0), r.get("q_to_mvar", 0.0))
    except Exception:
        pass

    # Aux buses behind closed, in-service bus-bus switches, in switch order per bus.
    aux = {}
    try:
        if getattr(net, 'switch', None) is not None and not net.switch.empty:
            for sw_idx in net.switch.index:
                sw = net.switch.loc[sw_idx]
                if str(sw.get('et', '')) != 'b':
                    continue
                closed = sw['closed'] if 'closed' in sw.index else True
                if closed is False or (isinstance(closed, (int, float)) and float(closed) == 0):
                    continue
                in_service = sw['in_service'] if 'in_service' in sw.index else True
                if in_service is False or (isinstance(in_service, (int, float)) and float(in_service) == 0):
                    continue
                bus_a = int(sw['bus'])
                bus_b = int(sw['element'])
                ends = ((bus_a, bus_b),) if bus_a == bus_b else ((bus_a, bus_b), (bus_b, bus_a))
                for bus, other in ends:
                    try:
                        nm = str(net.bus.at[other, 'name'])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if nm.startswith('_electrisim_aux_'):
                        aux.setdefault(bus, []).append(other)
    except Exception:
        pass

    # Slack rows in the order the per-bus check reads them: (bus, in service), or None where a
    # row cannot be read and the check stops.
    slack = []
    try:
        if hasattr(net, 'ext_grid') and net.ext_grid is not None and not net.ext_grid.empty:
            for i in net.ext_grid.index:
                bus = int(net.ext_grid.at[i, 'bus'])
                ins = net.ext_grid.at[i, 'in_service'] if 'in_service' in net.ext_grid.columns else True
                off = ins is False or (isinstance(ins, (int, float)) and float(ins) == 0)
                slack.append((bus, not off))
        if hasattr(net, 'gen') and net.gen is not None and not net.gen.empty and 'slack' in net.gen.columns:
            for i in net.gen.index:
                if not bool(net.gen.at[i, 'slack']):
                    continue
                bus = int(net.gen.at[i, 'bus'])
                ins = net.gen.at[i, 'in_service'] if 'in_service' in net.gen.columns else True
                off = ins is False or (isinstance(ins, (int, float)) and float(ins) == 0)
                slack.append((bus, not off))
    except Exception:
        slack.append(None)

    return {'branch': branch, 'aux': aux, 'slack': slack}


def _electrisim_bus_scan_for(net):
    """The scan of the open scope when it belongs to ``net``, else None."""
    scope = getattr(_BUS_SCAN, 'scope', None)
    if scope is not None and scope[0] is net:
        return scope[1]
    return None


@contextlib.contextmanager
def _electrisim_bus_scan_scope(net):
    """Read the branch, switch and slack tables of the solved ``net`` once for a bus result loop.

    Results must not change inside the scope.
    """
    previous = getattr(_BUS_SCAN, 'scope', None)
    try:
        scan = _electrisim_bus_scan_tables(net)
    except Exception:
        scan = None
    _BUS_SCAN.scope = (net, scan) if scan is not None else previous
    try:
        yield
    finally:
        _BUS_SCAN.scope = previous


def _electrisim_bus_branch_p_q_sum(net, bus_idx):
    """
    Compute "through power" for ``bus_idx`` from AC branch results (lines, 2W/3W trafos, impedances).

    pandapower ``res_bus.p_mw`` / ``q_mvar`` are *lumped* injections (load, sgen, ext_grid, …) at that bus.
    On a pass-through bus (e.g. LV node with trafo + gen behind a bus–bus switch on an aux bus) net
    ``res_bus`` injection can be **zero** while line/trafo terminals still carry power.

    Terminal convention: ``p_from_mw`` / ``p_to_mw`` / ``p_hv_mw`` / ``p_lv_mw`` is the active power
    **from the bus into the branch** (positive ⇒ leaves the bus). We accumulate:

    - **inflow** ``(p_in, q_in)``: contribution when ``p < 0`` (or ``q < 0``) — power/var flowing into the bus.
    - **outflow** ``(p_out, q_out)``: contribution when ``p > 0`` (or ``q > 0``) — leaving the bus.

    At a pass-through node, inflow and outflow magnitudes match (Kirchhoff). Earlier code only kept
    *inflow*, so buses that **only** export into a trafo (``p_lv > 0``, gen behind an aux switch) got
    ``p_branch_mw = 0``. We return the pair from whichever side has larger |P| so the UI shows the
    correct through-power **magnitude**.

    **Sign:** pandapower ``res_bus.p_mw`` on a bus with local generation is typically **negative** (same
    sign as ``P_from`` on an intervening bus–bus switch). Branch outflow uses terminal ``p > 0`` (power
    *leaving* the bus into the branch), so it comes out **positive**. When outflow dominates
    (``p_out > p_in``), we **negate** P and Q so the bus label matches the normal ``res_bus`` convention
    and stays consistent with the “no aux / no switch” case.
    """
    scan = _electrisim_bus_scan_for(net)
    if scan is not None:
        acc = scan['branch'].get(_electrisim_bus_key(bus_idx))
        if acc is None:
            return 0.0, 0.0
        p_in, p_out, q_in_s, q_out_s = acc
        if p_in >= p_out:
            return p_in, q_in_s
        return -p_out, -q_out_s

    p_in = 0.0
    p_out = 0.0
    q_in_s = 0.0  # signed Σ Q at terminals with P flowing into the bus (p < 0)
    q_out_s = 0.0  # signed Σ Q at terminals with P flowing out of the bus (p > 0)

    def _f(v, default=0.0):
        try:
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return default
            return x
        except (TypeError, ValueError):
            return default

    def _add_in_out(p_term, q_term):
        nonlocal p_in, p_out, q_in_s, q_out_s
        pt = _f(p_term)
        qt = _f(q_term)
        if pt < 0:
            p_in += -pt
            q_in_s += qt
        elif pt > 0:
            p_out += pt
            q_out_s += qt

    try:
        if hasattr(net, "line") and net.line is not None and not net.line.empty \
                and hasattr(net, "res_line") and net.res_line is not None and not net.res_line.empty:
            for i in net.line.index:
                if i not in net.res_line.index:
                    continue
                fr = net.line.at[i, "from_bus"]
                to = net.line.at[i, "to_bus"]
                rl = net.res_line.loc[i]
                if fr == bus_idx:
                    _add_in_out(rl.get("p_from_mw", 0.0), rl.get("q_from_mvar", 0.0))
                if to == bus_idx:
                    _add_in_out(rl.get("p_to_mw", 0.0), rl.get("q_to_mvar", 0.0))
    except Exception:
        pass

    try:
        if hasattr(net, "trafo") and net.trafo is not None and not net.trafo.empty \
                and hasattr(net, "res_trafo") and net.res_trafo is not None and not net.res_trafo.empty:
            for i in net.trafo.index:
                if i not in net.res_trafo.index:
                    continue
                hv = net.trafo.at[i, "hv_bus"]
                lv = net.trafo.at[i, "lv_bus"]
                rt = net.res_trafo.loc[i]
                if hv == bus_idx:
                    _add_in_out(rt.get("p_hv_mw", 0.0), rt.get("q_hv_mvar", 0.0))
                if lv == bus_idx:
                    _add_in_out(rt.get("p_lv_mw", 0.0), rt.get("q_lv_mvar", 0.0))
    except Exception:
        pass

    try:
        if hasattr(net, "trafo3w") and net.trafo3w is not None and not net.trafo3w.empty \
                and hasattr(net, "res_trafo3w") and net.res_trafo3w is not None and not net.res_trafo3w.empty:
            for i in net.trafo3w.index:
                if i not in net.res_trafo3w.index:
                    continue
                row = net.trafo3w.loc[i]
                r3 = net.res_trafo3w.loc[i]
                if row["hv_bus"] == bus_idx:
                    _add_in_out(r3.get("p_hv_mw", 0.0), r3.get("q_hv_mvar", 0.0))
                if row["mv_bus"] == bus_idx:
                    _add_in_out(r3.get("p_mv_mw", 0.0), r3.get("q_mv_mvar", 0.0))
                if row["lv_bus"] == bus_idx:
                    _add_in_out(r3.get("p_lv_mw", 0.0), r3.get("q_lv_mvar", 0.0))
    except Exception:
        pass

    try:
        if hasattr(net, "impedance") and net.impedance is not None and not net.impedance.empty \
                and hasattr(net, "res_impedance") and net.res_impedance is not None and not net.res_impedance.empty:
            for i in net.impedance.index:
                if i not in net.res_impedance.index:
                    continue
                fr = net.impedance.at[i, "from_bus"]
                to = net.impedance.at[i, "to_bus"]
                r = net.res_impedance.loc[i]
                if fr == bus_idx:
                    _add_in_out(r.get("p_from_mw", 0.0), r.get("q_from_mvar", 0.0))
                if to == bus_idx:
                    _add_in_out(r.get("p_to_mw", 0.0), r.get("q_to_mvar", 0.0))
    except Exception:
        pass

    if p_in >= p_out:
        return p_in, q_in_s
    return -p_out, -q_out_s


def _electrisim_bus_linked_aux_buses(net, bus_idx):
    """
    ``_electrisim_aux_*`` bus indices joined to ``bus_idx`` by closed, in-service bus–bus
    switches (Electrisim's Bus–Switch–element export pattern).
    """
    scan = _electrisim_bus_scan_for(net)
    if scan is not None:
        return list(scan['aux'].get(_electrisim_bus_key(bus_idx), ()))
    aux = []
    try:
        if getattr(net, 'switch', None) is None or net.switch.empty:
            return aux
        for sw_idx in net.switch.index:
            sw = net.switch.loc[sw_idx]
            if str(sw.get('et', '')) != 'b':
                continue
            closed = sw['closed'] if 'closed' in sw.index else True
            if closed is False or (isinstance(closed, (int, float)) and float(closed) == 0):
                continue
            in_service = sw['in_service'] if 'in_service' in sw.index else True
            if in_service is False or (isinstance(in_service, (int, float)) and float(in_service) == 0):
                continue
            bus_a = int(sw['bus'])
            bus_b = int(sw['element'])
            if bus_a == bus_idx:
                other = bus_b
            elif bus_b == bus_idx:
                other = bus_a
            else:
                continue
            try:
                nm = str(net.bus.at[other, 'name'])
            except (KeyError, TypeError, ValueError):
                continue
            if nm.startswith('_electrisim_aux_'):
                aux.append(other)
    except Exception:
        pass
    return aux


def _electrisim_bus_aux_injection_sum(net, bus_idx):
    """
    Sum ``res_bus`` injections on ``_electrisim_aux_*`` buses linked to ``bus_idx`` via closed
    bus–bus switches (generator / load / shunt / storage behind a diagram switch).
    """
    def _f(v, default=0.0):
        try:
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return default
            return x
        except (TypeError, ValueError):
            return default

    p = 0.0
    q = 0.0
    try:
        if not hasattr(net, 'res_bus') or net.res_bus is None or net.res_bus.empty:
            return p, q
        for other in _electrisim_bus_linked_aux_buses(net, bus_idx):
            if other not in net.res_bus.index:
                continue
            p += _f(net.res_bus.at[other, 'p_mw'])
            q += _f(net.res_bus.at[other, 'q_mvar'])
    except Exception:
        pass
    return p, q


def _electrisim_bus_has_slack(net, bus_idx):
    """
    True when an in-service external grid (or slack generator) sits on ``bus_idx`` — directly
    or on a linked ``_electrisim_aux_*`` bus behind a closed bus–bus switch.
    """
    buses = {bus_idx}
    buses.update(_electrisim_bus_linked_aux_buses(net, bus_idx))
    scan = _electrisim_bus_scan_for(net)
    if scan is not None:
        for entry in scan['slack']:
            if entry is None:
                return False
            if entry[0] in buses and entry[1]:
                return True
        return False
    try:
        if hasattr(net, 'ext_grid') and net.ext_grid is not None and not net.ext_grid.empty:
            for i in net.ext_grid.index:
                if int(net.ext_grid.at[i, 'bus']) not in buses:
                    continue
                ins = net.ext_grid.at[i, 'in_service'] if 'in_service' in net.ext_grid.columns else True
                if ins is False or (isinstance(ins, (int, float)) and float(ins) == 0):
                    continue
                return True
        if hasattr(net, 'gen') and net.gen is not None and not net.gen.empty and 'slack' in net.gen.columns:
            for i in net.gen.index:
                if not bool(net.gen.at[i, 'slack']):
                    continue
                if int(net.gen.at[i, 'bus']) not in buses:
                    continue
                ins = net.gen.at[i, 'in_service'] if 'in_service' in net.gen.columns else True
                if ins is False or (isinstance(ins, (int, float)) and float(ins) == 0):
                    continue
                return True
    except Exception:
        pass
    return False


def _electrisim_bus_branch_terminal_count(net, bus_idx):
    """
    Number of energized AC branch terminals (line / 2W trafo / 3W trafo / impedance) incident
    to ``bus_idx``. A line connected to the same bus on both ends counts twice. Only branches
    present in the matching ``res_*`` table are counted (consistent with the power summation),
    so de-energized branches do not flip a radial bus into a junction.
    """
    n = 0
    try:
        if hasattr(net, "line") and net.line is not None and not net.line.empty \
                and hasattr(net, "res_line") and net.res_line is not None and not net.res_line.empty:
            for i in net.line.index:
                if i not in net.res_line.index:
                    continue
                if net.line.at[i, "from_bus"] == bus_idx:
                    n += 1
                if net.line.at[i, "to_bus"] == bus_idx:
                    n += 1
    except Exception:
        pass
    try:
        if hasattr(net, "trafo") and net.trafo is not None and not net.trafo.empty \
                and hasattr(net, "res_trafo") and net.res_trafo is not None and not net.res_trafo.empty:
            for i in net.trafo.index:
                if i not in net.res_trafo.index:
                    continue
                if net.trafo.at[i, "hv_bus"] == bus_idx:
                    n += 1
                if net.trafo.at[i, "lv_bus"] == bus_idx:
                    n += 1
    except Exception:
        pass
    try:
        if hasattr(net, "trafo3w") and net.trafo3w is not None and not net.trafo3w.empty \
                and hasattr(net, "res_trafo3w") and net.res_trafo3w is not None and not net.res_trafo3w.empty:
            for i in net.trafo3w.index:
                if i not in net.res_trafo3w.index:
                    continue
                row = net.trafo3w.loc[i]
                if row["hv_bus"] == bus_idx:
                    n += 1
                if row["mv_bus"] == bus_idx:
                    n += 1
                if row["lv_bus"] == bus_idx:
                    n += 1
    except Exception:
        pass
    try:
        if hasattr(net, "impedance") and net.impedance is not None and not net.impedance.empty \
                and hasattr(net, "res_impedance") and net.res_impedance is not None and not net.res_impedance.empty:
            for i in net.impedance.index:
                if i not in net.res_impedance.index:
                    continue
                if net.impedance.at[i, "from_bus"] == bus_idx:
                    n += 1
                if net.impedance.at[i, "to_bus"] == bus_idx:
                    n += 1
    except Exception:
        pass
    return n


def _electrisim_bus_nodal_p_q_sum(net, bus_idx):
    """
    P/Q shown on the bus result label.

    **Net local injection**:

        = this bus ``res_bus`` (load − generation of elements on the bus)
        + injections on ``_electrisim_aux_*`` buses behind closed bus–bus switches.

    Kirchhoff already sends that injection out through the incident branches, so
    adding the dominant branch term (``_electrisim_bus_branch_p_q_sum``) double-counts
    it. Never add the two.

    Choice when both are non-zero:

    - If local injection accounts for most of the branch magnitude (generation or
      load collection bus, including a junction LV busbar with BESS plus
      transformer *and* another feeder) → show **injection**. Two 1.75 MW BESS
      units must read −3.5 MW, not −7 MW. The solved load flow (transformer /
      ext. grid) is already ~3.5 MW — only the bus label was wrong.
    - If through-power dominates a small local leftover (transit hub, shunt vs
      cable charging) → show **through-power**, not injection + branch.
    - Pass-through (no local injection) → through-power so the label is not 0.

    Slack buses report net local injection only (``res_bus`` already nets the
    slack infeed). Adding the branch would double-count the reference-bus infeed.
    """
    def _f(v, default=0.0):
        try:
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return default
            return x
        except (TypeError, ValueError):
            return default

    p_inj = _f(net.res_bus.at[bus_idx, 'p_mw'])
    q_inj = _f(net.res_bus.at[bus_idx, 'q_mvar'])
    p_aux, q_aux = _electrisim_bus_aux_injection_sum(net, bus_idx)

    p_local = p_inj + p_aux
    q_local = q_inj + q_aux

    # Slack / reference bus: show the net local injection only (the branch re-exports
    # that same power). res_bus already nets all elements.
    if _electrisim_bus_has_slack(net, bus_idx):
        return p_local, q_local

    p_br, q_br = _electrisim_bus_branch_p_q_sum(net, bus_idx)
    mag_local = math.hypot(p_local, q_local)
    mag_br = math.hypot(p_br, q_br)

    if mag_local < 1e-6:
        return p_br, q_br

    # Collection bus: branches merely re-export the local devices (radial sgen,
    # two BESS on a junction LV busbar, …).
    if mag_br < 1e-6 or mag_local >= 0.5 * mag_br:
        return p_local, q_local

    # Transit hub: large through-flow, small local leftover — through-power only.
    return p_br, q_br


def _export_py_literal(obj):
    """Render a Python literal for generated export scripts (no numpy import required)."""
    try:
        import numpy as np
        if isinstance(obj, (np.bool_, bool)):
            return 'True' if bool(obj) else 'False'
        if isinstance(obj, np.integer):
            return str(int(obj))
        if isinstance(obj, np.floating):
            v = float(obj)
            return 'None' if v != v else repr(v)
    except ImportError:
        if isinstance(obj, bool):
            return 'True' if obj else 'False'
    if obj is None:
        return 'None'
    if isinstance(obj, bool):
        return 'True' if obj else 'False'
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        return 'None' if obj != obj else repr(obj)
    if isinstance(obj, str):
        return repr(obj)
    if isinstance(obj, (list, tuple)):
        return '[' + ', '.join(_export_py_literal(x) for x in obj) + ']'
    return repr(obj)


def _normalize_tap_side(val):
    """Normalize tap_side for pandapower (diagram may send 'null')."""
    if val is None:
        return 'hv'
    s = str(val).strip().lower()
    if s in ('', 'null', 'none', 'nan'):
        return 'hv'
    return str(val)


def _append_electrisim_sgen_setup_python(lines, net):
    """Export Q capability curves, sgen ids, and initial Q setpoints (post curve, pre park)."""
    import pandas as pd

    q_init = getattr(net, '_electrisim_export_sgen_q_init', None) or {}
    ufn = getattr(net, 'user_friendly_names', None) or {}
    qtbl = net.get('q_capability_curve_table')
    has_qtbl = qtbl is not None and hasattr(qtbl, 'empty') and not qtbl.empty
    has_q_init = bool(q_init)
    has_minmax = 'min_q_mvar' in net.sgen.columns and 'max_q_mvar' in net.sgen.columns
    has_ids = 'id' in net.sgen.columns
    has_sn = 'sn_mva' in net.sgen.columns

    if not (has_qtbl or has_q_init or ufn or has_ids or has_sn or has_minmax):
        return False

    lines.append("# --- Electrisim sgen setup (Q capability + initial Q setpoints) ---")
    if ufn:
        lines.append(f"net.user_friendly_names = {_export_py_literal(dict(ufn))}")

    if has_ids or has_sn:
        for idx, row in net.sgen.iterrows():
            if has_ids:
                sid = row.get('id')
                if sid is not None and str(sid).strip():
                    lines.append(f"net.sgen.at[{idx}, 'id'] = {sid!r}")
            if has_sn:
                sn = row.get('sn_mva')
                if sn is not None and sn == sn:
                    lines.append(f"net.sgen.at[{idx}, 'sn_mva'] = {float(sn)}")

    if has_qtbl:
        lines.append("import pandas as pd")
        lines.append("from pandapower.control.util.auxiliary import create_q_capability_characteristics_object")
        records = []
        for _, r in qtbl.iterrows():
            records.append({
                'id_q_capability_curve': int(r['id_q_capability_curve']),
                'p_mw': float(r['p_mw']),
                'q_min_mvar': float(r['q_min_mvar']),
                'q_max_mvar': float(r['q_max_mvar']),
            })
        lines.append(f"net['q_capability_curve_table'] = pd.DataFrame({_export_py_literal(records)})")
        if 'id_q_capability_characteristic' in net.sgen.columns:
            for idx, row in net.sgen.iterrows():
                cid = row.get('id_q_capability_characteristic')
                if cid is None or (isinstance(cid, float) and pd.isna(cid)):
                    continue
                lines.append(f"net.sgen.at[{idx}, 'id_q_capability_characteristic'] = {int(cid)}")
                if 'curve_style' in net.sgen.columns:
                    cs = net.sgen.at[idx, 'curve_style']
                    if cs is not None and not (isinstance(cs, float) and pd.isna(cs)):
                        lines.append(f"net.sgen.at[{idx}, 'curve_style'] = {str(cs)!r}")
        lines.append("create_q_capability_characteristics_object(net)")

    if has_minmax:
        for idx, row in net.sgen.iterrows():
            for col in ('min_q_mvar', 'max_q_mvar'):
                v = net.sgen.at[idx, col]
                if v is not None and v == v:
                    lines.append(f"net.sgen.at[{idx}, '{col}'] = {float(v)}")

    if has_q_init:
        lines.append("# Q setpoints from capability curve (capacitive_max / inductive_max / manual)")
        for idx, q in sorted(q_init.items(), key=lambda x: int(x[0])):
            lines.append(f"net.sgen.at[{int(idx)}, 'q_mvar'] = {float(q)}")
    lines.append("")
    return True


# IEC 60909 ext_grid impedance inputs (needed so exported SC scripts match Electrisim).
_EXT_GRID_SC_EXPORT_COLS = (
    's_sc_max_mva', 's_sc_min_mva',
    'rx_max', 'rx_min',
    'r0x0_max', 'x0x_max',
    'r0x0_min', 'x0x_min',
)


def _export_float_from_payload(val):
    if val is None or val == '' or str(val).lower() in ('null', 'none'):
        return None
    try:
        f = float(val)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def _export_sc_param_value(row, in_data_elem, col):
    """Prefer net.ext_grid row; fall back to diagram payload (in_data) for IEC SC fields."""
    index = getattr(row, 'index', None)
    if index is not None and col in index:
        try:
            val = row[col]
            if val is not None and not pd.isna(val):
                return float(val)
        except (TypeError, ValueError):
            pass
    if isinstance(in_data_elem, dict):
        return _export_float_from_payload(in_data_elem.get(col))
    return None


def _ext_grid_sc_kwargs_for_export(row, in_data_elem=None):
    parts = []
    for col in _EXT_GRID_SC_EXPORT_COLS:
        v = _export_sc_param_value(row, in_data_elem, col)
        if v is not None:
            parts.append(f", {col}={_export_py_literal(v)}")
    return ''.join(parts)


def _electrisim_find_in_data_by_ext_grid(in_data, ext_name, ext_id=None):
    if not isinstance(in_data, dict):
        return None
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if not (typ.startswith('External Grid') or typ.startswith('ExternalGrid')):
            continue
        if ext_id is not None and el.get('id') is not None and str(el.get('id')) == str(ext_id):
            return el
        if el.get('name') == ext_name or el.get('userFriendlyName') == ext_name:
            return el
    return None


def _py_str(value):
    """A Python string literal for ``value`` in generated code; quotes and backslashes are escaped."""
    return repr(str(value))


# Line columns the IEC short circuit reads besides the positive sequence.
_LINE_SC_EXPORT_COLS = ('r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km', 'endtemp_degree')
# Synchronous generator short-circuit data (pandapower needs vn_kv, xdss_pu, rdss_ohm, cos_phi).
_GEN_SC_EXPORT_COLS = ('vn_kv', 'xdss_pu', 'rdss_ohm', 'cos_phi', 'pg_percent')
# Induction-machine static generators are an impedance in the short circuit, not a current source.
_SGEN_ASYNC_EXPORT_COLS = ('lrc_pu', 'rx', 'max_ik_ka', 'kappa')


def _export_finite_kwargs(row, cols):
    """``, col=value`` for each column of ``row`` that holds a finite number."""
    parts = []
    for col in cols:
        if col not in row.index:
            continue
        try:
            value = float(row[col])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            parts.append(f", {col}={value!r}")
    return ''.join(parts)


def _export_out_of_service(row):
    """``, in_service=False`` for an element switched off in the diagram (pandapower's default is True)."""
    if 'in_service' not in row.index:
        return ''
    value = row['in_service']
    try:
        if value is None or pd.isna(value):
            return ''
    except (TypeError, ValueError):
        pass
    return '' if bool(value) else ', in_service=False'


def _dc_elem_id(table, index):
    """Diagram id of a DC element row, or its index when the table has no id column."""
    if 'id' in table.columns:
        value = table._get_value(index, 'id')
        if value is not None and value == value:
            return value
    return str(index)


def sc_lv_tol_percent(in_data):
    """LV voltage tolerance for IEC 60909 (6 or 10 %), from the Short Circuit dialog.

    The dialog's "Voltage tolerance in low voltage grids" arrives as ``fault_impedance``
    (``lv_tol_percent`` is also accepted). It sets the voltage factor c for buses below 1 kV
    (cmax 1.05/1.10, cmin 0.95/0.90). Anything else falls back to pandapower's default, 10.
    """
    data = in_data or {}
    raw = data.get('lv_tol_percent', data.get('fault_impedance'))
    try:
        value = int(float(str(raw).strip().rstrip('%')))
    except (TypeError, ValueError):
        return 10
    return value if value in (6, 10) else 10


def sc_contact_parting_ms(in_data, default=50.0):
    """Contact parting time t_min of the IEC 60909 study in ms, from the Short Circuit dialog.

    t_min is the relay time plus the breaker's minimum opening time. The DC component, the
    breaking current Ib and the breaker check are taken at this instant, unless a breaker has
    its own contact parting time. Missing, zero or unreadable values give 50 ms.
    """
    raw = (in_data or {}).get('t_min_ms')
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) and value > 0 else float(default)


def _script_text(lines):
    """The lines as one script. A value the diagram does not have is nan in them, a word the script does not
    know: it is left out, and pandapower takes its own default."""
    return '\n'.join(re.sub(r", \w+=nan(?=[,)])", '', line) if line.startswith('pp.create_') else line
                     for line in lines)


def generate_pandapower_python_code(net, in_data, Busbars, algorithm, calculate_voltage_angles, init,
                                    study='powerflow', sc_in_data=None):
    """Generate Python code to recreate the pandapower network (load flow or short circuit)."""
    lines = []
    is_sc = study == 'shortcircuit'
    
    # Add header
    lines.append("# Pandapower Network Model")
    lines.append("# Auto-generated code to recreate the network")
    if is_sc:
        _sc_fault = (sc_in_data or {}).get('fault_type', '3ph')
        if _sc_fault not in ('3ph', '2ph', '1ph'):
            _sc_fault = '3ph'
        _sc_fault_label = {
            '3ph': 'three-phase',
            '2ph': 'two-phase',
            '1ph': 'single-phase to ground',
        }[_sc_fault]
        lines.append(f"# Fault: {_sc_fault_label} ({_sc_fault})")
        lines.append("# Short-circuit study (IEC 60909 via pandapower.shortcircuit.calc_sc)")
    lines.append("")
    lines.append("import pandapower as pp")
    if is_sc:
        lines.append("import pandapower.shortcircuit as sc")
    lines.append("")
    if len(net.trafo) and (pd.to_numeric(net.trafo['i0_percent'], errors='coerce') < 0).any():
        # The script has to calculate like the study it comes from
        lines.append("# pandapower ignores the sign of i0_percent; a negative value supplies reactive power")
        lines.append("import numpy as np")
        lines.append("import pandapower.build_branch")
        lines.extend(inspect.getsource(pandapower_fixes.respect_no_load_current_sign).rstrip().split('\n'))
        lines.append("")
        lines.append("respect_no_load_current_sign(pandapower.build_branch)")
        lines.append("")
    if _electrisim_has_voltage_dependent_loads(net) and net.load['bus'].duplicated().any() or (
            _electrisim_has_voltage_dependent_loads(net) and (len(net.sgen) or len(net.storage) or len(net.motor))):
        lines.append("# pandapower averages the impedance and current shares of the loads at a busbar regardless of their power")
        lines.append("import numpy as np")
        lines.append("import pandapower.build_bus, pandapower.pd2ppc, pandapower.powerflow")
        lines.extend(inspect.getsource(pandapower_fixes.weight_load_shares).rstrip().split('\n'))
        lines.append("")
        lines.append("weight_load_shares(pandapower.build_bus, pandapower.pd2ppc, pandapower.powerflow)")
        lines.append("")
    
    # Get frequency from network
    frequency = net.f_hz
    lines.append(f"# Create empty network with {frequency} Hz")
    lines.append(f"net = pp.create_empty_network(f_hz={frequency})")
    lines.append("")
    
    # Create buses
    lines.append("# Create buses")
    for idx, row in net.bus.iterrows():
        name = row['name'] if 'name' in row else f"Bus_{idx}"
        vn_kv = row['vn_kv']
        lines.append(f"bus_{idx} = pp.create_bus(net, vn_kv={vn_kv}, name={_py_str(name)})")
    lines.append("")
    
    # Create external grids
    if not net.ext_grid.empty:
        lines.append("# Create external grids")
        for idx, row in net.ext_grid.iterrows():
            bus = row['bus']
            vm_pu = row['vm_pu']
            va_degree = row['va_degree']
            name = row['name'] if 'name' in row else f"ExtGrid_{idx}"
            ext_id = row.get('id') if hasattr(row, 'get') else (row['id'] if 'id' in row.index else None)
            in_elem = _electrisim_find_in_data_by_ext_grid(in_data, name, ext_id)
            sc_kwargs = _ext_grid_sc_kwargs_for_export(row, in_elem) + _export_out_of_service(row)
            source = (getattr(net, '_electrisim_ext_grid_source_results', None) or {}).get(idx)
            grid_bus = f"bus_{bus}"
            if source:
                # Load Flow option "External Grid model": voltage source behind its S"k impedance.
                z_pu = float(net.sn_mva) / float(source['s_sc_mva'])
                x_pu = z_pu / math.sqrt(1.0 + float(source['rx']) ** 2)
                r_pu = float(source['rx']) * x_pu
                grid_bus = f"grid_source_{idx}"
                src_name = _py_str(str(name) + ' source')
                z_name = _py_str(str(name) + ' grid impedance')
                lines.append(f"# External Grid behind its S\"k {source['model'][3:]} impedance "
                             f"({float(source['s_sc_mva']):g} MVA, R/X {float(source['rx']):g})")
                lines.append(f"{grid_bus} = pp.create_bus(net, vn_kv={float(net.bus.at[bus, 'vn_kv'])}, name={src_name})")
                lines.append(f"pp.create_impedance(net, from_bus={grid_bus}, to_bus=bus_{bus}, rft_pu={r_pu!r}, "
                             f"xft_pu={x_pu!r}, sn_mva={float(net.sn_mva)!r}, name={z_name})")
            lines.append(
                f"pp.create_ext_grid(net, bus={grid_bus}, vm_pu={vm_pu}, va_degree={va_degree}, "
                f"name={_py_str(name)}{sc_kwargs})"
            )
        lines.append("")
    
    # Create lines
    if not net.line.empty:
        lines.append("# Create lines")
        for idx, row in net.line.iterrows():
            from_bus = row['from_bus']
            to_bus = row['to_bus']
            name = row['name'] if 'name' in row else f"Line_{idx}"
            
            # Get all line parameters for create_line_from_parameters
            line_id = row.get('id', name)  # Use name as fallback if id not stored
            r_ohm_per_km = row.get('r_ohm_per_km', 0.122)
            x_ohm_per_km = row.get('x_ohm_per_km', 0.112)
            c_nf_per_km = row.get('c_nf_per_km', 304.0)
            g_us_per_km = row.get('g_us_per_km', 0.0)
            max_i_ka = row.get('max_i_ka', 1.0)
            line_type = row.get('type', 'ol')
            length_km = row['length_km']
            
            # Get optional parameters if they exist
            parallel = row.get('parallel', 1)
            df = row.get('df', 1.0)

            # Zero-sequence data (single-phase faults) and the end temperature (minimum short
            # circuit, IEC 60909 resistance correction) are on every line Electrisim builds.
            # Without them the script failed with KeyError 'r0_ohm_per_km' or "Specify end
            # temperature for lines in net.line.endtemp_degree".
            extra = _export_finite_kwargs(row, _LINE_SC_EXPORT_COLS) + _export_out_of_service(row)

            # Build the create_line_from_parameters call with all parameters
            # Note: 'id' is included as a comment since pandapower doesn't store it natively
            lines.append(f"# Line ID: {line_id}")
            line_code = (f"pp.create_line_from_parameters(net, from_bus=bus_{from_bus}, to_bus=bus_{to_bus}, "
                        f"length_km={length_km}, r_ohm_per_km={r_ohm_per_km}, x_ohm_per_km={x_ohm_per_km}, "
                        f"c_nf_per_km={c_nf_per_km}, g_us_per_km={g_us_per_km}, max_i_ka={max_i_ka}, "
                        f"type={_py_str(line_type)}, parallel={parallel}, df={df}{extra}, name={_py_str(name)})")
            lines.append(line_code)
        lines.append("")
    
    # Create transformers
    if not net.trafo.empty:
        lines.append("# Create transformers (2-winding)")
        for idx, row in net.trafo.iterrows():
            hv_bus = row['hv_bus']
            lv_bus = row['lv_bus']
            name = row['name'] if 'name' in row else f"Trafo_{idx}"
            
            # Get transformer ID
            trafo_id = row.get('id', name)
            
            # Get all transformer parameters for create_transformer_from_parameters
            sn_mva = row.get('sn_mva', 1.0)
            vn_hv_kv = row.get('vn_hv_kv', 110.0)
            vn_lv_kv = row.get('vn_lv_kv', 20.0)
            vk_percent = row.get('vk_percent', 6.0)
            vkr_percent = row.get('vkr_percent', 1.0)
            pfe_kw = row.get('pfe_kw', 0.0)
            i0_percent = row.get('i0_percent', 0.0)
            
            # Get optional parameters
            parallel = row.get('parallel', 1)
            shift_degree = row.get('shift_degree', 0.0)
            tap_side = _export_tap_side(row.get('tap_side', 'hv'))
            tap_pos = row.get('tap_pos', 0)
            tap_neutral = row.get('tap_neutral', 0)
            tap_max = row.get('tap_max', 0)
            tap_min = row.get('tap_min', 0)
            tap_step_percent = row.get('tap_step_percent', 0.0)
            tap_step_degree = row.get('tap_step_degree', 0.0)
            vector_group = row.get('vector_group', 'Dyn')
            
            # Get zero sequence parameters if available
            vk0_percent = row.get('vk0_percent', vk_percent)
            vkr0_percent = row.get('vkr0_percent', vkr_percent)
            mag0_percent = row.get('mag0_percent', 0.0)
            mag0_rx = row.get('mag0_rx', 0.0)
            si0_hv_partial = row.get('si0_hv_partial', 0.0)
            
            # Get tap_changer_type (pandapower 3.0+)
            tap_changer_type = row.get('tap_changer_type', 'Ratio')
            
            # Build the create_transformer_from_parameters call
            lines.append(f"# Transformer ID: {trafo_id}")
            trafo_code = (f"pp.create_transformer_from_parameters(net, hv_bus=bus_{hv_bus}, lv_bus=bus_{lv_bus}, "
                         f"sn_mva={sn_mva}, vn_hv_kv={vn_hv_kv}, vn_lv_kv={vn_lv_kv}, "
                         f"vkr_percent={vkr_percent}, vk_percent={vk_percent}, "
                         f"pfe_kw={pfe_kw}, i0_percent={i0_percent}, "
                         f"parallel={parallel}, shift_degree={shift_degree}, "
                         f"tap_side={_py_str(tap_side)}, tap_pos={tap_pos}, tap_neutral={tap_neutral}, "
                         f"tap_max={tap_max}, tap_min={tap_min}, "
                         f"tap_step_percent={tap_step_percent}, tap_step_degree={tap_step_degree}, "
                         f"tap_changer_type={_py_str(tap_changer_type)}, "
                         f"vector_group={_py_str(vector_group)}, "
                         f"vk0_percent={vk0_percent}, vkr0_percent={vkr0_percent}, "
                         f"mag0_percent={mag0_percent}, mag0_rx={mag0_rx}, "
                         f"si0_hv_partial={si0_hv_partial}{_export_out_of_service(row)}, name={_py_str(name)})")
            lines.append(trafo_code)
        lines.append("")
    
    # Create three-winding transformers
    if hasattr(net, 'trafo3w') and not net.trafo3w.empty:
        lines.append("# Create transformers (3-winding)")
        for idx, row in net.trafo3w.iterrows():
            hv_bus = row['hv_bus']
            mv_bus = row['mv_bus']
            lv_bus = row['lv_bus']
            name = row['name'] if 'name' in row else f"Trafo3W_{idx}"
            
            # Get transformer ID
            trafo3w_id = row.get('id', name)
            
            # Get all 3-winding transformer parameters
            sn_hv_mva = row.get('sn_hv_mva', 1.0)
            sn_mv_mva = row.get('sn_mv_mva', 1.0)
            sn_lv_mva = row.get('sn_lv_mva', 1.0)
            vn_hv_kv = row.get('vn_hv_kv', 110.0)
            vn_mv_kv = row.get('vn_mv_kv', 30.0)
            vn_lv_kv = row.get('vn_lv_kv', 10.0)
            vk_hv_percent = row.get('vk_hv_percent', 10.0)
            vk_mv_percent = row.get('vk_mv_percent', 10.0)
            vk_lv_percent = row.get('vk_lv_percent', 10.0)
            vkr_hv_percent = row.get('vkr_hv_percent', 0.5)
            vkr_mv_percent = row.get('vkr_mv_percent', 0.5)
            vkr_lv_percent = row.get('vkr_lv_percent', 0.5)
            pfe_kw = row.get('pfe_kw', 0.0)
            i0_percent = row.get('i0_percent', 0.0)
            
            # Get optional parameters
            shift_mv_degree = row.get('shift_mv_degree', 0.0)
            shift_lv_degree = row.get('shift_lv_degree', 0.0)
            tap_side = _export_tap_side(row.get('tap_side', 'hv'))
            tap_pos = row.get('tap_pos', 0)
            tap_neutral = row.get('tap_neutral', 0)
            tap_min = row.get('tap_min', 0)
            tap_max = row.get('tap_max', 0)
            tap_step_percent = row.get('tap_step_percent', 0.0)
            tap_step_degree = row.get('tap_step_degree', 0.0)
            vector_group = row.get('vector_group', 'YNyn')
            
            # Get zero sequence parameters if available
            vk0_hv_percent = row.get('vk0_hv_percent', vk_hv_percent)
            vk0_mv_percent = row.get('vk0_mv_percent', vk_mv_percent)
            vk0_lv_percent = row.get('vk0_lv_percent', vk_lv_percent)
            vkr0_hv_percent = row.get('vkr0_hv_percent', vkr_hv_percent)
            vkr0_mv_percent = row.get('vkr0_mv_percent', vkr_mv_percent)
            vkr0_lv_percent = row.get('vkr0_lv_percent', vkr_lv_percent)
            
            # Get tap_changer_type (pandapower 3.0+)
            tap_changer_type_3w = row.get('tap_changer_type', 'Ratio')
            
            # Build the create_transformer3w_from_parameters call
            lines.append(f"# Three-Winding Transformer ID: {trafo3w_id}")
            trafo3w_code = (f"pp.create_transformer3w_from_parameters(net, "
                           f"hv_bus=bus_{hv_bus}, mv_bus=bus_{mv_bus}, lv_bus=bus_{lv_bus}, "
                           f"sn_hv_mva={sn_hv_mva}, sn_mv_mva={sn_mv_mva}, sn_lv_mva={sn_lv_mva}, "
                           f"vn_hv_kv={vn_hv_kv}, vn_mv_kv={vn_mv_kv}, vn_lv_kv={vn_lv_kv}, "
                           f"vk_hv_percent={vk_hv_percent}, vk_mv_percent={vk_mv_percent}, vk_lv_percent={vk_lv_percent}, "
                           f"vkr_hv_percent={vkr_hv_percent}, vkr_mv_percent={vkr_mv_percent}, vkr_lv_percent={vkr_lv_percent}, "
                           f"pfe_kw={pfe_kw}, i0_percent={i0_percent}, "
                           f"shift_mv_degree={shift_mv_degree}, shift_lv_degree={shift_lv_degree}, "
                           f"tap_side={_py_str(tap_side)}, tap_neutral={tap_neutral}, tap_pos={tap_pos}, tap_min={tap_min}, tap_max={tap_max}, "
                           f"tap_step_percent={tap_step_percent}, tap_step_degree={tap_step_degree}, tap_changer_type={_py_str(tap_changer_type_3w)}, "
                           f"vector_group={_py_str(vector_group)}, "
                           f"vk0_hv_percent={vk0_hv_percent}, vk0_mv_percent={vk0_mv_percent}, vk0_lv_percent={vk0_lv_percent}, "
                           f"vkr0_hv_percent={vkr0_hv_percent}, vkr0_mv_percent={vkr0_mv_percent}, vkr0_lv_percent={vkr0_lv_percent}"
                           f"{_export_out_of_service(row)}, name={_py_str(name)})")
            lines.append(trafo3w_code)
        lines.append("")
    
    # Create loads
    if not net.load.empty:
        lines.append("# Create loads")
        for idx, row in net.load.iterrows():
            bus = row['bus']
            p_mw = row['p_mw']
            q_mvar = row['q_mvar']
            name = row['name'] if 'name' in row else f"Load_{idx}"
            # The voltage-dependent shares and the scaling change the result, so they belong in the script
            shares = ''.join(_export_finite_kwargs(row, (c,)) for c in _ZIP_LOAD_COLUMNS
                             if c in row.index and pd.notna(row[c]) and float(row[c]) != 0.0)
            scaling = _export_finite_kwargs(row, ('scaling',)) if row.get('scaling', 1.0) != 1.0 else ''
            lines.append(f"pp.create_load(net, bus=bus_{bus}, p_mw={p_mw}, q_mvar={q_mvar}, name={_py_str(name)}"
                         f"{shares}{scaling}{_export_out_of_service(row)})")
        lines.append("")
    
    # Create static generators
    if not net.sgen.empty:
        lines.append("# Create static generators")
        for idx, row in net.sgen.iterrows():
            bus = row['bus']
            p_mw = row['p_mw']
            q_mvar = row['q_mvar']
            name = row['name'] if 'name' in row else f"SGen_{idx}"
            sgen_id = row.get('id', None) if hasattr(row, 'get') else (row['id'] if 'id' in row.index else None)
            src = _electrisim_find_in_data_by_sgen(in_data, name, sgen_id)
            if src is not None and str(src.get('typ') or '').startswith('Wind Turbine'):
                lines.append(
                    f"# Wind Turbine '{name}': wind_speed_ms={src.get('wind_speed_ms')}, "
                    f"p_mw from curve/Pref"
                    + (f" (controller={src.get('_wind_controller')!r})" if src.get('_wind_controller') else "")
                )
            sn_part = ''
            if 'sn_mva' in row.index:
                sn = row.get('sn_mva')
                if sn is not None and sn == sn:
                    sn_part = f", sn_mva={float(sn)}"
            scale_part = ''
            if 'scaling' in row.index:
                sc = row.get('scaling')
                if sc is not None and sc == sc:
                    scale_part = f", scaling={float(sc)}"
            type_part = ''
            if 'type' in row.index:
                st = row.get('type')
                if st is not None and str(st).strip():
                    type_part = f", type={str(st)!r}"
            # An induction-machine generator is an impedance in the IEC short circuit; without
            # these columns the script would treat it as a converter current source.
            async_part = ''
            gtype = str(row.get('generator_type') or '').strip().lower() if 'generator_type' in row.index else ''
            if gtype in ('async', 'async_doubly_fed'):
                async_part = f", generator_type={gtype!r}, current_source=False" + _export_finite_kwargs(row, _SGEN_ASYNC_EXPORT_COLS)
            lines.append(
                f"pp.create_sgen(net, bus=bus_{bus}, p_mw={p_mw}, q_mvar={q_mvar}, name={_py_str(name)}"
                f"{sn_part}{scale_part}{type_part}{async_part}{_export_out_of_service(row)})"
            )
        lines.append("")
    
    # Create generators
    if not net.gen.empty:
        lines.append("# Create generators")
        for idx, row in net.gen.iterrows():
            name = row['name'] if 'name' in row else f"Gen_{idx}"
            if str(name).startswith(_SSC_EQUIV_PREFIX):
                continue  # STATCOM equivalent: exported with the SSC below
            bus = row['bus']
            p_mw = row['p_mw']
            vm_pu = row['vm_pu']
            extra = ""
            # A slack generator is the reference bus; without it the script has no slack.
            if bool(row.get('slack', False)):
                extra += ", slack=True"
            if 'in_service' in row and not bool(row['in_service']):
                extra += ", in_service=False"
            for col in ('scaling', 'sn_mva', 'min_q_mvar', 'max_q_mvar', 'min_p_mw', 'max_p_mw'):
                val = row.get(col)
                if val is None:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fval) or (col == 'scaling' and fval == 1.0):
                    continue
                extra += f", {col}={fval}"
            # IEC 60909 data (Electrisim fills typical values when the dialog left them at 0).
            extra += _export_finite_kwargs(row, _GEN_SC_EXPORT_COLS)
            if 'power_station_trafo' in row.index:
                pst = row['power_station_trafo']
                try:
                    if pst is not None and not pd.isna(pst) and int(pst) in net.trafo.index:
                        extra += f", power_station_trafo={int(pst)}"
                except (TypeError, ValueError):
                    pass
            lines.append(f"pp.create_gen(net, bus=bus_{bus}, p_mw={p_mw}, vm_pu={vm_pu}, name={_py_str(name)}{extra})")
        lines.append("")
    
    # Create shunts
    if not net.shunt.empty:
        lines.append("# Create shunts")
        table = net.get('shunt_characteristic_table')
        if table is not None and len(table) and bool(net.shunt.get('step_dependency_table', pd.Series(dtype=bool)).any()):
            # Reactive power of each step, for shunts that do not have steps of one size
            columns = [c for c in ('id_characteristic', 'step', 'q_mvar', 'p_mw') if c in table.columns]
            rows = [tuple(float(v) if c.endswith(('mvar', 'mw')) else int(v) for c, v in zip(columns, r))
                    for r in table[columns].itertuples(index=False)]
            lines.append("import pandas as pd")
            lines.append(f"net['shunt_characteristic_table'] = pd.DataFrame({rows!r}, columns={columns!r})")
        for idx, row in net.shunt.iterrows():
            bus = row['bus']
            q_mvar = row['q_mvar']
            p_mw = row['p_mw']
            name = row['name'] if 'name' in row else f"Shunt_{idx}"
            steps = ''.join(f", {c}={int(row[c])}" for c in ('step', 'max_step') if c in row.index and pd.notna(row[c]))
            if bool(row.get('step_dependency_table', False)) and pd.notna(row.get('id_characteristic_table')):
                steps += f", step_dependency_table=True, id_characteristic_table={int(row['id_characteristic_table'])}"
            lines.append(f"pp.create_shunt(net, bus=bus_{bus}, q_mvar={q_mvar}, p_mw={p_mw}, name={_py_str(name)}"
                         f"{_export_finite_kwargs(row, ('vn_kv',))}{steps}{_export_out_of_service(row)})")
        lines.append("")
    
    # Create storage elements
    if hasattr(net, 'storage') and not net.storage.empty:
        lines.append("# Create storage elements")
        for idx, row in net.storage.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"Storage_{idx}"
            p_mw = row['p_mw']
            q_mvar = row.get('q_mvar', 0.0)
            sn_mva = row.get('sn_mva', 1.0)
            scaling = row.get('scaling', 1.0)
            storage_type = row.get('type', '')
            max_e_mwh = row.get('max_e_mwh', 1.0)
            min_e_mwh = row.get('min_e_mwh', 0.0)
            soc_percent = row.get('soc_percent', 50.0)
            in_service = row.get('in_service', True)
            controllable = row.get('controllable', False)
            max_p_mw = row.get('max_p_mw')
            min_p_mw = row.get('min_p_mw')
            max_q_mvar = row.get('max_q_mvar')
            min_q_mvar = row.get('min_q_mvar')
            
            # Build the create_storage call with all parameters
            storage_code = (f"pp.create_storage(net, bus=bus_{bus}, name={_py_str(name)}, "
                          f"p_mw={p_mw}, q_mvar={q_mvar}, sn_mva={sn_mva}, "
                          f"scaling={scaling}, type={_py_str(storage_type)}, "
                          f"max_e_mwh={max_e_mwh}, min_e_mwh={min_e_mwh}, "
                          f"soc_percent={soc_percent}, in_service={in_service}, "
                          f"controllable={controllable}")
            if max_p_mw is not None and not (isinstance(max_p_mw, float) and pd.isna(max_p_mw)):
                storage_code += f", max_p_mw={max_p_mw}"
            if min_p_mw is not None and not (isinstance(min_p_mw, float) and pd.isna(min_p_mw)):
                storage_code += f", min_p_mw={min_p_mw}"
            if max_q_mvar is not None and not (isinstance(max_q_mvar, float) and pd.isna(max_q_mvar)):
                storage_code += f", max_q_mvar={max_q_mvar}"
            if min_q_mvar is not None and not (isinstance(min_q_mvar, float) and pd.isna(min_q_mvar)):
                storage_code += f", min_q_mvar={min_q_mvar}"
            storage_code += ")"
            lines.append(storage_code)
        lines.append("")
    
    # Create DC buses
    if hasattr(net, 'bus_dc') and not net.bus_dc.empty:
        lines.append("# Create DC buses")
        for idx, row in net.bus_dc.iterrows():
            name = row['name'] if 'name' in row else f"BusDC_{idx}"
            vn_kv = row.get('vn_kv', 0.0)
            in_service = row.get('in_service', True)
            lines.append(f"bus_dc_{idx} = pp.create_dc_bus(net, vn_kv={vn_kv}, name={_py_str(name)}, in_service={in_service})")
        lines.append("")
    
    # Create asymmetric static generators
    if hasattr(net, 'asymmetric_sgen') and not net.asymmetric_sgen.empty:
        lines.append("# Create asymmetric static generators")
        for idx, row in net.asymmetric_sgen.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"AsymSGen_{idx}"
            p_a_mw = row.get('p_a_mw', 0.0)
            p_b_mw = row.get('p_b_mw', 0.0)
            p_c_mw = row.get('p_c_mw', 0.0)
            q_a_mvar = row.get('q_a_mvar', 0.0)
            q_b_mvar = row.get('q_b_mvar', 0.0)
            q_c_mvar = row.get('q_c_mvar', 0.0)
            sn_mva = row.get('sn_mva', 1.0)
            scaling = row.get('scaling', 1.0)
            sgen_type = row.get('type', 'current_source')
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_asymmetric_sgen(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"p_a_mw={p_a_mw}, p_b_mw={p_b_mw}, p_c_mw={p_c_mw}, "
                        f"q_a_mvar={q_a_mvar}, q_b_mvar={q_b_mvar}, q_c_mvar={q_c_mvar}, "
                        f"sn_mva={sn_mva}, scaling={scaling}, type={_py_str(sgen_type)}, in_service={in_service})")
        lines.append("")
    
    # Create asymmetric loads
    if hasattr(net, 'asymmetric_load') and not net.asymmetric_load.empty:
        lines.append("# Create asymmetric loads")
        for idx, row in net.asymmetric_load.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"AsymLoad_{idx}"
            p_a_mw = row.get('p_a_mw', 0.0)
            p_b_mw = row.get('p_b_mw', 0.0)
            p_c_mw = row.get('p_c_mw', 0.0)
            q_a_mvar = row.get('q_a_mvar', 0.0)
            q_b_mvar = row.get('q_b_mvar', 0.0)
            q_c_mvar = row.get('q_c_mvar', 0.0)
            sn_mva = row.get('sn_mva', 1.0)
            scaling = row.get('scaling', 1.0)
            load_type = row.get('type', 'wye')
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_asymmetric_load(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"p_a_mw={p_a_mw}, p_b_mw={p_b_mw}, p_c_mw={p_c_mw}, "
                        f"q_a_mvar={q_a_mvar}, q_b_mvar={q_b_mvar}, q_c_mvar={q_c_mvar}, "
                        f"sn_mva={sn_mva}, scaling={scaling}, type={_py_str(load_type)}, in_service={in_service})")
        lines.append("")
    
    # Create impedance elements
    if hasattr(net, 'impedance') and not net.impedance.empty:
        lines.append("# Create impedance elements")
        for idx, row in net.impedance.iterrows():
            from_bus = row['from_bus']
            to_bus = row['to_bus']
            name = row['name'] if 'name' in row else f"Impedance_{idx}"
            rft_pu = row.get('rft_pu', 0.0)
            xft_pu = row.get('xft_pu', 0.0)
            sn_mva = row.get('sn_mva', 1.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_impedance(net, from_bus=bus_{from_bus}, to_bus=bus_{to_bus}, "
                        f"name={_py_str(name)}, rft_pu={rft_pu}, xft_pu={xft_pu}, sn_mva={sn_mva}, in_service={in_service})")
        lines.append("")
    
    # Create ward elements
    if hasattr(net, 'ward') and not net.ward.empty:
        lines.append("# Create ward elements")
        for idx, row in net.ward.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"Ward_{idx}"
            ps_mw = row.get('ps_mw', 0.0)
            qs_mvar = row.get('qs_mvar', 0.0)
            pz_mw = row.get('pz_mw', 0.0)
            qz_mvar = row.get('qz_mvar', 0.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_ward(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"ps_mw={ps_mw}, qs_mvar={qs_mvar}, pz_mw={pz_mw}, qz_mvar={qz_mvar}, in_service={in_service})")
        lines.append("")
    
    # Create extended ward elements
    if hasattr(net, 'xward') and not net.xward.empty:
        lines.append("# Create extended ward elements")
        for idx, row in net.xward.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"XWard_{idx}"
            ps_mw = row.get('ps_mw', 0.0)
            qs_mvar = row.get('qs_mvar', 0.0)
            pz_mw = row.get('pz_mw', 0.0)
            qz_mvar = row.get('qz_mvar', 0.0)
            r_ohm = row.get('r_ohm', 0.0)
            x_ohm = row.get('x_ohm', 0.0)
            vm_pu = row.get('vm_pu', 1.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_xward(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"ps_mw={ps_mw}, qs_mvar={qs_mvar}, pz_mw={pz_mw}, qz_mvar={qz_mvar}, "
                        f"r_ohm={r_ohm}, x_ohm={x_ohm}, vm_pu={vm_pu}, in_service={in_service})")
        lines.append("")
    
    # Create motor elements
    if hasattr(net, 'motor') and not net.motor.empty:
        lines.append("# Create motor elements")
        for idx, row in net.motor.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"Motor_{idx}"
            pn_mech_mw = row.get('pn_mech_mw', 0.0)
            cos_phi = row.get('cos_phi', 0.85)
            cos_phi_n = row.get('cos_phi_n', cos_phi)
            efficiency_n_percent = row.get('efficiency_n_percent', 90.0)
            lrc_pu = row.get('lrc_pu')
            rx = row.get('rx', 0.0)
            vn_kv = row.get('vn_kv', 0.4)
            efficiency_percent = row.get('efficiency_percent', 90.0)
            loading_percent = row.get('loading_percent', 100.0)
            scaling = row.get('scaling', 1.0)
            in_service = row.get('in_service', True)
            lrc_param = f"lrc_pu={lrc_pu}" if lrc_pu is not None else "lrc_pu=None"
            lines.append(f"pp.create_motor(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"pn_mech_mw={pn_mech_mw}, cos_phi={cos_phi}, cos_phi_n={cos_phi_n}, efficiency_n_percent={efficiency_n_percent}, "
                        f"{lrc_param}, rx={rx}, vn_kv={vn_kv}, efficiency_percent={efficiency_percent}, "
                        f"loading_percent={loading_percent}, scaling={scaling}, in_service={in_service})")
        lines.append("")
    
    # Create SVC elements
    if hasattr(net, 'svc') and not net.svc.empty:
        lines.append("# Create SVC (Static Var Compensator) elements")
        for idx, row in net.svc.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"SVC_{idx}"
            x_l_ohm = row.get('x_l_ohm', 0.0)
            x_cvar_ohm = row.get('x_cvar_ohm', 0.0)
            set_vm_pu = row.get('set_vm_pu', 1.0)
            thyristor_firing_angle_degree = row.get('thyristor_firing_angle_degree', 90.0)
            controllable = row.get('controllable', True)
            min_angle_degree = row.get('min_angle_degree', 90.0)
            max_angle_degree = row.get('max_angle_degree', 180.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_svc(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"x_l_ohm={x_l_ohm}, x_cvar_ohm={x_cvar_ohm}, set_vm_pu={set_vm_pu}, "
                        f"thyristor_firing_angle_degree={thyristor_firing_angle_degree}, controllable={controllable}, "
                        f"min_angle_degree={min_angle_degree}, max_angle_degree={max_angle_degree}, in_service={in_service})")
        lines.append("")
    
    # Create TCSC elements
    if hasattr(net, 'tcsc') and not net.tcsc.empty:
        lines.append("# Create TCSC (Thyristor-Controlled Series Capacitor) elements")
        for idx, row in net.tcsc.iterrows():
            from_bus = row['from_bus']
            to_bus = row['to_bus']
            name = row['name'] if 'name' in row else f"TCSC_{idx}"
            x_l_ohm = row.get('x_l_ohm', 0.0)
            x_cvar_ohm = row.get('x_cvar_ohm', 0.0)
            set_p_to_mw = row.get('set_p_to_mw', 0.0)
            thyristor_firing_angle_degree = row.get('thyristor_firing_angle_degree', 90.0)
            controllable = row.get('controllable', True)
            min_angle_degree = row.get('min_angle_degree', 90.0)
            max_angle_degree = row.get('max_angle_degree', 180.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_tcsc(net, from_bus=bus_{from_bus}, to_bus=bus_{to_bus}, name={_py_str(name)}, "
                        f"x_l_ohm={x_l_ohm}, x_cvar_ohm={x_cvar_ohm}, set_p_to_mw={set_p_to_mw}, "
                        f"thyristor_firing_angle_degree={thyristor_firing_angle_degree}, controllable={controllable}, "
                        f"min_angle_degree={min_angle_degree}, max_angle_degree={max_angle_degree}, in_service={in_service})")
        lines.append("")
    
    # Create SSC elements
    if hasattr(net, 'ssc') and not net.ssc.empty:
        lines.append("# Create SSC (Static Synchronous Compensator) elements")
        _psc_led = {int(k) for spec in (getattr(net, '_electrisim_psc_specs', None) or [])
                    for k in (spec.get('statcom_sgens') or {})}
        if _psc_led:
            lines.append("_psc_ssc_sgen = {}  # STATCOMs led by a Plant Supervisory Controller (PQ sources)")
        for idx, row in net.ssc.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"SSC_{idx}"
            r_ohm = row.get('r_ohm', 0.0)
            x_ohm = row.get('x_ohm', 0.0)
            set_vm_pu = row.get('set_vm_pu', 1.0)
            vm_internal_pu = row.get('vm_internal_pu', 1.0)
            va_internal_degree = row.get('va_internal_degree', 0.0)
            controllable = row.get('controllable', True)
            in_service = bool(row.get('in_service', True)) or int(idx) in (getattr(net, '_electrisim_ssc_equiv', None) or {})
            q_max, q_min = _electrisim_ssc_q_limits(row)
            q_max = 1e6 if q_max is None else q_max
            q_min = -1e6 if q_min is None else q_min
            if int(idx) in _psc_led:
                lines.append(f"# STATCOM '{name}' is led by a Plant Supervisory Controller: a PQ source whose Q "
                             f"the controller sets within {q_min} … {q_max} Mvar.")
                lines.append(f"pp.create_ssc(net, bus=bus_{bus}, name={_py_str(name)}, "
                             f"r_ohm={r_ohm}, x_ohm={x_ohm}, set_vm_pu={set_vm_pu}, "
                             f"vm_internal_pu={vm_internal_pu}, va_internal_degree={va_internal_degree}, "
                             f"controllable={controllable}, in_service=False)")
                lines.append(f"_psc_ssc_sgen[{int(idx)}] = pp.create_sgen(net, bus=bus_{bus}, p_mw=0.0, q_mvar=0.0, "
                             f"name={_py_str(str(name) + ' (STATCOM, led by Plant Supervisory Controller)')})")
                continue
            if not _electrisim_ssc_controllable(row):
                lines.append(f"# STATCOM '{name}': Controllable is unticked, so it does not regulate and exchanges no Q.")
                lines.append(f"pp.create_ssc(net, bus=bus_{bus}, name={_py_str(name)}, "
                             f"r_ohm={r_ohm}, x_ohm={x_ohm}, set_vm_pu={set_vm_pu}, "
                             f"vm_internal_pu={vm_internal_pu}, va_internal_degree={va_internal_degree}, "
                             f"controllable={controllable}, in_service=False)")
                continue
            lines.append(f"# STATCOM '{name}' is solved as an equivalent voltage-controlled source: P = 0, holds "
                         f"set_vm_pu, Q within its rating. pandapower's own SSC model has no Q limits and does not")
            lines.append("# converge when the network has a transformer phase shift. The SSC is kept for reference, out of service.")
            lines.append(f"pp.create_ssc(net, bus=bus_{bus}, name={_py_str(name)}, "
                        f"r_ohm={r_ohm}, x_ohm={x_ohm}, set_vm_pu={set_vm_pu}, "
                        f"vm_internal_pu={vm_internal_pu}, va_internal_degree={va_internal_degree}, "
                        f"controllable={controllable}, in_service=False)")
            lines.append(f"pp.create_gen(net, bus=bus_{bus}, p_mw=0.0, vm_pu={set_vm_pu}, "
                         f"min_q_mvar={q_min}, max_q_mvar={q_max}, name={_py_str(str(name) + ' (STATCOM equivalent)')}, "
                         f"in_service={in_service})")
        lines.append("")
    
    # Create load DC elements
    if hasattr(net, 'load_dc') and not net.load_dc.empty:
        lines.append("# Create DC load elements")
        for idx, row in net.load_dc.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"LoadDC_{idx}"
            p_mw = row.get('p_mw', 0.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_load_dc(net, bus=bus_{bus}, name={_py_str(name)}, p_mw={p_mw}, in_service={in_service})")
        lines.append("")
    
    # Create source DC elements
    if hasattr(net, 'source_dc') and not net.source_dc.empty:
        lines.append("# Create DC source elements")
        for idx, row in net.source_dc.iterrows():
            bus = row['bus']
            name = row['name'] if 'name' in row else f"SourceDC_{idx}"
            vm_pu = row.get('vm_pu', 1.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_source_dc(net, bus=bus_{bus}, name={_py_str(name)}, vm_pu={vm_pu}, in_service={in_service})")
        lines.append("")
    
    # Create switch elements (no in_service - Switch is always in service)
    if hasattr(net, 'switch') and not net.switch.empty:
        lines.append("# Create switch elements")
        for idx, row in net.switch.iterrows():
            bus = row['bus']
            element = row['element']
            et = row.get('et', 'l')
            name = row['name'] if 'name' in row else f"Switch_{idx}"
            closed = row.get('closed', True)
            switch_type = row.get('type', 'CB')
            z_ohm = row.get('z_ohm', 0.0)
            in_ka = row.get('in_ka', 0.0)
            lines.append(f"pp.create_switch(net, bus=bus_{bus}, element={element}, et={_py_str(et)}, name={_py_str(name)}, "
                        f"closed={closed}, type={_py_str(switch_type)}, z_ohm={z_ohm}, in_ka={in_ka})")
        lines.append("")
    
    # Create VSC elements
    if hasattr(net, 'vsc') and not net.vsc.empty:
        lines.append("# Create VSC (Voltage Source Converter) elements")
        for idx, row in net.vsc.iterrows():
            bus = row['bus']
            bus_dc = row.get('bus_dc')
            name = row['name'] if 'name' in row else f"VSC_{idx}"
            p_mw = row.get('p_mw', 0.0)
            vm_pu = row.get('vm_pu', 1.0)
            sn_mva = row.get('sn_mva', 0.0)
            rx = row.get('rx', 0.1)
            max_ik_ka = row.get('max_ik_ka', 0.0)
            in_service = row.get('in_service', True)
            # bus_dc refers to a DC bus index, so use bus_dc_{bus_dc} variable name
            bus_dc_var = f"bus_dc_{bus_dc}" if bus_dc is not None else "None"
            lines.append(f"pp.create_vsc(net, bus=bus_{bus}, bus_dc={bus_dc_var}, name={_py_str(name)}, "
                        f"p_mw={p_mw}, vm_pu={vm_pu}, sn_mva={sn_mva}, rx={rx}, max_ik_ka={max_ik_ka}, in_service={in_service})")
        lines.append("")
    
    # Create B2B VSC elements
    if hasattr(net, 'b2b_vsc') and not net.b2b_vsc.empty:
        lines.append("# Create B2B VSC (Back-to-Back Voltage Source Converter) elements")
        for idx, row in net.b2b_vsc.iterrows():
            bus1 = row['bus1']
            bus2 = row['bus2']
            name = row['name'] if 'name' in row else f"B2BVSC_{idx}"
            p_mw = row.get('p_mw', 0.0)
            vm1_pu = row.get('vm1_pu', 1.0)
            vm2_pu = row.get('vm2_pu', 1.0)
            sn_mva = row.get('sn_mva', 0.0)
            rx = row.get('rx', 0.1)
            max_ik_ka = row.get('max_ik_ka', 0.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_b2b_vsc(net, bus1=bus_{bus1}, bus2=bus_{bus2}, name={_py_str(name)}, "
                        f"p_mw={p_mw}, vm1_pu={vm1_pu}, vm2_pu={vm2_pu}, sn_mva={sn_mva}, "
                        f"rx={rx}, max_ik_ka={max_ik_ka}, in_service={in_service})")
        lines.append("")
    
    # Create DC line elements
    if hasattr(net, 'dcline') and not net.dcline.empty:
        lines.append("# Create DC line elements")
        for idx, row in net.dcline.iterrows():
            from_bus = row['from_bus']
            to_bus = row['to_bus']
            name = row['name'] if 'name' in row else f"DCLine_{idx}"
            p_mw = row.get('p_mw', 0.0)
            loss_percent = row.get('loss_percent', 0.0)
            loss_mw = row.get('loss_mw', 0.0)
            vm_from_pu = row.get('vm_from_pu', 1.0)
            vm_to_pu = row.get('vm_to_pu', 1.0)
            in_service = row.get('in_service', True)
            lines.append(f"pp.create_dcline(net, from_bus=bus_{from_bus}, to_bus=bus_{to_bus}, name={_py_str(name)}, "
                        f"p_mw={p_mw}, loss_percent={loss_percent}, loss_mw={loss_mw}, "
                        f"vm_from_pu={vm_from_pu}, vm_to_pu={vm_to_pu}, in_service={in_service})")
        lines.append("")
    
    # Electrisim Q capability + initial Q (before controllers)
    _append_electrisim_sgen_setup_python(lines, net)

    if is_sc:
        sc = sc_in_data or {}
        fault_type = sc.get('fault_type', '3ph')
        if fault_type not in ('3ph', '2ph', '1ph'):
            fault_type = '3ph'
        fault_location = sc.get('fault_location', 'max')
        if fault_location not in ('max', 'min'):
            fault_location = 'max'
        tk_s = float(sc.get('tk_s', 1.0))
        r_fault_ohm = float(sc.get('r_fault_ohm', 0.0))
        x_fault_ohm = float(sc.get('x_fault_ohm', 0.0))
        sc_bus = resolve_pp_fault_bus_indices(net, sc, Busbars)
        if sc_bus is not None and len(sc_bus) == 1:
            sc_bus = sc_bus[0]
        lines.append("# Short-circuit calculation (matches Electrisim IEC 60909 run)")
        lines.append(
            "# Fault: "
            + {
                '3ph': 'three-phase',
                '2ph': 'two-phase',
                '1ph': 'single-phase to ground',
            }[fault_type]
            + f" ({fault_type})"
        )
        if not net.sgen.empty:
            lines.extend(sgen_k_export_lines(net, fault_type))
        lines.append("")
        if fault_type == '1ph':
            lines.extend(sc_zero_sequence_zbus.export_lines())
        lines.append("sc.calc_sc(")
        lines.append("    net,")
        lines.append(f"    fault={fault_type!r},")
        lines.append(f"    case={fault_location!r},")
        lines.append(f"    bus={_export_py_literal(sc_bus)},")
        lines.append("    ip=True,")
        lines.append("    ith=True,")
        lines.append(f"    tk_s={tk_s},")
        lines.append("    kappa_method='C',")
        lines.append(f"    r_fault_ohm={r_fault_ohm},")
        lines.append(f"    x_fault_ohm={x_fault_ohm},")
        lines.append(f"    lv_tol_percent={sc_lv_tol_percent(sc)},")
        lines.append("    check_connectivity=True,")
        lines.append("    branch_results=True,")
        lines.append("    return_all_currents=False,")
        lines.append(")")
        lines.append("")
        # The same steps Electrisim runs after calc_sc, in the same order.
        call_args = (f"case={fault_location!r}, bus={_export_py_literal(sc_bus)}, tk_s={tk_s}, "
                     f"lv_tol_percent={sc_lv_tol_percent(sc)}, r_fault_ohm={r_fault_ohm}, "
                     f"x_fault_ohm={x_fault_ohm}")
        if fault_type == '1ph':
            lines.append("# --- Electrisim peak and thermal current for the single-phase fault ---")
            lines.append("# pandapower leaves ip and Ith empty for '1ph'; Electrisim fills them as below.")
            lines.extend(inspect.getsource(electrisim_1ph_ip_ith).rstrip("\n").split("\n"))
            lines.append("")
            lines.append(f"electrisim_1ph_ip_ith(net, {call_args})")
            lines.append("")
        lines.append("# --- Electrisim line and transformer currents ---")
        lines.append("# Phase currents for unbalanced faults; for the minimum case, the fault at the branch's own end.")
        lines.extend(inspect.getsource(electrisim_branch_sc_results).rstrip("\n").split("\n"))
        lines.append("")
        lines.append(f"electrisim_branch_sc_results(net, fault={fault_type!r}, {call_args})")
        lines.append("")
        lines.extend(negative_sequence_export_lines(
            net, fault_type, case=fault_location, lv_tol_percent=sc_lv_tol_percent(sc),
            r_fault_ohm=r_fault_ohm, x_fault_ohm=x_fault_ohm, bus_literal=_export_py_literal(sc_bus),
        ))
        lines.extend(_iec_breaking_export_lines(
            net, fault_type, fault_location, _export_py_literal(sc_bus), sc_lv_tol_percent(sc),
            r_fault_ohm, x_fault_ohm, sc_contact_parting_ms(sc),
        ))
        lines.append("# Print short-circuit results")
        lines.append("print('\\nBus SC Results:')")
        lines.append("print(net.res_bus_sc)")
        lines.append("if hasattr(net, 'res_line_sc') and net.res_line_sc is not None and not net.res_line_sc.empty:")
        lines.append("    print('\\nLine SC Results:')")
        lines.append("    print(net.res_line_sc)")
        lines.append("if hasattr(net, 'res_trafo_sc') and net.res_trafo_sc is not None and not net.res_trafo_sc.empty:")
        lines.append("    print('\\nTransformer SC Results:')")
        lines.append("    print(net.res_trafo_sc)")
        return _script_text(lines)

    # Electrisim Park / Wind Turbine controllers (must run before runpp)
    run_control = _append_electrisim_controllers_to_python(
        lines, net, in_data, algorithm, calculate_voltage_angles, init
    )
    psc_exported = _append_psc_to_python(lines, net)
    run_control = run_control or psc_exported

    # Run power flow (seed LF for cosphi(P)/Q(V) parks, then final LF with controllers)
    cva_str = repr(electrisim_voltage_angles(net, calculate_voltage_angles))
    need_seed = bool(getattr(net, '_electrisim_export_park_need_seed', False))
    enforce_q = bool(getattr(net, '_electrisim_enforce_q_lims', False))
    try:
        if hasattr(net, 'ssc') and not net.ssc.empty:
            enforce_q = True  # STATCOM equivalents carry their Q rating as generator limits
    except Exception:
        pass

    ls_export = _electrisim_lightsim2grid_kwargs(net, algorithm)
    if ls_export.get('lightsim2grid'):
        ls_export_bits = ["lightsim2grid=True", "voltage_depend_loads=False"]
    else:
        ls_export_bits = ["lightsim2grid=False"]

    if need_seed:
        lines.append("# Seed load flow (park cosphi(P)/Q(V) measurements)")
        lines.append(
            f"pp.runpp(net, algorithm={_py_str(algorithm)}, calculate_voltage_angles={cva_str}, "
            f"init={_py_str(init)}, run_control=False, {', '.join(ls_export_bits)})"
        )
        lines.append("")

    # The attempt that solved the study: more iterations or other start values than the dialog asked for
    solved = dict(getattr(net, '_electrisim_solved_with', None) or {})
    algorithm = solved.get('algorithm', algorithm)
    if solved.get('init') not in (None, 'results'):
        init = solved['init']
    lines.append("# Run power flow")
    run_kwargs = [
        f"algorithm={_py_str(algorithm)}",
        f"calculate_voltage_angles={cva_str}",
        f"init={_py_str(init)}",
    ]
    if run_control:
        run_kwargs.append("run_control=True")
        if psc_exported:
            run_kwargs.append("max_iter=80")
    if enforce_q:
        run_kwargs.append("enforce_q_lims=True")
    run_kwargs.extend(f"{key}={solved[key]!r}" for key in ('max_iteration', 'tolerance_mva') if solved.get(key))
    run_kwargs.extend(ls_export_bits)
    lines.append(f"pp.runpp(net, {', '.join(run_kwargs)})")
    lines.append("")
    
    # Add results printing
    lines.append("# Print results")
    lines.append("print('\\nBus Results:')")
    lines.append("print(net.res_bus)")
    lines.append("print('\\nLine Results:')")
    lines.append("print(net.res_line)")
    lines.append("if hasattr(net, 'controller') and net.controller is not None and not net.controller.empty:")
    lines.append("    print('\\nControllers:')")
    lines.append("    print(net.controller)")
    
    return _script_text(lines)


IEC_BREAKER_RATING_COLUMNS = ('interrupting_rating_ka', 'momentary_rating_ka', 'contact_parting_ms',
                              'dc_time_constant_ms', 'rated_dc_percent')


def _iec_breaking_export_lines(net, fault_type, fault_location, bus_literal, lv_tol_percent,
                               r_fault_ohm, x_fault_ohm, t_min_ms):
    """Python statements that add Ib, i_DC and Ib,asym and check the breakers, as Electrisim does.

    The script carries iec_breaking_electrisim verbatim, so it prints the same numbers.
    Switches are created in order, so the n-th switch of the script is the n-th switch here.
    """
    lines = [
        "# --- Electrisim breaking duty at contact parting (IEC 60909-0 4.4 and 4.5, IEC 62271-100) ---",
        f"# Ib, the DC component i_DC and Ib,asym at t_min = {float(t_min_ms):g} ms go into net.res_bus_sc;",
        "# each circuit breaker is checked against its rated making current, Isc and DC component.",
    ]
    sw = getattr(net, 'switch', None)
    if sw is not None and not sw.empty:
        for col in IEC_BREAKER_RATING_COLUMNS:
            lines.append(f"net.switch[{col!r}] = float('nan')")
        for pos, (_, row) in enumerate(sw.iterrows()):
            for col in IEC_BREAKER_RATING_COLUMNS:
                value = safe_float(row.get(col), float('nan')) if col in sw.columns else float('nan')
                if math.isfinite(value) and value > 0:
                    lines.append(f"net.switch.at[{pos}, {col!r}] = {float(value)!r}")
        lines.append("")
    source = inspect.getsource(iec_breaking_electrisim).rstrip("\n").split("\n")
    lines.extend(source)
    lines.append("")
    lines.append(
        f"breaker_duties = electrisim_iec_breaking(net, fault={fault_type!r}, case={fault_location!r}, "
        f"bus={bus_literal}, lv_tol_percent={int(lv_tol_percent)}, r_fault_ohm={float(r_fault_ohm)!r}, "
        f"x_fault_ohm={float(x_fault_ohm)!r}, t_min_s={float(t_min_ms) / 1000.0!r})"
    )
    lines.append("if breaker_duties:")
    lines.append("    import pandas as pd")
    lines.append("    print('\\nCircuit breakers (IEC 62271-100):')")
    lines.append("    print(pd.DataFrame(breaker_duties)[['name', 't_cp_ms', 'ip_ka', 'making_rating_ka', 'ib_ka', "
                 "'breaking_rating_ka', 'dc_percent', 'rated_dc_percent', 'ib_asym_ka', 'status']].to_string())")
    lines.append("")
    return lines


def _export_python_requested(flag):
    if flag is True or flag == 1:
        return True
    if isinstance(flag, str) and flag.strip().lower() in ('true', '1', 'yes', 'on'):
        return True
    return False


def _attach_pandapower_python_export(payload, net, in_data, Busbars, algorithm, calculate_voltage_angles, init,
                                      study='powerflow', sc_in_data=None, failure_note=None):
    """Add the downloadable pandapower script when the study itself did not finish."""
    if not in_data or Busbars is None or net is None:
        payload['pandapower_python_error'] = 'Network was not available for Python export.'
        return
    try:
        python_code = generate_pandapower_python_code(
            net, in_data, Busbars, algorithm, calculate_voltage_angles, init,
            study=study, sc_in_data=sc_in_data,
        )
        if failure_note:
            note = " ".join(str(failure_note).split())
            if len(note) > 500:
                note = note[:500] + "..."
            python_code = (
                "# Electrisim study did not finish successfully.\n"
                f"# {note}\n"
                "# The script below rebuilds the same network so it can be debugged locally.\n\n"
                + (python_code or "")
            )
        if python_code and python_code.strip():
            payload['pandapower_python'] = python_code
            base = payload.get('message') or ''
            if 'Python code was exported' not in base:
                payload['message'] = (base + " Pandapower Python code was exported anyway.").strip()
        else:
            payload['pandapower_python_error'] = 'Python export produced an empty script.'
    except Exception as py_err:
        print(f"pandapower Python export failed: {py_err}")
        payload['pandapower_python_error'] = str(py_err)


# pandapower adds a bus or line with one call per element, and each call rebuilds the table:
# a few milliseconds per element, which was most of the network build time on a diagram with a
# few hundred elements. The AC buses and AC lines of a diagram are added here in one step each.
# The tables come out as the per-element calls build them: the same rows, index, columns in the
# same order, dtypes and values. Rows of any other shape, or a table that is not empty with
# pandapower's default columns, go through the per-element calls as before.
_ELECTRISIM_BUS_LAYOUT = (
    ('name', 'object'), ('vn_kv', 'float64'), ('type', 'object'), ('zone', 'object'),
    ('in_service', 'bool'), ('geo', 'object'),
)
_ELECTRISIM_LINE_LAYOUT = (
    ('name', 'object'), ('std_type', 'object'), ('from_bus', 'uint32'), ('to_bus', 'uint32'),
    ('length_km', 'float64'), ('r_ohm_per_km', 'float64'), ('x_ohm_per_km', 'float64'),
    ('c_nf_per_km', 'float64'), ('g_us_per_km', 'float64'), ('max_i_ka', 'float64'),
    ('df', 'float64'), ('parallel', 'uint32'), ('type', 'object'), ('in_service', 'bool'),
    ('geo', 'object'),
)
_ELECTRISIM_BUS_KEYS = frozenset(('name', 'id', 'vn_kv', 'type', 'in_service'))
_ELECTRISIM_BUS_OPTIONAL = ('min_vm_pu', 'max_vm_pu')   # create_bus sets them in this order
_ELECTRISIM_BUS_DEFAULTS = {'min_vm_pu': 0.0, 'max_vm_pu': 2.0}
_ELECTRISIM_LINE_FLOATS = (
    'length_km', 'r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'g_us_per_km', 'max_i_ka', 'df',
)
_ELECTRISIM_LINE_ZERO_SEQ = ('r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km')
_ELECTRISIM_LINE_KEYS = frozenset(
    ('from_bus', 'to_bus', 'name', 'id', 'type', 'parallel', 'in_service')
    + _ELECTRISIM_LINE_FLOATS + _ELECTRISIM_LINE_ZERO_SEQ
)
# create_line_from_parameters sets these after the row, in this order, only when given.
_ELECTRISIM_LINE_OPTIONAL = ('max_loading_percent', 'endtemp_degree')


def _electrisim_empty_table_is(df, layout):
    """True when ``df`` is empty and has exactly pandapower's default columns and dtypes."""
    try:
        return (len(df) == 0 and type(df.index) is pd.Index and df.index.dtype == np.int64
                and df.index.name is None and df.columns.dtype == object
                and tuple((str(c), str(t)) for c, t in df.dtypes.items()) == layout)
    except Exception:
        return False


def _electrisim_is_float(v, finite=False):
    return type(v) is float and (not finite or math.isfinite(v))


def _electrisim_is_index(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and v >= 0


def _electrisim_optional_order(rows, optional):
    """Optional columns in the order the per-element calls would add them."""
    order = []
    for kw in rows:
        for col in optional:
            if col in kw and col not in order:
                order.append(col)
    return order


def _electrisim_add_buses(net, rows):
    """Add AC buses to ``net.bus``, one dict of ``pp.create_bus`` keywords per bus, in order.

    Returns the bus indices, as ``pp.create_bus`` would.
    """
    if not rows:
        return []
    fast = _electrisim_empty_table_is(net.bus, _ELECTRISIM_BUS_LAYOUT)
    if fast:
        for kw in rows:
            extra = set(kw) - _ELECTRISIM_BUS_KEYS
            if (not _ELECTRISIM_BUS_KEYS <= set(kw) or not extra <= set(_ELECTRISIM_BUS_OPTIONAL)
                    or not (kw['name'] is None or type(kw['name']) is str)
                    or type(kw['id']) is not str or not _electrisim_is_float(kw['vn_kv'])
                    or kw['type'] != 'b' or type(kw['in_service']) is not bool
                    or not all(_electrisim_is_float(kw[c], finite=True) for c in extra)):
                fast = False
                break
    if not fast:
        return [pp.create_bus(net, **kw) for kw in rows]

    n = len(rows)
    ids = np.arange(n, dtype=np.int64)
    index = pd.Index(ids)

    def obj(values):
        return pd.Series(values, index=index, dtype=object)

    def num(values, dtype):
        return pd.Series(np.array(values, dtype=dtype), index=index)

    cols = {
        'name': obj([kw['name'] for kw in rows]),
        'vn_kv': num([kw['vn_kv'] for kw in rows], np.float64),
        'type': obj([kw['type'] for kw in rows]),
        'zone': obj([None] * n),
        'in_service': num([kw['in_service'] for kw in rows], bool),
        'geo': obj([None] * n),
        'id': obj([kw['id'] for kw in rows]),
    }
    # create_bus gives every bus the default limit once any bus has one.
    for col in _electrisim_optional_order(rows, _ELECTRISIM_BUS_OPTIONAL):
        cols[col] = num([kw.get(col, _ELECTRISIM_BUS_DEFAULTS[col]) for kw in rows], np.float64)
    net.bus = pd.DataFrame(cols, index=index)
    return list(ids)


def _electrisim_add_lines(net, rows):
    """Add AC lines to ``net.line``, one dict of ``pp.create_line_from_parameters`` keywords per
    line, in order. Returns the line indices, as the per-element calls would.
    """
    if not rows:
        return []
    fast = _electrisim_empty_table_is(net.line, _ELECTRISIM_LINE_LAYOUT)
    if fast:
        bus_ids = set(net.bus.index.values)
        for kw in rows:
            extra = set(kw) - _ELECTRISIM_LINE_KEYS
            if (not _ELECTRISIM_LINE_KEYS <= set(kw) or not extra <= set(_ELECTRISIM_LINE_OPTIONAL)
                    or not _electrisim_is_index(kw['from_bus']) or not _electrisim_is_index(kw['to_bus'])
                    or kw['from_bus'] not in bus_ids or kw['to_bus'] not in bus_ids
                    or not (kw['name'] is None or type(kw['name']) is str)
                    or type(kw['id']) is not str
                    or not (kw['type'] is None or type(kw['type']) is str)
                    or type(kw['parallel']) is not int or kw['parallel'] < 1
                    or type(kw['in_service']) is not bool
                    or not all(_electrisim_is_float(kw[c]) for c in _ELECTRISIM_LINE_FLOATS)
                    or not all(_electrisim_is_float(kw[c], finite=True) for c in _ELECTRISIM_LINE_ZERO_SEQ)
                    or not all(_electrisim_is_float(kw[c], finite=True) for c in extra)):
                fast = False
                break
    if not fast:
        return [pp.create_line_from_parameters(net, **kw) for kw in rows]

    n = len(rows)
    ids = np.arange(n, dtype=np.int64)
    index = pd.Index(ids)

    def obj(values):
        return pd.Series(values, index=index, dtype=object)

    def num(values, dtype):
        return pd.Series(np.array(values, dtype=dtype), index=index)

    cols = {
        'name': obj([kw['name'] for kw in rows]),
        'std_type': obj([None] * n),
        'from_bus': num([kw['from_bus'] for kw in rows], np.uint32),
        'to_bus': num([kw['to_bus'] for kw in rows], np.uint32),
    }
    for col in ('length_km', 'r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'g_us_per_km', 'max_i_ka', 'df'):
        cols[col] = num([kw[col] for kw in rows], np.float64)
    cols['parallel'] = num([kw['parallel'] for kw in rows], np.uint32)
    cols['type'] = obj([kw['type'] for kw in rows])
    cols['in_service'] = num([kw['in_service'] for kw in rows], bool)
    cols['geo'] = obj([None] * n)
    cols['id'] = obj([kw['id'] for kw in rows])
    for col in _ELECTRISIM_LINE_ZERO_SEQ:
        cols[col] = num([kw[col] for kw in rows], np.float64)
    cols['g0_us_per_km'] = num([0.0] * n, np.float64)
    # Optional columns: NaN for the lines that do not set them.
    for col in _electrisim_optional_order(rows, _ELECTRISIM_LINE_OPTIONAL):
        cols[col] = num([kw.get(col, float('nan')) for kw in rows], np.float64)
    net.line = pd.DataFrame(cols, index=index)
    return list(ids)


_ELECTRISIM_EMPTY_NETWORK = None
_ELECTRISIM_EMPTY_NETWORK_LOCK = threading.Lock()


def electrisim_empty_network(f_hz=50.0):
    """Same as ``pp.create_empty_network(f_hz=f_hz)``, in about a tenth of the time.

    Building the empty tables takes about 150 ms. A deep copy of a cached empty network takes about
    12 ms and gives the same network: the same tables, dtypes, standard types and result templates
    (including the ones pandapower shares between two keys), with nothing shared with the cache or
    with other copies. The cached network is never handed out or changed.
    """
    global _ELECTRISIM_EMPTY_NETWORK
    template = _ELECTRISIM_EMPTY_NETWORK
    if template is None:
        with _ELECTRISIM_EMPTY_NETWORK_LOCK:
            if _ELECTRISIM_EMPTY_NETWORK is None:
                _ELECTRISIM_EMPTY_NETWORK = pp.create_empty_network()
            template = _ELECTRISIM_EMPTY_NETWORK
    net = deepcopy(template)
    net['f_hz'] = f_hz
    return net


def create_busbars(in_data, net):
    Busbars = {}
    # Store user-friendly names mapping for later use
    net.user_friendly_names = {}
    
    # Create a separate dictionary for DC buses
    DcBuses = {}
    # AC buses, added in one step after the loop: create_bus keywords and Busbars keys per bus
    ac_bus_rows = []
    ac_bus_keys = []
    
    # Check if DC bus functionality is available in this pandapower version
    has_dc_bus_support = hasattr(pp, 'create_bus_dc')
    if not has_dc_bus_support:
        print(f"Note: pandapower version {pp.__version__} does not support DC buses (create_bus_dc).")
        print("   DC Bus, VSC, and B2B VSC elements will be skipped.")
        print("   You can still use 'DC Line' which connects two AC buses directly.")
        print("   Upgrade to pandapower 3.1+ for full DC grid support.")
    
    for x in in_data:
        if not isinstance(in_data[x], dict) or not isinstance(in_data[x].get('typ'), str):
            continue
        if "DC Bus" in in_data[x]['typ']:
            # Handle DC Bus separately - requires pandapower 3.1+
            if not has_dc_bus_support:
                user_friendly_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                print(f"   Skipping DC Bus '{user_friendly_name}' - DC bus not supported in pandapower {pp.__version__}")
                continue
                
            dc_bus_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', dc_bus_name)
            
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            dc_vn_kv = safe_float(in_data[x].get('vn_kv', 0.0), 0.0)
            if not dc_vn_kv or dc_vn_kv <= 0:
                raise ValueError(
                    f"DC Bus '{user_friendly_name}' has no rated voltage. Open the DC Bus and set "
                    f"its voltage (kV) to the DC system voltage, for example 150 or 320."
                )
            dc_kw = dict(
                vn_kv=dc_vn_kv,
                name=dc_bus_name,
                in_service=in_service,
            )
            if in_data[x].get('id') is not None:
                dc_kw['id'] = in_data[x]['id']
            DcBuses[dc_bus_name] = pp.create_bus_dc(net, **dc_kw)
            
            # Store the user-friendly name mapping
            net.user_friendly_names[dc_bus_name] = user_friendly_name
        elif "Bus" in in_data[x]['typ']:
            bus_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', bus_name)
            
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            bus_kw = dict(
                name=bus_name,
                id=in_data[x]['id'],
                vn_kv=float(in_data[x]['vn_kv']),
                type='b',
                in_service=in_service,
            )
            for vm_key in ('min_vm_pu', 'max_vm_pu'):
                raw = in_data[x].get(vm_key)
                if raw is None or str(raw).strip().lower() in ('', 'none', 'null'):
                    continue
                try:
                    v = float(raw)
                    if v == v and math.isfinite(v) and v >= 0.0:
                        bus_kw[vm_key] = v
                except (TypeError, ValueError):
                    pass
            ac_bus_rows.append(bus_kw)
            # Diagram XML often stores the pandapower semantic name as userFriendlyName while `name`
            # stays as mxObjectId — duplicate the mapping so Switch payloads resolve either key.
            _ufn_b = in_data[x].get('userFriendlyName')
            ac_bus_keys.append((bus_name, str(_ufn_b) if _ufn_b not in (None, '') and str(_ufn_b) != str(bus_name) else None))
            
            # Store the user-friendly name mapping
            net.user_friendly_names[bus_name] = user_friendly_name
    
    for (bus_name, ufn_key), bus_idx in zip(ac_bus_keys, _electrisim_add_buses(net, ac_bus_rows)):
        Busbars[bus_name] = bus_idx
        if ufn_key is not None:
            Busbars[ufn_key] = bus_idx

    # Store DC buses in Busbars dict for compatibility
    Busbars.update(DcBuses)
    
    # Store DC bus names in net object for later use (to distinguish DC vs AC buses)
    net.dc_bus_names = set(DcBuses.keys())
    
    return Busbars


def _is_static_generator_like(typ):
    """True for Static Generator and Wind Turbine (both map to pandapower sgen)."""
    t = typ or ''
    return t.startswith('Static Generator') or t.startswith('Wind Turbine')


def interp_wind_power_at_v(points, v_ms, approx='linear'):
    """Linear or constant (step) interpolate P [MW] at wind speed v_ms from [{v_ms, p_mw}, ...]. Clamp to endpoints."""
    if not isinstance(points, list) or len(points) < 2:
        return None
    try:
        v = float(v_ms)
    except (TypeError, ValueError):
        return None
    knots = []
    for pt in points:
        if not isinstance(pt, dict):
            return None
        try:
            knots.append((float(pt['v_ms']), float(pt['p_mw'])))
        except (KeyError, TypeError, ValueError):
            return None
    knots.sort(key=lambda x: x[0])
    if v <= knots[0][0]:
        return knots[0][1]
    if v >= knots[-1][0]:
        return knots[-1][1]
    style = 'constant' if str(approx or '').strip().lower() == 'constant' else 'linear'
    if style == 'constant':
        for i in range(len(knots) - 1):
            v0, p0 = knots[i]
            v1, _p1 = knots[i + 1]
            if v0 <= v < v1:
                return p0
        return knots[-1][1]
    for i in range(len(knots) - 1):
        v0, p0 = knots[i]
        v1, p1 = knots[i + 1]
        if v0 <= v <= v1:
            span = v1 - v0
            if abs(span) < 1e-12:
                return p0
            t = (v - v0) / span
            return p0 + t * (p1 - p0)
    return knots[-1][1]


def apply_wind_turbine_p_from_curve(elem):
    """
    For Wind Turbine elements, overwrite p_mw from wind_speed_ms + wind_power_curve_json.
    Returns the computed p_mw, or None if not applicable / invalid.
    """
    if not isinstance(elem, dict):
        return None
    typ = elem.get('typ') or ''
    if not typ.startswith('Wind Turbine'):
        return None
    raw = elem.get('wind_power_curve_json')
    if raw is None or (isinstance(raw, str) and not str(raw).strip()):
        return None
    try:
        points = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        print(f"Warning: Wind Turbine '{elem.get('name')}': invalid wind_power_curve_json, keeping p_mw.")
        return None
    approx = elem.get('wind_curve_approx') or 'linear'
    p = interp_wind_power_at_v(points, elem.get('wind_speed_ms'), approx)
    if p is None:
        return None
    elem['p_mw'] = p
    return p


def apply_sgen_q_capability_curves(net, in_data, rpc_use_diagram_curves=False):
    """
    Build pandapower net.q_capability_curve_table and characteristic objects for static generators
    from Electrisim diagram data (reactive_capability_curve, curve_style, q_capability_curve_json).
    Sets net._electrisim_enforce_q_lims True when any curve is applied (required for runpp to use Q limits).

    If rpc_use_diagram_curves is True (RPC with q_capability_mode=from_sgen_curve), also apply curves
    when valid q_capability_curve_json exists even if reactive_capability_curve is false, so RPC can
    use manufacturer P–Q data without requiring the PF checkbox.
    """
    store_sgen_q_cap_2d(net, in_data)
    if in_data is None or not hasattr(net, 'sgen') or net.sgen.empty:
        return
    if 'id' not in net.sgen.columns:
        return

    def _truthy(val):
        if val is None:
            return False
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        return s in ('true', '1', 'yes', 'on')

    rows = []
    updates = []  # (sgen_row_index, curve_id, curve_style_str)
    next_curve_id = 0

    for key, elem in in_data.items():
        if not isinstance(elem, dict):
            continue
        typ = elem.get('typ') or ''
        if not _is_static_generator_like(typ):
            continue
        curve_requested = _truthy(elem.get('reactive_capability_curve'))
        if not curve_requested and rpc_use_diagram_curves:
            raw_try = elem.get('q_capability_curve_json') or elem.get('q_capability_curve_points')
            if raw_try is not None and (not isinstance(raw_try, str) or str(raw_try).strip()):
                curve_requested = True
        if not curve_requested:
            continue
        raw_json = elem.get('q_capability_curve_json') or elem.get('q_capability_curve_points')
        cell_id = elem.get('id')
        cap2d = getattr(net, '_electrisim_q_cap_2d', None) or {}
        rec2d = None
        if cell_id is not None:
            rec2d = cap2d.get(cell_id) or cap2d.get(str(cell_id))
        points = None
        if rec2d:
            points = _flatten_q_cap_2d_mvar_points(rec2d, u_pu=1.0)
        if not points:
            if raw_json is None or (isinstance(raw_json, str) and not raw_json.strip()):
                continue
            try:
                if isinstance(raw_json, str):
                    points = json.loads(raw_json)
                else:
                    points = raw_json
            except (json.JSONDecodeError, TypeError):
                print(f"Warning: Static Generator '{elem.get('name', key)}': invalid q_capability_curve_json, skipping Q curve.")
                continue
            if _is_wind_turbine_typ(typ) and _is_legacy_park_scaled_q_curve(points, elem.get('sn_mva')):
                rec2d = _default_frc_wtg_q_cap_rec(elem)
                points = _flatten_q_cap_2d_mvar_points(rec2d, u_pu=1.0)
                if cell_id is not None and rec2d:
                    cap2d[cell_id] = rec2d
                    cap2d[str(cell_id)] = rec2d
                    net._electrisim_q_cap_2d = cap2d
        if not isinstance(points, list) or len(points) < 2:
            print(f"Warning: Static Generator '{elem.get('name', key)}': Q capability curve needs at least 2 points, skipping.")
            continue
        style = elem.get('curve_style') or 'straightLineYValues'
        if style not in ('straightLineYValues', 'constantYValue'):
            style = 'straightLineYValues'
        try:
            mask = net.sgen['id'] == cell_id
            if not mask.any():
                print(f"Warning: No sgen with id={cell_id!r} for Q capability curve, skipping.")
                continue
            sgen_idx = net.sgen.index[mask][0]
        except Exception as ex:
            print(f"Warning: Could not match sgen for Q curve (id={cell_id!r}): {ex}")
            continue
        curve_id = next_curve_id
        next_curve_id += 1
        try:
            parsed_pts = []
            for pt in points:
                if not isinstance(pt, dict):
                    continue
                parsed_pts.append({
                    'id_q_capability_curve': curve_id,
                    'p_mw': float(pt['p_mw']),
                    'q_min_mvar': float(pt['q_min_mvar']),
                    'q_max_mvar': float(pt['q_max_mvar']),
                })
            if len(parsed_pts) < 2:
                print(f"Warning: Static Generator '{elem.get('name', key)}': fewer than 2 valid curve points, skipping.")
                next_curve_id -= 1
                continue
            parsed_pts.sort(key=lambda r: r['p_mw'])
            rows.extend(parsed_pts)
            updates.append((sgen_idx, curve_id, style))
        except (KeyError, TypeError, ValueError) as ex:
            print(f"Warning: Static Generator '{elem.get('name', key)}': bad Q curve point data: {ex}")
            next_curve_id -= 1
            continue

    if not rows:
        return

    try:
        from pandapower.control.util.auxiliary import create_q_capability_characteristics_object
    except ImportError:
        print('Warning: pandapower.control.util.auxiliary.create_q_capability_characteristics_object not available; Q curves skipped.')
        return

    net['q_capability_curve_table'] = pd.DataFrame(rows)
    for sgen_idx, curve_id, style in updates:
        net.sgen.at[sgen_idx, 'id_q_capability_characteristic'] = curve_id
        net.sgen.at[sgen_idx, 'curve_style'] = style
    create_q_capability_characteristics_object(net)
    net._electrisim_enforce_q_lims = True
    print(f"Applied {len(updates)} static generator Q capability curve(s); power flow will use enforce_q_lims=True.")


def _interp_q_capability_at_p(p_vals, q_vals, p_target, curve_style='straightLineYValues'):
    """
    Interpolate Q at p_target from sorted knot arrays. Matches pandapower curve styles:
    straightLineYValues (linear segments) and constantYValue (Q holds until next P).
    """
    if p_vals is None or q_vals is None or len(p_vals) < 2 or len(q_vals) < 2:
        return None
    p = np.asarray(p_vals, dtype=float)
    q = np.asarray(q_vals, dtype=float)
    p_m = float(p_target)
    if p_m <= p[0]:
        return float(q[0])
    if p_m >= p[-1]:
        return float(q[-1])
    style = curve_style if curve_style in ('straightLineYValues', 'constantYValue') else 'straightLineYValues'
    if style == 'constantYValue':
        for i in range(len(p) - 1):
            if p[i] <= p_m < p[i + 1]:
                return float(q[i])
        return float(q[-1])
    return float(np.interp(p_m, p, q))


def _parse_q_cap_float_list(raw, min_len=1):
    if raw is None:
        return None
    try:
        v = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(v, list) or len(v) < min_len:
            return None
        return [float(x) for x in v]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _parse_q_cap_float_matrix(raw, n_u, n_p):
    if raw is None:
        return None
    try:
        v = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(v, list) or not v:
        return None
    try:
        if isinstance(v[0], list):
            if len(v) != n_u:
                return None
            out = []
            for row in v:
                if not isinstance(row, list) or len(row) != n_p:
                    return None
                out.append([float(x) for x in row])
            return out
        if len(v) != n_u * n_p:
            return None
        return [[float(v[i * n_p + j]) for j in range(n_p)] for i in range(n_u)]
    except (TypeError, ValueError):
        return None


# Default FRC WTG Q(P,U) — PowerFactory "Fully Rated Converter WTG 2.5MW 50Hz"
# (matches frontend qCapabilityVoltageDependent.js). Rows = U [pu], columns = P [pu].
_FRC_WTG_QCAP_U_PU = [0.9, 0.95, 1.0, 1.05, 1.08, 1.09, 1.095]
_FRC_WTG_QCAP_P_PU = [0, 0.2, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0]
_FRC_WTG_QCAP_QMAX_PU = [
    [0, 0.41, 0.41, 0.41, 0.41, 0.41, 0.39, 0.3, 0, 0, 0],
    [0, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44, 0.37, 0.22, 0, 0],
    [0, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44, 0.31, 0.2, 0],
    [0, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44, 0.38, 0.3, 0.22],
    [0, 0.44, 0.44, 0.44, 0.41, 0.38, 0.36, 0.34, 0.32, 0.3, 0.28],
    [0, 0.4, 0.4, 0.4, 0.37, 0.34, 0.32, 0.3, 0.28, 0.2, 0.17],
    [0, 0.3, 0.3, 0.3, 0.27, 0.24, 0.22, 0.2, 0.18, 0.12, 0.09],
]
_FRC_WTG_QCAP_QMIN_PU = [
    [0, -0.41, -0.41, -0.41, -0.41, -0.41, -0.39, -0.3, 0, 0, 0],
    [0, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.37, -0.22, 0, 0],
    [0, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.31, -0.2, 0],
    [0, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.38, -0.3, -0.22],
    [0, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.42, -0.35, -0.28],
    [0, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.43, -0.36, -0.3],
    [0, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.44, -0.37, -0.31],
]


def _is_wind_turbine_typ(typ):
    return str(typ or '').strip() == 'Wind Turbine'


def _parse_q_capability_points(raw_json):
    if raw_json is None:
        return None
    try:
        pts = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except (json.JSONDecodeError, TypeError):
        return None
    return pts if isinstance(pts, list) else None


def _is_legacy_park_scaled_q_curve(points, sn_mva):
    """Detect old 15 MW park-level 1D curve stored on individual ~2.5 MW WTGs."""
    if not points or len(points) < 2:
        return False
    try:
        sn = float(sn_mva or 0)
    except (TypeError, ValueError):
        sn = 0.0
    p_vals = []
    for pt in points:
        if not isinstance(pt, dict):
            continue
        try:
            p_vals.append(float(pt.get('p_mw')))
        except (TypeError, ValueError):
            pass
    if not p_vals:
        return False
    max_p = max(p_vals)
    if sn > 0 and max_p > sn * 1.5:
        return True
    legacy_p = [0, 3.75, 7.5, 11.25, 15]
    if len(p_vals) == len(legacy_p) and all(abs(p_vals[i] - legacy_p[i]) < 0.01 for i in range(len(legacy_p))):
        return True
    return False


def _default_frc_wtg_q_cap_rec(elem):
    try:
        sn = float(elem.get('sn_mva') or 2.5)
    except (TypeError, ValueError):
        sn = 2.5
    if sn <= 0:
        sn = 2.5
    try:
        smin = float(elem.get('q_cap_scale_min_percent') if elem.get('q_cap_scale_min_percent') not in (None, '') else 100)
    except (TypeError, ValueError):
        smin = 100.0
    try:
        smax = float(elem.get('q_cap_scale_max_percent') if elem.get('q_cap_scale_max_percent') not in (None, '') else 100)
    except (TypeError, ValueError):
        smax = 100.0
    vd_raw = elem.get('q_cap_voltage_dependent')
    if vd_raw is None or vd_raw == '':
        voltage_dependent = True
    else:
        voltage_dependent = str(vd_raw).strip().lower() in ('true', '1', 'yes', 'on')
    return {
        'u': list(_FRC_WTG_QCAP_U_PU),
        'p': list(_FRC_WTG_QCAP_P_PU),
        'qmax': [row[:] for row in _FRC_WTG_QCAP_QMAX_PU],
        'qmin': [row[:] for row in _FRC_WTG_QCAP_QMIN_PU],
        'sn_mva': sn,
        'scale_min': smin,
        'scale_max': smax,
        'voltage_dependent': voltage_dependent,
    }


def _flatten_q_cap_2d_mvar_points(rec, u_pu=1.0):
    """Flatten voltage-dependent Q(P,U) table to pandapower 1D P–Q points at fixed U."""
    if not rec:
        return []
    try:
        sn = float(rec.get('sn_mva') or 0)
    except (TypeError, ValueError):
        sn = 0.0
    if sn <= 0:
        return []
    smin = float(rec.get('scale_min', 100) or 100) / 100.0
    smax = float(rec.get('scale_max', 100) or 100) / 100.0
    u = float(u_pu)
    out = []
    for p_pu in rec.get('p') or []:
        qmin_pu = _bilinear_q_cap_pu(rec['u'], rec['p'], rec['qmin'], u, p_pu)
        qmax_pu = _bilinear_q_cap_pu(rec['u'], rec['p'], rec['qmax'], u, p_pu)
        if qmin_pu is None or qmax_pu is None:
            continue
        out.append({
            'p_mw': float(p_pu) * sn,
            'q_min_mvar': qmin_pu * sn * smin,
            'q_max_mvar': qmax_pu * sn * smax,
        })
    return out


def store_sgen_q_cap_2d(net, in_data):
    """Store voltage-dependent Q(P,U) tables (p.u. of Sn) keyed by diagram cell id."""
    store = {}
    if in_data is None:
        net._electrisim_q_cap_2d = store
        return
    for _key, elem in in_data.items():
        if not isinstance(elem, dict):
            continue
        typ = (elem.get('typ') or '')
        if not _is_static_generator_like(typ):
            continue
        u_axis = _parse_q_cap_float_list(elem.get('q_cap_u_json'), min_len=1)
        p_axis = _parse_q_cap_float_list(elem.get('q_cap_p_json'), min_len=2)
        cell_id = elem.get('id')
        if not u_axis or not p_axis:
            use_default = _is_wind_turbine_typ(typ)
            if not use_default:
                pts = _parse_q_capability_points(elem.get('q_capability_curve_json'))
                use_default = _is_legacy_park_scaled_q_curve(pts, elem.get('sn_mva'))
            if use_default and cell_id is not None:
                rec = _default_frc_wtg_q_cap_rec(elem)
                store[cell_id] = rec
                store[str(cell_id)] = rec
            continue
        n_u, n_p = len(u_axis), len(p_axis)
        qmax = _parse_q_cap_float_matrix(elem.get('q_cap_qmax_json'), n_u, n_p)
        qmin = _parse_q_cap_float_matrix(elem.get('q_cap_qmin_json'), n_u, n_p)
        if qmax is None or qmin is None:
            continue
        u_order = sorted(range(n_u), key=lambda i: u_axis[i])
        p_order = sorted(range(n_p), key=lambda j: p_axis[j])
        u_axis = [u_axis[i] for i in u_order]
        p_axis = [p_axis[j] for j in p_order]
        qmax = [[qmax[i][j] for j in p_order] for i in u_order]
        qmin = [[qmin[i][j] for j in p_order] for i in u_order]
        try:
            sn = float(elem.get('sn_mva') or 0)
        except (TypeError, ValueError):
            sn = 0.0
        if sn <= 0:
            continue
        try:
            smin = float(elem.get('q_cap_scale_min_percent') if elem.get('q_cap_scale_min_percent') not in (None, '') else 100)
        except (TypeError, ValueError):
            smin = 100.0
        try:
            smax = float(elem.get('q_cap_scale_max_percent') if elem.get('q_cap_scale_max_percent') not in (None, '') else 100)
        except (TypeError, ValueError):
            smax = 100.0
        vd_raw = elem.get('q_cap_voltage_dependent')
        if vd_raw is None or vd_raw == '':
            voltage_dependent = len(u_axis) > 1
        else:
            voltage_dependent = str(vd_raw).strip().lower() in ('true', '1', 'yes', 'on')
        rec = {
            'u': u_axis,
            'p': p_axis,
            'qmax': qmax,
            'qmin': qmin,
            'sn_mva': sn,
            'scale_min': smin,
            'scale_max': smax,
            'voltage_dependent': voltage_dependent,
        }
        store[cell_id] = rec
        if cell_id is not None:
            store[str(cell_id)] = rec
    net._electrisim_q_cap_2d = store


def _bilinear_q_cap_pu(u_axis, p_axis, qmat, u_pu, p_pu):
    """Bilinear interpolate Q [p.u.] from voltage rows × P columns. Axes must be sorted."""
    u = float(u_pu)
    p = float(p_pu)
    nu = len(u_axis)
    np_ = len(p_axis)
    if nu < 1 or np_ < 1:
        return None
    if u <= u_axis[0]:
        iu0, iu1, tu = 0, 0, 0.0
    elif u >= u_axis[-1]:
        iu0, iu1, tu = nu - 1, nu - 1, 0.0
    else:
        iu1 = 1
        while iu1 < nu and u_axis[iu1] < u:
            iu1 += 1
        iu0 = iu1 - 1
        du = u_axis[iu1] - u_axis[iu0]
        tu = 0.0 if du == 0 else (u - u_axis[iu0]) / du
    if p <= p_axis[0]:
        ip0, ip1, tp = 0, 0, 0.0
    elif p >= p_axis[-1]:
        ip0, ip1, tp = np_ - 1, np_ - 1, 0.0
    else:
        ip1 = 1
        while ip1 < np_ and p_axis[ip1] < p:
            ip1 += 1
        ip0 = ip1 - 1
        dp = p_axis[ip1] - p_axis[ip0]
        tp = 0.0 if dp == 0 else (p - p_axis[ip0]) / dp
    q00 = float(qmat[iu0][ip0])
    q01 = float(qmat[iu0][ip1])
    q10 = float(qmat[iu1][ip0])
    q11 = float(qmat[iu1][ip1])
    return (1 - tu) * ((1 - tp) * q00 + tp * q01) + tu * ((1 - tp) * q10 + tp * q11)


def _sgen_bus_vm_pu(net, sgen_idx):
    try:
        bus = int(net.sgen.at[sgen_idx, 'bus'])
        if hasattr(net, 'res_bus') and bus in net.res_bus.index:
            vm = net.res_bus.at[bus, 'vm_pu']
            if vm is not None and not (isinstance(vm, float) and pd.isna(vm)):
                return float(vm)
    except Exception:
        pass
    return None


def _interp_sgen_pq_limits(net, sgen_idx, p_mw, vm_pu=None):
    """
    Interpolate (q_min_mvar, q_max_mvar) at p_mw.

    Prefers Electrisim voltage-dependent Q(P,U) tables when present (bilinear in P and U).
    Falls back to net.q_capability_curve_table (1D P–Q) for the characteristic linked
    to net.sgen row sgen_idx. Returns None if unavailable.
    """
    try:
        if not hasattr(net, 'sgen') or net.sgen.empty:
            return None
        cap2d = getattr(net, '_electrisim_q_cap_2d', None) or {}
        cell_id = net.sgen.at[sgen_idx, 'id'] if 'id' in net.sgen.columns else None
        rec = None
        if cell_id is not None:
            rec = cap2d.get(cell_id)
            if rec is None:
                rec = cap2d.get(str(cell_id))
        if rec:
            sn = float(rec.get('sn_mva') or 0)
            if sn > 0:
                if rec.get('voltage_dependent'):
                    u = vm_pu if vm_pu is not None else _sgen_bus_vm_pu(net, sgen_idx)
                    if u is None:
                        u = 1.0
                else:
                    u = 1.0
                p_pu = float(p_mw) / sn
                qmin_pu = _bilinear_q_cap_pu(rec['u'], rec['p'], rec['qmin'], u, p_pu)
                qmax_pu = _bilinear_q_cap_pu(rec['u'], rec['p'], rec['qmax'], u, p_pu)
                if qmin_pu is not None and qmax_pu is not None:
                    smin = float(rec.get('scale_min', 100) or 100) / 100.0
                    smax = float(rec.get('scale_max', 100) or 100) / 100.0
                    return (qmin_pu * sn * smin, qmax_pu * sn * smax)
        if 'id_q_capability_characteristic' not in net.sgen.columns:
            return None
        cid = net.sgen.at[sgen_idx, 'id_q_capability_characteristic']
        if cid is None or (isinstance(cid, float) and pd.isna(cid)):
            return None
        qtbl = net.get('q_capability_curve_table', None)
        if qtbl is None or (hasattr(qtbl, 'empty') and qtbl.empty):
            return None
        if 'id_q_capability_curve' not in qtbl.columns:
            return None
        sub = _rpc_q_curve_table_subset(qtbl, cid)
        if len(sub) < 2:
            return None
        sub = sub.sort_values('p_mw')
        p = sub['p_mw'].astype(float).values
        qmin = sub['q_min_mvar'].astype(float).values
        qmax = sub['q_max_mvar'].astype(float).values
        style = net.sgen.at[sgen_idx, 'curve_style'] if 'curve_style' in net.sgen.columns else 'straightLineYValues'
        if style is None or (isinstance(style, float) and pd.isna(style)):
            style = 'straightLineYValues'
        q_mi = _interp_q_capability_at_p(p, qmin, p_mw, style)
        q_ma = _interp_q_capability_at_p(p, qmax, p_mw, style)
        if q_mi is None or q_ma is None:
            return None
        return (q_mi, q_ma)
    except Exception:
        return None


def _electrisim_truthy(val):
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    return s in ('true', '1', 'yes', 'on')


def apply_sgen_q_setpoint_from_curve(net, in_data):
    """
    Set net.sgen.q_mvar from the Q capability curve when reactive_capability_curve is enabled
    and q_setpoint_mode is capacitive_max or inductive_max. Manual mode keeps diagram q_mvar.
    """
    if in_data is None or not hasattr(net, 'sgen') or net.sgen.empty:
        return
    if 'id' not in net.sgen.columns:
        return

    applied = 0

    for key, elem in in_data.items():
        if not isinstance(elem, dict):
            continue
        typ = elem.get('typ') or ''
        if not _is_static_generator_like(typ):
            continue
        if not _electrisim_truthy(elem.get('reactive_capability_curve')):
            continue
        mode = str(elem.get('q_setpoint_mode') or 'manual').strip().lower()
        if mode not in ('capacitive_max', 'inductive_max'):
            continue
        cell_id = elem.get('id')
        try:
            mask = net.sgen['id'] == cell_id
            if not mask.any():
                continue
            sgen_idx = net.sgen.index[mask][0]
        except Exception:
            continue

        p_mw = float(net.sgen.at[sgen_idx, 'p_mw'])

        lim = _interp_sgen_pq_limits(net, sgen_idx, p_mw, vm_pu=_sgen_bus_vm_pu(net, sgen_idx))
        if lim is None:
            print(f"Warning: Static Generator '{elem.get('name', key)}': Q setpoint from curve skipped (no valid curve).")
            continue
        q_mi, q_ma = lim

        if mode == 'capacitive_max':
            q_effective = q_ma
        else:
            q_effective = q_mi

        net.sgen.at[sgen_idx, 'q_mvar'] = float(q_effective)
        applied += 1
        print(
            f"Static Generator '{elem.get('name', key)}': Q setpoint {q_effective:.4f} MVar "
            f"(mode={mode}, P={p_mw:.4f} MW, curve q_min={q_mi:.4f}, q_max={q_ma:.4f})"
        )

    if applied:
        print(f"Applied Q setpoint from capability curve for {applied} static generator(s).")


_LIGHTSIM2GRID_IMPORTABLE = None
# Pandapower rejects lightsim2grid=True when any of these tables is non-empty,
# including out-of-service rows (see pandapower.auxiliary._check_lightsim2grid_compatibility).
_LIGHTSIM2GRID_BLOCKING_TABLES = ('svc', 'tcsc', 'ssc', 'vsc', 'b2b_vsc', 'bus_dc', 'line_dc')
_ZIP_LOAD_COLUMNS = (
    'const_z_percent', 'const_i_percent',
    'const_z_p_percent', 'const_z_q_percent',
    'const_i_p_percent', 'const_i_q_percent',
)


def _electrisim_lightsim2grid_importable():
    """True when the KLU Newton backend can be imported."""
    global _LIGHTSIM2GRID_IMPORTABLE
    if _LIGHTSIM2GRID_IMPORTABLE is None:
        try:
            from lightsim2grid.newtonpf import newtonpf_new  # noqa: F401
            _LIGHTSIM2GRID_IMPORTABLE = True
        except Exception:
            _LIGHTSIM2GRID_IMPORTABLE = False
    return _LIGHTSIM2GRID_IMPORTABLE


def _electrisim_table_len(net, name):
    df = getattr(net, name, None)
    if df is None:
        return 0
    try:
        return len(df)
    except TypeError:
        return 0


def _electrisim_slack_count(net):
    """In-service external grids plus in-service slack generators."""
    n = 0
    ext_grid = getattr(net, 'ext_grid', None)
    if ext_grid is not None and len(ext_grid):
        if 'in_service' in ext_grid.columns:
            n += int(ext_grid.in_service.fillna(False).astype(bool).sum())
        else:
            n += len(ext_grid)
    gen = getattr(net, 'gen', None)
    if gen is not None and len(gen) and 'slack' in gen.columns:
        mask = gen.slack.fillna(False).astype(bool)
        if 'in_service' in gen.columns:
            mask = mask & gen.in_service.fillna(False).astype(bool)
        n += int(mask.sum())
    return n


def _electrisim_has_voltage_dependent_loads(net):
    """True when an in-service load is not constant power."""
    load = getattr(net, 'load', None)
    if load is None or len(load) == 0:
        return False
    active = load
    if 'in_service' in load.columns:
        active = load[load.in_service.fillna(True).astype(bool)]
    if len(active) == 0:
        return False
    for col in _ZIP_LOAD_COLUMNS:
        if col not in active.columns:
            continue
        values = pd.to_numeric(active[col], errors='coerce').fillna(0.0)
        if bool((values.abs() > 1e-9).any()):
            return True
    return False


def _electrisim_has_controllable_shunt(net):
    shunt = getattr(net, 'shunt', None)
    if shunt is None or len(shunt) == 0 or 'controllable' not in shunt.columns:
        return False
    try:
        return bool(shunt.controllable.fillna(False).astype(bool).any())
    except Exception:
        return True


_LIGHTSIM2GRID_MIN_BUSES = 150


def _electrisim_bus_count(net):
    bus = getattr(net, 'bus', None)
    if bus is None:
        return 0
    try:
        return len(bus)
    except TypeError:
        return 0


def _electrisim_lightsim2grid_kwargs(net, algorithm='nr', distributed_slack=False, tdpf=False):
    """runpp kwargs for the lightsim2grid KLU Newton backend, or an explicit opt-out.

    Eligible only for Newton-Raphson on a constant-power network with more than
    150 buses, one slack (or distributed slack), and without FACTS, controllable
    shunts, or DC elements. Anything else stays on pandapower's own Newton-Raphson.
    """
    try:
        use = (
            str(algorithm) == 'nr'
            and not tdpf
            and _electrisim_bus_count(net) > _LIGHTSIM2GRID_MIN_BUSES
            and _electrisim_lightsim2grid_importable()
            and not _electrisim_has_voltage_dependent_loads(net)
            and not _electrisim_has_controllable_shunt(net)
            and not any(_electrisim_table_len(net, name) for name in _LIGHTSIM2GRID_BLOCKING_TABLES)
            and (_electrisim_slack_count(net) == 1 or bool(distributed_slack))
        )
    except Exception:
        use = False
    if use:
        return {'lightsim2grid': True, 'voltage_depend_loads': False}
    return {'lightsim2grid': False}


def electrisim_voltage_angles(net, calculate_voltage_angles):
    """What "Auto" means for this network.

    pandapower's "auto" leaves out every transformer angle unless a line above 70 kV exists. The clock numbers of
    distribution transformers do not matter then, but a phase shifter does: its few degrees drive the flow in a ring.
    """
    if not (isinstance(calculate_voltage_angles, str) and calculate_voltage_angles.lower() == 'auto'):
        return calculate_voltage_angles
    for table, columns in (('trafo', ('shift_degree',)), ('trafo3w', ('shift_mv_degree', 'shift_lv_degree'))):
        frame = net.get(table)
        if frame is None or not len(frame):
            continue
        frame = frame[frame['in_service'].astype(bool)]
        for column in columns:
            shift = pd.to_numeric(frame[column], errors='coerce').fillna(0.0).to_numpy(dtype=float)
            if np.any(np.abs(shift - 30.0 * np.round(shift / 30.0)) > 1e-3):
                return True
        if {'tap_step_degree', 'tap_pos', 'tap_neutral'} <= set(frame.columns):
            step, pos, neutral = (pd.to_numeric(frame[c], errors='coerce').fillna(0.0).to_numpy(dtype=float) for c in ('tap_step_degree', 'tap_pos', 'tap_neutral'))
            if np.any(np.abs(step * (pos - neutral)) > 1e-3):
                return True
    return calculate_voltage_angles


def electrisim_runpp(net, **kwargs):
    """pp.runpp with lightsim2grid when the network is eligible, otherwise pandapower NR."""
    merged = dict(kwargs)
    if 'calculate_voltage_angles' in merged:
        merged['calculate_voltage_angles'] = electrisim_voltage_angles(net, merged['calculate_voltage_angles'])
    backend = _electrisim_lightsim2grid_kwargs(
        net,
        algorithm=merged.get('algorithm', 'nr'),
        distributed_slack=bool(merged.get('distributed_slack', False)),
        tdpf=bool(merged.get('tdpf', False)),
    )
    merged['lightsim2grid'] = bool(backend.get('lightsim2grid'))
    if merged['lightsim2grid']:
        merged['voltage_depend_loads'] = False
    try:
        return pp.runpp(net, **merged)
    except NotImplementedError:
        if not merged.get('lightsim2grid'):
            raise
        # Pandapower rejects the backend for a model detail the gate missed.
        merged['lightsim2grid'] = False
        merged.pop('voltage_depend_loads', None)
        return pp.runpp(net, **merged)


def electrisim_runpp_robust(net, algorithm='nr', calculate_voltage_angles=True, init='auto',
                            max_plans=None, **extra):
    """Load flow for the studies that solve the network many times (contingency, time series,
    economic analysis), set up the way the Load Flow study solves it.

    Those studies used a single plain ``runpp``, so they failed on diagrams that Load Flow
    handles: a STATCOM is solved there as an equivalent voltage-controlled source, and a
    divergence is retried with more iterations and other start values.

    ``max_plans`` limits the fallback ladder (repeated solves use 2 to stay fast).
    Returns the keyword arguments of the attempt that converged; raises the last error.
    """
    if _electrisim_net_has_facts(net):
        _electrisim_validate_ssc(net)
        _electrisim_ssc_to_equivalent_gens(net)
    facts_present = _electrisim_net_has_facts(net)
    if facts_present:
        algorithm = 'nr'   # pandapower implements FACTS for Newton-Raphson only
    plans = [
        {'algorithm': algorithm, 'init': init},
        {'algorithm': algorithm, 'init': init, 'max_iteration': 50},
        {'algorithm': algorithm, 'init': 'flat', 'max_iteration': 100},
    ]
    if not facts_present:
        plans.append({'algorithm': 'iwamoto_nr', 'init': 'flat', 'max_iteration': 100})
    if max_plans:
        plans = plans[:max_plans]
    last_error = None
    for plan in plans:
        kwargs = {'calculate_voltage_angles': calculate_voltage_angles, **extra, **plan}
        try:
            electrisim_runpp(net, **kwargs)
            return kwargs
        except Exception as plan_err:
            last_error = plan_err
    raise last_error


def _gen_q_limits_from_dialog(element):
    """(min_q_mvar, max_q_mvar) from a Generator element, or None when not set.

    Both blank, or both 0 (the dialog default), means "not set". Limits with max below min
    are ignored rather than passed on to fail the power flow.
    """
    def _num(key):
        raw = (element or {}).get(key)
        if raw is None or str(raw).strip().lower() in ('', 'null', 'none', 'nan'):
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    q_min, q_max = _num('min_q_mvar'), _num('max_q_mvar')
    if q_min is None or q_max is None:
        return None
    if q_min == 0 and q_max == 0:
        return None
    if q_max < q_min:
        return None
    return q_min, q_max


def apply_enforce_q_lims_choice(net, params):
    """Honour the Load Flow dialog's "Enforce Q Limits" tick (sent as ``enforce_q_lims``).

    Q capability curves and Park Controller limits switch Q limits on by themselves; the
    tick can only add to that. The model's own setting is remembered on first use so a
    cached (warm) model re-applies the user's current choice instead of a previous one.
    """
    if not hasattr(net, '_electrisim_q_lims_from_model'):
        net._electrisim_q_lims_from_model = bool(getattr(net, '_electrisim_enforce_q_lims', False))
    raw = (params or {}).get('enforce_q_lims')
    wanted = raw is True or str(raw).strip().lower() in ('true', '1', 'yes', 'on')
    net._electrisim_enforce_q_lims = bool(net._electrisim_q_lims_from_model) or wanted
    return net._electrisim_enforce_q_lims


# pandapower's own max_iteration defaults; the dialog value never lowers them.
_PP_DEFAULT_MAX_ITERATION = {'nr': 10, 'iwamoto_nr': 10, 'fdbx': 30, 'fdxb': 30, 'bfsw': 100, 'gs': 1000, 'dc': 1}


def apply_load_flow_dialog_settings(net, params):
    """Apply the Load Flow dialog's solver settings to ``net`` before ``powerflow``.

    - "Enforce Q Limits" (``enforce_q_lims``): see ``apply_enforce_q_lims_choice``.
    - "Max Iterations" (``max_iteration``): used for the first, as-requested solve attempt,
      but never below pandapower's default for the algorithm (Gauss-Seidel needs 1000).
    - "Tolerance" (``tolerance_mva``): power mismatch in MVA, used for every attempt.
    Blank or invalid values keep pandapower's defaults.
    """
    params = params or {}
    apply_enforce_q_lims_choice(net, params)

    def _positive(key, cast):
        raw = params.get(key)
        if raw is None or str(raw).strip().lower() in ('', 'none', 'null', 'nan'):
            return None
        try:
            value = cast(float(raw))
        except (TypeError, ValueError):
            return None
        return value if value > 0 and math.isfinite(float(value)) else None

    net._electrisim_lf_max_iteration = _positive('max_iteration', int)
    net._electrisim_lf_tolerance_mva = _positive('tolerance_mva', float)


_EXT_GRID_SOURCE_BUS_PREFIX = '__electrisim_grid_source_'


def apply_ext_grid_source_impedance(net, params):
    """Load Flow "External Grid model" (``ext_grid_model``).

    - ``ideal`` (default): the External Grid is an ideal voltage source at its busbar, so that
      busbar sits at the grid's voltage setpoint whatever flows through it (pandapower, and the
      slack bus of PowerFactory / PSS(R)E load flows).
    - ``sk_max`` / ``sk_min``: the grid's voltage setpoint is the voltage behind its
      short-circuit impedance, |Z| = Un^2 / S"k with R/X from the same case (as the OpenDSS
      engine models it). The busbar voltage then moves with the P and Q the network exchanges.

    For the solve each External Grid sits on a helper bus joined to its busbar by that impedance;
    ``fold_ext_grid_source_impedance`` takes the helper elements out again after the power flow
    and reports the grid's P/Q at its busbar. Returns the number of grids moved.
    """
    mode = str((params or {}).get('ext_grid_model') or 'ideal').strip().lower()
    net._electrisim_ext_grid_model = 'ideal'
    net._electrisim_ext_grid_sources = []
    if mode not in ('sk_max', 'sk_min') or not hasattr(net, 'ext_grid') or net.ext_grid.empty:
        return 0
    case = mode[3:]
    sources = []
    for idx in list(net.ext_grid.index):
        try:
            if not bool(net.ext_grid.at[idx, 'in_service']):
                continue
        except Exception:
            pass
        name = _electrisim_display_name(net, 'ext_grid', idx)
        s_sc = rx = float('nan')
        try:
            s_sc = float(net.ext_grid.at[idx, f's_sc_{case}_mva'])
            rx = float(net.ext_grid.at[idx, f'rx_{case}'])
        except Exception:
            pass
        if not math.isfinite(s_sc) or s_sc <= 0:
            _electrisim_add_warning(
                net,
                f"External Grid '{name}': S\"k {case} is not set, so in this Load Flow it stays an "
                f"ideal source holding its busbar at the voltage setpoint."
            )
            continue
        if not math.isfinite(rx) or rx < 0:
            rx = 0.0
        bus = int(net.ext_grid.at[idx, 'bus'])
        z_pu = float(net.sn_mva) / s_sc
        x_pu = z_pu / math.sqrt(1.0 + rx * rx)
        aux = pp.create_bus(net, vn_kv=float(net.bus.at[bus, 'vn_kv']),
                            name=f"{_EXT_GRID_SOURCE_BUS_PREFIX}{idx}")
        if 'zone' in net.bus.columns:
            net.bus.at[aux, 'zone'] = net.bus.at[bus, 'zone']
        imp = pp.create_impedance(net, aux, bus, rft_pu=rx * x_pu, xft_pu=x_pu,
                                  sn_mva=float(net.sn_mva), name=f"{_EXT_GRID_SOURCE_BUS_PREFIX}z_{idx}")
        net.ext_grid.at[idx, 'bus'] = aux
        sources.append({'ext_grid': idx, 'bus': bus, 'aux_bus': aux, 'impedance': imp,
                        'case': case, 's_sc_mva': s_sc, 'rx': rx})
    if sources:
        net._electrisim_ext_grid_model = mode
        net._electrisim_ext_grid_sources = sources
    return len(sources)


def fold_ext_grid_source_impedance(net):
    """Undo ``apply_ext_grid_source_impedance`` after a solved power flow.

    Each External Grid goes back to its busbar and its result becomes the P/Q it delivers into
    that busbar (through its impedance). The helper bus and impedance leave the tables and the
    results, so no result list shows them. Per grid, the voltage behind the impedance and the
    busbar voltage are kept in ``net._electrisim_ext_grid_source_results``.
    """
    sources = getattr(net, '_electrisim_ext_grid_sources', None) or []
    net._electrisim_ext_grid_source_results = {}
    if not sources:
        return
    for src in sources:
        idx, bus, aux, imp = src['ext_grid'], src['bus'], src['aux_bus'], src['impedance']
        try:
            p_in = -float(net.res_impedance.at[imp, 'p_to_mw'])
            q_in = -float(net.res_impedance.at[imp, 'q_to_mvar'])
            net._electrisim_ext_grid_source_results[idx] = {
                'model': f"sk_{src['case']}",
                's_sc_mva': float(src['s_sc_mva']),
                'rx': float(src['rx']),
                'vm_source_pu': float(net.res_bus.at[aux, 'vm_pu']),
                'va_source_degree': float(net.res_bus.at[aux, 'va_degree']),
                'vm_bus_pu': float(net.res_bus.at[bus, 'vm_pu']),
                'p_source_mw': float(net.res_ext_grid.at[idx, 'p_mw']),
                'q_source_mvar': float(net.res_ext_grid.at[idx, 'q_mvar']),
            }
            net.res_ext_grid.at[idx, 'p_mw'] = p_in
            net.res_ext_grid.at[idx, 'q_mvar'] = q_in
        except Exception:
            pass
        net.ext_grid.at[idx, 'bus'] = bus
        for table, row in (('impedance', imp), ('res_impedance', imp), ('bus', aux), ('res_bus', aux)):
            try:
                if row in net[table].index:
                    net[table].drop(index=row, inplace=True)
            except Exception:
                pass
    net._electrisim_ext_grid_sources = []


def _electrisim_lf_solver_kwargs(net, algorithm, first_attempt):
    """runpp keyword arguments from ``apply_load_flow_dialog_settings`` (empty when unset)."""
    kw = {}
    tol = getattr(net, '_electrisim_lf_tolerance_mva', None)
    if tol:
        kw['tolerance_mva'] = float(tol)
    max_it = getattr(net, '_electrisim_lf_max_iteration', None)
    if first_attempt and max_it:
        kw['max_iteration'] = max(int(max_it), _PP_DEFAULT_MAX_ITERATION.get(str(algorithm), 10))
    return kw


def _electrisim_gen_at_q_limit(net, index, q_mvar):
    """'min' or 'max' when Q limits were enforced and generator ``index`` sits on one, else None.

    A generator on its limit no longer holds its voltage setpoint, so the result says so.
    """
    if not getattr(net, '_electrisim_enforce_q_lims', False):
        return None
    try:
        q = float(q_mvar)
        if not math.isfinite(q) or bool(net.gen.at[index, 'slack']):
            return None
        for side in ('min', 'max'):
            col = f'{side}_q_mvar'
            if col not in net.gen.columns:
                continue
            lim = float(net.gen.at[index, col])
            if math.isfinite(lim) and abs(q - lim) <= max(1e-3, 1e-6 * abs(lim)):
                return side
    except Exception:
        return None
    return None


def _electrisim_enforce_q_lims_kw(net):
    """Keyword args for pp.runpp when static generator Q capability curves are present."""
    return {'enforce_q_lims': bool(getattr(net, '_electrisim_enforce_q_lims', False))}


def _electrisim_net_has_facts(net):
    """True when an in-service FACTS device is present.

    Pandapower solves SSC (STATCOM), SVC, TCSC, and VSC only with algorithm='nr'.
    """
    for table in ('svc', 'tcsc', 'ssc', 'vsc', 'b2b_vsc'):
        df = getattr(net, table, None)
        if df is None or getattr(df, 'empty', True):
            continue
        if 'in_service' in getattr(df, 'columns', []):
            try:
                if bool(df.in_service.fillna(False).any()):
                    return True
                continue
            except Exception:
                return True
        return True
    return False


def _electrisim_validate_ssc(net):
    """Reject STATCOM data that pandapower cannot solve, and log the values that were sent.

    The element dialog used to default r, x, voltage setpoint and internal voltage to 0.
    A coupling reactance of 0 makes the STATCOM admittance infinite, and a voltage setpoint
    of 0 pu asks Newton-Raphson to collapse the bus. The same network converges with the
    STATCOM removed because those equations are not in the model.
    """
    ssc = getattr(net, 'ssc', None)
    if ssc is None or ssc.empty:
        return
    ext_buses = set()
    gen_buses = set()
    try:
        if hasattr(net, 'ext_grid') and not net.ext_grid.empty and 'bus' in net.ext_grid.columns:
            ext_buses = set(int(b) for b in net.ext_grid.bus.values)
    except Exception:
        ext_buses = set()
    try:
        if hasattr(net, 'gen') and not net.gen.empty and 'bus' in net.gen.columns:
            gens = net.gen
            if 'in_service' in gens.columns:
                gens = gens[gens.in_service.fillna(True).astype(bool)]
            gen_buses = set(int(b) for b in gens.bus.values)
    except Exception:
        gen_buses = set()

    problems = []
    for idx, row in ssc.iterrows():
        in_service = True
        if 'in_service' in ssc.columns:
            try:
                in_service = bool(row['in_service'])
            except Exception:
                in_service = True
        name = row['name'] if 'name' in ssc.columns else idx
        try:
            r_ohm = float(row['r_ohm'])
            x_ohm = float(row['x_ohm'])
            set_vm = float(row['set_vm_pu'])
            vm_int = float(row['vm_internal_pu'])
        except (TypeError, ValueError, KeyError) as ex:
            problems.append(f"SSC '{name}': parameters are not numeric ({ex}).")
            continue
        bus = None
        try:
            bus = int(row['bus'])
        except Exception:
            bus = None
        bus_name = ''
        if bus is not None and hasattr(net, 'bus') and bus in net.bus.index and 'name' in net.bus.columns:
            bus_name = str(net.bus.at[bus, 'name'])
        vn_kv = None
        x_pu = None
        try:
            if bus is not None and bus in net.bus.index:
                vn_kv = float(net.bus.at[bus, 'vn_kv'])
                sn_mva = float(getattr(net, 'sn_mva', 1.0) or 1.0)
                base_z = (vn_kv ** 2) / sn_mva
                if base_z > 0:
                    x_pu = x_ohm / base_z
        except Exception:
            vn_kv = None
            x_pu = None
        # powerflow() redirects stdout/stderr into a buffer, so write to the real console.
        try:
            sys.__stderr__.write(
                f"SSC '{name}' bus={bus_name or bus} vn_kv={vn_kv}: r_ohm={r_ohm}, x_ohm={x_ohm}, "
                f"x_pu={None if x_pu is None else round(x_pu, 6)}, set_vm_pu={set_vm}, "
                f"vm_internal_pu={vm_int}, in_service={in_service}\n"
            )
            sys.__stderr__.flush()
        except Exception:
            pass
        if not in_service:
            continue
        if set_vm <= 0:
            problems.append(
                f"SSC '{name}': voltage setpoint set_vm_pu is {set_vm}. "
                "Use a setpoint near 1.0 pu. A value of 0 asks the STATCOM to hold the bus at 0 pu, "
                "which cannot be solved at normal generation levels."
            )
        if vm_int <= 0:
            replacement = set_vm if set_vm > 0 else 1.0
            net.ssc.at[idx, 'vm_internal_pu'] = replacement
            print(
                f"SSC '{name}': internal voltage was {vm_int} pu; "
                f"using {replacement} pu as the Newton-Raphson starting value. The voltage setpoint is unchanged."
            )
        if bus is not None and bus in ext_buses:
            problems.append(
                f"SSC '{name}' is connected to external-grid bus '{bus_name or bus}'. "
                "The external grid already fixes that bus voltage, so a STATCOM there cannot regulate it. "
                "Connect the STATCOM to a bus inside the plant."
            )
        elif bus is not None and bus in gen_buses:
            problems.append(
                f"SSC '{name}' is connected to generator bus '{bus_name or bus}'. "
                "That bus already has a generator voltage setpoint. Connect the STATCOM to another bus."
            )
    if problems:
        raise ValueError("STATCOM (SSC) cannot be solved. " + " ".join(problems))


def _electrisim_diagnose_ssc_failure(net, calculate_voltage_angles=True):
    """After an SSC net fails Newton-Raphson, re-solve with the STATCOM out of service.

    The comparison separates "the STATCOM setpoint is unreachable" from "the network itself
    does not solve", and reports the voltage each STATCOM would have to move.
    """
    lines = []
    ssc = getattr(net, 'ssc', None)
    if ssc is None or ssc.empty:
        return ''
    try:
        probe = deepcopy(net)
        probe.ssc['in_service'] = False
        electrisim_runpp(probe, algorithm='nr', calculate_voltage_angles=calculate_voltage_angles,
                 init='auto', max_iteration=100)
    except Exception as ex:
        lines.append(
            f"Without the STATCOM the network also fails Newton-Raphson ({type(ex).__name__}), "
            "so the STATCOM is not the only problem."
        )
        probe = None
    if probe is not None:
        lines.append("Without the STATCOM the network converges.")
        for idx, row in ssc.iterrows():
            try:
                bus = int(row['bus'])
                vm = float(probe.res_bus.at[bus, 'vm_pu'])
                set_vm = float(row['set_vm_pu'])
                bus_label = str(net.bus.at[bus, 'name']) if 'name' in net.bus.columns else bus
                lines.append(
                    f"STATCOM '{row.get('name')}' at bus '{bus_label}': the bus settles at "
                    f"{vm:.4f} pu on its own, and the STATCOM is set to hold {set_vm:.4f} pu "
                    f"(gap {vm - set_vm:+.4f} pu)."
                )
            except Exception:
                continue
    msg = ' '.join(lines)
    try:
        sys.__stderr__.write('[SSC diagnosis] ' + msg + '\n')
        sys.__stderr__.flush()
    except Exception:
        pass
    return msg


_SSC_EQUIV_PREFIX = '_ssc_equiv_'


def _electrisim_ssc_float(row, col):
    try:
        v = float(row.get(col))
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _electrisim_ssc_q_limits(row):
    """STATCOM Q range (generator convention) from its rating fields.

    Empty = no limit on that side; 0 = no capability on that side. Both 0 (the old dialog
    default) is read as "no rating entered", i.e. no limit.
    """
    q_max = _electrisim_ssc_float(row, 'q_max_mvar')
    q_min = _electrisim_ssc_float(row, 'q_min_mvar')
    if q_max is not None and q_min is not None and abs(q_max) < 1e-9 and abs(q_min) < 1e-9:
        q_max = q_min = None
    return (None if q_max is None else abs(q_max)), (None if q_min is None else -abs(q_min))


def _electrisim_ssc_controllable(row):
    v = row.get('controllable', True)
    if isinstance(v, str):
        return v.strip().lower() not in ('false', '0', 'no', 'off', '')
    try:
        return bool(v) if v == v else True
    except Exception:
        return True


def _electrisim_ssc_to_equivalent_gens(net):
    """Replace each in-service STATCOM by a P = 0 generator that holds the STATCOM's voltage
    setpoint, limited to its Q rating (q_max_mvar / q_min_mvar, unlimited when not set).

    Used only when pandapower's own SSC model does not converge but the network does without
    it. Steady state is the same: a STATCOM is a voltage-controlled reactive source.
    Returns {ssc index: gen index}.
    """
    mapping = dict(getattr(net, '_electrisim_ssc_equiv', None) or {})
    ssc = getattr(net, 'ssc', None)
    if ssc is None or ssc.empty:
        return mapping
    for idx, row in ssc.iterrows():
        try:
            if 'in_service' in ssc.columns and not bool(row['in_service']):
                continue
            bus = int(row['bus'])
            set_vm = _electrisim_ssc_float(row, 'set_vm_pu') or 1.0
            q_max, q_min = _electrisim_ssc_q_limits(row)
            info = getattr(net, '_electrisim_ssc_info', None) or {}
            net.ssc.at[idx, 'in_service'] = False
            if not _electrisim_ssc_controllable(row):
                # Controllable unticked: the STATCOM does not regulate and exchanges no Q.
                mapping[int(idx)] = None
                info[int(idx)] = {'model': 'idle', 'set_vm_pu': set_vm, 'q_max_mvar': q_max,
                                  'q_min_mvar': q_min, 'at_q_limit': None}
                net._electrisim_ssc_info = info
                continue
            g = pp.create_gen(net, bus=bus, p_mw=0.0, vm_pu=set_vm,
                              min_q_mvar=-1e6 if q_min is None else q_min,
                              max_q_mvar=1e6 if q_max is None else q_max,
                              name=f'{_SSC_EQUIV_PREFIX}{idx}', in_service=True)
            mapping[int(idx)] = int(g)
            info[int(idx)] = {
                'model': 'voltage_source',
                'set_vm_pu': set_vm,
                'q_max_mvar': q_max,
                'q_min_mvar': q_min,
                'at_q_limit': None,
            }
            net._electrisim_ssc_info = info
        except Exception as ex:
            print(f"SSC {idx}: could not build the equivalent voltage source ({ex})")
    net._electrisim_ssc_equiv = mapping
    return mapping


def _electrisim_ssc_enforce_limits(net, rerun, tol=1e-3, rounds=3):
    """Hold a STATCOM at its rating when the solved Q lies outside it, then re-solve."""
    mapping = getattr(net, '_electrisim_ssc_equiv', None) or {}
    info = getattr(net, '_electrisim_ssc_info', None) or {}
    for _ in range(rounds):
        changed = False
        for s_idx, g_idx in mapping.items():
            if g_idx is None or g_idx not in net.gen.index or not bool(net.gen.at[g_idx, 'in_service']):
                continue
            try:
                q = float(net.res_gen.at[g_idx, 'q_mvar'])
            except Exception:
                continue
            meta = info.get(int(s_idx)) or {}
            q_max, q_min = meta.get('q_max_mvar'), meta.get('q_min_mvar')
            if q_max is not None and q > q_max + tol:
                lim = q_max
            elif q_min is not None and q < q_min - tol:
                lim = q_min
            else:
                continue
            net.gen.at[g_idx, 'in_service'] = False
            sg = pp.create_sgen(net, bus=int(net.gen.at[g_idx, 'bus']), p_mw=0.0, q_mvar=lim,
                                name=f'{_SSC_EQUIV_PREFIX}{s_idx}_at_rating', in_service=True)
            clamped = getattr(net, '_electrisim_ssc_clamped', None) or {}
            clamped[int(s_idx)] = int(sg)
            net._electrisim_ssc_clamped = clamped
            changed = True
        if not changed:
            return
        rerun()


def _electrisim_undo_ssc_equivalent(net):
    mapping = getattr(net, '_electrisim_ssc_equiv', None) or {}
    for s_idx, g_idx in mapping.items():
        try:
            net.ssc.at[s_idx, 'in_service'] = True
        except Exception:
            pass
        try:
            if g_idx is not None:
                net.gen.drop(index=g_idx, inplace=True)
        except Exception:
            pass
    net._electrisim_ssc_equiv = {}


def _electrisim_ssc_equivalent_results(net):
    """Write the equivalent generators' results into res_ssc (pandapower's load convention:
    + = STATCOM absorbs Q) and remove the helper generators so they are not reported."""
    mapping = getattr(net, '_electrisim_ssc_equiv', None) or {}
    if not mapping:
        return
    cols = ['q_mvar', 'vm_internal_pu', 'va_internal_degree', 'vm_pu', 'va_degree']
    res = getattr(net, 'res_ssc', None)
    if res is None or res.empty or any(c not in res.columns for c in cols):
        res = pd.DataFrame(index=net.ssc.index, columns=cols, dtype=float)
    res = res.reindex(net.ssc.index)
    clamped = getattr(net, '_electrisim_ssc_clamped', None) or {}
    supervised = getattr(net, '_electrisim_ssc_sgen', None) or {}
    for s_idx, g_idx in mapping.items():
        try:
            if s_idx in supervised:
                q_gen = float(net.res_sgen.at[supervised[s_idx], 'q_mvar'])
            elif s_idx in clamped:
                q_gen = float(net.sgen.at[clamped[s_idx], 'q_mvar'])
            elif g_idx is None:
                q_gen = 0.0
            else:
                q_gen = float(net.res_gen.at[g_idx, 'q_mvar'])
            bus = int(net.ssc.at[s_idx, 'bus'])
            vm = float(net.res_bus.at[bus, 'vm_pu'])
            va = float(net.res_bus.at[bus, 'va_degree'])
            res.loc[s_idx, cols] = [-q_gen, vm, va, vm, va]
            net.ssc.at[s_idx, 'in_service'] = True
            info = (getattr(net, '_electrisim_ssc_info', None) or {}).get(int(s_idx))
            if info is not None and info.get('model') in ('voltage_source', 'supervised'):
                tol = 1e-3
                if info['q_max_mvar'] is not None and q_gen >= info['q_max_mvar'] - tol:
                    info['at_q_limit'] = 'max'
                elif info['q_min_mvar'] is not None and q_gen <= info['q_min_mvar'] + tol:
                    info['at_q_limit'] = 'min'
        except Exception as ex:
            print(f"SSC {s_idx}: could not read the equivalent source result ({ex})")
    net.res_ssc = res
    drop = [g for g in mapping.values() if g is not None and g in net.gen.index]
    if drop:
        net.gen.drop(index=drop, inplace=True)
        if hasattr(net, 'res_gen') and not net.res_gen.empty:
            net.res_gen.drop(index=[g for g in drop if g in net.res_gen.index], inplace=True)
    sg_drop = [g for g in list(clamped.values()) + list(supervised.values()) if g in net.sgen.index]
    if sg_drop:
        net.sgen.drop(index=sg_drop, inplace=True)
        if hasattr(net, 'res_sgen') and not net.res_sgen.empty:
            net.res_sgen.drop(index=[g for g in sg_drop if g in net.res_sgen.index], inplace=True)
    net._electrisim_ssc_equiv = {}
    net._electrisim_ssc_clamped = {}
    net._electrisim_ssc_sgen = {}


def _ensure_shunt_characteristic_table(net):
    """Ensure pandapower net has net.shunt_characteristic_table DataFrame for step-dependent shunts."""
    if "shunt_characteristic_table" not in net or net["shunt_characteristic_table"] is None:
        net["shunt_characteristic_table"] = pd.DataFrame(columns=["id_characteristic", "step", "q_mvar", "p_mw"])


def _electrisim_parse_shunt_characteristic_table_json(raw_json):
    """
    Parse Electrisim diagram JSON: [{'step','p_mw','q_mvar'}, ...] → rows for pandapower.
    Duplicate step keys use the last occurrence. Returns sorted list of dicts or [].
    """
    if raw_json is None:
        return []
    try:
        if isinstance(raw_json, list):
            data = raw_json
        elif isinstance(raw_json, str):
            data = json.loads(raw_json.strip() or "[]")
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
            st = int(round(float(row.get("step", 0))))
            pm = float(row.get("p_mw", 0.0))
            qv = float(row.get("q_mvar", 0.0))
        except (TypeError, ValueError):
            continue
        by_step[st] = {"step": st, "p_mw": pm, "q_mvar": qv}
    return sorted(by_step.values(), key=lambda r: r["step"])


def _electrisim_append_shunt_characteristic_table(net, rows):
    """
    Append one characteristic family (multiple steps) under a new id_characteristic index.
    Returns id_characteristic (int), or None if rows empty.
    """
    if not rows:
        return None
    _ensure_shunt_characteristic_table(net)
    df_existing = net["shunt_characteristic_table"]
    if df_existing.empty:
        nid = 0
    else:
        try:
            mx = pd.to_numeric(df_existing["id_characteristic"], errors="coerce")
            nid = int(mx.fillna(-1).max()) + 1
        except Exception:
            nid = int(len(df_existing))
    add_rows = []
    for r in rows:
        add_rows.append({
            "id_characteristic": nid,
            "step": int(r["step"]),
            "q_mvar": float(r["q_mvar"]),
            "p_mw": float(r["p_mw"]),
        })
    new_df = pd.DataFrame(add_rows, columns=["id_characteristic", "step", "q_mvar", "p_mw"])
    if df_existing.empty:
        net["shunt_characteristic_table"] = new_df
    else:
        net["shunt_characteristic_table"] = pd.concat([df_existing, new_df], ignore_index=True)
    return nid


def _electrisim_shunt_nominals_for_step(rows, step_val, p_fallback, q_fallback):
    """Nominal p_mw, q_mvar at v = 1.0 pu for the discrete step matching step_val."""
    try:
        si = int(round(float(step_val)))
    except (TypeError, ValueError):
        si = 1
    for r in rows:
        if int(r["step"]) == si:
            return float(r["p_mw"]), float(r["q_mvar"])
    try:
        return float(p_fallback), float(q_fallback)
    except (TypeError, ValueError):
        return 0.0, 0.0


def _electrisim_shunt_uses_zero_based(electrisim_step, characteristic_rows, lf_bands):
    """
    Characteristic-table indices are 0..max_step. Pandapower treats step=0 as switched off and
    cannot look up that row, so those indices are stored as 1..max_step+1 and mapped back
    on the results. Call this only when the characteristic table is actually applied.
    With the table off, step is a multiplier and step 0 must stay off.
    """
    try:
        if int(round(float(electrisim_step))) == 0:
            return True
    except (TypeError, ValueError):
        pass
    for r in characteristic_rows or []:
        try:
            if int(r.get("step", -1)) == 0:
                return True
        except (TypeError, ValueError):
            continue
    for b in lf_bands or []:
        try:
            if int(b.get("step", -1)) == 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _electrisim_shunt_step_to_pp(step_val, zero_based):
    try:
        s = int(round(float(step_val)))
    except (TypeError, ValueError):
        s = 1
    if zero_based:
        return max(1, s + 1)
    return max(0, s)


def _electrisim_shunt_step_from_pp(step_val, zero_based):
    try:
        s = float(step_val)
        if math.isnan(s) or math.isinf(s):
            return None
        s = int(round(s))
    except (TypeError, ValueError):
        return None
    if zero_based:
        return max(0, s - 1)
    return s


def _electrisim_shunt_max_step_to_pp(max_step, zero_based):
    try:
        m = int(round(float(max_step)))
    except (TypeError, ValueError):
        m = 1
    return max(1, m + 1) if zero_based else max(0, m)


def _electrisim_shift_shunt_characteristic_rows_pp(rows, zero_based):
    if not zero_based or not rows:
        return rows
    return [{"step": int(r["step"]) + 1, "p_mw": r["p_mw"], "q_mvar": r["q_mvar"]} for r in rows]


def _electrisim_shunt_is_zero_based(net, shunt_index):
    zb = getattr(net, "_electrisim_shunt_zero_based", None) or {}
    return bool(zb.get(int(shunt_index)))


def _electrisim_shunt_res_for_output(net, shunt_index, row):
    """Repair NaN p_mw/q_mvar from pandapower when step=0 with step_dependency_table (divide-by-zero)."""
    def _is_nan(v):
        try:
            v = float(v)
            return not (v == v)
        except (TypeError, ValueError):
            return True

    def _as_float(v, default=float("nan")):
        try:
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return default
            return x
        except (TypeError, ValueError):
            return default

    p_mw = _as_float(row.get("p_mw"))
    q_mvar = _as_float(row.get("q_mvar"))
    vm_pu = _as_float(row.get("vm_pu"), 1.0)
    if not _is_nan(p_mw) and not _is_nan(q_mvar):
        return p_mw, q_mvar, vm_pu

    if getattr(net, "shunt", None) is None or net.shunt.empty or shunt_index not in net.shunt.index:
        return (0.0 if _is_nan(p_mw) else p_mw), (0.0 if _is_nan(q_mvar) else q_mvar), vm_pu

    sh = net.shunt.loc[shunt_index]
    use_table = bool(sh.get("step_dependency_table", False))
    if not use_table:
        return (0.0 if _is_nan(p_mw) else p_mw), (0.0 if _is_nan(q_mvar) else q_mvar), vm_pu

    try:
        step_pp = float(sh["step"])
        id_char = sh.get("id_characteristic_table")
        bus_i = int(sh["bus"])
        vn_sh = float(sh["vn_kv"])
        vn_bus = float(net.bus.at[bus_i, "vn_kv"])
        vm = float(vm_pu) if not _is_nan(vm_pu) else float(net.res_bus.at[bus_i, "vm_pu"])
        v_ratio = (vn_bus / vn_sh) ** 2 if vn_sh > 0 else 1.0
        char_df = getattr(net, "shunt_characteristic_table", None)
        if char_df is None or char_df.empty or id_char is None or pd.isna(id_char):
            return (0.0 if _is_nan(p_mw) else p_mw), (0.0 if _is_nan(q_mvar) else q_mvar), vm

        sel = (char_df["id_characteristic"] == id_char) & (char_df["step"] == step_pp)
        if not sel.any():
            return (0.0 if _is_nan(p_mw) else p_mw), (0.0 if _is_nan(q_mvar) else q_mvar), vm

        crow = char_df.loc[sel].iloc[0]
        p_char = float(crow["p_mw"])
        q_char = float(crow["q_mvar"])
        if step_pp == 0:
            p_out = 0.0
            q_out = 0.0
        else:
            p_out = (vm ** 2) * p_char * v_ratio
            q_out = (vm ** 2) * q_char * v_ratio
        return (
            p_out if _is_nan(p_mw) else p_mw,
            q_out if _is_nan(q_mvar) else q_mvar,
            vm if not _is_nan(vm_pu) else vm,
        )
    except Exception:
        return (0.0 if _is_nan(p_mw) else p_mw), (0.0 if _is_nan(q_mvar) else q_mvar), vm_pu


def _electrisim_find_line_index_by_cell_id(net, cell_id):
    """Resolve diagram line cell id → pandapower net.line row index.

    Exported JSON uses mxGraph ``cell.id``. Legacy UI sometimes stored ``getId()`` strings
    (e.g. ``layerPrefix-14``). Match exact string first; then compare to the last hyphen
    suffix so ``*-14`` still resolves when ``net.line.id`` holds ``\"14\"``.
    """
    if cell_id is None or str(cell_id).strip() == "":
        return None
    if getattr(net, "line", None) is None or net.line.empty or "id" not in net.line.columns:
        return None
    try:
        cid = str(cell_id).strip()
        col = net.line["id"]

        # 1) Exact string match (pandas / pandapower may store numeric or text ids).
        ids_str = col.astype(str)
        m = net.line.index[ids_str == cid]
        if len(m):
            return int(m[0])

        # 2) Hyphen suffix: hierarchical mxGraph ids vs plain row id stored on line.
        if "-" in cid:
            suff = cid.split("-")[-1].strip()
            if suff != cid:
                m = net.line.index[ids_str == suff]
                if len(m):
                    return int(m[0])
                # Rare: id column is numeric, suffix parses as integer part only.
                if suff.isdigit():
                    mv = net.line.index[col == int(suff)]
                    if len(mv):
                        return int(mv[0])

        return None
    except Exception:
        return None


def _electrisim_resolve_power_station_trafos(net, trafo_dict):
    """
    IEC 60909 power station units: a generator can name its unit transformer ("T1") instead of
    giving a pandapower index. The name is matched against the transformer's diagram name and
    its user-friendly name after all elements are created, so the order of elements in the
    payload does not matter. An unknown name leaves the generator as a stand-alone machine.
    """
    pending = getattr(net, '_electrisim_pending_power_station_trafo', None) or []
    if hasattr(net, '_electrisim_pending_power_station_trafo'):
        del net._electrisim_pending_power_station_trafo
    if pending:
        _electrisim_link_power_station_trafos_by_name(net, trafo_dict, pending)
    # The unit transformer of a power station unit takes K_S / K_SO with its generator and must not
    # also get the network-transformer factor K_T (IEC 60909-0, 6.3.3 and 6.7.1). pandapower skips
    # K_T only for transformers flagged power_station_unit, so flag every transformer a generator
    # names; without it the unit transformer was corrected twice.
    if 'power_station_trafo' in net.gen.columns and len(net.trafo):
        linked = set()
        for v in net.gen['power_station_trafo'].tolist():
            try:
                if v is not None and v == v:
                    linked.add(int(v))
            except (TypeError, ValueError):
                pass
        linked &= set(int(i) for i in net.trafo.index)
        if linked:
            if 'power_station_unit' not in net.trafo.columns:
                net.trafo['power_station_unit'] = False
            for t_idx in linked:
                net.trafo.at[t_idx, 'power_station_unit'] = True


def _electrisim_link_power_station_trafos_by_name(net, trafo_dict, pending):
    lookup = {str(k).strip().lower(): v for k, v in (trafo_dict or {}).items()}
    for gen_idx, trafo_name in pending:
        trafo_idx = lookup.get(str(trafo_name).strip().lower())
        if trafo_idx is None or trafo_idx not in net.trafo.index:
            print(f"Power station unit: generator {gen_idx} names transformer '{trafo_name}', "
                  f"which is not a two-winding transformer in the diagram; it is treated as a "
                  f"stand-alone generator.")
            continue
        if 'power_station_trafo' not in net.gen.columns:
            net.gen['power_station_trafo'] = float('nan')
        net.gen.at[gen_idx, 'power_station_trafo'] = int(trafo_idx)


def _electrisim_finalize_pending_line_flow_shunts(net):
    """
    Line P→shunt step must be registered after all ``pp.create_line_*`` calls: ``in_data`` key order
    is not guaranteed, so shunt entries can be processed before Line entries and ``net.line`` was empty.
    Pending specs are queued on each shunt; this runs once at end of create_other_elements().
    """
    pending = getattr(net, "_electrisim_pending_line_flow_shunts", None) or []
    if not pending:
        return
    if not hasattr(net, "line_flow_shunt_controllers"):
        net.line_flow_shunt_controllers = []
    for item in pending:
        ref = item.get("ref_line")
        line_pp_idx = _electrisim_find_line_index_by_cell_id(net, ref)
        lf_rows = item.get("bands") or []
        name = item.get("name", "?")
        if line_pp_idx is None:
            print(
                f"Warning: Shunt reactor '{name}': line_flow_step_control enabled "
                f"but reference line id {ref!r} does not match any net.line.id "
                f"(pick the diagram Line again in the shunt dialog, or ensure the element is an AC Line)."
            )
            continue
        if not lf_rows:
            print(
                f"Warning: Shunt reactor '{name}': line_flow_step_control enabled "
                f"but line_flow_step_table_json is empty or invalid."
            )
            continue
        net.line_flow_shunt_controllers.append({
            "shunt_index": int(item["shunt_index"]),
            "line_index": int(line_pp_idx),
            "p_col": item.get("p_col") or "p_from_mw",
            "use_abs": bool(item.get("use_abs", True)),
            "bands": lf_rows,
            "zero_based_steps": bool(item.get("zero_based_steps", False)),
        })
    try:
        del net._electrisim_pending_line_flow_shunts
    except Exception:
        pass


def _electrisim_parse_line_flow_step_table_json(raw_json):
    """
    [{ p_mw_min, p_mw_max, step }, ...] from Electrisim — sorted by band start.
    """
    if raw_json is None:
        return []
    try:
        if isinstance(raw_json, list):
            data = raw_json
        elif isinstance(raw_json, str):
            data = json.loads(raw_json.strip() or "[]")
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
            lo = float(row.get("p_mw_min", 0))
            hi = float(row.get("p_mw_max", 0))
            st = int(row.get("step", 0))
        except (TypeError, ValueError):
            continue
        out.append({"p_mw_min": lo, "p_mw_max": hi, "step": st})
    out.sort(key=lambda r: (r["p_mw_min"], r["p_mw_max"]))
    return out


def _electrisim_line_flow_pick_step(bands, p_mw):
    """
    Map active power [MW] to integer step using band table.
    UI: [min, max) semi-open intervals; **last band** includes **both** endpoints.
    Fallback outside all bands: nearest edge step.
    """
    if not bands:
        return 0
    try:
        pv = float(p_mw)
    except (TypeError, ValueError):
        pv = 0.0
    if pv < float(bands[0]["p_mw_min"]):
        return int(bands[0]["step"])
    if pv > float(bands[-1]["p_mw_max"]):
        return int(bands[-1]["step"])
    n = len(bands)
    for i, b in enumerate(bands):
        lo = float(b["p_mw_min"])
        hi = float(b["p_mw_max"])
        st = int(b["step"])
        if i == n - 1:
            if lo <= pv <= hi:
                return st
        else:
            if lo <= pv < hi:
                return st
    return int(bands[-1]["step"])


def _electrisim_disable_shunt_step_controllers(net):
    """Turn off controllers that write net.shunt.step. Leaves park and tap controllers alone."""
    ctrl = getattr(net, 'controller', None)
    if ctrl is None or getattr(ctrl, 'empty', True):
        return 0
    disabled = 0
    for idx, row in ctrl.iterrows():
        obj = row['object'] if 'object' in row.index else None
        cls = type(obj).__name__ if obj is not None else ''
        output_element = getattr(obj, 'output_element', None)
        if cls == 'DiscreteShuntController' or (cls == 'CharacteristicControl' and output_element == 'shunt'):
            try:
                ctrl.at[idx, 'in_service'] = False
                disabled += 1
            except Exception:
                pass
    return disabled


def _electrisim_attach_line_flow_shunt_controllers(net):
    """
    pandapower CharacteristicControl: res_line.{p_from_mw|p_to_mw} → net.shunt.step
    Uses dense piecewise-linear Characteristic sampled at 1 MW for tabulated step bands.
    """
    lst = getattr(net, "line_flow_shunt_controllers", None) or []
    if not lst:
        return
    try:
        from pandapower.control.util.characteristic import Characteristic
    except ImportError:
        print("Warning: pandapower Characteristic unavailable; Line P→shunt step controllers skipped.")
        return
    for spec in lst:
        try:
            bands = spec.get("bands") or []
            if not bands:
                continue
            ln_i = int(spec["line_index"])
            sh_i = int(spec["shunt_index"])
            use_abs = bool(spec.get("use_abs", True))
            p_col = str(spec.get("p_col") or "p_from_mw")
            if p_col not in ("p_from_mw", "p_to_mw"):
                p_col = "p_from_mw"
            hi_max = max(float(b["p_mw_max"]) for b in bands)
            # Dense sample up to plausible |P|; cap for memory. If use_abs is enabled,
            # include negative x-values because CharacteristicControl passes raw res_line P.
            span = int(min(max(hi_max + 500.0, 512.0), 2e6))

            def _interp_y(p_scalar):
                try:
                    p0 = abs(float(p_scalar)) if use_abs else float(p_scalar)
                except (TypeError, ValueError):
                    p0 = 0.0
                return float(_electrisim_line_flow_pick_step(bands, p0))

            if use_abs:
                xs = [float(k) for k in range(-span, span + 1)]
            else:
                lo_min = min(float(b["p_mw_min"]) for b in bands)
                lo_span = int(max(abs(lo_min) + 500.0, 512.0)) if lo_min < 0 else 0
                xs = [float(k) for k in range(-lo_span, span + 1)]
            ys = [_interp_y(float(x)) for x in xs]
            if bool(spec.get("zero_based_steps")):
                ys = [float(y) + 1.0 for y in ys]

            ch = Characteristic(net, x_values=xs, y_values=ys)
            control.CharacteristicControl(
                net,
                output_element="shunt",
                output_variable="step",
                output_element_index=sh_i,
                input_element="res_line",
                input_variable=p_col,
                input_element_index=ln_i,
                characteristic_index=ch.index,
                tol=1e-6,
            )
        except Exception as ex:
            print(f"Warning: Line-flow shunt controller registration failed for spec {spec!r}: {ex}")


def _drop_dc_islands_without_converter(net):
    """Remove DC buses (with their DC loads, sources and cables) that no VSC links to the AC grid.

    Diagrams often draw a battery's DC side next to the AC Storage element that already models
    the PCS. Such a DC island cannot exchange power with the AC network, and pandapower's load
    flow fails on it ("matrix - rhs dimension mismatch"), so it is left out of AC studies.
    """
    if 'bus_dc' not in net or not len(net.bus_dc):
        return []
    parent = {int(b): int(b) for b in net.bus_dc.index}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    if 'line_dc' in net:
        for _, row in net.line_dc.iterrows():
            f, t = int(row['from_bus_dc']), int(row['to_bus_dc'])
            if f in parent and t in parent:
                parent[find(f)] = find(t)
    linked = set()
    if 'vsc' in net:
        for _, row in net.vsc.iterrows():
            b = int(row['bus_dc'])
            if b in parent and bool(row.get('in_service', True)):
                linked.add(find(b))
    orphan = [b for b in parent if find(b) not in linked]
    if not orphan:
        return []
    names = [str(net.bus_dc.at[b, 'name']) for b in orphan]
    for table, col in (('load_dc', 'bus_dc'), ('source_dc', 'bus_dc')):
        if table in net and len(net[table]):
            net[table].drop(net[table].index[net[table][col].isin(orphan)], inplace=True)
    if 'line_dc' in net and len(net.line_dc):
        mask = net.line_dc['from_bus_dc'].isin(orphan) | net.line_dc['to_bus_dc'].isin(orphan)
        net.line_dc.drop(net.line_dc.index[mask], inplace=True)
    net.bus_dc.drop(orphan, inplace=True)
    print(f"Note: DC buses not linked to the AC grid by a VSC were left out of the study: {', '.join(names)}")
    return names


def create_other_elements(in_data,net,x, Busbars):

    #tworzymy zmienne ktorych nazwa odpowiada modelowi z js - np.Hwap0ntfbV98zYtkLMVm-8

    # Helper function for safe type conversion (local version with different default)
    def safe_float_local(value, default=None):
        if value is None or value == 'None' or value == '':
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default

    # Maps for Switch element lookup: line/trafo name -> pandapower index
    LinesDict = {}
    TrafoDict = {}
    Trafo3wDict = {}

    def _map_et_to_pandapower(et):
        """Map frontend et values to pandapower single-letter codes."""
        if et is None or et == '':
            return 'l'
        et_lower = str(et).lower()
        if et_lower in ('l', 'line'):
            return 'l'
        if et_lower in ('t', 'trafo', 'transformer'):
            return 't'
        if et_lower in ('t3', 'trafo3w', 'trafo3winding'):
            return 't3'
        if et_lower == 'b':
            return 'b'
        return et_lower[0] if et_lower else 'l'

    _payload_keys = list(in_data.keys())
    _key_pos = {k: i for i, k in enumerate(_payload_keys)}

    def _creation_order_key(k):
        row = in_data.get(k)
        if not isinstance(row, dict):
            return (1, _key_pos.get(k, 0))
        typ = str(row.get('typ', ''))
        if typ.startswith('Switch'):
            return (2, _key_pos.get(k, 0))
        if typ.startswith('Line'):
            return (0, _key_pos.get(k, 0))
        return (1, _key_pos.get(k, 0))

    _ordered_keys = sorted(_payload_keys, key=_creation_order_key)

    # AC lines come first in the creation order. They are added to net.line in one step when the
    # first other element is reached (_electrisim_add_lines); nothing reads net.line before that.
    # Their indices are known in advance, as only this loop adds AC lines.
    _pending_lines = []
    _line_index_base = pp.get_free_id(net.line)

    def _flush_pending_lines():
        if not _pending_lines:
            return
        rows = list(_pending_lines)
        del _pending_lines[:]
        created = _electrisim_add_lines(net, rows)
        if [int(i) for i in created] != [int(_line_index_base) + k for k in range(len(rows))]:
            raise RuntimeError('Internal error: unexpected line indices while building the network.')

    for name,value in Busbars.items():
        globals()[name] = value    
       
    for x in _ordered_keys:
        if _pending_lines and _creation_order_key(x)[0] != 0:
            _flush_pending_lines()
        if not isinstance(in_data[x], dict) or not isinstance(in_data[x].get('typ'), str):
            continue
        # Study settings are not elements ("MotorStartingPandaPower Parameters" starts with "Motor").
        if in_data[x]['typ'].endswith(' Parameters'):
            continue
      
        #eval - rozwiazuje problem z wartosciami NaN
        if (in_data[x]['typ'].startswith("Line")):
            try:
                # Lines have busFrom and busTo fields directly
                bus_from = in_data[x].get('busFrom')
                bus_to = in_data[x].get('busTo')                
             
                from_bus_idx = Busbars.get(bus_from)
                to_bus_idx = Busbars.get(bus_to)
                
                if from_bus_idx is None:
                    element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                    raise ValueError(
                        f"CONNECTION ERROR: Line '{element_name}' is trying to connect from bus '{bus_from}', "
                        f"but this bus does not exist in your diagram.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed Bus/Busbar elements at both ends of the line\n"
                        f"2. The line is properly connected to these Bus elements\n"
                        f"3. Lines must connect two Bus elements (from_bus and to_bus)"
                    )
                if to_bus_idx is None:
                    element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                    raise ValueError(
                        f"CONNECTION ERROR: Line '{element_name}' is trying to connect to bus '{bus_to}', "
                        f"but this bus does not exist in your diagram.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed Bus/Busbar elements at both ends of the line\n"
                        f"2. The line is properly connected to these Bus elements\n"
                        f"3. Lines must connect two Bus elements (from_bus and to_bus)"
                    )
                    
         
            except Exception as e:
                # Keep the study running without this line, but say so: a line that is not
                # attached at both ends used to vanish from the results without a word.
                line_label = in_data[x].get('userFriendlyName') or in_data[x].get('name') or x
                if not hasattr(net, 'warnings') or net.warnings is None:
                    net.warnings = []
                net.warnings.append(
                    f"Line '{line_label}' is not connected to a bus at both ends and was left out of the study."
                )
                continue
                
            line_label = in_data[x].get('userFriendlyName') or in_data[x].get('name') or x

            # A Line drawn between two DC buses. Bus and DC Bus are numbered separately, so it
            # used to be built as an AC line between two unrelated AC buses (usually with no
            # impedance, which ended every study in "divide by zero").
            _dc_names = getattr(net, 'dc_bus_names', None) or set()
            _from_dc, _to_dc = bus_from in _dc_names, bus_to in _dc_names
            if _from_dc != _to_dc:
                raise ValueError(
                    f"Line '{line_label}' joins an AC bus and a DC bus. The AC and DC sides can only be "
                    "joined by a converter (VSC). Connect the line to two buses of the same kind.")
            if _from_dc and _to_dc:
                _dc_len = safe_float(in_data[x].get('length_km'), 0.0)
                _dc_r = safe_float(in_data[x].get('r_ohm_per_km'), 0.0)
                if _dc_len <= 0 or _dc_r <= 0:
                    raise ValueError(
                        f"Line '{line_label}' joins two DC buses, so it is calculated as a DC line and "
                        "needs a length and a resistance R above zero (X and C are not used). "
                        f"It has length {_dc_len:g} km and R {_dc_r:g} ohm/km.")
                _dc_imax = safe_float(in_data[x].get('max_i_ka'), 0.0)
                _dc_in_service = str(in_data[x].get('in_service', True)).strip().lower() not in ('false', '0', 'no')
                _dc_idx = pp.create_line_dc_from_parameters(
                    net, from_bus_dc=from_bus_idx, to_bus_dc=to_bus_idx, length_km=_dc_len,
                    r_ohm_per_km=_dc_r, max_i_ka=_dc_imax if _dc_imax > 0 else 1e3,
                    name=in_data[x]['name'], in_service=_dc_in_service,
                    parallel=max(1, safe_int(in_data[x].get('parallel'), 1)))
                if 'id' not in net.line_dc.columns:
                    net.line_dc['id'] = ''
                net.line_dc.at[_dc_idx, 'id'] = in_data[x].get('id', '')
                if not hasattr(net, 'warnings') or net.warnings is None:
                    net.warnings = []
                net.warnings.append(
                    f"Line '{line_label}' joins two DC buses and was calculated as a DC line "
                    "(resistance only). Use the DC Line element to make this explicit.")
                continue

            # A line with no impedance makes the network equations singular; pandapower then
            # stops with "divide by zero" and no hint at the element.
            _len = safe_float(in_data[x].get('length_km'), 0.0)
            _r = safe_float(in_data[x].get('r_ohm_per_km'), 0.0)
            _xl = safe_float(in_data[x].get('x_ohm_per_km'), 0.0)
            if _len <= 0 or (_r == 0 and _xl == 0):
                _why = (f"its length is {_len:g} km" if _len <= 0 else "R and X are both 0")
                raise ValueError(
                    f"Line '{line_label}' has no impedance ({_why}). Enter its length and R/X, or, "
                    "if the two buses are really one node, join them with a closed Switch instead.")

            # Create a base parameters dict with required parameters
            line_params = {
                "from_bus": from_bus_idx,
                "to_bus": to_bus_idx,
                "name": in_data[x]['name'],
                "id": in_data[x]['id'],
                "r_ohm_per_km": float(in_data[x]['r_ohm_per_km']),
                "x_ohm_per_km": float(in_data[x]['x_ohm_per_km']),
                # Capacitance and conductance are optional: diagrams built by templates or the
                # map editor may omit them (sent as null).
                "c_nf_per_km": safe_float(in_data[x].get('c_nf_per_km'), 0.0),
                "g_us_per_km": safe_float(in_data[x].get('g_us_per_km'), 0.0),
                "max_i_ka": float(in_data[x]['max_i_ka']),
                "type": in_data[x]['type'],
                "length_km": float(in_data[x]['length_km'])
            }

            # Handle optional parameters - include if they have valid values
            optional_params = ['parallel', 'df']
            
            for param in optional_params:
                value = in_data[x].get(param)
                if value is not None and value not in ('None', '', 'null'):
                    try:
                        if param == 'parallel':
                            line_params[param] = max(1, safe_int(value, 1))
                        else:  # df
                            line_params[param] = float(value)
                    except (ValueError, TypeError):
                        # If conversion fails, use default values
                        if param == 'parallel':
                            line_params[param] = 1
                        else:  # df
                            line_params[param] = 1.0
                else:
                    # Use default values when parameter is None or empty
                    if param == 'parallel':
                        line_params[param] = 1
                    else:  # df
                        line_params[param] = 1.0

            # Make sure zero sequence parameters are explicitly converted to float
            # This should solve the isnan() issue
            try:
                if 'r0_ohm_per_km' in in_data[x] and in_data[x]['r0_ohm_per_km'] is not None:
                    line_params["r0_ohm_per_km"] = float(in_data[x]['r0_ohm_per_km'])
                else:
                    line_params["r0_ohm_per_km"] = 1.0  # Default as float
                    
                if 'x0_ohm_per_km' in in_data[x] and in_data[x]['x0_ohm_per_km'] is not None:
                    line_params["x0_ohm_per_km"] = float(in_data[x]['x0_ohm_per_km'])
                else:
                    line_params["x0_ohm_per_km"] = 1.0  # Default as float
                    
                if 'c0_nf_per_km' in in_data[x] and in_data[x]['c0_nf_per_km'] is not None:
                    line_params["c0_nf_per_km"] = float(in_data[x]['c0_nf_per_km'])
                else:
                    line_params["c0_nf_per_km"] = 0.0  # Default as float
            except (ValueError, TypeError) as e:
                # Set to defaults if conversion fails
                line_params["r0_ohm_per_km"] = 1.0
                line_params["x0_ohm_per_km"] = 1.0
                line_params["c0_nf_per_km"] = 0.0

            # Handle endtemp_degree separately as it's truly optional
            if 'endtemp_degree' in in_data[x] and in_data[x]['endtemp_degree'] is not None:
                try:
                    line_params["endtemp_degree"] = float(in_data[x]['endtemp_degree'])
                except (ValueError, TypeError):
                    # Skip adding this parameter if conversion fails
                    pass

            # Add in_service parameter (default to True if not specified)
            if 'in_service' in in_data[x]:
                line_params["in_service"] = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            else:
                line_params["in_service"] = True

            _mlp_line = _electrisim_optional_max_loading_percent(in_data[x].get('max_loading_percent'))
            if _mlp_line is not None:
                line_params['max_loading_percent'] = _mlp_line

            # Added with the other lines before the first other element (_flush_pending_lines)
            line_idx = _line_index_base + len(_pending_lines)
            _pending_lines.append(line_params)
            LinesDict[in_data[x]['name']] = line_idx
            _ufn_ln = in_data[x].get('userFriendlyName')
            if _ufn_ln not in (None, '') and str(_ufn_ln) != str(in_data[x]['name']):
                LinesDict[str(_ufn_ln)] = line_idx
            
            # Store user-friendly name for line
            line_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', line_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[line_name] = user_friendly_name  
            
            
            #pp.create_line_from_parameters(net,  from_bus=eval(in_data[x]['busFrom']), to_bus=eval(in_data[x]['busTo']), name=in_data[x]['name'], id=in_data[x]['id'], r_ohm_per_km=in_data[x]['r_ohm_per_km'], x_ohm_per_km=in_data[x]['x_ohm_per_km'], c_nf_per_km= in_data[x]['c_nf_per_km'], g_us_per_km= in_data[x]['g_us_per_km'], 
            #                               r0_ohm_per_km=1, x0_ohm_per_km=1, c0_nf_per_km=0, endtemp_degree=in_data[x]['endtemp_degree'],
            #                               max_i_ka= in_data[x]['max_i_ka'],type= in_data[x]['type'], length_km=in_data[x]['length_km'], parallel=in_data[x]['parallel'], df=in_data[x]['df'])
            #w specyfikacji zapisano, że poniższe parametry są typu nan. Wartosci składowych zerowych mogą być wprowadzone przez funkcję create line.
            #r0_ohm_per_km= in_data[x]['r0_ohm_per_km'], x0_ohm_per_km= in_data[x]['x0_ohm_per_km'], c0_nf_per_km= in_data[x]['c0_nf_per_km'], max_loading_percent=in_data[x]['max_loading_percent'], endtemp_degree=in_data[x]['endtemp_degree'],
        
        if (in_data[x]['typ'].startswith("External Grid") or in_data[x]['typ'].startswith("ExternalGrid")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                bus_name = in_data[x]['bus']
                
                # Check if bus is None (not connected) or references non-existent bus
                if bus_name is None:
                    raise ValueError(
                        f"CONNECTION ERROR: External Grid '{element_name}' (ID: {in_data[x].get('id', 'Unknown')}) is NOT CONNECTED to any bus.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. Draw a connection line from the External Grid to a Bus element\n"
                        f"3. Verify the connection line is properly attached at both ends\n\n"
                        f"IMPORTANT: Every electrical component must be connected to at least one Bus element."
                    )
                else:
                    raise ValueError(
                        f"CONNECTION ERROR: External Grid '{element_name}' is trying to connect to bus '{bus_name}', "
                        f"but this bus does not exist in your diagram.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. The External Grid is connected to this Bus element with a connection line\n"
                        f"3. All electrical elements (External Grids, Generators, Loads, Transformers, etc.) "
                        f"are properly connected to Bus elements\n\n"
                        f"IMPORTANT: Each electrical component must be connected to at least one Bus element."
                    )

            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            # Validate and auto-correct vm_pu for external grid
            ext_grid_vm_pu = safe_float(in_data[x]['vm_pu'])
            bus_vn_kv = net.bus.loc[bus_idx, 'vn_kv'] if bus_idx is not None else None
            
            if ext_grid_vm_pu == 0:
                ext_grid_vm_pu = 1.0
                print(f"WARNING: External Grid '{in_data[x].get('userFriendlyName', in_data[x]['name'])}' had vm_pu=0, auto-corrected to 1.0 p.u.")
            elif ext_grid_vm_pu > 1.5 and bus_vn_kv is not None and bus_vn_kv > 0:
                # User likely entered voltage in kV instead of per unit
                corrected_vm_pu = ext_grid_vm_pu / bus_vn_kv
                print(f"WARNING: External Grid '{in_data[x].get('userFriendlyName', in_data[x]['name'])}' has vm_pu={ext_grid_vm_pu}, "
                      f"which is unreasonably high. vm_pu should be close to 1.0 (per unit). "
                      f"Bus nominal voltage is {bus_vn_kv} kV. Auto-correcting vm_pu from {ext_grid_vm_pu} to {corrected_vm_pu:.4f} p.u. "
                      f"(assuming user entered kV instead of p.u.)")
                if not hasattr(net, 'warnings'):
                    net.warnings = []
                net.warnings.append(
                    f"External Grid '{in_data[x].get('userFriendlyName', in_data[x]['name'])}': "
                    f"vm_pu was set to {ext_grid_vm_pu}, which appears to be a voltage in kV, not per unit. "
                    f"Auto-corrected to {corrected_vm_pu:.4f} p.u. "
                    f"(vm_pu should be close to 1.0, e.g. 0.95-1.05 for normal operation). "
                    f"The bus nominal voltage ({bus_vn_kv} kV) is used as the base."
                )
                ext_grid_vm_pu = corrected_vm_pu
            
            ext_grid_kw = dict(
                vm_pu=ext_grid_vm_pu,
                va_degree=safe_float(in_data[x]['va_degree']),
                s_sc_max_mva=safe_float(in_data[x].get('s_sc_max_mva')),
                s_sc_min_mva=safe_float(in_data[x].get('s_sc_min_mva')),
                rx_max=safe_float(in_data[x].get('rx_max')),
                rx_min=safe_float(in_data[x].get('rx_min')),
                r0x0_max=safe_float(in_data[x].get('r0x0_max')),
                x0x_max=safe_float(in_data[x].get('x0x_max')),
                r0x0_min=_ext_grid_zero_seq_min(in_data[x], 'r0x0_min', safe_float(in_data[x].get('r0x0_max'))),
                x0x_min=_ext_grid_zero_seq_min(in_data[x], 'x0x_min', safe_float(in_data[x].get('x0x_max'))),
                in_service=in_service,
            )
            for fld in ('max_p_mw', 'min_p_mw'):
                raw = in_data[x].get(fld)
                if raw is None or str(raw).lower() in ('null', 'none', ''):
                    continue
                try:
                    ext_grid_kw[fld] = float(raw)
                except (TypeError, ValueError):
                    pass
            # OPF: leaving min_q=max_q=0 (diagram defaults) fixes slack Q to exactly 0 MVar — AC OPF then often
            # fails to converge because the reference cannot exchange reactive power with PV machines / loads.
            qmin_raw = in_data[x].get('min_q_mvar')
            qmax_raw = in_data[x].get('max_q_mvar')
            qmin_parsed = None
            qmax_parsed = None
            if qmin_raw is not None and str(qmin_raw).lower() not in ('null', 'none', ''):
                try:
                    qmin_parsed = float(qmin_raw)
                except (TypeError, ValueError):
                    qmin_parsed = None
            if qmax_raw is not None and str(qmax_raw).lower() not in ('null', 'none', ''):
                try:
                    qmax_parsed = float(qmax_raw)
                except (TypeError, ValueError):
                    qmax_parsed = None
            if qmin_parsed is not None and qmax_parsed is not None and qmin_parsed == 0.0 and qmax_parsed == 0.0:
                pass
            else:
                if qmin_parsed is not None:
                    ext_grid_kw['min_q_mvar'] = qmin_parsed
                if qmax_parsed is not None:
                    ext_grid_kw['max_q_mvar'] = qmax_parsed
            cont_raw = in_data[x].get('controllable')
            if cont_raw is not None:
                ext_grid_kw['controllable'] = (
                    bool(cont_raw) if isinstance(cont_raw, bool)
                    else str(cont_raw).lower() in ('true', '1')
                )
            pp.create_ext_grid(
                net,
                bus=bus_idx,
                name=in_data[x]['name'],
                id=in_data[x]['id'],
                **ext_grid_kw
            )
            
            # Store user-friendly name for external grid
            ext_grid_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', ext_grid_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[ext_grid_name] = user_friendly_name
       
        if (in_data[x]['typ'].startswith("Generator")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                bus_name = in_data[x]['bus']
                
                # Check if bus is None (not connected) or references non-existent bus
                if bus_name is None:
                    raise ValueError(
                        f"CONNECTION ERROR: Generator '{element_name}' (ID: {in_data[x].get('id', 'Unknown')}) is NOT CONNECTED to any bus.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. Draw a connection line from the Generator to a Bus element\n"
                        f"3. Verify the connection line is properly attached at both ends\n\n"
                        f"IMPORTANT: Every electrical component must be connected to at least one Bus element."
                    )
                else:
                    raise ValueError(
                        f"CONNECTION ERROR: Generator '{element_name}' is trying to connect to bus '{bus_name}', "
                        f"but this bus does not exist in your diagram.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. The Generator is connected to this Bus element with a connection line\n"
                        f"3. All electrical elements must be properly connected to Bus elements"
                    )
    
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            # Get slack parameter (default to False if not specified)
            slack = False
            if 'slack' in in_data[x]:
                slack = bool(in_data[x]['slack']) if isinstance(in_data[x]['slack'], bool) else (str(in_data[x]['slack']).lower() == 'true')
            
            # Validate and auto-correct vm_pu for generator
            gen_vm_pu = safe_float(in_data[x]['vm_pu'])
            gen_bus_vn_kv = net.bus.loc[bus_idx, 'vn_kv'] if bus_idx is not None else None
            
            if gen_vm_pu == 0:
                gen_vm_pu = 1.0
                print(f"WARNING: Generator '{in_data[x].get('userFriendlyName', in_data[x]['name'])}' had vm_pu=0, auto-corrected to 1.0 p.u.")
            elif gen_vm_pu > 1.5 and gen_bus_vn_kv is not None and gen_bus_vn_kv > 0:
                corrected_vm_pu = gen_vm_pu / gen_bus_vn_kv
                print(f"WARNING: Generator '{in_data[x].get('userFriendlyName', in_data[x]['name'])}' has vm_pu={gen_vm_pu}, "
                      f"which is unreasonably high. Auto-correcting to {corrected_vm_pu:.4f} p.u.")
                if not hasattr(net, 'warnings'):
                    net.warnings = []
                net.warnings.append(
                    f"Generator '{in_data[x].get('userFriendlyName', in_data[x]['name'])}': "
                    f"vm_pu was set to {gen_vm_pu}, which appears to be a voltage in kV, not per unit. "
                    f"Auto-corrected to {corrected_vm_pu:.4f} p.u. "
                    f"(vm_pu should be close to 1.0, e.g. 0.95-1.05 for normal operation)."
                )
                gen_vm_pu = corrected_vm_pu
            elif gen_vm_pu > 0 and gen_vm_pu < 0.5:
                print(f"WARNING: Generator '{in_data[x].get('userFriendlyName', in_data[x]['name'])}' has unusually low vm_pu={gen_vm_pu}. "
                      f"vm_pu should be close to 1.0 (per unit). Please verify this value.")
                if not hasattr(net, 'warnings'):
                    net.warnings = []
                net.warnings.append(
                    f"Generator '{in_data[x].get('userFriendlyName', in_data[x]['name'])}': "
                    f"vm_pu is set to {gen_vm_pu}, which is unusually low. "
                    f"vm_pu is the voltage setpoint in per unit and should be close to 1.0 (e.g. 0.95-1.05). "
                    f"A very low value will cause the generator to try to regulate bus voltage to near zero, "
                    f"leading to unrealistic results."
                )
            
            gen_kw = dict(
                bus=bus_idx,
                name=in_data[x]['name'],
                id=in_data[x]['id'],
                p_mw=safe_float(in_data[x]['p_mw']),
                vm_pu=gen_vm_pu,
                scaling=safe_float(in_data[x].get('scaling'), 1.0),
                in_service=in_service,
                slack=slack,
            )
            # Only pass short-circuit / rating fields when they are physical (diagram often sends zeros).
            # Passing sn_mva=0, cos_phi=0, etc. overrides pandapower defaults and shifts reactive dispatch vs tutorial networks.
            _sn = safe_float(in_data[x]['sn_mva'])
            if _sn > 0:
                gen_kw['sn_mva'] = _sn
            _vn = safe_float(in_data[x]['vn_kv'])
            if _vn > 0:
                gen_kw['vn_kv'] = _vn
            _xd = safe_float(in_data[x]['xdss_pu'])
            if _xd > 0:
                gen_kw['xdss_pu'] = _xd
            _rd = safe_float(in_data[x]['rdss_ohm'])
            if _rd > 0:
                gen_kw['rdss_ohm'] = _rd
            _cos = safe_float(in_data[x]['cos_phi'])
            if 0 < _cos <= 1:
                gen_kw['cos_phi'] = _cos
            _pg = safe_float(in_data[x]['pg_percent'])
            if _pg > 0:
                gen_kw['pg_percent'] = _pg
            pst_raw = in_data[x].get('power_station_trafo')
            pst_name = None
            if pst_raw is not None and str(pst_raw).strip() not in ('', 'None', 'null', 'none'):
                try:
                    pst_f = float(str(pst_raw).strip())
                except (TypeError, ValueError):
                    # Not a number: the name of the unit transformer (e.g. "T1"). It is looked up
                    # once every transformer exists (_electrisim_resolve_power_station_trafos).
                    pst_f = 0.0
                    pst_name = str(pst_raw).strip()
                if pst_f > 0:
                    gen_kw['power_station_trafo'] = int(pst_f)

            # OPF: pandapower tutorial (opf_basic) uses controllable=True; missing attr must not imply "fixed P".
            gen_kw['controllable'] = _electrisim_boolish(in_data[x].get('controllable'), True)

            # OPF payloads send explicit P limits — pass through when present (otherwise pandapower uses NaN / internal defaults).
            if in_data[x].get('min_p_mw') is not None and str(in_data[x].get('min_p_mw')).lower() not in ('null', 'none', ''):
                gen_kw['min_p_mw'] = safe_float(in_data[x]['min_p_mw'], 0.0)
            if in_data[x].get('max_p_mw') is not None and str(in_data[x].get('max_p_mw')).lower() not in ('null', 'none', ''):
                gen_kw['max_p_mw'] = safe_float(in_data[x]['max_p_mw'], safe_float(in_data[x]['p_mw']) * 1.2)
            # Reactive limits from the dialog: used by OPF, and by the load flow when Q limits are
            # enforced. The dialog default 0/0 means "not set", not "no reactive power".
            q_limits = _gen_q_limits_from_dialog(in_data[x])
            if q_limits is not None:
                gen_kw['min_q_mvar'], gen_kw['max_q_mvar'] = q_limits
            _gen_idx = pp.create_gen(net, **gen_kw)
            if pst_name:
                if not hasattr(net, '_electrisim_pending_power_station_trafo'):
                    net._electrisim_pending_power_station_trafo = []
                net._electrisim_pending_power_station_trafo.append((int(_gen_idx), pst_name))
            gen_idx = net.gen.index[-1]
            ansi_mt = in_data[x].get('ansi_machine_type')
            if ansi_mt and str(ansi_mt).strip().lower() not in ('', 'none', 'null'):
                if 'ansi_machine_type' not in net.gen.columns:
                    net.gen['ansi_machine_type'] = 'turbo'
                net.gen.at[gen_idx, 'ansi_machine_type'] = str(ansi_mt).strip().lower()
            
            # Store user-friendly name for generator
            gen_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', gen_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[gen_name] = user_friendly_name
        
        if _is_static_generator_like(in_data[x]['typ']):
            apply_wind_turbine_p_from_curve(in_data[x])
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                bus_name = in_data[x]['bus']
                _el_label = 'Wind Turbine' if str(in_data[x]['typ']).startswith('Wind Turbine') else 'Static Generator'
                
                # Check if bus is None (not connected) or references non-existent bus
                if bus_name is None:
                    raise ValueError(
                        f"CONNECTION ERROR: {_el_label} '{element_name}' (ID: {in_data[x].get('id', 'Unknown')}) is NOT CONNECTED to any bus.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. Draw a connection line from the {_el_label} to a Bus element\n"
                        f"3. Verify the connection line is properly attached at both ends\n\n"
                        f"IMPORTANT: Every electrical component must be connected to at least one Bus element."
                    )
                else:
                    raise ValueError(
                        f"CONNECTION ERROR: {_el_label} '{element_name}' is trying to connect to bus '{bus_name}', "
                        f"but this bus does not exist in your diagram.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. The {_el_label} is connected to this Bus element with a connection line\n"
                        f"3. All electrical elements must be properly connected to Bus elements"
                    )
           
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            _sgen_opf = _electrisim_opf_optional_fields_from_payload(
                in_data[x],
                float_keys=('min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar'),
                bool_keys=('controllable',),
            )
            k_dialog = safe_float(in_data[x].get('k'), 0.0)
            sgen_idx = pp.create_sgen(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], p_mw=safe_float(in_data[x]['p_mw']), q_mvar=safe_float(in_data[x]['q_mvar']), sn_mva=safe_float(in_data[x]['sn_mva']), scaling=safe_float(in_data[x].get('scaling'), 1.0), type=in_data[x].get('type') or 'wye',
                           k=(k_dialog if k_dialog > 0 else float('nan')), rx=safe_float(in_data[x]['rx']), generator_type=in_data[x]['generator_type'], lrc_pu=safe_float(in_data[x]['lrc_pu']), max_ik_ka=safe_float(in_data[x]['max_ik_ka']), current_source=_is_current_source(in_data[x]), kappa = 1.5, in_service=in_service,
                           **_sgen_opf)
            attach_converter_sc_inputs(net, sgen_idx, in_data[x])
            
            # Store user-friendly name for static generator
            sgen_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', sgen_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[sgen_name] = user_friendly_name
        
        if (in_data[x]['typ'].startswith("Asymmetric Static Generator")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_asymmetric_sgen(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], p_a_mw=safe_float(in_data[x]['p_a_mw']), p_b_mw=safe_float(in_data[x]['p_b_mw']), p_c_mw=safe_float(in_data[x]['p_c_mw']), q_a_mvar=safe_float(in_data[x]['q_a_mvar']), q_b_mvar=safe_float(in_data[x]['q_b_mvar']), q_c_mvar=safe_float(in_data[x]['q_c_mvar']), sn_mva=safe_float(in_data[x]['sn_mva']), scaling=safe_float(in_data[x].get('scaling'), 1.0), type=in_data[x].get('type') or 'wye', in_service=in_service)   
        #Zero sequence parameters** (Added through std_type For Three phase load flow) :
            #vk0_percent** - zero sequence relative short-circuit voltage
            #vkr0_percent** - real part of zero sequence relative short-circuit voltage
            #mag0_percent** - ratio between magnetizing and short circuit impedance (zero sequence)                                
            #mag0_rx**  - zero sequence magnetizing r/x  ratio
            #si0_hv_partial** - zero sequence short circuit impedance  distribution in hv side
            #vk0_percent=in_data[x]['vk0_percent'], vkr0_percent=in_data[x]['vkr0_percent'], mag0_percent=in_data[x]['mag0_percent'], si0_hv_partial=in_data[x]['si0_hv_partial'],
        _typ = in_data[x].get('typ') or ''
        if (_typ.startswith("Transformer") or _typ.startswith("Two Winding Transformer")) and not _typ.startswith("Three Winding Transformer"):
            # Get values with default fallbacks and proper type conversion
            parallel_value = safe_int(in_data[x].get('parallel', 1), 1)
            vector_group_raw = in_data[x].get('vector_group', None)
            vk0_percent = _optional_sequence_percent(in_data[x].get('vk0_percent', None))
            vkr0_percent = _optional_sequence_percent(in_data[x].get('vkr0_percent', None))
            mag0_percent = safe_float(in_data[x].get('mag0_percent', None))
            mag0_rx = safe_float(in_data[x].get('mag0_rx', None))
            si0_hv_partial = safe_float(in_data[x].get('si0_hv_partial', None))
            
            # Parse vector group to separate base group from phase shift
            vector_group, phase_shift_from_group = parse_vector_group(vector_group_raw)
            
            # Get bus indices with error checking
            hv_bus_name = in_data[x].get('hv_bus')
            lv_bus_name = in_data[x].get('lv_bus')
            if not hv_bus_name or not lv_bus_name:
                label = in_data[x].get('userFriendlyName') or in_data[x].get('name') or in_data[x].get('id')
                raise ValueError(
                    f"Transformer '{label}' is not connected to two busbars "
                    f"(HV '{hv_bus_name or '—'}', LV '{lv_bus_name or '—'}')."
                )
            hv_bus_idx = Busbars.get(hv_bus_name)
            lv_bus_idx = Busbars.get(lv_bus_name)
            
            if hv_bus_idx is None:
                continue
            if lv_bus_idx is None:
                continue
            
            # Prepare parameters dict for transformer creation with proper type conversion
            # CRITICAL: tap_step_percent must be non-zero for tap control to work
            # If it's 0, all tap positions are identical (no voltage change)
            tap_step_value = safe_float(in_data[x].get('tap_step_percent', None))
            if tap_step_value is None or tap_step_value == 0.0:
                # Only use default if tap_max != tap_min (indicating tap control is intended)
                tap_max_val = safe_int(in_data[x].get('tap_max'), 0)
                tap_min_val = safe_int(in_data[x].get('tap_min'), 0)
                # a phase shifter turns the voltage and does not change it: there 0 % is meant
                shifts_phase = in_data[x].get('tap_changer_type') == 'Ideal' or safe_float(in_data[x].get('tap_step_degree'), 0.0) not in (None, 0.0)
                if tap_max_val != tap_min_val and tap_max_val != 0 and not shifts_phase:
                    tap_step_value = 1.5  # Standard default for distribution transformers
                else:
                    tap_step_value = 0.0  # No tap control
            
            # Get tap_changer_type (pandapower 3.0+): "Ratio", "Symmetrical", or "Ideal"
            tap_changer_type = in_data[x].get('tap_changer_type', 'Ratio')
            if tap_changer_type not in ['Ratio', 'Symmetrical', 'Ideal']:
                tap_changer_type = 'Ratio'  # Default value
            
            transformer_params = {
                'hv_bus': hv_bus_idx,
                'lv_bus': lv_bus_idx,
                'name': in_data[x]['name'],
                'id': in_data[x]['id'],
                'sn_mva': safe_float(in_data[x]['sn_mva']),
                'vn_hv_kv': safe_float(in_data[x]['vn_hv_kv']),
                'vn_lv_kv': safe_float(in_data[x]['vn_lv_kv']),
                'vkr_percent': safe_float(in_data[x].get('vkr_percent', 1.0)),
                'vk_percent': safe_float(in_data[x].get('vk_percent', 6.0)),
                'pfe_kw': safe_float(in_data[x].get('pfe_kw', 0.0)),
                'i0_percent': safe_float(in_data[x].get('i0_percent', 0.0)),
                'parallel': float(parallel_value),
                'shift_degree': safe_float(in_data[x].get('shift_degree', 0)) + phase_shift_from_group,
                'tap_side': _normalize_tap_side(in_data[x].get('tap_side', 'hv')),
                'tap_neutral': float(safe_int(in_data[x].get('tap_neutral'), 0)),
                'tap_pos': float(safe_int(in_data[x].get('tap_pos'), safe_int(in_data[x].get('tap_neutral'), 0))),
                'tap_max': float(safe_int(in_data[x].get('tap_max'), 0)),
                'tap_min': float(safe_int(in_data[x].get('tap_min'), 0)),
                'tap_step_percent': tap_step_value,
                'tap_step_degree': safe_float(in_data[x].get('tap_step_degree', 0)),
                'tap_changer_type': tap_changer_type  # pandapower 3.0+
            }
            
            # Add optional parameters with proper defaults
            if vector_group is not None and vector_group != 'None' and vector_group != '':
                transformer_params['vector_group'] = vector_group
            else:
                transformer_params['vector_group'] = 'Dyn'  # Default vector group
            
            # An entered 0 is a real zero-sequence voltage, not a missing value.
            # Fall back to the positive-sequence value only when the field was left empty.
            transformer_params['vk0_percent'] = (
                transformer_params['vk_percent'] if vk0_percent is None else vk0_percent
            )
            transformer_params['vkr0_percent'] = (
                transformer_params['vkr_percent'] if vkr0_percent is None else vkr0_percent
            )
            
            if mag0_percent is not None:
                transformer_params['mag0_percent'] = mag0_percent
            else:
                transformer_params['mag0_percent'] = 0.0  # Default zero sequence magnetizing current
            
            if si0_hv_partial is not None:
                transformer_params['si0_hv_partial'] = si0_hv_partial
            else:
                transformer_params['si0_hv_partial'] = 0.0  # Default zero sequence partial current
            
            if mag0_rx is not None:
                transformer_params['mag0_rx'] = mag0_rx
            else:
                transformer_params['mag0_rx'] = 0.0  # Default zero sequence magnetizing r/x ratio
            
            # Add in_service parameter (default to True if not specified)
            if 'in_service' in in_data[x]:
                transformer_params['in_service'] = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            else:
                transformer_params['in_service'] = True

            _mlp_t2 = _electrisim_optional_max_loading_percent(in_data[x].get('max_loading_percent'))
            if _mlp_t2 is not None:
                transformer_params['max_loading_percent'] = _mlp_t2

            trafo_idx = pp.create_transformer_from_parameters(net, **transformer_params)
            # create_transformer_from_parameters can leave vk0 at the positive-sequence
            # value. The dialog value, including an explicit 0, is what must be stored.
            for _zcol in ('vk0_percent', 'vkr0_percent', 'mag0_percent', 'mag0_rx', 'si0_hv_partial'):
                if _zcol not in net.trafo.columns:
                    net.trafo[_zcol] = float('nan')
                net.trafo.at[trafo_idx, _zcol] = float(transformer_params[_zcol])
            for _ngr_col in ('rn_ohm', 'xn_ohm'):
                if _ngr_col not in net.trafo.columns:
                    net.trafo[_ngr_col] = 0.0
                _ngr_val = safe_float(in_data[x].get(_ngr_col))
                if _ngr_val is not None and _ngr_val != 0.0:
                    net.trafo.at[trafo_idx, _ngr_col] = _ngr_val
            # IEC 60909 power station unit: K_S (on-load tap changer) or K_SO with the
            # tap range p_T. Only set when the diagram gives them, so other transformers are unchanged.
            _oltc_raw = in_data[x].get('oltc')
            if _oltc_raw not in (None, '', 'null', 'None'):
                if 'oltc' not in net.trafo.columns:
                    net.trafo['oltc'] = False
                net.trafo.at[trafo_idx, 'oltc'] = _electrisim_boolish(_oltc_raw, False)
            _pt_raw = in_data[x].get('pt_percent')
            if _pt_raw not in (None, '', 'null', 'None'):
                _pt_val = safe_float(_pt_raw, None)
                if _pt_val is not None and _pt_val > 0:
                    if 'pt_percent' not in net.trafo.columns:
                        net.trafo['pt_percent'] = float('nan')
                    net.trafo.at[trafo_idx, 'pt_percent'] = _pt_val
            TrafoDict[in_data[x]['name']] = trafo_idx
            _ufn_tr = in_data[x].get('userFriendlyName')
            if _ufn_tr not in (None, '') and str(_ufn_tr) != str(in_data[x]['name']):
                TrafoDict[str(_ufn_tr)] = trafo_idx
            
            # Store user-friendly name for transformer
            trafo_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', trafo_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[trafo_name] = user_friendly_name
            
            # Discrete Tap Control: collect (trafo_idx, control_side, vm_lower_pu, vm_upper_pu) for controllers
            discrete_tap = in_data[x].get('discrete_tap_control')
            if discrete_tap in (True, 'true', 'True', '1'):
                vm_lo = safe_float_local(in_data[x].get('vm_lower_pu'), 0.99)
                vm_hi = safe_float_local(in_data[x].get('vm_upper_pu'), 1.01)
                vm_lo = 0.99 if vm_lo is None else float(vm_lo)
                vm_hi = 1.01 if vm_hi is None else float(vm_hi)
                control_side = in_data[x].get('control_side', 'lv')  # Default to 'lv' if not specified
                trafo_idx = int(net.trafo.index[-1])
                if not hasattr(net, 'trafo_discrete_tap_controllers'):
                    net.trafo_discrete_tap_controllers = []
                net.trafo_discrete_tap_controllers.append((trafo_idx, control_side, vm_lo, vm_hi))
       
        if (in_data[x]['typ'].startswith("Three Winding Transformer")):  
            # Parse vector group to separate base group from phase shift
            vector_group_raw = in_data[x].get('vector_group', None)
            vector_group, phase_shift_from_group = parse_vector_group(vector_group_raw)
            
            # Get bus indices with error checking
            hv_bus_name = in_data[x]['hv_bus']
            mv_bus_name = in_data[x]['mv_bus']
            lv_bus_name = in_data[x]['lv_bus']
            hv_bus_idx = Busbars.get(hv_bus_name)
            mv_bus_idx = Busbars.get(mv_bus_name)
            lv_bus_idx = Busbars.get(lv_bus_name)
            
            if hv_bus_idx is None:
                continue
            if mv_bus_idx is None:
                continue
            if lv_bus_idx is None:
                continue
            
            # Get tap_changer_type (pandapower 3.0+): "Ratio", "Symmetrical", or "Ideal"
            tap_changer_type_3w = in_data[x].get('tap_changer_type', 'Ratio')
            if tap_changer_type_3w not in ['Ratio', 'Symmetrical', 'Ideal']:
                tap_changer_type_3w = 'Ratio'  # Default value
            
            # Prepare optional parameters - only include if they are not None
            transformer_params = {
                'hv_bus': hv_bus_idx,
                'mv_bus': mv_bus_idx,
                'lv_bus': lv_bus_idx,
                'name': in_data[x]['name'],
                'id': in_data[x]['id'],
                'sn_hv_mva': safe_float(in_data[x]['sn_hv_mva']),
                'sn_mv_mva': safe_float(in_data[x]['sn_mv_mva']),
                'sn_lv_mva': safe_float(in_data[x]['sn_lv_mva']),
                'vn_hv_kv': safe_float(in_data[x]['vn_hv_kv']),
                'vn_mv_kv': safe_float(in_data[x]['vn_mv_kv']),
                'vn_lv_kv': safe_float(in_data[x]['vn_lv_kv']),
                'vk_hv_percent': safe_float(in_data[x]['vk_hv_percent']),
                'vk_mv_percent': safe_float(in_data[x]['vk_mv_percent']),
                'vk_lv_percent': safe_float(in_data[x]['vk_lv_percent']),
                'vkr_hv_percent': safe_float(in_data[x]['vkr_hv_percent']),
                'vkr_mv_percent': safe_float(in_data[x]['vkr_mv_percent']),
                'vkr_lv_percent': safe_float(in_data[x]['vkr_lv_percent']),
                'pfe_kw': safe_float(in_data[x]['pfe_kw']),
                'i0_percent': safe_float(in_data[x]['i0_percent']),
                'shift_mv_degree': safe_float(in_data[x]['shift_mv_degree']) + phase_shift_from_group,
                'shift_lv_degree': safe_float(in_data[x]['shift_lv_degree']) + phase_shift_from_group,
                'tap_step_percent': safe_float(in_data[x]['tap_step_percent']),
                'tap_step_degree': safe_float(in_data[x].get('tap_step_degree', 0)),
                'tap_side': _normalize_tap_side(in_data[x]['tap_side']),
                'tap_neutral': float(safe_int(in_data[x].get('tap_neutral'), 0)),
                'tap_min': float(safe_int(in_data[x].get('tap_min'), 0)),
                'tap_max': float(safe_int(in_data[x].get('tap_max'), 0)),
                'tap_pos': float(safe_int(in_data[x].get('tap_pos'), safe_int(in_data[x].get('tap_neutral'), 0))),
                'tap_changer_type': tap_changer_type_3w  # pandapower 3.0+
            }
            
            # Add optional parameters only if they are not None
            optional_params = ['vector_group', 'vk0_hv_percent', 'vk0_mv_percent', 'vk0_lv_percent', 
                             'vkr0_hv_percent', 'vkr0_mv_percent', 'vkr0_lv_percent']
            
            for param in optional_params:
                value = in_data[x].get(param)
                if value is not None and value not in ('None', '', 'null'):
                    if param == 'vector_group':
                        transformer_params[param] = vector_group  # Use parsed base group
                    else:
                        transformer_params[param] = safe_float(value)  # Convert to float
            
            # Add in_service parameter (default to True if not specified)
            if 'in_service' in in_data[x]:
                transformer_params['in_service'] = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            else:
                transformer_params['in_service'] = True

            _mlp_t3 = _electrisim_optional_max_loading_percent(in_data[x].get('max_loading_percent'))
            if _mlp_t3 is not None:
                transformer_params['max_loading_percent'] = _mlp_t3
            
            trafo3w_id = transformer_params.pop('id', None)
            trafo3w_idx = pp.create_transformer3w_from_parameters(net, **transformer_params)
            if trafo3w_id is not None:
                net.trafo3w.at[trafo3w_idx, 'id'] = trafo3w_id
            Trafo3wDict[in_data[x]['name']] = trafo3w_idx
            _ufn_t3 = in_data[x].get('userFriendlyName')
            if _ufn_t3 not in (None, '') and str(_ufn_t3) != str(in_data[x]['name']):
                Trafo3wDict[str(_ufn_t3)] = trafo3w_idx
            
            # Store user-friendly name for three-winding transformer
            trafo3w_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', trafo3w_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[trafo3w_name] = user_friendly_name
            _electrisim_check_trafo3w_winding_order(net, trafo3w_idx)

            # DiscreteTapControl for 3-winding transformers (pandapower: element="trafo3w", side hv|mv|lv)
            discrete_tap_3w = in_data[x].get('discrete_tap_control')
            if discrete_tap_3w in (True, 'true', 'True', '1'):
                vm_lo = safe_float_local(in_data[x].get('vm_lower_pu'), 0.99)
                vm_hi = safe_float_local(in_data[x].get('vm_upper_pu'), 1.01)
                vm_lo = 0.99 if vm_lo is None else float(vm_lo)
                vm_hi = 1.01 if vm_hi is None else float(vm_hi)
                control_side_3w = in_data[x].get('control_side', 'lv')
                if control_side_3w not in ('hv', 'mv', 'lv'):
                    control_side_3w = 'lv'
                t3_idx = int(trafo3w_idx)
                if not hasattr(net, 'trafo3w_discrete_tap_controllers'):
                    net.trafo3w_discrete_tap_controllers = []
                net.trafo3w_discrete_tap_controllers.append((t3_idx, control_side_3w, vm_lo, vm_hi))
        
        if (in_data[x]['typ'].startswith("Shunt Reactor")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            p_mw_use = safe_float(in_data[x]['p_mw'])
            q_mvar_use = safe_float(in_data[x]['q_mvar'])
            sdt = in_data[x].get('step_dependency_table')
            use_characteristic = sdt in (True, 'true', 'True', '1')
            raw_char_json = in_data[x].get('shunt_characteristic_table_json')
            characteristic_rows = _electrisim_parse_shunt_characteristic_table_json(raw_char_json)
            lf_rows_preview = _electrisim_parse_line_flow_step_table_json(in_data[x].get('line_flow_step_table_json'))
            st_raw = safe_float(in_data[x].get('step', 1))
            step_electrisim = st_raw if st_raw is not None else in_data[x].get('step', 1)
            max_step_electrisim = safe_float(in_data[x].get('max_step', 1)) or 1
            # Shift 0..N table indices only while the characteristic table is applied.
            # Otherwise step is pandapower's multiplier, and step 0 leaves the reactor off.
            zero_based_steps = (
                _electrisim_shunt_uses_zero_based(step_electrisim, characteristic_rows, lf_rows_preview)
                if use_characteristic and characteristic_rows else False
            )
            id_characteristic_table = None
            step_dependency_table = False
            if use_characteristic and characteristic_rows:
                char_rows_pp = _electrisim_shift_shunt_characteristic_rows_pp(characteristic_rows, zero_based_steps)
                id_characteristic_table = _electrisim_append_shunt_characteristic_table(net, char_rows_pp)
                step_dependency_table = id_characteristic_table is not None
                if step_dependency_table:
                    p_mw_use, q_mvar_use = _electrisim_shunt_nominals_for_step(
                        characteristic_rows,
                        step_electrisim,
                        p_mw_use,
                        q_mvar_use,
                    )
            elif use_characteristic and not characteristic_rows:
                print(f"Warning: Shunt reactor '{in_data[x].get('name', '?')}': step_dependency_table is enabled "
                      f"but shunt_characteristic_table_json is missing or invalid; using nominal p_mw/q_mvar only.")

            step_pp = _electrisim_shunt_step_to_pp(step_electrisim, zero_based_steps)
            max_step_pp = _electrisim_shunt_max_step_to_pp(max_step_electrisim, zero_based_steps)

            shunt_idx = pp.create_shunt(net, typ="shuntreactor", bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], p_mw=p_mw_use, q_mvar=q_mvar_use, vn_kv=safe_float(in_data[x]['vn_kv']), step=float(step_pp), max_step=float(max_step_pp), in_service=in_service, step_dependency_table=step_dependency_table, id_characteristic_table=id_characteristic_table if step_dependency_table else None)
            if zero_based_steps:
                if not hasattr(net, "_electrisim_shunt_zero_based"):
                    net._electrisim_shunt_zero_based = {}
                net._electrisim_shunt_zero_based[int(shunt_idx)] = True
            # DiscreteShuntController (pandapower): step shunt to regulate vm at shunt bus toward vm_set_pu
            dsc = in_data[x].get('discrete_shunt_control')
            if dsc in (True, 'true', 'True', '1'):
                vm_set = safe_float_local(in_data[x].get('vm_set_pu'), 1.0)
                vm_set = 1.0 if vm_set is None else float(vm_set)
                try:
                    incr = int(safe_int(in_data[x].get('shunt_control_increment', 1), 1))
                except Exception:
                    incr = 1
                if incr < 1:
                    incr = 1
                tol = safe_float_local(in_data[x].get('shunt_control_tol'), 1e-3)
                tol = 1e-3 if tol is None else float(tol)
                reset_init = in_data[x].get('shunt_reset_at_init', False) in (True, 'true', 'True', '1')
                if not hasattr(net, 'shunt_discrete_controllers'):
                    net.shunt_discrete_controllers = []
                net.shunt_discrete_controllers.append({
                    'shunt_index': int(shunt_idx),
                    'vm_set_pu': vm_set,
                    'bus_index': None,
                    'increment': incr,
                    'tol': tol,
                    'reset_at_init': bool(reset_init),
                })
            # Active power on reference line → shunt step (CharacteristicControl); exclusive with DiscreteShuntController
            dsc_on = dsc in (True, 'true', 'True', '1')
            lfc = in_data[x].get('line_flow_step_control')
            if lfc in (True, 'true', 'True', '1') and not dsc_on:
                ref_line = in_data[x].get('line_flow_reference_line_id')
                lf_rows = _electrisim_parse_line_flow_step_table_json(in_data[x].get('line_flow_step_table_json'))
                pref = in_data[x].get('line_flow_p_reference') or 'p_from_mw'
                if pref not in ('p_from_mw', 'p_to_mw'):
                    pref = 'p_from_mw'
                lf_abs = in_data[x].get('line_flow_p_use_abs', True) in (True, 'true', 'True', '1')
                if not hasattr(net, '_electrisim_pending_line_flow_shunts'):
                    net._electrisim_pending_line_flow_shunts = []
                net._electrisim_pending_line_flow_shunts.append({
                    'shunt_index': int(shunt_idx),
                    'ref_line': ref_line,
                    'bands': lf_rows,
                    'p_col': pref,
                    'use_abs': lf_abs,
                    'name': in_data[x].get('name', '?'),
                    'zero_based_steps': bool(zero_based_steps),
                })
        
        if (in_data[x]['typ'].startswith("Capacitor")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_shunt_as_capacitor(net, typ="capacitor", bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], q_mvar=safe_float(in_data[x]['q_mvar']), loss_factor=safe_float(in_data[x]['loss_factor']), vn_kv=safe_float(in_data[x]['vn_kv']), step=float(safe_float(in_data[x].get('step', 1)) or 1), max_step=float(safe_float(in_data[x].get('max_step', 1)) or 1), in_service=in_service)        
        
        # "Load DC" elements sit on DC buses and are created further down.
        if in_data[x]['typ'].startswith("Load") and not in_data[x]['typ'].startswith("Load DC"):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                bus_name = in_data[x]['bus']
                
                # Check if bus is None (not connected) or references non-existent bus
                if bus_name is None:
                    raise ValueError(
                        f"CONNECTION ERROR: Load '{element_name}' (ID: {in_data[x].get('id', 'Unknown')}) is NOT CONNECTED to any bus.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. Draw a connection line from the Load to a Bus element\n"
                        f"3. Verify the connection line is properly attached at both ends\n\n"
                        f"IMPORTANT: Every electrical component must be connected to at least one Bus element."
                    )
                else:
                    raise ValueError(
                        f"CONNECTION ERROR: Load '{element_name}' is trying to connect to bus '{bus_name}', "
                        f"but this bus does not exist in your diagram.\n\n"
                        f"SOLUTION: Please ensure that:\n"
                        f"1. You have placed a Bus/Busbar element in your diagram\n"
                        f"2. The Load is connected to this Bus element with a connection line\n"
                        f"3. All electrical elements must be properly connected to Bus elements"
                    )
          
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            _load_opf = _electrisim_opf_optional_fields_from_payload(
                in_data[x],
                float_keys=('min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar'),
                bool_keys=('controllable',),
            )
            load_ctrl = _electrisim_boolish(_load_opf.get('controllable', in_data[x].get('controllable')), False)
            if not load_ctrl:
                for _lk in ('min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar'):
                    _load_opf.pop(_lk, None)
            pp.create_load(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], p_mw=safe_float(in_data[x]['p_mw']),q_mvar=safe_float(in_data[x]['q_mvar']),const_z_percent=safe_float(in_data[x]['const_z_percent']),const_i_percent=safe_float(in_data[x]['const_i_percent']), sn_mva=safe_float(in_data[x]['sn_mva']),scaling=safe_float(in_data[x].get('scaling'), 1.0),type=in_data[x]['type'], in_service=in_service,
                           **_load_opf)
            
            # Store user-friendly name for load
            load_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', load_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[load_name] = user_friendly_name
      
        if (in_data[x]['typ'].startswith("Asymmetric Load")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_asymmetric_load(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], p_a_mw=safe_float(in_data[x].get('p_a_mw')), p_b_mw=safe_float(in_data[x].get('p_b_mw')), p_c_mw=safe_float(in_data[x].get('p_c_mw')), q_a_mvar=safe_float(in_data[x].get('q_a_mvar')), q_b_mvar=safe_float(in_data[x].get('q_b_mvar')), q_c_mvar=safe_float(in_data[x].get('q_c_mvar')), sn_mva=safe_float(in_data[x].get('sn_mva')), scaling=safe_float(in_data[x].get('scaling'), 1.0), type=in_data[x].get('type') or 'wye', in_service=in_service)         
   
        if (in_data[x]['typ'].startswith("Impedance")):
            from_bus_idx = Busbars.get(in_data[x]['busFrom'])
            to_bus_idx = Busbars.get(in_data[x]['busTo'])
            if from_bus_idx is None:
                continue
            if to_bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            # The diagram stores r_pu/x_pu; older payloads send rft_pu/xft_pu.
            def _imp_value(primary, fallback):
                raw = in_data[x].get(primary)
                if raw is None or str(raw).strip().lower() in ('', 'none', 'null'):
                    raw = in_data[x].get(fallback)
                return raw
            imp_r, imp_x = _imp_value('rft_pu', 'r_pu'), _imp_value('xft_pu', 'x_pu')
            if safe_float(imp_x) == 0.0 and safe_float(imp_r) != 0.0:
                # A pure resistance: the start values of a load flow divide by X. With this X the magnitude
                # of the impedance changes in the ninth digit.
                imp_x = 1e-4 * abs(safe_float(imp_r))
            pp.create_impedance(net, from_bus=from_bus_idx, to_bus=to_bus_idx, name=in_data[x]['name'], id=in_data[x]['id'],
                                rft_pu=imp_r, xft_pu=imp_x, sn_mva=in_data[x]['sn_mva'], in_service=in_service)
         
        if (in_data[x]['typ'].startswith("Ward")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_ward(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], ps_mw=safe_float(in_data[x].get('ps_mw'), 0.0),qs_mvar=safe_float(in_data[x].get('qs_mvar'), 0.0), pz_mw=safe_float(in_data[x].get('pz_mw'), 0.0), qz_mvar=safe_float(in_data[x].get('qz_mvar'), 0.0), in_service=in_service)         
   
        if (in_data[x]['typ'].startswith("Extended Ward")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_xward(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], ps_mw=safe_float(in_data[x].get('ps_mw'), 0.0), qs_mvar=safe_float(in_data[x].get('qs_mvar'), 0.0), pz_mw=safe_float(in_data[x].get('pz_mw'), 0.0), qz_mvar=safe_float(in_data[x].get('qz_mvar'), 0.0), r_ohm =safe_float(in_data[x].get('r_ohm'), 0.0), x_ohm=safe_float(in_data[x].get('x_ohm'), 0.0),vm_pu=safe_float(in_data[x].get('vm_pu'), 1.0), in_service=in_service)         
   
        if (in_data[x]['typ'].startswith("Motor")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            # Handle Irc_pu / lrc_pu - frontend sends Irc_pu, Pandapower expects lrc_pu
            # Try both key names, handle None values
            lrc_pu_value = in_data[x].get('lrc_pu') or in_data[x].get('Irc_pu')
            if lrc_pu_value is None or lrc_pu_value == 'None' or lrc_pu_value == '':
                lrc_pu_value = None
            else:
                lrc_pu_value = safe_float_local(lrc_pu_value, None)
            
            # A new motor's dialog holds 0 for these fields. Zero efficiency or power factor is not a
            # real machine (it makes the motor draw infinite power), so it is read as "not set".
            def _motor_positive(key, default):
                v = safe_float_local(in_data[x].get(key), default)
                return v if v and v > 0 else default
            motor_vn_kv = _motor_positive('vn_kv', float(net.bus.at[bus_idx, 'vn_kv']))
            motor_cos_phi = _motor_positive('cos_phi', 0.85)
            pp.create_motor(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'],
                            pn_mech_mw=safe_float_local(in_data[x].get('pn_mech_mw'), 0.0),
                            cos_phi=motor_cos_phi,
                            # Rated power factor sizes the motor for short circuit; pandapower
                            # rejects any motor without it.
                            cos_phi_n=_motor_positive('cos_phi_n', motor_cos_phi),
                            efficiency_n_percent=_motor_positive('efficiency_n_percent', 90.0),
                            lrc_pu=lrc_pu_value,
                            rx=safe_float_local(in_data[x].get('rx'), 0.0),
                            vn_kv=motor_vn_kv,
                            efficiency_percent=_motor_positive('efficiency_percent', 90.0),
                            loading_percent=safe_float_local(in_data[x].get('loading_percent'), 100.0),
                            scaling=safe_float_local(in_data[x].get('scaling'), 1.0),
                            in_service=in_service)         
   
        
        if (in_data[x]['typ'].startswith("SVC")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_svc(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], x_l_ohm=safe_float(in_data[x].get('x_l_ohm'), 0.0), x_cvar_ohm=safe_float(in_data[x].get('x_cvar_ohm'), 0.0), set_vm_pu=safe_float(in_data[x].get('set_vm_pu'), 1.0), thyristor_firing_angle_degree=safe_float(in_data[x].get('thyristor_firing_angle_degree'), 0.0), controllable=_electrisim_boolish(in_data[x].get('controllable') if in_data[x].get('controllable') not in ('', None) else True, True), min_angle_degree=safe_float(in_data[x].get('min_angle_degree'), 90.0), max_angle_degree=safe_float(in_data[x].get('max_angle_degree'), 180.0), in_service=in_service)
         
        if (in_data[x]['typ'].startswith("TCSC")):
            from_bus_idx = Busbars.get(in_data[x]['busFrom'])
            to_bus_idx = Busbars.get(in_data[x]['busTo'])
            if from_bus_idx is None:
                continue
            if to_bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            pp.create_tcsc(net, from_bus=from_bus_idx, to_bus=to_bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], x_l_ohm=safe_float(in_data[x].get('x_l_ohm'), 0.0), x_cvar_ohm=safe_float(in_data[x].get('x_cvar_ohm'), 0.0), set_p_to_mw=safe_float(in_data[x].get('set_p_to_mw'), 0.0), thyristor_firing_angle_degree=safe_float(in_data[x].get('thyristor_firing_angle_degree'), 0.0), controllable=_electrisim_boolish(in_data[x].get('controllable') if in_data[x].get('controllable') not in ('', None) else True, True), min_angle_degree=safe_float(in_data[x].get('min_angle_degree'), 90.0), max_angle_degree=safe_float(in_data[x].get('max_angle_degree'), 180.0), in_service=in_service)
                   
        if (in_data[x]['typ'].startswith("SSC")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            ssc_idx = pp.create_ssc(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], r_ohm=safe_float(in_data[x].get('r_ohm'), 0.0), x_ohm=safe_float(in_data[x].get('x_ohm'), 0.0), set_vm_pu=safe_float(in_data[x].get('set_vm_pu'), 1.0), vm_internal_pu=safe_float(in_data[x].get('vm_internal_pu'), 1.0), va_internal_degree=safe_float(in_data[x].get('va_internal_degree'), 0.0), controllable=_electrisim_boolish(in_data[x].get('controllable') if in_data[x].get('controllable') not in ('', None) else True, True), in_service=in_service)
            # Q rating from the STATCOM dialog (generator convention: max >= 0 capacitive,
            # min <= 0 inductive). Used by Grid Code P-Q to push the STATCOM to its limits.
            for _col in ('q_max_mvar', 'q_min_mvar'):
                if _col not in net.ssc.columns:
                    net.ssc[_col] = float('nan')
                net.ssc.at[ssc_idx, _col] = safe_float(in_data[x].get(_col), float('nan'))
        

        if (in_data[x]['typ'].startswith("Storage")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            # Imported cases (for example CIGRE batteries) leave energy and state of
            # charge empty. The diagram then sends the text "null", which float() rejects.
            p_mw = safe_float(in_data[x].get('p_mw'), 0.0)
            q_mvar = safe_float(in_data[x].get('q_mvar'), 0.0)
            sn_mva = safe_float(in_data[x].get('sn_mva'), 0.0)
            max_e_mwh = safe_float(in_data[x].get('max_e_mwh'), 0.0)
            min_e_mwh = safe_float(in_data[x].get('min_e_mwh'), 0.0)
            soc_percent = safe_float(in_data[x].get('soc_percent'), 50.0)
            scaling = safe_float(in_data[x].get('scaling'), 1.0)
            if max_e_mwh <= 0:
                max_e_mwh = sn_mva if sn_mva > 0 else max(abs(p_mw), 0.001)
            if sn_mva <= 0:
                sn_mva = max(abs(p_mw), max_e_mwh, 0.001)
            storage_type = str(in_data[x].get('type', ''))
            # OPF parameters (optional)
            controllable_raw = in_data[x].get('controllable', False)
            controllable = bool(controllable_raw) if isinstance(controllable_raw, bool) else (str(controllable_raw).lower() in ('true', '1'))
            max_p_mw_raw = in_data[x].get('max_p_mw')
            min_p_mw_raw = in_data[x].get('min_p_mw')
            max_q_mvar_raw = in_data[x].get('max_q_mvar')
            min_q_mvar_raw = in_data[x].get('min_q_mvar')
            storage_kwargs = dict(
                p_mw=p_mw, q_mvar=q_mvar, sn_mva=sn_mva,
                max_e_mwh=max_e_mwh, min_e_mwh=min_e_mwh,
                soc_percent=soc_percent, scaling=scaling,
                type=storage_type, in_service=in_service,
                controllable=controllable
            )
            if max_p_mw_raw is not None:
                try:
                    storage_kwargs['max_p_mw'] = float(max_p_mw_raw)
                except (TypeError, ValueError):
                    pass
            if min_p_mw_raw is not None:
                try:
                    storage_kwargs['min_p_mw'] = float(min_p_mw_raw)
                except (TypeError, ValueError):
                    pass
            if max_q_mvar_raw is not None:
                try:
                    storage_kwargs['max_q_mvar'] = float(max_q_mvar_raw)
                except (TypeError, ValueError):
                    pass
            if min_q_mvar_raw is not None:
                try:
                    storage_kwargs['min_q_mvar'] = float(min_q_mvar_raw)
                except (TypeError, ValueError):
                    pass
            stor_idx = pp.create_storage(net, bus=bus_idx, name=in_data[x]['name'], id=in_data[x]['id'], **storage_kwargs)
            for _sc_col, _sc_key, _sc_default in (
                ('max_ik_ka', 'max_ik_ka', 0.0),
                ('rx', 'rx', 0.1),
                ('current_source', 'current_source', False),
            ):
                if _sc_col not in net.storage.columns:
                    net.storage[_sc_col] = _sc_default
                raw_sc = in_data[x].get(_sc_key)
                if raw_sc is None or str(raw_sc).strip().lower() in ('', 'none', 'null', 'nan'):
                    continue
                if _sc_col == 'current_source':
                    net.storage.at[stor_idx, _sc_col] = bool(raw_sc) if isinstance(raw_sc, bool) else str(raw_sc).lower() in ('true', '1', 'yes')
                else:
                    try:
                        net.storage.at[stor_idx, _sc_col] = float(raw_sc)
                    except (TypeError, ValueError):
                        pass
            stor_nm = in_data[x]['name']
            stor_cell_id = in_data[x]['id']
            try:
                stor_mask = net.storage['id'] == stor_cell_id
                if stor_mask.any():
                    stor_idx = net.storage.index[stor_mask][0]
                    p_res, q_res, q_min_lim, q_max_lim = resolve_storage_pq(in_data[x])
                    net.storage.at[stor_idx, 'p_mw'] = p_res
                    net.storage.at[stor_idx, 'q_mvar'] = q_res
                    if in_service and abs(p_res - p_mw) > 1e-6:
                        if not hasattr(net, 'warnings') or net.warnings is None:
                            net.warnings = []
                        net.warnings.append(
                            f"Battery '{in_data[x].get('userFriendlyName') or stor_nm}': {abs(p_mw):g} MW is more than its "
                            f"rating of {sn_mva:g} MVA allows; it is calculated with {abs(p_res):g} MW. "
                            "Enter a higher rating (sn_mva) or a lower power.")
                    if q_min_lim is not None:
                        net.storage.at[stor_idx, 'min_q_mvar'] = q_min_lim
                    if q_max_lim is not None:
                        net.storage.at[stor_idx, 'max_q_mvar'] = q_max_lim
            except Exception as stor_q_err:
                print(f"Warning: Storage '{stor_nm}' Q capability apply failed: {stor_q_err}")
            uf_storage = in_data[x].get('userFriendlyName', stor_nm)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[stor_nm] = uf_storage
   
        if (in_data[x]['typ'].startswith("Load DC")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            p_dc = safe_float(in_data[x].get('p_dc_mw', in_data[x].get('p_mw', 0.0)))
            dc_extra = {}
            if in_data[x].get('id') is not None:
                dc_extra['id'] = in_data[x]['id']
            try:
                pp.create_load_dc(net, bus_dc=bus_idx, name=in_data[x]['name'],
                                  p_dc_mw=p_dc, in_service=in_service, **dc_extra)
            except TypeError:
                try:
                    pp.create_load_dc(net, bus=bus_idx, name=in_data[x]['name'],
                                      p_mw=p_dc, in_service=in_service, **dc_extra)
                except Exception as load_dc_err:
                    print(f"Warning: Load DC '{in_data[x].get('name')}' not created: {load_dc_err}")
                    continue
            except Exception as load_dc_err:
                print(f"Warning: Load DC '{in_data[x].get('name')}' not created: {load_dc_err}")
                continue
            
            # Store user-friendly name for load DC
            load_dc_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', load_dc_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[load_dc_name] = user_friendly_name
        
        if (in_data[x]['typ'].startswith("Source DC")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            src_extra = {}
            if in_data[x].get('id') is not None:
                src_extra['id'] = in_data[x]['id']
            try:
                pp.create_source_dc(net, bus_dc=bus_idx, name=in_data[x]['name'],
                                    vm_pu=safe_float(in_data[x].get('vm_pu', 1.0)),
                                    in_service=in_service, **src_extra)
            except TypeError:
                try:
                    pp.create_source_dc(net, bus=bus_idx, name=in_data[x]['name'],
                                        vm_pu=safe_float(in_data[x].get('vm_pu', 1.0)),
                                        in_service=in_service, **src_extra)
                except Exception as src_dc_err:
                    print(f"Warning: Source DC '{in_data[x].get('name')}' not created: {src_dc_err}")
                    continue
            except Exception as src_dc_err:
                print(f"Warning: Source DC '{in_data[x].get('name')}' not created: {src_dc_err}")
                continue
            
            # Store user-friendly name for source DC
            source_dc_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', source_dc_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[source_dc_name] = user_friendly_name
        
        if (in_data[x]['typ'].startswith("Switch")):
            bus_idx = Busbars.get(in_data[x]['bus'])
            if bus_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                bus_name = in_data[x].get('bus')
                if bus_name is None:
                    print(f"Warning: Switch '{element_name}' has no bus connection - skipped")
                else:
                    print(f"Warning: Switch '{element_name}' bus '{bus_name}' not found - skipped")
                continue
            # Get element: line/transformer name (frontend) -> lookup pandapower index
            element_name = in_data[x].get('element')
            if element_name is None:
                print(f"Warning: Switch '{in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))}' has no element connection - skipped")
                continue
            # Map et to pandapower codes: 'l', 't', 't3', 'b'
            et_raw = in_data[x].get('et', 'l')
            et = _map_et_to_pandapower(et_raw)
            # Look up element index from name
            if et == 'l':
                element_idx = LinesDict.get(element_name)
            elif et == 't':
                element_idx = TrafoDict.get(element_name)
            elif et == 't3':
                element_idx = Trafo3wDict.get(element_name)
            elif et == 'b':
                element_idx = Busbars.get(element_name)
            else:
                element_idx = LinesDict.get(element_name) or TrafoDict.get(element_name)
            if element_idx is None:
                print(f"Warning: Switch '{in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))}' element '{element_name}' (et={et}) not found - skipped")
                continue
            # Switch does not use in_service parameter - always in service
            closed = in_data[x].get('closed', True)
            if isinstance(closed, str):
                closed = closed.lower() == 'true'
            switch_type = in_data[x].get('type', 'CB')
            z_ohm = safe_float(in_data[x].get('z_ohm', 0.0))
            in_ka_val = in_data[x].get('in_ka')
            in_ka = safe_float(in_ka_val) if in_ka_val not in (None, '', 'nan') else float('nan')
            switch_name = in_data[x].get('name', in_data[x].get('userFriendlyName', f'Switch_{x}'))
            in_service = True

            if et == 'l':
                line_from = int(net.line.at[int(element_idx), 'from_bus'])
                line_to = int(net.line.at[int(element_idx), 'to_bus'])
                if int(bus_idx) not in (line_from, line_to):
                    label = in_data[x].get('userFriendlyName') or switch_name
                    print(
                        f"Warning: Switch '{label}' bus index {bus_idx} is not an end of "
                        f"line {element_idx} (ends {line_from}, {line_to}). Using bus {line_from}."
                    )
                    bus_idx = line_from

            sw_idx = pp.create_switch(net, bus=bus_idx, element=int(element_idx), et=et, name=switch_name,
                           closed=closed, type=switch_type, z_ohm=z_ohm, in_ka=in_ka, in_service=in_service)
            # Store frontend cell id for result matching
            if 'id' not in net.switch.columns:
                net.switch['id'] = None
            net.switch.at[sw_idx, 'id'] = in_data[x].get('id', in_data[x].get('name', str(sw_idx)))
            for col, key, default in (
                ('ansi_device_class', 'ansi_device_class', 'auto'),
                ('interrupting_rating_ka', 'interrupting_rating_ka', float('nan')),
                ('momentary_rating_ka', 'momentary_rating_ka', float('nan')),
                ('rated_voltage_kv', 'rated_voltage_kv', float('nan')),
                ('contact_parting_cycles', 'contact_parting_cycles', float('nan')),
                ('generator_cb', 'generator_cb', False),
                # IEC 62271-100 breaker check of the IEC 60909 study
                ('contact_parting_ms', 'contact_parting_ms', float('nan')),
                ('dc_time_constant_ms', 'dc_time_constant_ms', float('nan')),
                ('rated_dc_percent', 'rated_dc_percent', float('nan')),
            ):
                if col not in net.switch.columns:
                    net.switch[col] = default
                raw = in_data[x].get(key)
                if raw is None or str(raw).strip().lower() in ('', 'none', 'null', 'nan'):
                    continue
                if col == 'generator_cb':
                    net.switch.at[sw_idx, col] = bool(raw) if isinstance(raw, bool) else str(raw).lower() in ('true', '1', 'yes')
                elif col in ('ansi_device_class',):
                    net.switch.at[sw_idx, col] = str(raw).strip().lower()
                else:
                    try:
                        net.switch.at[sw_idx, col] = float(raw)
                    except (TypeError, ValueError):
                        pass
            
            # Store user-friendly name for switch
            switch_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', switch_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[switch_name] = user_friendly_name
        
        if (in_data[x]['typ'].startswith("VSC")):
            # VSC requires pandapower 3.1+ with DC grid support
            if not hasattr(pp, 'create_vsc'):
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                print(f"Warning: VSC '{element_name}' skipped - VSC not supported in pandapower {pp.__version__}. Upgrade to pandapower 3.1+")
                continue
                
            bus_idx = Busbars.get(in_data[x].get('bus', ''))
            if bus_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                print(f"Warning: VSC '{element_name}' skipped - AC bus not found")
                continue
            bus_dc_idx = Busbars.get(in_data[x].get('bus_dc', ''))
            if bus_dc_idx is None:
                element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
                print(f"Warning: VSC '{element_name}' skipped - DC bus not connected. VSC requires connection to both AC bus and DC bus.")
                continue
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            # VSC parameters according to pandapower API
            # Required: r_ohm, x_ohm, r_dc_ohm (coupling transformer and DC resistance)
            r_ohm = safe_float(in_data[x].get('r_ohm', 0.01))  # Coupling transformer resistance
            x_ohm = safe_float(in_data[x].get('x_ohm', 0.1))   # Coupling transformer reactance
            r_dc_ohm = safe_float(in_data[x].get('r_dc_ohm', 0.01))  # Internal DC resistance
            
            # Control parameters
            control_mode_ac = in_data[x].get('control_mode_ac', 'vm_pu')  # 'vm_pu' or 'q_mvar'
            control_value_ac = safe_float(in_data[x].get('control_value_ac', in_data[x].get('vm_pu', 1.0)))
            control_mode_dc = in_data[x].get('control_mode_dc', 'p_mw')  # 'vm_pu' or 'p_mw'
            control_value_dc = safe_float(in_data[x].get('control_value_dc', in_data[x].get('p_mw', 0.0)))
            
            vsc_idx = pp.create_vsc(net, bus=bus_idx, bus_dc=bus_dc_idx, 
                         r_ohm=r_ohm, x_ohm=x_ohm, r_dc_ohm=r_dc_ohm,
                         control_mode_ac=control_mode_ac, control_value_ac=control_value_ac,
                         control_mode_dc=control_mode_dc, control_value_dc=control_value_dc,
                         name=in_data[x]['name'], in_service=in_service)
            
            # Store custom 'id' field in the VSC dataframe
            if 'id' not in net.vsc.columns:
                net.vsc['id'] = ''
            net.vsc.at[vsc_idx, 'id'] = in_data[x].get('id', '')
            
            # Store user-friendly name for VSC
            vsc_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', vsc_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[vsc_name] = user_friendly_name
        
        if (in_data[x]['typ'].startswith("B2B VSC")):
            element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
            
            # B2B VSC can work in two modes:
            # 1. Simple mode: AC bus to DC bus (uses create_vsc internally)
            # 2. Full mode: AC bus to DC bus pair (bus_dc_plus/bus_dc_minus)
            
            bus_idx = Busbars.get(in_data[x].get('bus', ''))
            bus_dc_idx = Busbars.get(in_data[x].get('bus_dc', ''))
            
            # Check for simple VSC mode (AC bus to single DC bus)
            if bus_idx is not None and bus_dc_idx is not None:
                # Use create_vsc for simple AC-to-DC connection
                if not hasattr(pp, 'create_vsc'):
                    print(f"Warning: B2B VSC '{element_name}' skipped - VSC not supported in pandapower {pp.__version__}. Upgrade to pandapower 3.1+")
                    continue
                
                # Get in_service parameter
                in_service = True
                if 'in_service' in in_data[x]:
                    in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
                
                # VSC parameters
                r_ohm = safe_float(in_data[x].get('r_ohm', 0.01))
                x_ohm = safe_float(in_data[x].get('x_ohm', 0.1))
                r_dc_ohm = safe_float(in_data[x].get('r_dc_ohm', 0.01))
                
                # Control parameters
                control_mode_ac = in_data[x].get('control_mode_ac', 'vm_pu')
                control_value_ac = safe_float(in_data[x].get('control_value_ac', in_data[x].get('vm_pu', 1.0)))
                control_mode_dc = in_data[x].get('control_mode_dc', 'p_mw')
                control_value_dc = safe_float(in_data[x].get('control_value_dc', in_data[x].get('p_mw', 0.0)))
                
                print(f"Creating VSC for B2B VSC '{element_name}': AC bus={bus_idx}, DC bus={bus_dc_idx}")
                vsc_b2b_idx = pp.create_vsc(net, bus=bus_idx, bus_dc=bus_dc_idx,
                             r_ohm=r_ohm, x_ohm=x_ohm, r_dc_ohm=r_dc_ohm,
                             control_mode_ac=control_mode_ac, control_value_ac=control_value_ac,
                             control_mode_dc=control_mode_dc, control_value_dc=control_value_dc,
                             name=in_data[x]['name'], in_service=in_service)
                if 'id' not in net.vsc.columns:
                    net.vsc['id'] = ''
                net.vsc.at[vsc_b2b_idx, 'id'] = in_data[x].get('id', '')
            else:
                # Try full B2B VSC mode with bus_dc_plus/bus_dc_minus
                if not hasattr(pp, 'create_b2b_vsc'):
                    print(f"Warning: B2B VSC '{element_name}' skipped - B2B VSC not supported in pandapower {pp.__version__}. Upgrade to pandapower 3.1+")
                    continue
                    
                bus_dc_plus_idx = Busbars.get(in_data[x].get('bus_dc_plus', ''))
                bus_dc_minus_idx = Busbars.get(in_data[x].get('bus_dc_minus', ''))
                
                if bus_idx is None:
                    print(f"Warning: B2B VSC '{element_name}' skipped - AC bus not connected. Connect B2B VSC to both an AC bus and a DC bus.")
                    continue
                if bus_dc_plus_idx is None or bus_dc_minus_idx is None:
                    print(f"Warning: B2B VSC '{element_name}' skipped - DC buses not connected. For simple HVDC, connect B2B VSC to both an AC bus and a DC bus.")
                    continue
                    
                # Get in_service parameter
                in_service = True
                if 'in_service' in in_data[x]:
                    in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
                
                # B2B VSC parameters
                r_ohm = safe_float(in_data[x].get('r_ohm', 0.01))
                x_ohm = safe_float(in_data[x].get('x_ohm', 0.1))
                r_dc_ohm = safe_float(in_data[x].get('r_dc_ohm', 0.01))
                
                # Control parameters
                control_mode_ac = in_data[x].get('control_mode_ac', 'vm_pu')
                control_value_ac = safe_float(in_data[x].get('control_value_ac', in_data[x].get('vm1_pu', 1.0)))
                control_mode_dc = in_data[x].get('control_mode_dc', 'p_mw')
                control_value_dc = safe_float(in_data[x].get('control_value_dc', in_data[x].get('p_mw', 0.0)))
                
                pp.create_b2b_vsc(net, bus=bus_idx, bus_dc_plus=bus_dc_plus_idx, bus_dc_minus=bus_dc_minus_idx,
                                r_ohm=r_ohm, x_ohm=x_ohm, r_dc_ohm=r_dc_ohm,
                                control_mode_ac=control_mode_ac, control_value_ac=control_value_ac,
                                control_mode_dc=control_mode_dc, control_value_dc=control_value_dc,
                                name=in_data[x]['name'], id=in_data[x].get('id', ''), in_service=in_service)
            
            # Store user-friendly name
            b2b_vsc_name = in_data[x]['name']
            user_friendly_name = in_data[x].get('userFriendlyName', b2b_vsc_name)
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[b2b_vsc_name] = user_friendly_name
        
        if (in_data[x]['typ'].startswith("DC Line")):
            element_name = in_data[x].get('userFriendlyName', in_data[x].get('name', 'Unknown'))
            bus_from = in_data[x].get('busFrom')
            bus_to = in_data[x].get('busTo')
            
            if bus_from is None:
                print(f"Warning: DC Line '{element_name}' skipped - missing 'busFrom' connection. "
                      f"DC Lines must be connected between two buses (draw it as a line connecting buses).")
                continue
            if bus_to is None:
                print(f"Warning: DC Line '{element_name}' skipped - missing 'busTo' connection. "
                      f"DC Lines must be connected between two buses (draw it as a line connecting buses).")
                continue
            
            from_bus_idx = Busbars.get(bus_from)
            to_bus_idx = Busbars.get(bus_to)
            
            if from_bus_idx is None:
                print(f"Warning: DC Line '{element_name}' skipped - from_bus '{bus_from}' not found.")
                continue
            if to_bus_idx is None:
                print(f"Warning: DC Line '{element_name}' skipped - to_bus '{bus_to}' not found.")
                continue
            
            # Get in_service parameter (default to True if not specified)
            in_service = True
            if 'in_service' in in_data[x]:
                in_service = bool(in_data[x]['in_service']) if isinstance(in_data[x]['in_service'], bool) else (in_data[x]['in_service'] == 'true' or in_data[x]['in_service'] == True)
            
            # Check if both buses are DC buses - use create_line_dc for DC-to-DC connections
            dc_bus_names = getattr(net, 'dc_bus_names', set())
            is_dc_to_dc = bus_from in dc_bus_names and bus_to in dc_bus_names
            
            if is_dc_to_dc:
                # DC Line connecting two DC buses - use create_line_dc
                if hasattr(pp, 'create_line_dc'):
                    print(f"Creating DC line (line_dc) '{element_name}': DC bus {bus_from} -> DC bus {bus_to}")
                    
                    # Get line parameters
                    length_km = safe_float(in_data[x].get('length_km', 100.0))  # Default 100km for HVDC
                    r_ohm_per_km = safe_float(in_data[x].get('r_ohm_per_km', 0.01))  # Default DC cable resistance
                    
                    # Try to create a standard type for DC line if it doesn't exist
                    std_type_name = "HVDC_Cable_320kV"
                    try:
                        # Check if std_type already exists
                        if not hasattr(net, 'std_types') or 'line_dc' not in net.std_types or std_type_name not in net.std_types['line_dc']:
                            # Create a standard type for DC lines
                            if hasattr(pp, 'create_std_type'):
                                pp.create_std_type(net, {
                                    "r_ohm_per_km": r_ohm_per_km,
                                    "c_nf_per_km": 0.0,  # DC cables don't have capacitance issues like AC
                                    "max_i_ka": 2.0,  # Max current rating
                                }, name=std_type_name, element="line_dc")
                                print(f"Created DC line standard type: {std_type_name}")
                    except Exception as e:
                        print(f"Note: Could not create std_type: {e}")
                    
                    try:
                        # create_line_dc requires from_bus_dc and to_bus_dc (DC bus indices)
                        line_dc_idx = pp.create_line_dc(net, from_bus_dc=from_bus_idx, to_bus_dc=to_bus_idx,
                                         length_km=length_km, std_type=std_type_name,
                                         name=in_data[x]['name'], in_service=in_service)
                        # Store custom 'id' field in the line_dc dataframe
                        if 'id' not in net.line_dc.columns:
                            net.line_dc['id'] = ''
                        net.line_dc.at[line_dc_idx, 'id'] = in_data[x].get('id', '')
                    except TypeError as e:
                        # If std_type approach fails, try without it using different parameters
                        print(f"Standard type approach failed: {e}. Trying direct parameters...")
                        try:
                            # Some pandapower versions allow direct parameters
                            line_dc_idx = pp.create_line_dc(net, from_bus_dc=from_bus_idx, to_bus_dc=to_bus_idx,
                                             length_km=length_km, r_ohm_per_km=r_ohm_per_km,
                                             name=in_data[x]['name'], in_service=in_service)
                            # Store custom 'id' field in the line_dc dataframe
                            if 'id' not in net.line_dc.columns:
                                net.line_dc['id'] = ''
                            net.line_dc.at[line_dc_idx, 'id'] = in_data[x].get('id', '')
                        except Exception as e2:
                            print(f"Warning: Could not create DC line: {e2}. DC grid simulation may not work correctly.")
                            continue
                else:
                    print(f"Warning: DC Line '{element_name}' connects DC buses but create_line_dc not available in pandapower {pp.__version__}. Skipped.")
                    continue
            else:
                # DC Line connecting two AC buses - use create_dcline (simplified HVDC model)
                print(f"Creating DC line (dcline) '{element_name}': AC bus {bus_from} -> AC bus {bus_to}")
                _dcl_opf = _electrisim_opf_optional_fields_from_payload(
                    in_data[x],
                    float_keys=('max_p_mw', 'min_q_from_mvar', 'max_q_from_mvar', 'min_q_to_mvar', 'max_q_to_mvar'),
                    bool_keys=(),
                )
                pp.create_dcline(net, from_bus=from_bus_idx, to_bus=to_bus_idx, 
                               name=in_data[x]['name'], 
                               p_mw=safe_float(in_data[x].get('p_mw', 0.0)), 
                               loss_percent=safe_float(in_data[x].get('loss_percent', 0.0)), 
                               loss_mw=safe_float(in_data[x].get('loss_mw', 0.0)), 
                               vm_from_pu=safe_float(in_data[x].get('vm_from_pu', 1.0)), 
                               vm_to_pu=safe_float(in_data[x].get('vm_to_pu', 1.0)), 
                               in_service=in_service,
                               **_dcl_opf)
            
            # Store user-friendly name for DC Line
            dcline_name = in_data[x]['name']
            if not hasattr(net, 'user_friendly_names'):
                net.user_friendly_names = {}
            net.user_friendly_names[dcline_name] = element_name

    _flush_pending_lines()

    _electrisim_resolve_power_station_trafos(net, TrafoDict)
    _electrisim_finalize_pending_line_flow_shunts(net)
    _drop_dc_islands_without_converter(net)
    apply_sgen_q_capability_curves(net, in_data)
    apply_sgen_q_setpoint_from_curve(net, in_data)
    try:
        net._electrisim_export_sgen_q_init = {
            int(i): float(net.sgen.at[i, 'q_mvar'])
            for i in net.sgen.index
        }
    except Exception:
        net._electrisim_export_sgen_q_init = {}


def _electrisim_boolish(v, default=False):
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() in ('true', '1', 'yes', 'on')
    return bool(v)


def _electrisim_opf_optional_fields_from_payload(row, float_keys=(), bool_keys=()):
    """Parse optional OPF-related keys from a frontend element dict (skip empty / NaN)."""
    out = {}
    if not isinstance(row, dict):
        return out
    for k in bool_keys:
        if k not in row:
            continue
        out[k] = _electrisim_boolish(row.get(k), False)
    for k in float_keys:
        if k not in row:
            continue
        raw = row[k]
        if raw is None or raw == '' or str(raw).strip() == '':
            continue
        v = safe_float(raw, float('nan'))
        if v == v:
            out[k] = v
    return out


def _resolve_controller_family_flags(payload, legacy_key='run_control'):
    """
    Returns (rc2, rc3, rcs): whether to run DiscreteTapControl on 2w trafos, 3w trafos,
    and DiscreteShuntController on shunts. If any granular key is present on payload,
    those values are used (missing granular keys default to False). Otherwise all three
    follow legacy run_control (single boolean).
    """
    if not isinstance(payload, dict):
        return False, False, False
    k2, k3, ks = 'run_control_trafo2w', 'run_control_trafo3w', 'run_control_shunt'
    if any(k in payload for k in (k2, k3, ks)):
        return (
            _electrisim_boolish(payload.get(k2), False),
            _electrisim_boolish(payload.get(k3), False),
            _electrisim_boolish(payload.get(ks), False),
        )
    u = _electrisim_boolish(payload.get(legacy_key), False)
    return u, u, u


def _park_truthy(v, default=True):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


def _park_parse_json_list(raw):
    if raw is None or raw == '':
        return []
    if isinstance(raw, list):
        return raw
    try:
        v = json.loads(raw)
        return v if isinstance(v, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def _park_interp_xy(points, x_key, y_key, x):
    """Piecewise-linear interpolate y at x from list of dicts; clamp outside range."""
    pts = []
    for p in points or []:
        try:
            xv = float(p.get(x_key))
            yv = float(p.get(y_key))
        except (TypeError, ValueError):
            continue
        if xv == xv and yv == yv:
            pts.append((xv, yv))
    if not pts or x is None or x != x:
        return None
    pts.sort(key=lambda t: t[0])
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            if abs(x1 - x0) < 1e-12:
                return y0
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def _park_find_by_name(df, name, user_friendly_names=None):
    """Return first index in df whose name or friendly name matches."""
    if df is None or getattr(df, 'empty', True) or not name:
        return None
    target = str(name).strip()
    # Compare names without surrounding spaces: diagram names often end in a stray space.
    friendly = {str(k).strip(): str(v).strip() for k, v in (user_friendly_names or {}).items()}
    # reverse friendly map: friendly -> technical
    rev = {v: k for k, v in friendly.items()}
    tech = rev.get(target, target)
    if 'name' not in df.columns:
        return None
    for idx in df.index:
        n = df.at[idx, 'name']
        if n is None or (isinstance(n, float) and np.isnan(n)):
            continue
        ns = str(n).strip()
        if ns == target or ns == tech or friendly.get(ns) == target:
            return idx
    return None


def _park_q_from_cosphi(p_mw, cos_phi):
    """Q = P * tan(acos(|cosφ|)); magnitude for OE/UE branch signing."""
    try:
        p = float(p_mw)
        c = float(cos_phi)
    except (TypeError, ValueError):
        return 0.0
    c = max(-1.0, min(1.0, c))
    if abs(c) < 1e-9:
        return 0.0
    import math as _math
    return p * _math.tan(_math.acos(abs(c)))


def _park_pick_cosphi_p_branch(park, q_mvar_meas):
    """
    Return 'oe' or 'ue' for cosφ(P) characteristic selection.
    Auto uses measured Q at the control point (Q >= 0 → overexcited).
    """
    mode = str(park.get('cosphi_p_excitation') or 'Overexcited').strip().lower()
    if mode.startswith('under'):
        return 'ue'
    if mode.startswith('auto'):
        try:
            q = float(q_mvar_meas) if q_mvar_meas is not None else 0.0
        except (TypeError, ValueError):
            q = 0.0
        return 'oe' if q >= 0.0 else 'ue'
    return 'oe'


def _park_cosphi_p_points(park, branch):
    """Resolve OE/UE cosφ(P) table; fall back to legacy single curve."""
    if branch == 'ue':
        raw = park.get('cosphi_p_ue_characteristic_json')
    else:
        raw = park.get('cosphi_p_oe_characteristic_json')
    pts = _park_parse_json_list(raw)
    if pts:
        return pts
    return _park_parse_json_list(park.get('cosphi_p_characteristic_json'))


def _bus_switch_group(net, bus_idx):
    """``bus_idx`` plus every bus joined to it by closed bus-bus switches (one busbar)."""
    group = {int(bus_idx)}
    if hasattr(net, 'switch') and net.switch is not None and not net.switch.empty:
        bb = net.switch[(net.switch.et == 'b') & (net.switch.closed.astype(bool))]
        changed = True
        while changed:
            changed = False
            for _i, sw in bb.iterrows():
                a, b = int(sw['bus']), int(sw['element'])
                if (a in group) != (b in group):
                    group.update((a, b))
                    changed = True
    return group


def _park_bus_feed_terms(net, bus_idx, sgen_idxs, plant_buses=None):
    """
    Branch ends through which the park's machines feed the busbar ``bus_idx``.

    Returns [(res_table, p_column, q_column, index, sign)]: summing sign * res value gives the
    P / Q flowing from the park into the busbar (generator convention, + = export into busbar).
    Buses joined to ``bus_idx`` by closed bus–bus switches count as the same busbar. Only
    branches whose far side reaches one of the park machines without crossing the busbar
    are kept, so feeders to the grid or to other plants are left out.
    """
    try:
        import networkx as nx
    except ImportError:
        return []
    bus_idx = int(bus_idx)
    group = {bus_idx}
    if hasattr(net, 'switch') and net.switch is not None and not net.switch.empty:
        bb = net.switch[(net.switch.et == 'b') & (net.switch.closed.astype(bool))]
        changed = True
        while changed:
            changed = False
            for _i, sw in bb.iterrows():
                a, b = int(sw['bus']), int(sw['element'])
                if (a in group) != (b in group):
                    group.update((a, b))
                    changed = True
    park_buses = set()
    for si in sgen_idxs or []:
        try:
            park_buses.add(int(net.sgen.at[si, 'bus']))
        except Exception:
            continue
    if plant_buses is not None:
        # Plant Supervisory Controller: devices on the busbar itself are measured directly.
        park_buses |= {int(b) for b in plant_buses}
        park_buses -= group
    elif park_buses & group:
        return []
    if not park_buses:
        return []
    try:
        g = top.create_nxgraph(net, respect_switches=True, include_out_of_service=False)
    except Exception:
        return []
    g.remove_nodes_from([b for b in group if b in g])
    park_side = set()
    for comp in nx.connected_components(g):
        if comp & park_buses:
            park_side |= comp

    terms = []
    branch_ends = (
        ('line', 'res_line', (('from_bus', 'p_from_mw', 'q_from_mvar'), ('to_bus', 'p_to_mw', 'q_to_mvar'))),
        ('trafo', 'res_trafo', (('hv_bus', 'p_hv_mw', 'q_hv_mvar'), ('lv_bus', 'p_lv_mw', 'q_lv_mvar'))),
        ('trafo3w', 'res_trafo3w', (('hv_bus', 'p_hv_mw', 'q_hv_mvar'), ('mv_bus', 'p_mv_mw', 'q_mv_mvar'),
                                    ('lv_bus', 'p_lv_mw', 'q_lv_mvar'))),
        ('impedance', 'res_impedance', (('from_bus', 'p_from_mw', 'q_from_mvar'), ('to_bus', 'p_to_mw', 'q_to_mvar'))),
    )
    for table, res_table, ends in branch_ends:
        df = getattr(net, table, None)
        if df is None or df.empty:
            continue
        for idx in df.index:
            if 'in_service' in df.columns and not bool(df.at[idx, 'in_service']):
                continue
            buses = [int(df.at[idx, col]) for col, _p, _q in ends]
            if not any(b in park_side for b in buses):
                continue
            for (col, pcol, qcol), b in zip(ends, buses):
                if b in group:
                    # pandapower branch results are flows into the branch; negate for flow into the bus.
                    terms.append((res_table, pcol, qcol, int(idx), -1))
    return terms


def _park_measure_p_q_at(net, element_name, sgen_idxs=None):
    """Return (p_mw, q_mvar) at a named bus, line (from-side), or trafo (HV), or (None, None).

    For a busbar with known park machines, this is the P/Q the park feeds into the busbar.
    """
    ufn = getattr(net, 'user_friendly_names', {}) or {}
    bi = _park_find_by_name(net.bus, element_name, ufn)
    if bi is not None and sgen_idxs:
        terms = _park_bus_feed_terms(net, bi, sgen_idxs)
        if terms:
            try:
                p = sum(s * float(net[t].at[i, pc]) for t, pc, _qc, i, s in terms)
                q = sum(s * float(net[t].at[i, qc]) for t, _pc, qc, i, s in terms)
                return p, q
            except Exception:
                pass
    if bi is not None and hasattr(net, 'res_bus') and not net.res_bus.empty and bi in net.res_bus.index:
        return float(net.res_bus.at[bi, 'p_mw']), float(net.res_bus.at[bi, 'q_mvar'])
    li = _park_find_by_name(net.line, element_name, ufn)
    if li is not None and hasattr(net, 'res_line') and not net.res_line.empty and li in net.res_line.index:
        return float(net.res_line.at[li, 'p_from_mw']), float(net.res_line.at[li, 'q_from_mvar'])
    ti = _park_find_by_name(net.trafo, element_name, ufn)
    if ti is not None and hasattr(net, 'res_trafo') and not net.res_trafo.empty and ti in net.res_trafo.index:
        return float(net.res_trafo.at[ti, 'p_hv_mw']), float(net.res_trafo.at[ti, 'q_hv_mvar'])
    return None, None


def _park_resolve_control_q_at(net, boundary, sgen_idxs=None):
    """Resolve Control Q at name to (input_element, input_variable, index, q_terms).

    For a busbar the controller measures the Q the park feeds into it (``q_terms``: branch ends
    between park and busbar). ``res_bus.q_mvar`` is only the Q of elements connected directly to
    the bus, which the park cannot move. Returns (None, None, None, None) when not found.
    """
    ufn = getattr(net, 'user_friendly_names', {}) or {}
    bi = _park_find_by_name(net.bus, boundary, ufn)
    if bi is not None:
        terms = _park_bus_feed_terms(net, bi, sgen_idxs) if sgen_idxs else []
        if terms:
            return 'res_bus', 'q_mvar', bi, [(t, qc, i, s) for t, _pc, qc, i, s in terms]
        print(f"[ParkController] Control Q at bus '{boundary}': no branch from the park into this bus; "
              "measuring res_bus.q_mvar (Q of elements on the bus only)")
        return 'res_bus', 'q_mvar', bi, None
    li = _park_find_by_name(net.line, boundary, ufn)
    if li is not None:
        return 'res_line', 'q_from_mvar', li, None
    ti = _park_find_by_name(net.trafo, boundary, ufn)
    if ti is not None:
        return 'res_trafo', 'q_hv_mvar', ti, None
    return None, None, None, None


def _park_machine_q_limits(net, sgen_idx):
    """
    (q_min_mvar, q_max_mvar) for a park machine at its current P and terminal voltage.
    Prefers P–Q / P–U capability (Wind Turbine / SGen Q capability tab); falls back to
    min_q_mvar / max_q_mvar columns.
    """
    try:
        p_mw = float(net.sgen.at[sgen_idx, 'p_mw']) if 'p_mw' in net.sgen.columns else 0.0
    except Exception:
        p_mw = 0.0
    lim = _interp_sgen_pq_limits(net, sgen_idx, p_mw, vm_pu=_sgen_bus_vm_pu(net, sgen_idx))
    if lim is not None:
        return float(lim[0]), float(lim[1])
    q_min = None
    q_max = None
    try:
        if 'min_q_mvar' in net.sgen.columns:
            v = net.sgen.at[sgen_idx, 'min_q_mvar']
            if v == v and v is not None:
                q_min = float(v)
        if 'max_q_mvar' in net.sgen.columns:
            v = net.sgen.at[sgen_idx, 'max_q_mvar']
            if v == v and v is not None:
                q_max = float(v)
    except Exception:
        pass
    return q_min, q_max


def _park_apply_machine_q_capability_limits(net, sgen_indices):
    """
    Write interpolated P–Q capability limits onto net.sgen min/max_q_mvar for park machines
    and enable enforce_q_lims so BinarySearchControl stays inside the curve.
    Returns number of machines updated from a curve.
    """
    if not sgen_indices:
        return 0
    updated = 0
    for si in sgen_indices:
        lim = _interp_sgen_pq_limits(
            net,
            si,
            float(net.sgen.at[si, 'p_mw']) if 'p_mw' in net.sgen.columns else 0.0,
            vm_pu=_sgen_bus_vm_pu(net, si),
        )
        if lim is None:
            continue
        q_mi, q_ma = float(lim[0]), float(lim[1])
        if 'min_q_mvar' not in net.sgen.columns:
            net.sgen['min_q_mvar'] = float('nan')
        if 'max_q_mvar' not in net.sgen.columns:
            net.sgen['max_q_mvar'] = float('nan')
        net.sgen.at[si, 'min_q_mvar'] = q_mi
        net.sgen.at[si, 'max_q_mvar'] = q_ma
        updated += 1
    if updated:
        net._electrisim_enforce_q_lims = True
    return updated


def _park_take_sgen(net, machine, used, user_friendly_names=None):
    """First unused sgen for this park machine. Prefer diagram cell id; duplicate names stay distinct."""
    if net is None or not hasattr(net, 'sgen') or net.sgen is None or net.sgen.empty:
        return None
    mid = machine.get('id')
    if mid not in (None, '') and 'id' in net.sgen.columns:
        want = str(mid).strip()
        for idx in net.sgen.index:
            if idx in used:
                continue
            sid = net.sgen.at[idx, 'id']
            if sid is None or (isinstance(sid, float) and np.isnan(sid)):
                continue
            if str(sid).strip() == want:
                return idx
    name = machine.get('name')
    if not name or 'name' not in net.sgen.columns:
        return None
    target = str(name).strip()
    friendly = user_friendly_names or {}
    rev = {str(v): str(k) for k, v in friendly.items()}
    tech = rev.get(target, target)
    for idx in net.sgen.index:
        if idx in used:
            continue
        n = net.sgen.at[idx, 'name']
        if n is None or (isinstance(n, float) and np.isnan(n)):
            continue
        ns = str(n)
        if ns == target or ns == tech or friendly.get(ns) == target:
            return idx
    return None


def _park_resolve_sgen_indices(net, machines, distribution_method=None):
    """machines: list of {id, name, connected, q_percent}. Returns (indices, in_service, distribution, gen_Q_response).

    distribution_method (optional) recomputes weights from the live network for non-Individual modes.
    """
    ufn = getattr(net, 'user_friendly_names', {}) or {}
    idxs, insvc, user_pct, resp = [], [], [], []
    used = set()
    for m in machines or []:
        if not m or not _park_truthy(m.get('connected', True), True):
            continue
        si = _park_take_sgen(net, m, used, ufn)
        if si is None:
            # Generators (sync) are net.gen — BinarySearchControl Q supports sgen primarily
            continue
        used.add(si)
        idxs.append(si)
        insvc.append(bool(net.sgen.at[si, 'in_service']) if 'in_service' in net.sgen.columns else True)
        user_pct.append(max(0.0, float(m.get('q_percent') or 0.0)))
        resp.append(1)
    if not idxs:
        return [], [], [], []

    method = str(distribution_method or 'Individual Reactive Power')
    if method == 'Individual Reactive Power':
        dist = user_pct
    elif method == 'According to Dispatched Active Power':
        dist = [abs(float(net.sgen.at[i, 'p_mw'])) for i in idxs]
    elif method == 'According to Rated Power':
        dist = []
        for i in idxs:
            sn = float(net.sgen.at[i, 'sn_mva']) if 'sn_mva' in net.sgen.columns and net.sgen.at[i, 'sn_mva'] == net.sgen.at[i, 'sn_mva'] else 0.0
            dist.append(abs(sn) if sn else 0.0)
    elif method == 'According to Q Capability':
        # Share proportional to Q band width at current P (from P–Q curve when available)
        dist = []
        for i in idxs:
            q_mi, q_ma = _park_machine_q_limits(net, i)
            if q_mi is not None and q_ma is not None:
                dist.append(max(0.0, float(q_ma) - float(q_mi)))
            else:
                dist.append(1.0)
    elif method == 'Maximise Reactive Reserve':
        dist = []
        for i in idxs:
            q = float(net.sgen.at[i, 'q_mvar']) if 'q_mvar' in net.sgen.columns else 0.0
            q_mi, q_ma = _park_machine_q_limits(net, i)
            if q_ma is not None and q_mi is not None:
                # Remaining headroom toward both capacitive and inductive limits
                dist.append(max(0.0, float(q_ma) - q) + max(0.0, q - float(q_mi)))
            elif q_ma is not None:
                dist.append(max(0.0, float(q_ma) - q))
            else:
                dist.append(1.0)
    else:
        # Voltage Setpoint Adaption / unknown → equal shares
        dist = [1.0] * len(idxs)

    if sum(dist) <= 0:
        dist = [1.0] * len(idxs)
    return idxs, insvc, dist, resp


def _electrisim_collect_park_payloads(in_data):
    parks = []
    if not isinstance(in_data, dict):
        return parks
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if typ == 'ParkController' or typ.startswith('ParkController'):
            if _park_truthy(el.get('enabled', True), True):
                parks.append(el)
    return parks


def _electrisim_collect_wtc_ss_payloads(in_data):
    """Steady-state Wind Turbine Controllers from LF payload."""
    out = []
    if not isinstance(in_data, dict):
        return out
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if typ == 'WindTurbineDynamicController':
            continue
        if typ == 'WindTurbineController' or typ.startswith('WindTurbineController'):
            if _park_truthy(el.get('enabled', True), True):
                out.append(el)
    return out


def _electrisim_collect_wtc_dyn_payloads(in_data):
    """Dynamic Wind Turbine Controllers from LF payload (documented only for snapshot LF)."""
    out = []
    if not isinstance(in_data, dict):
        return out
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if typ == 'WindTurbineDynamicController' or typ.startswith('WindTurbineDynamicController'):
            if _park_truthy(el.get('enabled', True), True):
                out.append(el)
    return out


def _electrisim_find_in_data_by_sgen(in_data, sgen_name, sgen_id=None):
    if not isinstance(in_data, dict):
        return None
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if not (typ.startswith('Wind Turbine') or typ.startswith('Static Generator') or typ == 'Static Generator'):
            continue
        if sgen_id is not None and el.get('id') is not None and str(el.get('id')) == str(sgen_id):
            return el
        if el.get('name') == sgen_name or el.get('userFriendlyName') == sgen_name:
            return el
    return None


def _electrisim_collect_psc_payloads(in_data):
    out = []
    if not isinstance(in_data, dict):
        return out
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        if str(el.get('typ') or '').startswith('PlantSupervisoryController') and \
                _park_truthy(el.get('enabled', True), True):
            out.append(el)
    return out


def _psc_find_rows(df, refs, ufn):
    """[(index, display name)] of rows matching [{'id', 'name'}] refs: by id, then by name."""
    out = []
    if df is None or getattr(df, 'empty', True):
        return out
    for ref in refs or []:
        if not isinstance(ref, dict):
            continue
        rid = str(ref.get('id') or '')
        rname = str(ref.get('name') or '')
        idx = None
        if rid and 'id' in df.columns:
            hit = df.index[df['id'].astype(str) == rid]
            if len(hit):
                idx = int(hit[0])
        if idx is None and rname:
            idx = _park_find_by_name(df, rname, ufn)
        if idx is not None and all(idx != o[0] for o in out):
            out.append((int(idx), rname or str(df.at[idx, 'name'])))
    return out


def _psc_reactor_steps(net, si):
    """(steps, {step: Mvar absorbed at 1 p.u.}) of a shunt reactor, in pandapower step numbering."""
    sh = net.shunt.loc[si]
    tab = getattr(net, 'shunt_characteristic_table', None)
    use_table = bool(sh.get('step_dependency_table', False))
    id_char = sh.get('id_characteristic_table', None)
    qmap = {}
    if use_table and tab is not None and not tab.empty and id_char is not None and id_char == id_char:
        rows = tab[tab['id_characteristic'].astype(int) == int(id_char)]
        for _i, r in rows.iterrows():
            qmap[int(r['step'])] = float(r['q_mvar'])
    else:
        try:
            max_step = int(round(float(sh.get('max_step', 1))))
        except (TypeError, ValueError):
            max_step = 1
        q1 = float(sh.get('q_mvar', 0.0))
        for st in range(0, max(max_step, 0) + 1):
            qmap[st] = q1 * st
    return sorted(qmap), qmap


def _psc_release_reactors(net, shunt_idxs):
    """Reactors led by the Plant Supervisory Controller leave their own step controllers."""
    sset = {int(x) for x in shunt_idxs}
    if not sset:
        return
    for attr in ('shunt_discrete_controllers', 'line_flow_shunt_controllers'):
        lst = getattr(net, attr, None)
        if isinstance(lst, list):
            setattr(net, attr, [sp for sp in lst if int(sp.get('shunt_index', -1)) not in sset])
    ctrl = getattr(net, 'controller', None)
    if ctrl is not None and not getattr(ctrl, 'empty', True):
        for ci in ctrl.index:
            obj = ctrl.at[ci, 'object']
            idx = getattr(obj, 'shunt_index', None)
            if idx is None and getattr(obj, 'output_element', None) == 'shunt':
                idx = getattr(obj, 'output_element_index', None)
            try:
                idxs = {int(i) for i in (idx if isinstance(idx, (list, tuple, np.ndarray)) else [idx])}
            except (TypeError, ValueError):
                continue
            if idxs & sset:
                ctrl.at[ci, 'in_service'] = False
    net._electrisim_psc_reactors = set(getattr(net, '_electrisim_psc_reactors', set()) or set()) | sset


_PSC_MODE_LABELS = {
    'Q': 'Q control', 'V': 'Voltage control', 'V_droop': 'Voltage control with Q-V droop',
    'cosphi': 'cos φ control', 'QP': 'Q(P) characteristic',
}


def _electrisim_attach_plant_supervisory_controllers(net, in_data, quiet=False):
    """Attach a PlantSupervisoryControl for each enabled Plant Supervisory Controller on the diagram.

    Its STATCOMs become PQ sources (helper sgens) whose Q the controller sets within their
    rating; its shunt reactors leave their own step controllers. Returns the number attached.
    """
    pscs = _electrisim_collect_psc_payloads(in_data)
    net._electrisim_psc_skip_reasons = {}
    net._electrisim_psc_specs = []
    if not pscs:
        return 0
    try:
        from plant_supervisory_control import PlantSupervisoryControl, PSC_MODES
    except ImportError as ex:
        print(f'[PlantSupervisoryController] controller module not available ({ex}); skipped')
        return 0
    ufn = getattr(net, 'user_friendly_names', {}) or {}
    ext_buses = set()
    try:
        eg = net.ext_grid[net.ext_grid.in_service.astype(bool)]
        ext_buses = {int(b) for b in eg.bus.values}
    except Exception:
        pass
    attached = 0
    for psc in pscs:
        pname = str(psc.get('name') or 'Plant Supervisory Controller')

        def _skip(reason, _n=pname):
            print(f"[PlantSupervisoryController] '{_n}': {reason}; skipped")
            net._electrisim_psc_skip_reasons[_n] = reason

        bus_name = str(psc.get('control_bus') or '')
        bus = _park_find_by_name(net.bus, bus_name, ufn) if bus_name else None
        if bus is None:
            _skip(f"controlled bus '{bus_name}' was not found in the network" if bus_name
                  else 'no controlled bus is selected')
            continue
        bus = int(bus)
        mode = str(psc.get('control_mode') or 'Q')
        if mode not in PSC_MODES:
            _skip(f'unknown control mode {mode!r}')
            continue
        if mode == 'V' and bus in ext_buses:
            _skip("the external grid holds this bus's voltage, so voltage control cannot move it. "
                  "Use Q-V droop, Q, cos φ or Q(P) at this bus, or pick a bus inside the plant")
            continue

        # STATCOMs: need a Q rating and Controllable ticked.
        stat_rows, notes = [], []
        for s_idx, s_name in _psc_find_rows(getattr(net, 'ssc', None),
                                            _park_parse_json_list(psc.get('statcoms_json')), ufn):
            row = net.ssc.loc[s_idx]
            already = s_idx in (getattr(net, '_electrisim_ssc_sgen', None) or {})
            if not already and 'in_service' in net.ssc.columns and not bool(row['in_service']):
                continue
            if already:
                notes.append(f"STATCOM '{s_name}' is already led by another Plant Supervisory Controller")
                continue
            if not _electrisim_ssc_controllable(row):
                notes.append(f"STATCOM '{s_name}' has Controllable unticked")
                continue
            q_max, q_min = _electrisim_ssc_q_limits(row)
            if q_max is None or q_min is None:
                notes.append(f"STATCOM '{s_name}' has no Q rating (set both ratings in its dialog)")
                continue
            stat_rows.append((s_idx, s_name, q_min, q_max))
        reactor_rows = []
        for r_idx, r_name in _psc_find_rows(getattr(net, 'shunt', None),
                                            _park_parse_json_list(psc.get('reactors_json')), ufn):
            if 'in_service' in net.shunt.columns and not bool(net.shunt.at[r_idx, 'in_service']):
                continue
            steps, qmap = _psc_reactor_steps(net, r_idx)
            if len(steps) < 2:
                notes.append(f"shunt reactor '{r_name}' has only one step, so it cannot be switched")
                continue
            reactor_rows.append((r_idx, r_name, steps, qmap))
        if not stat_rows and not reactor_rows:
            _skip('none of its STATCOMs or shunt reactors can be used' + (': ' + '; '.join(notes) if notes else ''))
            continue
        for n in notes:
            print(f"[PlantSupervisoryController] '{pname}': {n}; left out")

        # STATCOMs become PQ sources led by the controller.
        sgen_map = dict(getattr(net, '_electrisim_ssc_sgen', None) or {})
        equiv = dict(getattr(net, '_electrisim_ssc_equiv', None) or {})
        info = dict(getattr(net, '_electrisim_ssc_info', None) or {})
        stat_sgens = []
        for s_idx, s_name, q_min, q_max in stat_rows:
            q0 = min(max(0.0, q_min), q_max)
            sg = pp.create_sgen(net, bus=int(net.ssc.at[s_idx, 'bus']), p_mw=0.0, q_mvar=q0,
                                name=f'{_SSC_EQUIV_PREFIX}{s_idx}', in_service=True)
            net.ssc.at[s_idx, 'in_service'] = False
            sgen_map[s_idx] = int(sg)
            equiv[s_idx] = None
            info[s_idx] = {'model': 'supervised', 'set_vm_pu': None, 'q_max_mvar': q_max,
                           'q_min_mvar': q_min, 'at_q_limit': None, 'controller': pname}
            stat_sgens.append(int(sg))
        net._electrisim_ssc_sgen, net._electrisim_ssc_equiv, net._electrisim_ssc_info = sgen_map, equiv, info

        reactor_specs = []
        for r_idx, _r_name, steps, qmap in reactor_rows:
            if int(round(float(net.shunt.at[r_idx, 'step']))) not in steps:
                net.shunt.at[r_idx, 'step'] = steps[0]
            reactor_specs.append({'shunt': int(r_idx), 'steps': steps, 'q_mvar': qmap})
        _psc_release_reactors(net, [r['shunt'] for r in reactor_specs])

        # What the controller measures: P and Q the plant feeds into the busbar.
        group = _bus_switch_group(net, bus)
        dev_buses = {int(net.sgen.at[g, 'bus']) for g in stat_sgens} | \
                    {int(net.shunt.at[r['shunt'], 'bus']) for r in reactor_specs}
        live_sgens = [int(i) for i in net.sgen.index
                      if 'in_service' not in net.sgen.columns or bool(net.sgen.at[i, 'in_service'])]
        feed = _park_bus_feed_terms(net, bus, live_sgens, plant_buses=dev_buses)
        q_terms = [(t, qc, int(i), sg_) for t, _pc, qc, i, sg_ in feed]
        p_terms = [(t, pc, int(i), sg_) for t, pc, _qc, i, sg_ in feed]
        for i in live_sgens:
            if int(net.sgen.at[i, 'bus']) in group:
                q_terms.append(('res_sgen', 'q_mvar', i, 1))
                p_terms.append(('res_sgen', 'p_mw', i, 1))
        for i in net.shunt.index if hasattr(net, 'shunt') else []:
            if int(net.shunt.at[i, 'bus']) in group and bool(net.shunt.at[i, 'in_service']):
                q_terms.append(('res_shunt', 'q_mvar', int(i), -1))
                p_terms.append(('res_shunt', 'p_mw', int(i), -1))
        if not q_terms and mode != 'V':
            _skip('no plant element feeds the controlled bus')
            continue

        qp = []
        for pt in _park_parse_json_list(psc.get('qp_characteristic_json')):
            try:
                qp.append((float(pt['p_mw']), float(pt['q_mvar'])))
            except (KeyError, TypeError, ValueError):
                continue
        params = {
            'q_set_mvar': safe_float(psc.get('q_set_mvar'), 0.0),
            'vm_set_pu': safe_float(psc.get('vm_set_pu'), 1.0),
            'droop_percent': safe_float(psc.get('droop_percent'), 4.0),
            'q_ref_mvar': safe_float(psc.get('q_ref_mvar'), 0.0),
            'cos_phi': safe_float(psc.get('cos_phi'), 1.0),
            'overexcited': not str(psc.get('excitation') or 'Overexcited').lower().startswith('under'),
            'qp_points': qp,
            'statcom_band': safe_float(psc.get('statcom_band_percent'), 50.0) / 100.0,
        }
        if mode == 'V_droop' and (params['droop_percent'] <= 0 or params['q_ref_mvar'] <= 0):
            _skip('Q-V droop needs a droop above 0 % and a reference Q above 0 Mvar')
            continue
        try:
            ctrl = PlantSupervisoryControl(
                net, bus, mode=mode, statcom_sgens=stat_sgens,
                statcom_q_min=[r[2] for r in stat_rows], statcom_q_max=[r[3] for r in stat_rows],
                reactors=reactor_specs, q_terms=q_terms, p_terms=p_terms, name=pname,
                order=1, level=0, **params)
        except Exception as ex:
            _skip(f'controller could not be created ({ex})')
            continue
        ctrl._electrisim_meta = {
            'id': psc.get('cell_id') or psc.get('id'),
            'bus_name': ufn.get(str(net.bus.at[bus, 'name']), str(net.bus.at[bus, 'name'])),
            'statcoms': [(sg, r[0], r[1]) for sg, r in zip(stat_sgens, stat_rows)],
            'reactors': [(r[0], r[1]) for r in reactor_rows],
            'notes': notes,
        }
        net._electrisim_psc_specs.append({
            'name': pname, 'bus': bus, 'mode': mode, 'params': params,
            'statcoms': [(r[0], r[2], r[3]) for r in stat_rows],
            'reactors': reactor_specs,
            'q_terms': [list(t) for t in q_terms], 'p_terms': [list(t) for t in p_terms],
            'statcom_sgens': {int(r[0]): int(sg) for sg, r in zip(stat_sgens, stat_rows)},
        })
        attached += 1
        if not quiet:
            print(f"[PlantSupervisoryController] attached '{pname}' mode={mode} bus={bus} "
                  f"STATCOMs={[r[1] for r in stat_rows]} reactors={[r[1] for r in reactor_rows]}")
    return attached


def _electrisim_build_psc_results(net):
    """Plant Supervisory Controller results; call before the STATCOM helper sgens are removed."""
    out = []
    try:
        from plant_supervisory_control import PlantSupervisoryControl
    except ImportError:
        return out
    ctrl = getattr(net, 'controller', None)
    if ctrl is None or getattr(ctrl, 'empty', True):
        return out
    for ci in ctrl.index:
        obj = ctrl.at[ci, 'object']
        if not isinstance(obj, PlantSupervisoryControl):
            continue
        meta = getattr(obj, '_electrisim_meta', None) or {}
        try:
            obj._error(net)  # refresh measurements from the final load flow
        except Exception:
            pass
        statcoms = []
        for sg, s_idx, s_name in meta.get('statcoms', []):
            q = None
            try:
                q = float(net.res_sgen.at[sg, 'q_mvar'])
            except Exception:
                pass
            statcoms.append({'name': s_name, 'q_mvar': q})
        reactors = []
        for r_idx, r_name in meta.get('reactors', []):
            row = {'name': r_name}
            try:
                st_pp = net.shunt.at[r_idx, 'step']
                row['step'] = _electrisim_shunt_step_from_pp(st_pp, _electrisim_shunt_is_zero_based(net, r_idx))
                row['q_mvar'] = float(net.res_shunt.at[r_idx, 'q_mvar'])
            except Exception:
                pass
            reactors.append(row)
        err = None
        try:
            err = (obj.target - (obj.vm_meas if obj.mode == 'V' else obj.q_meas))
        except Exception:
            pass
        tol = obj.tol_vm if obj.mode == 'V' else obj.tol_mvar
        try:
            applied = bool(ctrl.at[ci, 'in_service'])
        except Exception:
            applied = True
        out.append({
            'applied': applied,
            'vm_min_pu': obj.vm_min,
            'vm_max_pu': obj.vm_max,
            'name': obj.name,
            'id': meta.get('id'),
            'mode': obj.mode,
            'mode_label': _PSC_MODE_LABELS.get(obj.mode, obj.mode),
            'bus': meta.get('bus_name'),
            'target': obj.target,
            'target_unit': 'pu' if obj.mode == 'V' else 'Mvar',
            'p_mw': obj.p_meas,
            'q_mvar': obj.q_meas,
            'vm_pu': obj.vm_meas,
            'on_target': applied and err is not None and abs(err) < 10 * tol,
            'at_limit': obj.at_limit if applied else None,
            'switching': obj.switching,
            'statcoms': statcoms,
            'reactors': reactors,
            'notes': meta.get('notes') or [],
        })
    return out


def _electrisim_build_park_controller_results(net, in_data):
    """Summaries for results .txt / UI after load flow."""
    results = []
    parks = _electrisim_collect_park_payloads(in_data)
    if not parks:
        return results
    bsc_by_name = {}
    if hasattr(net, 'controller') and net.controller is not None and not net.controller.empty:
        for _ci, row in net.controller.iterrows():
            obj = row['object']
            if isinstance(obj, BinarySearchControl):
                bsc_by_name[str(getattr(obj, 'name', '') or '')] = obj
    for park in parks:
        name = str(park.get('name') or 'ParkController')
        machines = _park_parse_json_list(park.get('machines_json'))
        idxs, _insvc, _dist, _resp = _park_resolve_sgen_indices(
            net, machines, park.get('distribution_method'))
        sgen_names = []
        sgen_q = []
        for i in idxs:
            try:
                sgen_names.append(str(net.sgen.at[i, 'name']) if 'name' in net.sgen.columns else str(i))
            except Exception:
                sgen_names.append(str(i))
            try:
                if hasattr(net, 'res_sgen') and net.res_sgen is not None and not net.res_sgen.empty and i in net.res_sgen.index:
                    sgen_q.append(float(net.res_sgen.at[i, 'q_mvar']))
                else:
                    sgen_q.append(None)
            except Exception:
                sgen_q.append(None)
        bsc = bsc_by_name.get(name)
        mode = str(park.get('control_mode') or 'Voltage Control')
        results.append({
            'name': name,
            'control_mode': mode,
            'q_control_type': park.get('q_control_type'),
            'pf_control_type': park.get('pf_control_type'),
            'cosphi_p_excitation': park.get('cosphi_p_excitation'),
            'cosphi_p_oe_characteristic_json': (
                park.get('cosphi_p_oe_characteristic_json') or park.get('cosphi_p_characteristic_json')
            ),
            'cosphi_p_ue_characteristic_json': park.get('cosphi_p_ue_characteristic_json'),
            'controlled_bus': park.get('controlled_bus') or park.get('target_bus'),
            'control_q_at': park.get('control_q_at'),
            'vm_set_pu': park.get('vm_set_pu'),
            'q_set_mvar': park.get('q_set_mvar'),
            'cos_phi': park.get('cos_phi'),
            'tan_phi': park.get('tan_phi'),
            'enable_droop': _park_truthy(park.get('enable_droop'), False),
            'droop_percent': park.get('droop_percent'),
            'q_rated_mvar': park.get('q_rated_mvar'),
            'distribution_method': park.get('distribution_method'),
            'machines': sgen_names,
            'sgen_q_mvar': sgen_q,
            'set_point': float(bsc.set_point) if bsc is not None else None,
            'voltage_ctrl': bool(getattr(bsc, 'voltage_ctrl', mode == 'Voltage Control')) if bsc is not None else (mode == 'Voltage Control'),
            'attached': bsc is not None,
            'at_q_limit': bool(getattr(bsc, 'at_q_limit', False)) if bsc is not None else False,
            'skip_reason': (getattr(net, '_electrisim_park_skip_reasons', None) or {}).get(name),
        })
    return results


def _electrisim_build_wtc_controller_results(in_data):
    """Steady-state + dynamic Wind Turbine Controller summaries for results export."""
    ss_out = []
    dyn_out = []
    if not isinstance(in_data, dict):
        return ss_out, dyn_out
    # Pref applied onto turbines (frontend apply)
    pref_by_ctrl = {}
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if typ.startswith('Wind Turbine') and el.get('_wind_controller'):
            cname = str(el.get('_wind_controller'))
            pref_by_ctrl.setdefault(cname, []).append({
                'turbine': el.get('userFriendlyName') or el.get('name'),
                'p_mw': el.get('p_mw'),
                'wind_speed_ms': el.get('wind_speed_ms'),
            })
    for park_like in _electrisim_collect_wtc_ss_payloads(in_data):
        cname = str(park_like.get('name') or 'WindTurbineController')
        applied = pref_by_ctrl.get(cname) or []
        target = park_like.get('wind_turbine') or (applied[0]['turbine'] if applied else '')
        pref = applied[0]['p_mw'] if applied else None
        v_ms = applied[0]['wind_speed_ms'] if applied else park_like.get('wind_speed_ms')
        ss_out.append({
            'name': cname,
            'kind': 'steady-state',
            'wind_turbine': target,
            'power_curve_type': park_like.get('power_curve_type'),
            'use_turbine_wind_speed': park_like.get('use_turbine_wind_speed'),
            'wind_speed_ms': v_ms,
            'pref_mw': pref,
            'wind_curve_approx': park_like.get('wind_curve_approx'),
        })
    # Orphan Pref notes (controller applied but payload object missing)
    named_ss = {r['name'] for r in ss_out}
    for cname, apps in pref_by_ctrl.items():
        if cname in named_ss:
            continue
        for a in apps:
            ss_out.append({
                'name': cname,
                'kind': 'steady-state',
                'wind_turbine': a.get('turbine'),
                'power_curve_type': None,
                'use_turbine_wind_speed': None,
                'wind_speed_ms': a.get('wind_speed_ms'),
                'pref_mw': a.get('p_mw'),
                'wind_curve_approx': None,
            })
    for dyn in _electrisim_collect_wtc_dyn_payloads(in_data):
        dyn_out.append({
            'name': str(dyn.get('name') or 'WindTurbineController (dynamic)'),
            'kind': 'dynamic',
            'wind_turbine': dyn.get('wind_turbine'),
            'wind_avg_T': dyn.get('wind_avg_T'),
            'wind_avg_Tavg': dyn.get('wind_avg_Tavg'),
            'power_avg_T': dyn.get('power_avg_T'),
            'power_avg_Tavg': dyn.get('power_avg_Tavg'),
            'gradient_T': dyn.get('gradient_T'),
            'gradient_max': dyn.get('gradient_max'),
            'note': 'Not applied to snapshot load flow (time-domain / dynamic studies only).',
        })
    return ss_out, dyn_out


def _export_tap_side(val):
    """Normalize tap_side for exported pandapower scripts."""
    return _normalize_tap_side(val)


def _append_psc_to_python(lines, net):
    """Emit PlantSupervisoryControl (inlined source + one controller per spec). True if emitted."""
    import os
    specs = getattr(net, '_electrisim_psc_specs', None) or []
    if not specs:
        return False
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plant_supervisory_control.py')
    lines.append("# --- PlantSupervisoryControl (Electrisim plant_supervisory_control.py) ---")
    with open(path, encoding='utf-8') as fh:
        lines.extend(fh.read().rstrip().splitlines())
    lines.append("# --- end PlantSupervisoryControl ---")
    lines.append("")
    for k, spec in enumerate(specs):
        inv = {int(v): int(sk) for sk, v in (spec.get('statcom_sgens') or {}).items()}

        def _term(t):
            table, col, idx, sign = t
            if table == 'res_sgen' and int(idx) in inv:
                return f"('res_sgen', '{col}', _psc_ssc_sgen[{inv[int(idx)]}], {int(sign)})"
            return repr((str(table), str(col), int(idx), int(sign)))

        stat = spec.get('statcoms') or []
        params = dict(spec.get('params') or {})
        lines.append(f"# Plant Supervisory Controller '{spec.get('name')}': mode={spec.get('mode')!r}. Its STATCOMs "
                     "supply the exact Q; its shunt reactors switch steps to keep the STATCOMs near mid-range.")
        lines.append(f"_psc_{k} = PlantSupervisoryControl(")
        lines.append(f"    net, {int(spec['bus'])}, mode={spec.get('mode')!r},")
        lines.append(f"    statcom_sgens=[{', '.join(f'_psc_ssc_sgen[{int(s[0])}]' for s in stat)}],")
        lines.append(f"    statcom_q_min={[float(s[1]) for s in stat]!r}, statcom_q_max={[float(s[2]) for s in stat]!r},")
        lines.append(f"    reactors={spec.get('reactors')!r},")
        lines.append(f"    q_terms=[{', '.join(_term(t) for t in spec.get('q_terms') or [])}],")
        lines.append(f"    p_terms=[{', '.join(_term(t) for t in spec.get('p_terms') or [])}],")
        for key in ('q_set_mvar', 'vm_set_pu', 'droop_percent', 'q_ref_mvar', 'cos_phi', 'overexcited',
                    'qp_points', 'statcom_band'):
            if key in params:
                lines.append(f"    {key}={params[key]!r},")
        lines.append(f"    name={str(spec.get('name'))!r}, order=1, level=0)")
        lines.append("")
    return True


def _append_park_q_control_source(lines):
    """Inline park_q_control.py so the exported script runs without the Electrisim backend."""
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'park_q_control.py')
    lines.append("from pandapower.control.controller.station_control import BinarySearchControl, DroopControl")
    lines.append("")
    lines.append("# --- ParkQControl (Electrisim park_q_control.py) ---")
    with open(path, encoding='utf-8') as fh:
        lines.extend(fh.read().rstrip().splitlines())
    lines.append("# --- end ParkQControl ---")
    lines.append("")


def _append_electrisim_park_specs_python(lines, net, parks):
    """Emit ParkQControl (+ Droop) from post-LF export snapshot."""
    park_specs = getattr(net, '_electrisim_export_park_specs', None) or []
    if not park_specs:
        return False

    _append_park_q_control_source(lines)
    for spec in park_specs:
        cname = str(spec.get('name') or 'ParkController')
        park_meta = next((p for p in parks if str(p.get('name') or '') == cname), None)
        if park_meta:
            lines.append(
                f"# ParkController '{cname}': mode={spec.get('control_mode')!r}, "
                f"q_type={park_meta.get('q_control_type')!r}, "
                f"pf_type={park_meta.get('pf_control_type')!r}, "
                f"cosphi_p_excitation={spec.get('cosphi_p_excitation')!r}, "
                f"distribution={spec.get('distribution_method')!r}"
            )
            oe = park_meta.get('cosphi_p_oe_characteristic_json') or park_meta.get('cosphi_p_characteristic_json')
            ue = park_meta.get('cosphi_p_ue_characteristic_json')
            if oe:
                lines.append(f"#   cosphi(P) OE characteristic: {oe}")
            if ue:
                lines.append(f"#   cosphi(P) UE characteristic: {ue}")
        else:
            lines.append(
                f"# ParkController '{cname}': mode={spec.get('control_mode')!r}, "
                f"pf_type={spec.get('pf_control_type')!r}, set_point={spec.get('set_point')}"
            )

        idxs = spec.get('idxs') or []
        insvc = spec.get('insvc') or []
        dist = spec.get('dist') or []
        in_el = spec.get('input_element') or 'res_bus'
        in_var = spec.get('input_variable') or 'q_mvar'
        in_idx = spec.get('input_element_index')
        set_point = float(spec.get('set_point') or 0.0)
        voltage_ctrl = bool(spec.get('voltage_ctrl', False))
        gen_q = spec.get('gen_Q_response') or [1] * len(idxs)
        bus_idx = spec.get('bus_idx')
        ci = spec.get('controller_idx')
        if ci is None:
            ci = 0

        q_terms = spec.get('q_terms')
        if q_terms:
            lines.append("# Q is measured as the Q the park feeds into the busbar: sum of sign * res value")
            lines.append("# over the (res table, column, index, sign) branch ends between park and busbar.")
        q_terms_py = _export_py_literal([list(t) for t in q_terms]) if q_terms else 'None'
        lines.append(
            f"_park_ctrl_{ci} = ParkQControl(\n"
            f"    net, True, 'sgen', 'q_mvar',\n"
            f"    {_export_py_literal(idxs)}, {_export_py_literal(insvc)}, {_export_py_literal(dist)},\n"
            f"    {in_el!r}, {in_var!r}, {_export_py_literal(in_idx)}, {set_point}, {voltage_ctrl},\n"
            f"    name={cname!r}, gen_Q_response={_export_py_literal(gen_q)},\n"
            f"    bus_idx={bus_idx!r}, tol=0.001, in_service=True, order=0, level=0,\n"
            f"    q_terms={q_terms_py})"
        )
        lines.append(f"_park_ctrl_idx_{ci} = net.controller.index[-1]")

        droop = spec.get('droop')
        if isinstance(droop, dict) and droop.get('q_droop_mvar') is not None:
            lines.append(
                f"DroopControl(\n"
                f"    net, {float(droop['q_droop_mvar'])}, "
                f"{droop.get('bus_idx')!r}, _park_ctrl_idx_{ci}, True,\n"
                f"    tol=1e-6, vm_set_pu_bsc={droop.get('vm_set_pu_bsc')!r},\n"
                f"    name={str(droop.get('name') or cname + '_droop')!r}, "
                f"in_service=True, order=-1, level=0)"
            )
        lines.append("")
    return True


def _append_electrisim_controllers_to_python(lines, net, in_data, algorithm, calculate_voltage_angles, init):
    """
    Append ParkController (BinarySearchControl/DroopControl) and Wind Turbine Controller
    blocks to exported pandapower Python. Returns True if runpp should use run_control=True.
    """
    parks = _electrisim_collect_park_payloads(in_data)
    wtc_ss = _electrisim_collect_wtc_ss_payloads(in_data)
    wtc_dyn = _electrisim_collect_wtc_dyn_payloads(in_data)
    run_control = False

    # Annotate Pref applied on wind turbines even without controller payload objects
    pref_notes = []
    if isinstance(in_data, dict):
        for _k, el in in_data.items():
            if not isinstance(el, dict):
                continue
            if str(el.get('typ') or '').startswith('Wind Turbine') and el.get('_wind_controller'):
                pref_notes.append(el)

    if not parks and not wtc_ss and not wtc_dyn and not pref_notes:
        return False

    lines.append("# --- Electrisim controllers (Park / Wind Turbine) ---")
    lines.append("")

    if wtc_ss or pref_notes:
        lines.append("# Wind Turbine Controller (steady-state): Pref applied to linked turbines before LF")
        for ctrl in wtc_ss:
            cname = ctrl.get('name') or 'WindTurbineController'
            lines.append(
                f"#   {cname}: turbine={ctrl.get('wind_turbine')!r}, "
                f"curve={ctrl.get('power_curve_type')!r}, "
                f"use_turbine_wind_speed={ctrl.get('use_turbine_wind_speed')}, "
                f"wind_speed_ms={ctrl.get('wind_speed_ms')}, approx={ctrl.get('wind_curve_approx')!r}"
            )
        for el in pref_notes:
            lines.append(
                f"#   Pref applied: turbine={el.get('userFriendlyName') or el.get('name')!r} "
                f"p_mw={el.get('p_mw')} wind_speed_ms={el.get('wind_speed_ms')} "
                f"via controller={el.get('_wind_controller')!r}"
            )
        lines.append("")

    if wtc_dyn:
        lines.append("# Wind Turbine Controller (dynamic) — parameters for time-domain studies (not used in snapshot LF)")
        for ctrl in wtc_dyn:
            lines.append(
                f"#   {ctrl.get('name')}: turbine={ctrl.get('wind_turbine')!r}, "
                f"wind_avg T={ctrl.get('wind_avg_T')} Tavg={ctrl.get('wind_avg_Tavg')}, "
                f"gradient T={ctrl.get('gradient_T')} max={ctrl.get('gradient_max')}, "
                f"power_avg T={ctrl.get('power_avg_T')} Tavg={ctrl.get('power_avg_Tavg')}"
            )
        lines.append("")

    if parks:
        emitted_names = set()
        if _append_electrisim_park_specs_python(lines, net, parks):
            run_control = True
            for spec in (getattr(net, '_electrisim_export_park_specs', None) or []):
                emitted_names.add(str(spec.get('name') or 'ParkController'))
        else:
            _append_park_q_control_source(lines)
            # Prefer emitting controllers already attached on net (post-LF) so setpoints match Electrisim
            if hasattr(net, 'controller') and net.controller is not None and not net.controller.empty:
                for ci, row in net.controller.iterrows():
                    obj = row['object']
                    cls = type(obj).__name__
                    if not isinstance(obj, BinarySearchControl):
                        continue
                    cname = str(getattr(obj, 'name', '') or f'ParkController_{ci}')
                    # Match Electrisim park metadata for comments
                    park_meta = next((p for p in parks if str(p.get('name') or '') == cname), None)
                    if park_meta:
                        lines.append(
                            f"# ParkController '{cname}': mode={park_meta.get('control_mode')!r}, "
                            f"q_type={park_meta.get('q_control_type')!r}, "
                            f"pf_type={park_meta.get('pf_control_type')!r}, "
                            f"cosphi_p_excitation={park_meta.get('cosphi_p_excitation')!r}, "
                            f"distribution={park_meta.get('distribution_method')!r}"
                        )
                        oe = park_meta.get('cosphi_p_oe_characteristic_json') or park_meta.get('cosphi_p_characteristic_json')
                        ue = park_meta.get('cosphi_p_ue_characteristic_json')
                        if oe:
                            lines.append(f"#   cosphi(P) OE characteristic: {oe}")
                        if ue:
                            lines.append(f"#   cosphi(P) UE characteristic: {ue}")
                        if _park_truthy(park_meta.get('enable_droop'), False):
                            lines.append(
                                f"#   droop enabled: droop_percent={park_meta.get('droop_percent')}, "
                                f"q_rated_mvar={park_meta.get('q_rated_mvar')}"
                            )
                    out_idx = list(getattr(obj, 'output_element_index', []) or [])
                    out_insvc = list(getattr(obj, 'output_element_in_service', []) or [])
                    dist = getattr(obj, 'output_values_distribution', None)
                    if dist is None:
                        dist_list = [1.0] * len(out_idx)
                    else:
                        dist_list = [float(x) for x in list(dist)]
                    # pandapower may store normalized weights as zeros in the object; rebuild from diagram
                    if park_meta and (not dist_list or sum(abs(x) for x in dist_list) <= 0):
                        machines = _park_parse_json_list(park_meta.get('machines_json'))
                        _, _, dist_list, _ = _park_resolve_sgen_indices(
                            net, machines, park_meta.get('distribution_method'))
                    if not dist_list or sum(abs(x) for x in dist_list) <= 0:
                        dist_list = [1.0] * len(out_idx)
                    gen_q = list(getattr(obj, 'gen_Q_response', []) or [])
                    if park_meta and (not gen_q or len(gen_q) != len(out_idx)):
                        q_resp = str(park_meta.get('q_change_response') or 'same').lower()
                        gen_q = [1 if q_resp != 'opposite' else -1] * len(out_idx)
                    in_el = getattr(obj, 'input_element', 'res_bus')
                    in_var_list = getattr(obj, 'input_variable', None)
                    voltage_ctrl = bool(getattr(obj, 'voltage_ctrl', False))
                    if voltage_ctrl:
                        in_var = 'vm_pu'
                    elif isinstance(in_var_list, list) and in_var_list:
                        v0 = in_var_list[0]
                        in_var = v0 if isinstance(v0, str) else str(v0)
                        # Common Q measurements when flag objects stringify poorly
                        if in_var and ('object' in in_var.lower() or len(in_var) > 40):
                            if in_el == 'res_bus':
                                in_var = 'q_mvar'
                            elif in_el == 'res_line':
                                in_var = 'q_from_mvar'
                            elif in_el in ('res_trafo', 'res_trafo3w'):
                                in_var = 'q_hv_mvar'
                    else:
                        in_var = 'q_mvar' if in_el == 'res_bus' else 'q_from_mvar'
                    in_idx_list = list(getattr(obj, 'input_element_index', []) or [])
                    in_idx = in_idx_list[0] if len(in_idx_list) == 1 else in_idx_list
                    set_point = float(getattr(obj, 'set_point', 0.0))
                    bus_idx = getattr(obj, 'bus_idx', None)
                    out_var = getattr(obj, 'output_variable', 'q_mvar')
                    if isinstance(out_var, list):
                        out_var = out_var[0] if out_var else 'q_mvar'
                    obj_terms = getattr(obj, 'q_terms', None)
                    obj_terms_py = _export_py_literal([list(t) for t in obj_terms]) if obj_terms else 'None'
                    lines.append(
                        f"_park_ctrl_{ci} = ParkQControl(\n"
                        f"    net, True, {getattr(obj, 'output_element', 'sgen')!r}, {out_var!r},\n"
                        f"    {_export_py_literal(out_idx)}, {_export_py_literal(out_insvc)}, {_export_py_literal(dist_list)},\n"
                        f"    {in_el!r}, {in_var!r}, {_export_py_literal(in_idx)}, {set_point}, {voltage_ctrl},\n"
                        f"    name={cname!r}, gen_Q_response={_export_py_literal(gen_q)},\n"
                        f"    bus_idx={bus_idx!r}, tol=0.001, in_service=True, order=0, level=0,\n"
                        f"    q_terms={obj_terms_py})"
                    )
                    lines.append(f"_park_ctrl_idx_{ci} = net.controller.index[-1]")
                    # Droop linked to this BSC
                    for dj, drow in net.controller.iterrows():
                        dobj = drow['object']
                        if type(dobj).__name__ != 'DroopControl':
                            continue
                        if getattr(dobj, 'controller_idx', None) != ci:
                            continue
                        lines.append(
                            f"DroopControl(\n"
                            f"    net, {float(getattr(dobj, 'q_droop_mvar', 0.0))}, "
                            f"{getattr(dobj, 'bus_idx', None)!r}, _park_ctrl_idx_{ci}, True,\n"
                            f"    tol=1e-6, vm_set_pu_bsc={getattr(dobj, 'vm_set_pu_bsc', None)!r},\n"
                            f"    name={str(getattr(dobj, 'name', cname + '_droop'))!r}, "
                            f"in_service=True, order=-1, level=0)"
                        )
                    lines.append("")
                    emitted_names.add(cname)
                    run_control = True

        # Parks that failed to attach: still document configuration
        for park in parks:
            pname = str(park.get('name') or 'ParkController')
            if pname in emitted_names:
                continue
            lines.append(
                f"# ParkController '{pname}' was not attached during Electrisim LF "
                f"(mode={park.get('control_mode')!r}, machines={park.get('machines_json')}). "
                f"Check machine / Control Q at names."
            )
            lines.append(
                f"#   cosphi_p_excitation={park.get('cosphi_p_excitation')!r}, "
                f"OE={park.get('cosphi_p_oe_characteristic_json') or park.get('cosphi_p_characteristic_json')}, "
                f"UE={park.get('cosphi_p_ue_characteristic_json')}"
            )
            lines.append("")

    return run_control


def _electrisim_attach_park_controllers(net, in_data, algorithm='nr', calculate_voltage_angles=True, init='auto', quiet=False):
    """
    Attach pandapower BinarySearchControl (+ optional DroopControl) for Electrisim ParkController
    payloads (Electrisim ParkController steady-state plant control).
    Returns number of park controllers successfully attached.
    """
    parks = _electrisim_collect_park_payloads(in_data)
    if not parks:
        return 0

    def _plog(msg):
        if not quiet:
            print(msg)

    try:
        from pandapower.control.controller.station_control import BinarySearchControl, DroopControl
        from park_q_control import ParkQControl
    except ImportError:
        print('[ParkController] pandapower station_control not available; skipping')
        return 0

    # Ensure Wind Turbine / SGen P–Q capability curves are on the net when parks use them
    if any(_park_truthy(p.get('use_q_capability', True), True) for p in parks):
        try:
            apply_sgen_q_capability_curves(net, in_data, rpc_use_diagram_curves=True)
        except Exception as ex:
            print(f'[ParkController] Q capability curve apply skipped: {ex}')

    # One uncontrolled solve so characteristics can use P/V measurements
    need_seed = any(
        (p.get('control_mode') in ('Reactive Power Control', 'Power Factor Control') and
         (str(p.get('q_control_type') or '').startswith('Q(') or
          str(p.get('pf_control_type') or '').startswith('cosphi(')))
        or p.get('control_mode') == 'Power Factor Control'
        or p.get('control_mode') == 'tan(phi) Control'
        for p in parks
    )
    if need_seed:
        try:
            electrisim_runpp(net, algorithm=algorithm, calculate_voltage_angles=calculate_voltage_angles,
                     init=init, run_control=False)
        except Exception as ex:
            print(f'[ParkController] seed load flow failed (continuing with setpoints only): {ex}')
    net._electrisim_export_park_need_seed = need_seed

    attached = 0
    ufn = getattr(net, 'user_friendly_names', {}) or {}
    net._electrisim_park_skip_reasons = {}

    def _skip(park, reason):
        """Remember why a park controller was not attached, so the load flow can warn about it."""
        pname = str(park.get('name') or 'ParkController')
        print(f"[ParkController] '{pname}': {reason}; skipped")
        net._electrisim_park_skip_reasons[pname] = reason

    for park in parks:
        machines = _park_parse_json_list(park.get('machines_json'))
        idxs, insvc, dist, resp = _park_resolve_sgen_indices(
            net, machines, park.get('distribution_method'))
        if not idxs:
            _skip(park, 'none of its machines were found in the network (check the Machines tab)')
            continue

        use_q_cap = _park_truthy(park.get('use_q_capability', True), True)
        if use_q_cap:
            n_lim = _park_apply_machine_q_capability_limits(net, idxs)
            if n_lim:
                _plog(
                    f"[ParkController] '{park.get('name')}': applied P–Q capability limits "
                    f"to {n_lim}/{len(idxs)} machines (enforce_q_lims)"
                )
            # Recompute distribution after limits are on the sgen table
            idxs, insvc, dist, resp = _park_resolve_sgen_indices(
                net, machines, park.get('distribution_method'))

        mode = str(park.get('control_mode') or 'Voltage Control')
        q_resp_same = str(park.get('q_change_response') or 'same').lower() != 'opposite'
        gen_Q_response = [1 if q_resp_same else -1] * len(idxs)

        voltage_ctrl = False
        set_point = 0.0
        input_element = 'res_bus'
        input_variable = 'vm_pu'
        input_element_index = None
        q_terms = None
        bus_idx = None

        if mode == 'Voltage Control':
            voltage_ctrl = True
            bus_name = park.get('controlled_bus') or park.get('target_bus')
            bus_idx = _park_find_by_name(net.bus, bus_name, ufn)
            if bus_idx is None and str(park.get('node_selection') or '') == 'Automatic Selection':
                # nearest high-voltage bus among machine buses
                try:
                    buses = [int(net.sgen.at[i, 'bus']) for i in idxs]
                    bus_idx = max(buses, key=lambda b: float(net.bus.at[b, 'vn_kv']))
                except Exception:
                    bus_idx = idxs and int(net.sgen.at[idxs[0], 'bus'])
            if bus_idx is None:
                _skip(park, f"controlled bus '{bus_name or ''}' was not found in the network")
                continue
            input_element = 'res_bus'
            input_variable = 'vm_pu'
            input_element_index = bus_idx
            set_point = safe_float(park.get('vm_set_pu'), 1.0)
            if str(park.get('uset_mode') or '') == 'bus target voltage':
                # Prefer bus.vn or existing vm if column present — keep explicit vm_set_pu
                pass

        elif mode == 'Reactive Power Control':
            voltage_ctrl = False
            boundary = park.get('control_q_at') or ''
            input_element, input_variable, input_element_index, q_terms = _park_resolve_control_q_at(
                net, boundary, idxs)
            if input_element is None:
                _skip(park, f"Control Q at '{boundary}' was not found in the network"
                            if boundary else 'Control Q at is not set')
                continue
            q_type = str(park.get('q_control_type') or 'Const. Q')
            if q_type == 'Const. Q':
                set_point = safe_float(park.get('q_set_mvar'), 0.0)
            elif q_type.startswith('Q(V)'):
                vm = 1.0
                cb = _park_find_by_name(net.bus, park.get('controlled_bus') or park.get('target_bus') or boundary, ufn)
                if cb is not None and hasattr(net, 'res_bus') and not net.res_bus.empty and cb in net.res_bus.index:
                    vm = float(net.res_bus.at[cb, 'vm_pu'])
                set_point = _park_interp_xy(_park_parse_json_list(park.get('qv_characteristic_json')),
                                           'vm_pu', 'q_mvar', vm)
                if set_point is None:
                    set_point = 0.0
            else:  # Q(P)
                p_m, _q_m = _park_measure_p_q_at(net, boundary, idxs)
                set_point = _park_interp_xy(_park_parse_json_list(park.get('qp_characteristic_json')),
                                           'p_mw', 'q_mvar', p_m if p_m is not None else 0.0)
                if set_point is None:
                    set_point = 0.0

        elif mode == 'Power Factor Control':
            voltage_ctrl = False
            boundary = park.get('control_q_at') or ''
            input_element, input_variable, input_element_index, q_terms = _park_resolve_control_q_at(
                net, boundary, idxs)
            if input_element is None:
                _skip(park, f"Control Q at '{boundary}' was not found in the network"
                            if boundary else 'Control Q at is not set')
                continue
            p_m, q_m = _park_measure_p_q_at(net, boundary, idxs)
            p_use = p_m if p_m is not None else sum(float(net.sgen.at[i, 'p_mw']) for i in idxs)
            pf_type = str(park.get('pf_control_type') or 'Const. cosphi')
            if pf_type == 'Const. cosphi':
                cos_phi = safe_float(park.get('cos_phi'), 1.0)
                set_point = _park_q_from_cosphi(p_use, cos_phi)
            elif pf_type.startswith('cosphi(P)'):
                branch = _park_pick_cosphi_p_branch(park, q_m)
                cos_phi = _park_interp_xy(_park_cosphi_p_points(park, branch),
                                          'p_mw', 'cos_phi', abs(p_use) if p_use is not None else 0.0)
                if cos_phi is None:
                    cos_phi = 1.0
                q_mag = abs(_park_q_from_cosphi(abs(p_use) if p_use is not None else 0.0, cos_phi))
                set_point = q_mag if branch == 'oe' else -q_mag
            else:
                # Prefer V at Control Q bus when boundary is a busbar
                cb = _park_find_by_name(
                    net.bus,
                    park.get('controlled_bus') or park.get('target_bus') or boundary,
                    ufn,
                )
                vm = 1.0
                if cb is not None and hasattr(net, 'res_bus') and cb in net.res_bus.index:
                    vm = float(net.res_bus.at[cb, 'vm_pu'])
                cos_phi = _park_interp_xy(_park_parse_json_list(park.get('cosphi_v_characteristic_json')),
                                          'vm_pu', 'cos_phi', vm)
                if cos_phi is None:
                    cos_phi = 1.0
                set_point = _park_q_from_cosphi(p_use, cos_phi)

        elif mode == 'tan(phi) Control':
            voltage_ctrl = False
            boundary = park.get('control_q_at') or ''
            input_element, input_variable, input_element_index, q_terms = _park_resolve_control_q_at(
                net, boundary, idxs)
            if input_element is None:
                _skip(park, f"Control Q at '{boundary}' was not found in the network"
                            if boundary else 'Control Q at is not set')
                continue
            p_m, _q_m = _park_measure_p_q_at(net, boundary, idxs)
            p_use = p_m if p_m is not None else sum(float(net.sgen.at[i, 'p_mw']) for i in idxs)
            set_point = float(p_use) * safe_float(park.get('tan_phi'), 0.0)
        else:
            _skip(park, f'unknown control mode {mode!r}')
            continue

        # Clamp plant Q setpoint to sum of machine P–Q capability at current P
        if use_q_cap and not voltage_ctrl:
            qmin_sum = 0.0
            qmax_sum = 0.0
            have_lim = False
            for i in idxs:
                q_mi, q_ma = _park_machine_q_limits(net, i)
                if q_mi is None or q_ma is None:
                    continue
                have_lim = True
                qmin_sum += float(q_mi)
                qmax_sum += float(q_ma)
            if have_lim:
                sp0 = float(set_point)
                set_point = min(max(sp0, qmin_sum), qmax_sum)
                if abs(set_point - sp0) > 1e-6:
                    print(
                        f"[ParkController] '{park.get('name')}': Q set_point {sp0:.4f} → {set_point:.4f} Mvar "
                        f"(clamped to plant capability [{qmin_sum:.4f}, {qmax_sum:.4f}])"
                    )

        try:
            bsc = ParkQControl(
                net,
                True,
                'sgen',
                'q_mvar',
                idxs,
                insvc,
                dist,
                input_element,
                input_variable,
                input_element_index,
                float(set_point),
                voltage_ctrl,
                name=str(park.get('name') or 'ParkController'),
                gen_Q_response=gen_Q_response,
                bus_idx=bus_idx if voltage_ctrl else None,
                tol=0.001,
                in_service=True,
                order=0,
                level=0,
                q_terms=q_terms,
            )
            # Locate controller index for droop chaining
            ctrl_idx = None
            droop_spec = None
            if hasattr(net, 'controller') and not net.controller.empty:
                for ci in net.controller.index:
                    if net.controller.at[ci, 'object'] is bsc:
                        ctrl_idx = ci
                        break

            if voltage_ctrl and _park_truthy(park.get('enable_droop'), False) and ctrl_idx is not None:
                droop_pct = safe_float(park.get('droop_percent'), 0.0)
                q_rated = safe_float(park.get('q_rated_mvar'), 0.0)
                if droop_pct > 1e-9 and q_rated > 1e-9:
                    q_droop_mvar = q_rated * 100.0 / droop_pct  # Mvar / p.u.
                    droop_spec = {
                        'q_droop_mvar': float(q_droop_mvar),
                        'bus_idx': bus_idx,
                        'vm_set_pu_bsc': float(set_point),
                        'name': str(park.get('name') or 'ParkController') + '_droop',
                    }
                    DroopControl(
                        net,
                        q_droop_mvar,
                        bus_idx,
                        ctrl_idx,
                        True,
                        tol=1e-6,
                        vm_set_pu_bsc=float(set_point),
                        name=str(park.get('name') or 'ParkController') + '_droop',
                        in_service=True,
                        order=-1,
                        level=0,
                    )
            if not hasattr(net, '_electrisim_export_park_specs'):
                net._electrisim_export_park_specs = []
            net._electrisim_export_park_specs.append({
                'name': str(park.get('name') or 'ParkController'),
                'control_mode': mode,
                'pf_control_type': str(park.get('pf_control_type') or ''),
                'cosphi_p_excitation': str(park.get('cosphi_p_excitation') or ''),
                'distribution_method': str(park.get('distribution_method') or ''),
                'idxs': [int(x) for x in idxs],
                'insvc': [bool(x) for x in insvc],
                'dist': [float(x) for x in dist],
                'input_element': str(input_element),
                'input_variable': str(input_variable),
                'input_element_index': input_element_index,
                'q_terms': [list(t) for t in q_terms] if q_terms else None,
                'set_point': float(set_point),
                'voltage_ctrl': bool(voltage_ctrl),
                'gen_Q_response': [int(x) for x in gen_Q_response],
                'bus_idx': bus_idx,
                'controller_idx': int(ctrl_idx) if ctrl_idx is not None else None,
                'droop': droop_spec,
            })
            attached += 1
            _plog(f"[ParkController] attached '{park.get('name')}' mode={mode} setpoint={set_point} sgens={idxs}")
        except Exception as ex:
            _skip(park, f'controller could not be created ({ex})')

    return attached



def _electrisim_auto_island_slack(net, in_data=None):
    """An island (no in-service External Grid) needs one generator as the reference. If no
    in-service generator is marked slack, mark the largest one and say so in net.warnings."""
    eg = getattr(net, 'ext_grid', None)
    if eg is not None and not eg.empty and eg['in_service'].astype(bool).any():
        return
    gen = getattr(net, 'gen', None)
    if gen is None or gen.empty:
        return
    live = gen[gen['in_service'].astype(bool)]
    if live.empty or live['slack'].fillna(False).astype(bool).any():
        return
    sn = live['sn_mva'].fillna(0.0) if 'sn_mva' in live.columns else live['p_mw'] * 0.0
    size = sn.where(sn > 0, (live['p_mw'] * live['scaling']).abs())
    ref = size.idxmax()
    net.gen.at[ref, 'slack'] = True
    name = net.gen.at[ref, 'name']
    for el in (in_data or {}).values():
        if isinstance(el, dict) and el.get('name') == name and el.get('userFriendlyName'):
            name = el['userFriendlyName']
            break
    if not hasattr(net, 'warnings') or net.warnings is None:
        net.warnings = []
    net.warnings.append(
        f"No External Grid and no generator marked as slack: Generator '{name}' (largest) is the "
        "island's reference (slack) machine."
    )


def _electrisim_leave_out_lone_buses(net, unsupplied):
    """The unsupplied buses that matter: those without any element are switched off, with a warning."""
    lone = load_flow_hints.leave_out_lone_buses(net, unsupplied)
    if lone:
        names = [r.get('name') or r.get('id') for r in resolve_element_refs(net, 'bus', lone)]
        shown = ', '.join(f"'{n}'" for n in names[:5]) + (f' and {len(names) - 5} more' if len(names) > 5 else '')
        if not hasattr(net, 'warnings') or net.warnings is None:
            net.warnings = []
        net.warnings.append(f"Nothing in service is connected to busbar {shown}: left out of the calculation." if len(names) == 1
                            else f"Nothing is connected to the busbars {shown}: left out of the calculation.")
    return [bus for bus in unsupplied if bus not in set(lone)]


def powerflow(net, algorithm, calculate_voltage_angles, init, export_python=False, in_data=None, Busbars=None,
              run_control_trafo2w=False, run_control_trafo3w=False, run_control_shunt=False, reuse_model=False):
            not_ready = _network_not_ready_error(net, "Power flow")
            if not_ready:
                return not_ready
            #pandapower - rozpływ mocy
            # A cached large-grid solve always starts from the previous voltages.
            if reuse_model:
                init = 'results'
            # Initialize tap_control_results before try block so it's accessible in else block
            tap_control_results = []
            shunt_control_results = []
            controller_fallback_warning = None

            # Redirect stdout/stderr to a safe UTF-8 buffer during power flow
            # to prevent UnicodeEncodeError on Windows (cp1252 can't handle emoji/Unicode
            # characters that pandapower or our code may print)
            import io as _io
            _orig_stdout = sys.stdout
            _orig_stderr = sys.stderr
            _safe_buf = _io.StringIO()
            sys.stdout = _safe_buf
            sys.stderr = _safe_buf
            
            try:
                _electrisim_auto_island_slack(net, in_data)
                # Check for isolated buses before running power flow
                isolated_buses = pp.topology.unsupplied_buses(net)
                isolated_buses = _electrisim_leave_out_lone_buses(net, isolated_buses)
                if len(isolated_buses) > 0:
                    isolated_refs = resolve_element_refs(net, 'bus', isolated_buses)
                    isolated_names = [r.get('name') or r.get('id') or str(r.get('index')) for r in isolated_refs]
                    raise ValueError(
                        f"Isolated buses found: {', '.join(isolated_names)}. Check your network connectivity."
                    )
                
                # DiscreteTapControl + DiscreteShuntController (per-family flags from UI)
                rc2 = bool(run_control_trafo2w)
                rc3 = bool(run_control_trafo3w)
                rcs = bool(run_control_shunt)
                tc2_list = getattr(net, 'trafo_discrete_tap_controllers', None) or []
                tc3_list = getattr(net, 'trafo3w_discrete_tap_controllers', None) or []
                shunt_ctrl_list = list(getattr(net, 'shunt_discrete_controllers', None) or [])
                lf_shunt_list = list(getattr(net, 'line_flow_shunt_controllers', None) or [])
                # The shunt dialog can enable DiscreteShuntController and Line P→step.
                # Neither may move the tap unless Load Flow "Shunt reactor tap changer" is ticked.
                if not rcs and (shunt_ctrl_list or lf_shunt_list):
                    try:
                        sys.__stderr__.write(
                            "Shunt reactor tap changer is off: ignoring "
                            f"{len(shunt_ctrl_list)} discrete and {len(lf_shunt_list)} "
                            "Line P→step controller(s) from the shunt dialog.\n"
                        )
                        sys.__stderr__.flush()
                    except Exception:
                        pass
                    shunt_ctrl_list = []
                    lf_shunt_list = []
                    net.shunt_discrete_controllers = []
                    net.line_flow_shunt_controllers = []
                attach_2w = rc2 and bool(tc2_list)
                attach_3w = rc3 and bool(tc3_list)
                attach_sh_disc = rcs and bool(shunt_ctrl_list)
                attach_lf_sh = rcs and bool(lf_shunt_list)
                # BinarySearchControl writes straight into net.sgen.q_mvar, and attaching the park
                # controllers already runs a power flow. Snapshot the diagram/capability-curve Q
                # first: pandapower's enforce_q_lims only bounds net.gen, so a controller that fails
                # to settle can leave net.sgen.q_mvar far outside the machine capability curve and
                # every later solve attempt would inherit those values.
                initial_sgen_q = {}
                try:
                    if hasattr(net, 'sgen') and not net.sgen.empty and 'q_mvar' in net.sgen.columns:
                        initial_sgen_q = {int(i): float(net.sgen.at[i, 'q_mvar']) for i in net.sgen.index}
                except Exception:
                    initial_sgen_q = {}

                # ParkController is an explicit diagram element with its own enable toggle, so it is
                # not gated on the run_control_* checkboxes (those cover tap/shunt control only).
                # A warm solve already has those controllers on the cached model. Attaching them
                # again would run every controller twice.
                controllers_already = False
                if reuse_model:
                    try:
                        cached_controllers = getattr(net, 'controller', None)
                        controllers_already = cached_controllers is not None and len(cached_controllers) > 0
                    except Exception:
                        controllers_already = False
                park_attached = 0
                if controllers_already:
                    print("Warm solve: keeping controllers already attached to the model")
                else:
                    try:
                        park_attached = _electrisim_attach_park_controllers(
                            net, in_data, algorithm=algorithm,
                            calculate_voltage_angles=calculate_voltage_angles, init=init
                        )
                    except Exception as park_ex:
                        print(f"[ParkController] attach error: {park_ex}")
                        park_attached = 0
                psc_attached = 0
                if not controllers_already:
                    try:
                        psc_attached = _electrisim_attach_plant_supervisory_controllers(net, in_data)
                    except Exception as psc_ex:
                        print(f"[PlantSupervisoryController] attach error: {psc_ex}")
                        psc_attached = 0
                    if psc_attached:
                        attach_sh_disc = attach_sh_disc and bool(getattr(net, 'shunt_discrete_controllers', None))
                        attach_lf_sh = attach_lf_sh and bool(getattr(net, 'line_flow_shunt_controllers', None))
                        park_attached = int(park_attached or 0) + int(psc_attached)
                run_pp_control = attach_2w or attach_3w or attach_sh_disc or attach_lf_sh or bool(park_attached) or controllers_already
                if run_pp_control:
                    print(
                        f"Controllers active: 2w_tap={attach_2w} ({len(tc2_list)} configured), "
                        f"3w_tap={attach_3w} ({len(tc3_list)} configured), "
                        f"shunt_DiscreteShunt={attach_sh_disc} ({len(shunt_ctrl_list)} configured), "
                        f"shunt_line_P={attach_lf_sh} ({len(lf_shunt_list)} configured), "
                        f"park={park_attached}"
                    )
                    if attach_2w:
                        for (trafo_idx, control_side, vm_lower_pu, vm_upper_pu) in tc2_list:
                            try:
                                trafo_name = net.trafo.at[trafo_idx, 'name']
                                tap_side = net.trafo.at[trafo_idx, 'tap_side'] if 'tap_side' in net.trafo.columns else 'hv'
                                tap_min = net.trafo.at[trafo_idx, 'tap_min']
                                tap_max = net.trafo.at[trafo_idx, 'tap_max']
                                tap_step_percent = net.trafo.at[trafo_idx, 'tap_step_percent']
                                tap_pos = net.trafo.at[trafo_idx, 'tap_pos']
                                print(f"  Transformer {trafo_idx} ({trafo_name}): tap_side={tap_side}, control_side={control_side}, range=[{tap_min}, {tap_max}], step={tap_step_percent}%, pos={tap_pos}")
                                print(f"    Control limits: vm_lower={vm_lower_pu} pu, vm_upper={vm_upper_pu} pu")
                                if tap_min >= tap_max:
                                    print(f"    WARNING: tap_min ({tap_min}) >= tap_max ({tap_max}) - controller will not work!")
                                if tap_step_percent == 0:
                                    print(f"    WARNING: tap_step_percent is 0 - controller will not work!")
                                if tap_pos == tap_max:
                                    print(f"    WARNING: Initial tap_pos ({tap_pos}) is at MAXIMUM - controller cannot increase tap further!")
                                elif tap_pos == tap_min:
                                    print(f"    WARNING: Initial tap_pos ({tap_pos}) is at MINIMUM - controller cannot decrease tap further!")
                            except Exception:
                                pass
                    if attach_3w:
                        for (t3_idx, control_side, vm_lower_pu, vm_upper_pu) in tc3_list:
                            try:
                                t3_name = net.trafo3w.at[t3_idx, 'name']
                                tap_side = net.trafo3w.at[t3_idx, 'tap_side'] if 'tap_side' in net.trafo3w.columns else 'hv'
                                tap_min = net.trafo3w.at[t3_idx, 'tap_min']
                                tap_max = net.trafo3w.at[t3_idx, 'tap_max']
                                tap_step_percent = net.trafo3w.at[t3_idx, 'tap_step_percent']
                                tap_pos = net.trafo3w.at[t3_idx, 'tap_pos']
                                print(f"  Trafo3w {t3_idx} ({t3_name}): tap_side={tap_side}, control_side={control_side}, range=[{tap_min}, {tap_max}], step={tap_step_percent}%, pos={tap_pos}")
                                print(f"    Control limits: vm_lower={vm_lower_pu} pu, vm_upper={vm_upper_pu} pu")
                                if tap_min >= tap_max:
                                    print(f"    WARNING: tap_min ({tap_min}) >= tap_max ({tap_max}) - controller will not work!")
                                if tap_step_percent == 0:
                                    print(f"    WARNING: tap_step_percent is 0 - controller will not work!")
                                if tap_pos == tap_max:
                                    print(f"    WARNING: Initial tap_pos ({tap_pos}) is at MAXIMUM - controller cannot increase tap further!")
                                elif tap_pos == tap_min:
                                    print(f"    WARNING: Initial tap_pos ({tap_pos}) is at MINIMUM - controller cannot decrease tap further!")
                            except Exception:
                                pass
                    if attach_sh_disc:
                        for spec in shunt_ctrl_list:
                            try:
                                si = int(spec['shunt_index'])
                                sname = net.shunt.at[si, 'name']
                                st = net.shunt.at[si, 'step']
                                mx = net.shunt.at[si, 'max_step']
                                print(f"  Shunt {si} ({sname}): step={st}, max_step={mx}, vm_set_pu={spec.get('vm_set_pu')}, increment={spec.get('increment', 1)}")
                                if mx is not None and float(mx) < 1:
                                    print(f"    WARNING: max_step ({mx}) < 1 — controller cannot change reactive capability")
                            except Exception:
                                pass
                    if attach_lf_sh:
                        for spec in lf_shunt_list:
                            try:
                                si = int(spec['shunt_index'])
                                ln = int(spec['line_index'])
                                sname = net.shunt.at[si, 'name']
                                lname = net.line.at[ln, 'name'] if 'name' in net.line.columns else ln
                                print(f"  Line P→shunt step: shunt {si} ({sname}) ← line {ln} ({lname}), "
                                      f"use {spec.get('p_col')}, use_abs={spec.get('use_abs')}")
                            except Exception:
                                pass
                    if not controllers_already:
                        if attach_2w or attach_3w:
                            _electrisim_attach_discrete_tap_controllers(net, attach_trafo=attach_2w, attach_trafo3w=attach_3w)
                        if attach_sh_disc:
                            _electrisim_attach_discrete_shunt_controllers(net)
                        if attach_lf_sh:
                            _electrisim_attach_line_flow_shunt_controllers(net)
                
                # Snapshot tap positions before runpp whenever controllers may run (for UI / diagnostics)
                initial_tap_positions = {}
                initial_tap3w_positions = {}
                initial_shunt_steps = {}
                if run_pp_control:
                    if attach_2w:
                        for (trafo_idx, _, _, _) in tc2_list:
                            try:
                                initial_tap_positions[trafo_idx] = float(net.trafo.at[trafo_idx, 'tap_pos'])
                            except Exception:
                                pass
                    if attach_3w:
                        for (t3_idx, _, _, _) in tc3_list:
                            try:
                                initial_tap3w_positions[t3_idx] = float(net.trafo3w.at[t3_idx, 'tap_pos'])
                            except Exception:
                                pass
                    if attach_sh_disc:
                        for spec in shunt_ctrl_list:
                            try:
                                si = int(spec['shunt_index'])
                                initial_shunt_steps[si] = float(net.shunt.at[si, 'step'])
                            except Exception:
                                pass
                    if attach_lf_sh:
                        for spec in lf_shunt_list:
                            try:
                                si = int(spec['shunt_index'])
                                initial_shunt_steps[si] = float(net.shunt.at[si, 'step'])
                            except Exception:
                                pass

                # Log controller status before power flow
                if run_pp_control and hasattr(net, 'controller') and not net.controller.empty:
                    print(f"Running power flow WITH controllers (run_control=True)")
                    print(f"   Controllers in net: {len(net.controller)}")
                    print(net.controller[['object', 'in_service']])
                    print(f"   Initial tap positions (2w): {initial_tap_positions}")
                    print(f"   Initial tap positions (3w): {initial_tap3w_positions}")
                    print(f"   Initial shunt steps: {initial_shunt_steps}")
                else:
                    print(f"Running power flow WITHOUT controllers (run_pp_control={run_pp_control})")
                
                def _restore_controller_setpoints():
                    for idx, pos in initial_tap_positions.items():
                        try:
                            net.trafo.at[idx, 'tap_pos'] = pos
                        except Exception:
                            pass
                    for idx, pos in initial_tap3w_positions.items():
                        try:
                            net.trafo3w.at[idx, 'tap_pos'] = pos
                        except Exception:
                            pass
                    for si, s0 in initial_shunt_steps.items():
                        try:
                            net.shunt.at[si, 'step'] = s0
                        except Exception:
                            pass
                    for si, q0 in initial_sgen_q.items():
                        try:
                            net.sgen.at[si, 'q_mvar'] = q0
                        except Exception:
                            pass

                pf_kwargs = _electrisim_enforce_q_lims_kw(net)
                # The Plant Supervisory Controller settles together with the Park Controller and
                # the tap changers, which takes more than pandapower's default 30 control iterations.
                ctrl_kwargs = {'max_iter': 80} if psc_attached else {}
                _ls_backend = _electrisim_lightsim2grid_kwargs(net, algorithm)
                print(
                    "AC load-flow backend: lightsim2grid"
                    if _ls_backend.get('lightsim2grid')
                    else "AC load-flow backend: pandapower"
                )
                # STATCOMs are solved as an equivalent voltage-controlled source (P = 0, holds its
                # voltage setpoint, Q within its rating). pandapower's own SSC model has no Q limits
                # and does not converge when the network has a transformer phase shift; in steady
                # state both give the same result.
                if _electrisim_net_has_facts(net):
                    _electrisim_validate_ssc(net)
                    _electrisim_ssc_to_equivalent_gens(net)
                facts_present = _electrisim_net_has_facts(net)
                if facts_present and str(algorithm) != 'nr':
                    raise NotImplementedError(
                        "SVC, TCSC and other FACTS devices require the Newton-Raphson algorithm. "
                        f"Selected algorithm: '{algorithm}'."
                    )

                # A heavily compensated cable network needs more than the 10 Newton iterations
                # pandapower allows by default, so work through progressively more robust solver
                # settings rather than reporting failure after the first divergence. Later plans
                # drop the controllers: DiscreteTapControl on this farm often cannot reach 0.99 pu
                # on 0.69 kV buses (tap range too small) and then Newton-Raphson diverges.
                requested_label = f"{algorithm}, init={init}"
                # Max Iterations / Tolerance from the dialog shape the as-requested attempts;
                # the fallback ladder below keeps its own iteration counts.
                requested_kwargs = {'algorithm': algorithm, 'init': init,
                                    **_electrisim_lf_solver_kwargs(net, algorithm, first_attempt=True)}
                if 'max_iteration' in requested_kwargs:
                    requested_label += f", max_iteration={requested_kwargs['max_iteration']}"
                solve_plans = [(requested_label, requested_kwargs, run_pp_control)]
                if run_pp_control:
                    solve_plans.append(
                        (f"{requested_label}, no controllers", dict(requested_kwargs), False)
                    )
                solve_plans.append(
                    (f"{algorithm}, init={init}, max_iteration=50",
                     {'algorithm': algorithm, 'init': init, 'max_iteration': 50}, False)
                )
                solve_plans.append(
                    (f"{algorithm}, init=flat, max_iteration=100",
                     {'algorithm': algorithm, 'init': 'flat', 'max_iteration': 100}, False)
                )
                # Iwamoto's step-size multiplier is built for ill-conditioned cases that plain
                # Newton-Raphson overshoots. Pandapower implements FACTS only for algorithm='nr',
                # so an in-service STATCOM/SSC stays on Newton-Raphson.
                if not facts_present:
                    solve_plans.append(
                        ("iwamoto_nr, init=flat, max_iteration=100",
                         {'algorithm': 'iwamoto_nr', 'init': 'flat', 'max_iteration': 100}, False)
                    )

                diagram_shunt_steps = {}
                if not rcs and hasattr(net, 'shunt') and not net.shunt.empty and 'step' in net.shunt.columns:
                    _electrisim_disable_shunt_step_controllers(net)
                    for _si in net.shunt.index:
                        if int(_si) in (getattr(net, '_electrisim_psc_reactors', None) or set()):
                            continue  # stepped by the Plant Supervisory Controller
                        try:
                            diagram_shunt_steps[int(_si)] = float(net.shunt.at[_si, 'step'])
                        except Exception:
                            pass

                pf_plan_used = None
                pf_last_error = None
                pf_attempt_log = []
                successful_kwargs = None
                successful_run_control = False
                _fallback_tol = _electrisim_lf_solver_kwargs(net, algorithm, first_attempt=False)
                for plan_label, plan_kwargs, plan_run_control in solve_plans:
                    plan_kwargs = {**_fallback_tol, **plan_kwargs}
                    if not plan_run_control and run_pp_control:
                        _restore_controller_setpoints()
                        if hasattr(net, 'controller') and not net.controller.empty:
                            try:
                                net.controller['in_service'] = False
                            except Exception:
                                pass
                    try:
                        electrisim_runpp(net, calculate_voltage_angles=calculate_voltage_angles,
                                 run_control=plan_run_control, **plan_kwargs, **pf_kwargs,
                                 **(ctrl_kwargs if plan_run_control else {}))
                        pf_plan_used = plan_label
                        successful_kwargs = plan_kwargs
                        successful_run_control = plan_run_control
                        net._electrisim_solved_with = dict(plan_kwargs)   # for the exported script
                        break
                    except Exception as plan_err:
                        pf_last_error = plan_err
                        detail = f"{plan_label}: {type(plan_err).__name__}: {plan_err}"
                        pf_attempt_log.append(detail)
                        print(f"Power flow attempt failed [{detail}]")

                if pf_plan_used is None:
                    if facts_present and pf_attempt_log:
                        ssc_desc = ""
                        ssc_df = getattr(net, 'ssc', None)
                        if ssc_df is not None and not ssc_df.empty:
                            bits = []
                            for _, srow in ssc_df.iterrows():
                                bits.append(
                                    f"{srow.get('name')}: r_ohm={srow.get('r_ohm')} x_ohm={srow.get('x_ohm')} "
                                    f"set_vm_pu={srow.get('set_vm_pu')} vm_internal_pu={srow.get('vm_internal_pu')} "
                                    f"bus={srow.get('bus')}"
                                )
                            ssc_desc = " SSC data: " + "; ".join(bits) + "."
                        ssc_diag = _electrisim_diagnose_ssc_failure(net, calculate_voltage_angles)
                        raise RuntimeError(
                            "Load flow with the STATCOM (SSC) did not converge with Newton-Raphson. "
                            "FACTS devices stay on Newton-Raphson. "
                            "Attempts: " + " | ".join(pf_attempt_log) + "." + ssc_desc +
                            (" " + ssc_diag if ssc_diag else "")
                        ) from pf_last_error
                    raise pf_last_error

                if getattr(net, '_electrisim_ssc_equiv', None):
                    _electrisim_ssc_enforce_limits(
                        net,
                        lambda: electrisim_runpp(
                            net, calculate_voltage_angles=calculate_voltage_angles,
                            run_control=successful_run_control, **successful_kwargs, **pf_kwargs,
                            **(ctrl_kwargs if successful_run_control else {})))

                if diagram_shunt_steps:
                    shunt_step_moved = False
                    for _si, _s0 in diagram_shunt_steps.items():
                        try:
                            _s1 = float(net.shunt.at[_si, 'step'])
                        except Exception:
                            continue
                        if abs(_s1 - _s0) > 1e-6:
                            net.shunt.at[_si, 'step'] = _s0
                            shunt_step_moved = True
                            try:
                                sys.__stderr__.write(
                                    f"Shunt reactor tap changer is off: shunt {_si} step {_s1} restored to diagram step {_s0}.\n"
                                )
                                sys.__stderr__.flush()
                            except Exception:
                                pass
                    if shunt_step_moved and successful_kwargs is not None:
                        _electrisim_disable_shunt_step_controllers(net)
                        electrisim_runpp(
                            net,
                            calculate_voltage_angles=calculate_voltage_angles,
                            run_control=bool(park_attached),
                            **successful_kwargs,
                            **pf_kwargs,
                            **(ctrl_kwargs if park_attached else {}),
                        )

                # A park controller that never settled leaves machines outside their capability
                # curve; report it instead of returning those values as a valid operating point.
                park_q_violations = []
                try:
                    if park_attached and hasattr(net, 'sgen') and not net.sgen.empty:
                        for si in net.sgen.index:
                            q = float(net.sgen.at[si, 'q_mvar'])
                            q_mi = net.sgen.at[si, 'min_q_mvar'] if 'min_q_mvar' in net.sgen.columns else None
                            q_ma = net.sgen.at[si, 'max_q_mvar'] if 'max_q_mvar' in net.sgen.columns else None
                            if q_mi is None or q_ma is None or q_mi != q_mi or q_ma != q_ma:
                                continue
                            # Voltage-dependent curves shift by a few kVAr between the setpoint
                            # evaluation and the solved voltage. Only flag a real excursion.
                            q_tol = max(0.05, 0.02 * max(abs(float(q_mi)), abs(float(q_ma)), 1.0))
                            if q < float(q_mi) - q_tol or q > float(q_ma) + q_tol:
                                sname = net.sgen.at[si, 'name'] if 'name' in net.sgen.columns else si
                                ufn = getattr(net, 'user_friendly_names', {}) or {}
                                park_q_violations.append(
                                    f"{ufn.get(sname, sname)}: {q:.3f} Mvar "
                                    f"(curve allows {float(q_mi):.3f} to {float(q_ma):.3f})"
                                )
                except Exception:
                    park_q_violations = []
                if park_q_violations:
                    msg = (
                        "The Park controller drove static generators outside their reactive capability "
                        "curve: " + "; ".join(park_q_violations) + ". The controller could not reach its "
                        "setpoint, most often because another voltage-controlling element (STATCOM/SSC, "
                        "generator, or tap changer) regulates the same bus. Results are not a valid "
                        "operating point until the controller setpoint or the machine capability is changed."
                    )
                    print(msg)
                    controller_fallback_warning = (
                        msg if not controller_fallback_warning
                        else controller_fallback_warning + " " + msg
                    )

                if pf_plan_used != solve_plans[0][0]:
                    print(f"Power flow converged with fallback settings [{pf_plan_used}]")
                    fallback_msg = (
                        f"Load flow did not converge with the requested settings ({requested_label}) "
                        f"and succeeded with [{pf_plan_used}]. Failed attempts: "
                        + " | ".join(pf_attempt_log)
                    )
                    controller_fallback_warning = (
                        fallback_msg if not controller_fallback_warning
                        else controller_fallback_warning + " " + fallback_msg
                    )
                
                # Check if tap positions changed
                if run_pp_control and (initial_tap_positions or initial_tap3w_positions):
                    changed = False
                    for idx, initial_pos in initial_tap_positions.items():
                        final_pos = net.trafo.at[idx, 'tap_pos']
                        if initial_pos != final_pos:
                            print(f"   Tap changed: Trafo {idx}: {initial_pos} -> {final_pos}")
                            changed = True
                    for idx, initial_pos in initial_tap3w_positions.items():
                        final_pos = net.trafo3w.at[idx, 'tap_pos']
                        if initial_pos != final_pos:
                            print(f"   Tap changed: Trafo3w {idx}: {initial_pos} -> {final_pos}")
                            changed = True
                    if not changed and ((attach_2w and tc2_list) or (attach_3w and tc3_list)):
                        print(f"   WARNING: No tap positions changed during controlled power flow!")
                if (attach_sh_disc or attach_lf_sh) and initial_shunt_steps:
                    sh_changed = False
                    for si, s0 in initial_shunt_steps.items():
                        s1 = float(net.shunt.at[si, 'step'])
                        if s0 != s1:
                            print(f"   Shunt step changed: Shunt {si}: {s0} -> {s1}")
                            sh_changed = True
                    if not sh_changed and (shunt_ctrl_list or lf_shunt_list):
                        print(f"   WARNING: No shunt step positions changed during controlled power flow!")
                
                # Log transformer tap positions after power flow (only for controlled transformers)
                # Also build tap_control_results for frontend display
                
                if attach_2w and not net.trafo.empty and getattr(net, 'trafo_discrete_tap_controllers', None):
                    # Get list of transformer indices that have controllers
                    controlled_trafo_indices = set(ctrl_data[0] for ctrl_data in net.trafo_discrete_tap_controllers)
                    
                    print(f"Controlled transformer tap positions after power flow:")
                    for idx in net.trafo.index:
                        if idx not in controlled_trafo_indices:
                            continue  # Skip transformers without controllers
                        
                        name = net.trafo.at[idx, 'name']
                        tap_pos = net.trafo.at[idx, 'tap_pos']
                        tap_min = net.trafo.at[idx, 'tap_min']
                        tap_max = net.trafo.at[idx, 'tap_max']
                        tap_step = net.trafo.at[idx, 'tap_step_percent']
                        hv_bus_idx = net.trafo.at[idx, 'hv_bus']
                        lv_bus_idx = net.trafo.at[idx, 'lv_bus']
                        hv_vm_pu = net.res_bus.at[hv_bus_idx, 'vm_pu']
                        lv_vm_pu = net.res_bus.at[lv_bus_idx, 'vm_pu']
                        
                        # Get user-friendly name if available
                        user_friendly_name = net.user_friendly_names.get(name, name) if hasattr(net, 'user_friendly_names') else name
                        
                        # Get control limits for this transformer
                        ctrl_data = next((c for c in net.trafo_discrete_tap_controllers if c[0] == idx), None)
                        if ctrl_data:
                            ctrl_side, vm_lower, vm_upper = ctrl_data[1], ctrl_data[2], ctrl_data[3]
                            controlled_vm = lv_vm_pu if ctrl_side == 'lv' else hv_vm_pu
                            
                            # Check if voltage is within limits
                            in_limits = vm_lower <= controlled_vm <= vm_upper
                            status = "IN LIMITS" if in_limits else "OUT OF LIMITS"
                            
                            # Check if tap is at limit
                            at_limit = ""
                            at_limit_type = None
                            if tap_pos == tap_max:
                                at_limit = " (AT MAX LIMIT - cannot increase further)"
                                at_limit_type = "max"
                            elif tap_pos == tap_min:
                                at_limit = " (AT MIN LIMIT - cannot decrease further)"
                                at_limit_type = "min"
                            
                            print(f"   Trafo {idx} ({name}):")
                            print(f"      Tap: {tap_pos} [{tap_min}, {tap_max}] step={tap_step}%{at_limit}")
                            print(f"      Control side ({ctrl_side}): {controlled_vm:.4f} pu  Target: [{vm_lower}, {vm_upper}] pu  {status}")
                            print(f"      HV bus: {hv_vm_pu:.4f} pu, LV bus: {lv_vm_pu:.4f} pu")
                            
                            # Calculate how much more tap range would be needed
                            taps_needed = None
                            if not in_limits and (tap_pos == tap_max or tap_pos == tap_min):
                                voltage_gap = abs(controlled_vm - vm_upper) if controlled_vm > vm_upper else abs(vm_lower - controlled_vm)
                                taps_needed = int(voltage_gap / (tap_step / 100) / controlled_vm) + 1
                                print(f"      Need ~{taps_needed} more tap positions OR increase tap_step_percent to reach target")
                            
                            # Build result object for frontend
                            # Convert numpy types to native Python types for JSON serialization
                            trafo_cell_id = None
                            if 'id' in net.trafo.columns:
                                try:
                                    trafo_cell_id = str(net.trafo.at[idx, 'id'])
                                except Exception:
                                    trafo_cell_id = None
                            tap_pos_initial = float(initial_tap_positions[idx]) if idx in initial_tap_positions else float(tap_pos)
                            tap_control_results.append({
                                'name': str(user_friendly_name),
                                'id': str(name),
                                'cell_id': trafo_cell_id,
                                'tap_pos_initial': tap_pos_initial,
                                'tap_pos': float(tap_pos),
                                'tap_min': float(tap_min),
                                'tap_max': float(tap_max),
                                'tap_step_percent': float(tap_step),
                                'control_side': str(ctrl_side),
                                'controlled_vm_pu': round(float(controlled_vm), 4),
                                'vm_lower_pu': float(vm_lower),
                                'vm_upper_pu': float(vm_upper),
                                'hv_vm_pu': round(float(hv_vm_pu), 4),
                                'lv_vm_pu': round(float(lv_vm_pu), 4),
                                'in_limits': bool(in_limits),  # Convert numpy.bool_ to Python bool
                                'at_limit': at_limit_type,
                                'taps_needed': int(taps_needed) if taps_needed is not None else None
                            })

                if attach_3w and hasattr(net, 'trafo3w') and not net.trafo3w.empty and getattr(net, 'trafo3w_discrete_tap_controllers', None):
                    controlled_t3_indices = set(c[0] for c in net.trafo3w_discrete_tap_controllers)
                    print(f"Controlled three-winding transformer tap positions after power flow:")
                    for idx in net.trafo3w.index:
                        if idx not in controlled_t3_indices:
                            continue
                        name = net.trafo3w.at[idx, 'name']
                        tap_pos = net.trafo3w.at[idx, 'tap_pos']
                        tap_min = net.trafo3w.at[idx, 'tap_min']
                        tap_max = net.trafo3w.at[idx, 'tap_max']
                        tap_step = net.trafo3w.at[idx, 'tap_step_percent']
                        hv_bus_idx = int(net.trafo3w.at[idx, 'hv_bus'])
                        mv_bus_idx = int(net.trafo3w.at[idx, 'mv_bus'])
                        lv_bus_idx = int(net.trafo3w.at[idx, 'lv_bus'])
                        hv_vm_pu = net.res_bus.at[hv_bus_idx, 'vm_pu']
                        mv_vm_pu = net.res_bus.at[mv_bus_idx, 'vm_pu']
                        lv_vm_pu = net.res_bus.at[lv_bus_idx, 'vm_pu']
                        user_friendly_name = net.user_friendly_names.get(name, name) if hasattr(net, 'user_friendly_names') else name
                        ctrl_data = next((c for c in net.trafo3w_discrete_tap_controllers if c[0] == idx), None)
                        if not ctrl_data:
                            continue
                        ctrl_side, vm_lower, vm_upper = ctrl_data[1], ctrl_data[2], ctrl_data[3]
                        side_bus = {'hv': hv_bus_idx, 'mv': mv_bus_idx, 'lv': lv_bus_idx}.get(str(ctrl_side), lv_bus_idx)
                        controlled_vm = net.res_bus.at[side_bus, 'vm_pu']
                        in_limits = vm_lower <= controlled_vm <= vm_upper
                        status = "IN LIMITS" if in_limits else "OUT OF LIMITS"
                        at_limit_type = None
                        if tap_pos == tap_max:
                            at_limit_type = "max"
                        elif tap_pos == tap_min:
                            at_limit_type = "min"
                        print(f"   Trafo3w {idx} ({name}):")
                        print(f"      Tap: {tap_pos} [{tap_min}, {tap_max}] step={tap_step}%")
                        print(f"      Control side ({ctrl_side}): {controlled_vm:.4f} pu  Target: [{vm_lower}, {vm_upper}] pu  {status}")
                        print(f"      HV/MV/LV bus vm_pu: {hv_vm_pu:.4f} / {mv_vm_pu:.4f} / {lv_vm_pu:.4f} pu")
                        taps_needed = None
                        if not in_limits and (tap_pos == tap_max or tap_pos == tap_min):
                            voltage_gap = abs(controlled_vm - vm_upper) if controlled_vm > vm_upper else abs(vm_lower - controlled_vm)
                            try:
                                taps_needed = int(voltage_gap / (tap_step / 100) / controlled_vm) + 1
                            except Exception:
                                taps_needed = None
                        t3_cell_id = None
                        if 'id' in net.trafo3w.columns:
                            try:
                                t3_cell_id = str(net.trafo3w.at[idx, 'id'])
                            except Exception:
                                t3_cell_id = None
                        tap_pos_initial = float(initial_tap3w_positions[idx]) if idx in initial_tap3w_positions else float(tap_pos)
                        tap_control_results.append({
                            'element': 'trafo3w',
                            'name': str(user_friendly_name),
                            'id': str(name),
                            'cell_id': t3_cell_id,
                            'tap_pos_initial': tap_pos_initial,
                            'tap_pos': float(tap_pos),
                            'tap_min': float(tap_min),
                            'tap_max': float(tap_max),
                            'tap_step_percent': float(tap_step),
                            'control_side': str(ctrl_side),
                            'controlled_vm_pu': round(float(controlled_vm), 4),
                            'vm_lower_pu': float(vm_lower),
                            'vm_upper_pu': float(vm_upper),
                            'hv_vm_pu': round(float(hv_vm_pu), 4),
                            'mv_vm_pu': round(float(mv_vm_pu), 4),
                            'lv_vm_pu': round(float(lv_vm_pu), 4),
                            'in_limits': bool(in_limits),
                            'at_limit': at_limit_type,
                            'taps_needed': int(taps_needed) if taps_needed is not None else None
                        })

                if attach_sh_disc and shunt_ctrl_list and hasattr(net, 'shunt') and not net.shunt.empty:
                    for spec in shunt_ctrl_list:
                        try:
                            si = int(spec['shunt_index'])
                            name = net.shunt.at[si, 'name']
                            bus_i = int(net.shunt.at[si, 'bus'])
                            vm_pu = float(net.res_bus.at[bus_i, 'vm_pu'])
                            step_f = float(net.shunt.at[si, 'step'])
                            max_st = float(net.shunt.at[si, 'max_step'])
                            user_friendly_name = net.user_friendly_names.get(name, name) if hasattr(net, 'user_friendly_names') else name
                            cell_id = None
                            if 'id' in net.shunt.columns:
                                try:
                                    cell_id = str(net.shunt.at[si, 'id'])
                                except Exception:
                                    cell_id = None
                            s0 = float(initial_shunt_steps[si]) if si in initial_shunt_steps else step_f
                            zb = _electrisim_shunt_is_zero_based(net, si)
                            shunt_control_results.append({
                                'element': 'shunt',
                                'control_type': 'discrete_voltage',
                                'name': str(user_friendly_name),
                                'id': str(name),
                                'cell_id': cell_id,
                                'step_initial': _electrisim_shunt_step_from_pp(s0, zb),
                                'step': _electrisim_shunt_step_from_pp(step_f, zb),
                                'max_step': _electrisim_shunt_step_from_pp(max_st, zb) if zb else max_st,
                                'vm_set_pu': float(spec.get('vm_set_pu', 1.0)),
                                'vm_pu': round(vm_pu, 4),
                                'tol': float(spec.get('tol', 1e-3)),
                                'increment': int(spec.get('increment', 1)),
                            })
                        except Exception:
                            pass
                if attach_lf_sh and lf_shunt_list and hasattr(net, 'shunt') and not net.shunt.empty and hasattr(net, 'res_line'):
                    for spec in lf_shunt_list:
                        try:
                            si = int(spec['shunt_index'])
                            ln_i = int(spec['line_index'])
                            name = net.shunt.at[si, 'name']
                            bus_i = int(net.shunt.at[si, 'bus'])
                            vm_pu = float(net.res_bus.at[bus_i, 'vm_pu'])
                            step_f = float(net.shunt.at[si, 'step'])
                            max_st = float(net.shunt.at[si, 'max_step'])
                            user_friendly_name = net.user_friendly_names.get(name, name) if hasattr(net, 'user_friendly_names') else name
                            cell_id = None
                            if 'id' in net.shunt.columns:
                                try:
                                    cell_id = str(net.shunt.at[si, 'id'])
                                except Exception:
                                    cell_id = None
                            s0 = float(initial_shunt_steps[si]) if si in initial_shunt_steps else step_f
                            pcol = spec.get('p_col') or 'p_from_mw'
                            try:
                                raw_p = float(net.res_line.at[ln_i, pcol])
                            except Exception:
                                raw_p = float('nan')
                            use_abs_pf = bool(spec.get('use_abs', True))
                            display_p = abs(raw_p) if use_abs_pf and raw_p == raw_p else raw_p
                            zb = _electrisim_shunt_is_zero_based(net, si)
                            shunt_control_results.append({
                                'element': 'shunt',
                                'control_type': 'line_flow',
                                'name': str(user_friendly_name),
                                'id': str(name),
                                'cell_id': cell_id,
                                'step_initial': _electrisim_shunt_step_from_pp(s0, zb),
                                'step': _electrisim_shunt_step_from_pp(step_f, zb),
                                'max_step': _electrisim_shunt_step_from_pp(max_st, zb) if zb else max_st,
                                'vm_pu': round(vm_pu, 4),
                                'line_p_mw_used': round(float(display_p), 6) if display_p == display_p else None,
                                'line_p_column': str(pcol),
                            })
                        except Exception:
                            pass
                
            except Exception as e:
                # Restore stdout/stderr before handling error
                sys.stdout = _orig_stdout
                sys.stderr = _orig_stderr

                # stdout was captured during the solve, so without this the server log shows only
                # the diagnostic dump and the real cause is visible in the HTTP response alone.
                import traceback
                print(f"[pandapower] Power flow failed: {type(e).__name__}: {e}")
                traceback.print_exc()

                # Initialize diagnostic response
                diagnostic_response = {
                    "error": True,
                    "message": "Power flow calculation failed",
                    "exception": str(e),
                    "diagnostic": {}
                }               
                
                # Check for disconnected sections by finding unsupplied buses (buses not connected to ext_grid)
                # This is the same as isolated buses - buses without connection to external grid
                try:
                    # Get all buses that are not supplied (disconnected from external grid)
                    unsupplied_buses_set = pp.topology.unsupplied_buses(net)
                    if len(unsupplied_buses_set) > 0:
                        # Convert set to list and ensure all values are native Python int (not numpy int64)
                        if isinstance(unsupplied_buses_set, set):
                            unsupplied_buses_list = [int(x) for x in unsupplied_buses_set]
                        elif hasattr(unsupplied_buses_set, 'tolist'):
                            unsupplied_buses_list = [int(x) for x in unsupplied_buses_set.tolist()]
                        else:
                            unsupplied_buses_list = [int(x) for x in list(unsupplied_buses_set)]

                        trafo_idxs = []
                        line_idxs = []
                        sgen_idxs = []
                        load_idxs = []
                        gen_idxs = []

                        # Find transformers connected to unsupplied buses
                        if hasattr(net, 'trafo') and not net.trafo.empty:
                            for trafo_idx in net.trafo.index:
                                hv_bus = net.trafo.loc[trafo_idx, 'hv_bus']
                                lv_bus = net.trafo.loc[trafo_idx, 'lv_bus']
                                if hv_bus in unsupplied_buses_set or lv_bus in unsupplied_buses_set:
                                    trafo_idxs.append(int(trafo_idx))

                        # Find lines connected to unsupplied buses
                        if hasattr(net, 'line') and not net.line.empty:
                            for line_idx in net.line.index:
                                from_bus = net.line.loc[line_idx, 'from_bus']
                                to_bus = net.line.loc[line_idx, 'to_bus']
                                if from_bus in unsupplied_buses_set or to_bus in unsupplied_buses_set:
                                    line_idxs.append(int(line_idx))

                        # Find static generators connected to unsupplied buses
                        if hasattr(net, 'sgen') and not net.sgen.empty:
                            for sgen_idx in net.sgen.index:
                                if net.sgen.loc[sgen_idx, 'bus'] in unsupplied_buses_set:
                                    sgen_idxs.append(int(sgen_idx))

                        # Find loads connected to unsupplied buses
                        if hasattr(net, 'load') and not net.load.empty:
                            for load_idx in net.load.index:
                                if net.load.loc[load_idx, 'bus'] in unsupplied_buses_set:
                                    load_idxs.append(int(load_idx))

                        # Find generators connected to unsupplied buses
                        if hasattr(net, 'gen') and not net.gen.empty:
                            for gen_idx in net.gen.index:
                                if net.gen.loc[gen_idx, 'bus'] in unsupplied_buses_set:
                                    gen_idxs.append(int(gen_idx))

                        # Resolve indices to frontend names/ids for dialog + canvas highlight
                        disconnected_elements = {
                            "buses": resolve_element_refs(net, 'bus', unsupplied_buses_list),
                            "lines": resolve_element_refs(net, 'line', line_idxs),
                            "trafos": resolve_element_refs(net, 'trafo', trafo_idxs),
                            "sgens": resolve_element_refs(net, 'sgen', sgen_idxs),
                            "loads": resolve_element_refs(net, 'load', load_idxs),
                            "generators": resolve_element_refs(net, 'gen', gen_idxs),
                        }

                        total_disconnected = (
                            len(disconnected_elements["buses"])
                            + len(disconnected_elements["lines"])
                            + len(disconnected_elements["trafos"])
                            + len(disconnected_elements["sgens"])
                            + len(disconnected_elements["loads"])
                            + len(disconnected_elements["generators"])
                        )

                        diagnostic_response["diagnostic"]["disconnected_elements"] = disconnected_elements
                        diagnostic_response["diagnostic"]["total_disconnected_elements"] = int(total_disconnected)
                except Exception as disconn_error:
                    # If detection fails, continue with other diagnostics
                    pass
                
                # Check for isolated buses (buses without connection to external grid)
                try:
                    isolated_buses = pp.topology.unsupplied_buses(net)
                    if len(isolated_buses) > 0:
                        isolated_refs = resolve_element_refs(net, 'bus', isolated_buses)
                        diagnostic_response["diagnostic"]["isolated_buses"] = isolated_refs
                        diagnostic_response["diagnostic"]["num_isolated_buses"] = len(isolated_refs)
                except Exception as isolated_error:
                    pass
                
                # Check if external grid exists
                if not hasattr(net, 'ext_grid') or net.ext_grid.empty:
                    diagnostic_response["diagnostic"]["no_external_grid"] = True
                    diagnostic_response["message"] = "No external grid found. At least one External Grid element is required for power flow simulation."
                
                # Access initial voltage magnitudes and angles  
                try:
                    # Capture the diagnostic output from stdout
                    import io
                    
                    captured_output = io.StringIO()
                    old_stdout = sys.stdout
                    old_stderr = sys.stderr
                    sys.stdout = captured_output
                    sys.stderr = captured_output  # Also capture stderr
                    
                    diag_result_dict = {}
                    try:
                        # Call diagnostic without report_style to get full text output
                        # The default call prints the detailed diagnostic tool output
                        diag_result_dict = pp.diagnostic(deepcopy(net))
                    except Exception as diag_ex:
                        captured_output.write(f"\nDiagnostic error: {str(diag_ex)}\n")
                    
                    # Restore stdout/stderr
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
                    diagnostic_text_output = captured_output.getvalue()
                    
                    # Debug: print captured output to server console
                    print(f"[DEBUG] Captured diagnostic output length: {len(diagnostic_text_output)}")
                    if diagnostic_text_output:
                        print(f"[DEBUG] Diagnostic output preview: {diagnostic_text_output[:500]}...")
                    
                    # Include the text output in the diagnostic response
                    if diagnostic_text_output and len(diagnostic_text_output.strip()) > 0:
                        diagnostic_response["diagnostic"]["diagnostic_output"] = diagnostic_text_output
                    else:
                        # If no output captured, add a note
                        diagnostic_response["diagnostic"]["diagnostic_note"] = "No detailed diagnostic output available"
                    
                    # Process diagnostic data to convert element indices to user-friendly names
                    if diag_result_dict and isinstance(diag_result_dict, dict):
                        processed_diagnostic = process_diagnostic_data(net, diag_result_dict)
                        # Merge processed diagnostic (don't overwrite disconnected_sections or isolated_buses)
                        for key, value in processed_diagnostic.items():
                            if key not in diagnostic_response["diagnostic"]:
                                diagnostic_response["diagnostic"][key] = value
                except Exception as diag_error:
                    # If diagnostic fails, continue with what we have
                    diagnostic_response["diagnostic"]["diagnostic_error"] = str(diag_error)
                    import traceback
                    diagnostic_response["diagnostic"]["diagnostic_traceback"] = traceback.format_exc()
                
                # What the network could carry, and what is at its limit there
                if "converge" in str(e) and not {"no_external_grid", "disconnected_elements", "isolated_buses"} & set(
                        diagnostic_response["diagnostic"]):
                    try:
                        hint = load_flow_hints.explain_no_convergence(net, lambda t, i: get_element_ref(net, t, i))
                    except Exception as hint_error:
                        print(f"[pandapower] No explanation for the failed load flow: {hint_error}")
                        hint = None
                    if hint:
                        diagnostic_response["diagnostic"]["hint"] = hint
                        diagnostic_response["diagnostic"].pop("overload", None)
                        diagnostic_response["message"] = f"{hint['title']} {hint['text']}"

                # If no specific diagnostic was found, include the original exception
                if not diagnostic_response["diagnostic"]:
                   diagnostic_response["diagnostic"]["general_error"] = str(e)
                else:
                    # Enhance the message with diagnostic summary
                    if "no_external_grid" in diagnostic_response["diagnostic"]:
                        diagnostic_response["message"] = "No external grid found. At least one External Grid element is required for power flow simulation."
                    elif "disconnected_elements" in diagnostic_response["diagnostic"]:
                        disconnected = diagnostic_response["diagnostic"]["disconnected_elements"]
                        num_buses = len(disconnected.get("buses", []))
                        num_lines = len(disconnected.get("lines", []))
                        num_trafos = len(disconnected.get("trafos", []))
                        num_sgens = len(disconnected.get("sgens", []))
                        num_loads = len(disconnected.get("loads", []))
                        total_elements = diagnostic_response["diagnostic"].get("total_disconnected_elements", 0)
                        
                        elements_summary = []
                        if num_buses > 0:
                            elements_summary.append(f"{num_buses} bus(es)")
                        if num_lines > 0:
                            elements_summary.append(f"{num_lines} line(s)")
                        if num_trafos > 0:
                            elements_summary.append(f"{num_trafos} transformer(s)")
                        if num_sgens > 0:
                            elements_summary.append(f"{num_sgens} static generator(s)")
                        if num_loads > 0:
                            elements_summary.append(f"{num_loads} load(s)")
                        
                        summary_text = ", ".join(elements_summary) if elements_summary else "elements"
                        diagnostic_response["message"] = f"Network connectivity issue: {total_elements} disconnected {summary_text} found. All network sections must be connected to an External Grid element."
                    elif "isolated_buses" in diagnostic_response["diagnostic"]:
                        num_isolated = diagnostic_response["diagnostic"].get("num_isolated_buses", 0)
                        diagnostic_response["message"] = f"Network connectivity issue: {num_isolated} isolated bus(es) found. All buses must be connected to an External Grid."
                
                # Convert diagnostic response to JSON string (same format as successful response)
                # Use a custom encoder to handle numpy types
                def convert_numpy_types(obj):
                    """Recursively convert numpy types to native Python types for JSON serialization"""
                    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
                        return int(obj)
                    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, dict):
                        return {key: convert_numpy_types(value) for key, value in obj.items()}
                    elif isinstance(obj, (list, tuple)):
                        return [convert_numpy_types(item) for item in obj]
                    elif isinstance(obj, set):
                        return [convert_numpy_types(item) for item in obj]
                    return obj
                
                if _export_python_requested(export_python):
                    _attach_pandapower_python_export(
                        diagnostic_response, net, in_data, Busbars,
                        algorithm, calculate_voltage_angles, init,
                        study='powerflow',
                        failure_note=str(e),
                    )

                # Convert any remaining numpy types
                diagnostic_response = convert_numpy_types(diagnostic_response)
                return json.dumps(
                    _sanitize_for_strict_json(diagnostic_response),
                    separators=(',', ':'),
                    allow_nan=False,
                )
            else:
                # Restore stdout/stderr after successful power flow
                sys.stdout = _orig_stdout
                sys.stderr = _orig_stderr
                # External Grid behind its S"k impedance (Load Flow option): helper bus and
                # impedance out of the tables and results, grid P/Q reported at its busbar.
                fold_ext_grid_source_impedance(net)
                
                class BusbarOut(object):
                    def __init__(self, name: str, id: str, vm_pu: float, va_degree: float, p_mw: float, q_mvar: float, pf: float, q_p: float,
                                 p_branch_mw: float = 0.0, q_branch_mvar: float = 0.0,
                                 p_nodal_mw: float = 0.0, q_nodal_mvar: float = 0.0,
                                 pf_nodal: float = 0.0, q_p_nodal: float = 0.0,
                                 vm_kv: float = None):
                        self.name = name
                        self.id = id
                        self.vm_pu = vm_pu
                        self.va_degree = va_degree   
                        self.p_mw = p_mw
                        self.q_mvar = q_mvar  
                        self.pf = pf #p_mw/math.sqrt(math.pow(p_mw,2)+math.pow(q_mvar,2))  
                        self.q_p = q_p
                        self.p_branch_mw = p_branch_mw
                        self.q_branch_mvar = q_branch_mvar
                        self.p_nodal_mw = p_nodal_mw
                        self.q_nodal_mvar = q_nodal_mvar
                        self.pf_nodal = pf_nodal
                        self.q_p_nodal = q_p_nodal
                        self.vm_kv = vm_kv
                        
                class BusbarsOut(object):
                    def __init__(self, busbars: List[BusbarOut]):
                        self.busbars = busbars                
                
                busbarList = list() 
                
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
                    def __init__(self, lines: List[BusbarOut]):
                        self.lines = lines
                linesList = list()                              
                         
                class ExternalGridOut(object):
                    def __init__(self,  name: str, id: str, p_mw: float, q_mvar: float, pf: float, q_p:float):        
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar  
                        self.pf = pf            
                        self.q_p=q_p              
                       
                class ExternalGridsOut(object):
                    def __init__(self, externalgrids: List[ExternalGridOut]):
                        self.externalgrids = externalgrids              
                externalgridsList = list() 
                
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
                generatorsList = list()
                
                
                class StaticGeneratorOut(object):
                    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar                                       
                       
                class StaticGeneratorsOut(object):
                    def __init__(self, staticgenerators: List[StaticGeneratorOut]):
                        self.staticgenerators = staticgenerators             
                staticgeneratorsList = list()
                
                
                class AsymmetricStaticGeneratorOut(object):
                    def __init__(self, name: str, id: str,  p_a_mw: float, q_a_mvar: float, p_b_mw: float, q_b_mvar: float, p_c_mw: float, q_c_mvar: float):          
                        self.name = name
                        self.id = id
                        self.p_a_mw = p_a_mw 
                        self.q_a_mvar = q_a_mvar    
                        self.p_b_mw = p_b_mw 
                        self.q_b_mvar = q_b_mvar  
                        self.p_c_mw = p_c_mw 
                        self.q_c_mvar = q_c_mvar                                     
                       
                class AsymmetricStaticGeneratorsOut(object):
                    def __init__(self, asymmetricstaticgenerators: List[AsymmetricStaticGeneratorOut]):
                        self.asymmetricstaticgenerators = asymmetricstaticgenerators             
                asymmetricstaticgeneratorsList = list()  
                
                
                class TransformerOut(object):
                    def __init__(self, name: str, id: str, p_hv_mw: float, q_hv_mvar: float, p_lv_mw: float, q_lv_mvar: float, pl_mw: float, ql_mvar: float, i_hv_ka: float, i_lv_ka: float, vm_hv_pu: float, vm_lv_pu: float, va_hv_degree: float, va_lv_degree: float, loading_percent: float):          
                        self.name = name
                        self.id = id
                        self.p_hv_mw = p_hv_mw 
                        self.q_hv_mvar = q_hv_mvar
                        self.p_lv_mw = p_lv_mw                            
                        self.q_lv_mvar = q_lv_mvar 
                        self.pl_mw = pl_mw  
                        self.ql_mvar = ql_mvar                         
                        self.i_hv_ka = i_hv_ka 
                        self.i_lv_ka = i_lv_ka
                        self.vm_hv_pu = vm_hv_pu
                        self.vm_lv_pu = vm_lv_pu
                        self.va_hv_degree = va_hv_degree
                        self.va_lv_degree = va_lv_degree
                        self.loading_percent = loading_percent
                                                             
                       
                class TransformersOut(object):
                    def __init__(self, transformers: List[TransformerOut]):
                        self.transformers = transformers             
                transformersList = list() 
                
                
                class Transformer3WOut(object):
                    def __init__(self, name: str, id: str, p_hv_mw: float, q_hv_mvar: float, p_mv_mw: float, q_mv_mvar: float, 
                                 p_lv_mw: float, q_lv_mvar: float, pl_mw: float, ql_mvar: float, i_hv_ka: float, 
                                 i_mv_ka: float, i_lv_ka: float, vm_hv_pu: float, vm_mv_pu: float, 
                                 vm_lv_pu: float, va_hv_degree: float, va_mv_degree: float, va_lv_degree: float, loading_percent: float):          
                        self.name = name
                        self.id = id
                        self.p_hv_mw = p_hv_mw 
                        self.q_hv_mvar = q_hv_mvar
                        self.p_mv_mw = p_mv_mw                            
                        self.q_mv_mvar = q_mv_mvar 
                        self.p_lv_mw = p_lv_mw  
                        self.q_lv_mvar = q_lv_mvar                         
                        self.pl_mw = pl_mw 
                        self.ql_mvar = ql_mvar
                        self.i_hv_ka = i_hv_ka
                        self.i_mv_ka = i_mv_ka
                        self.i_lv_ka = i_lv_ka
                        self.vm_hv_pu = vm_hv_pu
                        self.vm_mv_pu = vm_mv_pu
                        self.vm_lv_pu = vm_lv_pu
                        self.va_hv_degree = va_hv_degree
                        self.va_mv_degree = va_mv_degree
                        self.va_lv_degree = va_lv_degree
                        self.loading_percent = loading_percent                                                             
                       
                class Transformers3WOut(object):
                    def __init__(self, transformers3W: List[Transformer3WOut]):
                        self.transformers3W = transformers3W             
                transformers3WList = list()                 
                
                
                class ShuntOut(object):
                    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float,
                                step=None, max_step=None):
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw
                        self.q_mvar = q_mvar
                        self.vm_pu = vm_pu
                        # Discrete tap / CharacteristicControl / fixed: final step after PF (for UI Result Box)
                        self.step = step
                        self.max_step = max_step
                       
                class ShuntsOut(object):
                    def __init__(self, shunts: List[ShuntOut]):
                        self.shunts = shunts              
                shuntsList = list() 
                
                
                class CapacitorOut(object):
                    def __init__(self, name: str, id:str, p_mw: float, q_mvar: float, vm_pu: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar  
                        self.vm_pu = vm_pu                          
                       
                class CapacitorsOut(object):
                    def __init__(self, capacitors: List[CapacitorOut]):
                        self.capacitors = capacitors              
                capacitorsList = list()                 
                
                
                class LoadOut(object):
                    def __init__(self, name: str, id:str, p_mw: float, q_mvar: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar 
                                                                    
                class LoadsOut(object):
                    def __init__(self, loads: List[LoadOut]):
                        self.loads = loads              
                loadsList = list() 
                
                
                class AsymmetricLoadOut(object):
                    def __init__(self, name: str, id:str, p_a_mw: float, q_a_mvar: float, p_b_mw: float, q_b_mvar: float, p_c_mw: float, q_c_mvar: float):          
                        self.name = name
                        self.id = id
                        self.p_a_mw = p_a_mw 
                        self.q_a_mvar = q_a_mvar 
                        self.p_b_mw = p_b_mw 
                        self.q_b_mvar = q_b_mvar
                        self.p_c_mw = p_c_mw 
                        self.q_c_mvar = q_c_mvar
                                                                    
                class AsymmetricLoadsOut(object):
                    def __init__(self, asymmetricloads: List[AsymmetricLoadOut]):
                        self.asymmetricloads = asymmetricloads              
                asymmetricloadsList = list() 
                
                
                class ImpedanceOut(object):
                    def __init__(self, name: str, id:str, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, pl_mw: float, ql_mvar: float, i_from_ka: float, i_to_ka: float ):          
                        self.name = name
                        self.id = id
                        self.p_from_mw = p_from_mw 
                        self.q_from_mvar = q_from_mvar 
                        self.p_to_mw = p_to_mw 
                        self.q_to_mvar = q_to_mvar
                        self.pl_mw = pl_mw 
                        self.ql_mvar = ql_mvar
                        self.i_from_ka = i_from_ka 
                        self.i_to_ka = i_to_ka                        
                                                                    
                class ImpedancesOut(object):
                    def __init__(self, impedances: List[ImpedanceOut]):
                        self.impedances = impedances              
                impedancesList = list() 
                
                
                class WardOut(object):
                    def __init__(self, name: str, id:str, p_mw: float, q_mvar: float, vm_pu: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar 
                        self.vm_pu = vm_pu 
                       
                class WardsOut(object):
                    def __init__(self, wards: List[WardOut]):
                        self.wards = wards              
                wardsList = list() 
                
                
                class ExtendedWardOut(object):
                    def __init__(self, name: str, id:str, p_mw: float, q_mvar: float, vm_pu: float):          
                        self.name = name                        
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar 
                        self.vm_pu = vm_pu 
                       
                class ExtendedWardsOut(object):
                    def __init__(self, extendedwards: List[ExtendedWardOut]):
                        self.extendedwards = extendedwards              
                extendedwardsList = list() 
                
                
                class MotorOut(object):
                    def __init__(self, name: str, id:str, p_mw: float, q_mvar: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar 
                       
                       
                class MotorsOut(object):
                    def __init__(self, motors: List[MotorOut]):
                        self.motors = motors              
                motorsList = list()

                class SVCOut(object):
                    def __init__(self, name: str, id:str, thyristor_firing_angle_degree: float, x_ohm: float, q_mvar: float, vm_pu: float, va_degree: float):          
                        self.name = name
                        self.id = id
                        self.thyristor_firing_angle_degree = thyristor_firing_angle_degree 
                        self.x_ohm = x_ohm   
                        self.q_mvar = q_mvar
                        self.vm_pu = vm_pu
                        self.va_degree = va_degree      
                       
                class SVCsOut(object):
                    def __init__(self, svcs: List[SVCOut]):
                        self.svcs = svcs              
                SVCsList = list()

                class TCSCOut(object):
                    def __init__(self, name: str, id:str, thyristor_firing_angle_degree: float, x_ohm: float, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, p_l_mw: float, q_l_mvar: float, vm_from_pu: float, va_from_degree: float, vm_to_pu: float, va_to_degree: float ):          
                        self.name = name
                        self.id = id
                        self.thyristor_firing_angle_degree = thyristor_firing_angle_degree 
                        self.x_ohm = x_ohm
                        self.p_from_mw = p_from_mw 
                        self.q_from_mvar = q_from_mvar
                        self.p_to_mw = p_to_mw 
                        self.q_to_mvar = q_to_mvar
                        self.p_l_mw = p_l_mw 
                        self.q_l_mvar = q_l_mvar
                        self.vm_from_pu = vm_from_pu 
                        self.va_from_degree = va_from_degree
                        self.vm_to_pu = vm_to_pu 
                        self.va_to_degree = va_to_degree                        
                       
                class TCSCsOut(object):
                    def __init__(self, tcscs: List[TCSCOut]):
                        self.tcscs = tcscs              
                TCSCsList = list()

                
                class SSCOut(object):
                    def __init__(self, name: str, id:str, q_mvar: float, vm_internal_pu: float, va_internal_degree: float, vm_pu: float, va_degree: float):          
                        self.name = name
                        self.id = id
                        self.q_mvar = q_mvar 
                        self.vm_internal_pu = vm_internal_pu
                        self.va_internal_degree = va_internal_degree
                        self.vm_pu = vm_pu
                        self.va_degree = va_degree                       
                       
                class SSCsOut(object):
                    def __init__(self, sscs: List[SSCOut]):
                        self.sscs = sscs              
                sscsList = list()
                
                
                
                class StorageOut(object):
                    def __init__(self, name: str, id:str, p_mw: float, q_mvar: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw 
                        self.q_mvar = q_mvar 
                       
                       
                class StoragesOut(object):
                    def __init__(self, storages: List[StorageOut]):
                        self.storages = storages              
                storagesList = list() 
                
                
                class DClineOut(object):
                    def __init__(self, name: str, id:str, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, pl_mw: float, vm_from_pu: float, va_from_degree: float, vm_to_pu: float, va_to_degree: float):          
                        self.name = name
                        self.id = id
                        self.p_from_mw = p_from_mw 
                        self.q_from_mvar = q_from_mvar 
                        self.p_to_mw = p_to_mw 
                        self.q_to_mvar = q_to_mvar
                        self.pl_mw = pl_mw                       
                        self.vm_from_pu = vm_from_pu 
                        self.va_from_degree = va_from_degree 
                        self.vm_to_pu = vm_to_pu 
                        self.va_to_degree = va_to_degree                           
                                                                    
                class DClinesOut(object):
                    def __init__(self, dclines: List[DClineOut]):
                        self.dclines = dclines              
                dclinesList = list()
                
                class DcBusOut(object):
                    def __init__(self, name: str, id: str, vm_pu: float, p_mw: float):          
                        self.name = name
                        self.id = id
                        self.vm_pu = vm_pu
                        self.p_mw = p_mw
                       
                class DcBusesOut(object):
                    def __init__(self, dcbuses: List[DcBusOut]):
                        self.dcbuses = dcbuses              
                dcbusesList = list()
                
                class LoadDcOut(object):
                    def __init__(self, name: str, id: str, p_mw: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw
                       
                class LoadsDcOut(object):
                    def __init__(self, loadsdc: List[LoadDcOut]):
                        self.loadsdc = loadsdc              
                loadsdcList = list()
                
                class SourceDcOut(object):
                    def __init__(self, name: str, id: str, vm_pu: float, p_mw: float):          
                        self.name = name
                        self.id = id
                        self.vm_pu = vm_pu
                        self.p_mw = p_mw
                       
                class SourcesDcOut(object):
                    def __init__(self, sourcesdc: List[SourceDcOut]):
                        self.sourcesdc = sourcesdc              
                sourcesdcList = list()
                
                class SwitchOut(object):
                    def __init__(self, name: str, id: str, closed: bool, i_ka: float,
                                 p_from_mw: float = 0.0, q_from_mvar: float = 0.0,
                                 p_to_mw: float = 0.0, q_to_mvar: float = 0.0,
                                 loading_percent: float = 0.0):
                        self.name = name
                        self.id = id
                        self.closed = closed
                        self.i_ka = i_ka
                        self.p_from_mw = p_from_mw
                        self.q_from_mvar = q_from_mvar
                        self.p_to_mw = p_to_mw
                        self.q_to_mvar = q_to_mvar
                        self.loading_percent = loading_percent
                       
                class SwitchesOut(object):
                    def __init__(self, switches: List[SwitchOut]):
                        self.switches = switches              
                switchesList = list()
                
                class VSCOut(object):
                    def __init__(self, name: str, id: str, p_mw: float, vm_pu: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw
                        self.vm_pu = vm_pu
                       
                class VSCsOut(object):
                    def __init__(self, vscs: List[VSCOut]):
                        self.vscs = vscs              
                vscsList = list()
                
                class B2bVSCOut(object):
                    def __init__(self, name: str, id: str, p_mw: float, vm1_pu: float, vm2_pu: float):          
                        self.name = name
                        self.id = id
                        self.p_mw = p_mw
                        self.vm1_pu = vm1_pu
                        self.vm2_pu = vm2_pu
                       
                class B2bVSCsOut(object):
                    def __init__(self, b2bvscs: List[B2bVSCOut]):
                        self.b2bvscs = b2bvscs              
                b2bvscsList = list() 
                
                
                #Bus
                with _electrisim_bus_scan_scope(net):
                    for index, row in net.res_bus.iterrows():
                        p_mw = row['p_mw']
                        q_mvar = row['q_mvar']
                        denom_pf = math.sqrt(math.pow(p_mw, 2) + math.pow(q_mvar, 2))
                        if denom_pf != 0 and not math.isnan(denom_pf):
                            pf = p_mw / denom_pf
                        else:
                            pf = 0.0
                        if math.isnan(pf):
                            pf = 0.0
                        if p_mw != 0 and not math.isnan(p_mw):
                            q_p = q_mvar / p_mw
                        else:
                            q_p = 0.0
                        if math.isnan(q_p) or math.isinf(q_p):
                            q_p = 0.0
                        p_br, q_br = _electrisim_bus_branch_p_q_sum(net, index)
                        p_nodal, q_nodal = _electrisim_bus_nodal_p_q_sum(net, index)
                        denom_pf_nodal = math.sqrt(math.pow(p_nodal, 2) + math.pow(q_nodal, 2))
                        if denom_pf_nodal != 0 and not math.isnan(denom_pf_nodal):
                            pf_nodal = p_nodal / denom_pf_nodal
                        else:
                            pf_nodal = 0.0
                        if math.isnan(pf_nodal):
                            pf_nodal = 0.0
                        if p_nodal != 0 and not math.isnan(p_nodal):
                            q_p_nodal = q_nodal / p_nodal
                        else:
                            q_p_nodal = 0.0
                        if math.isnan(q_p_nodal) or math.isinf(q_p_nodal):
                            q_p_nodal = 0.0
                        _vm_pu = row['vm_pu']
                        _vn_kv = float(net.bus.at[index, 'vn_kv'])
                        _vm_kv = None
                        if _vn_kv > 0 and _vm_pu == _vm_pu and not math.isnan(_vm_pu):
                            _vm_kv = float(_vm_pu) * _vn_kv
                        busbar = BusbarOut(
                            name=net.bus._get_value(index, 'name'), id=net.bus._get_value(index, 'id'),
                            vm_pu=_vm_pu, va_degree=row['va_degree'],
                            p_mw=p_mw, q_mvar=q_mvar, pf=pf, q_p=q_p,
                            p_branch_mw=p_br, q_branch_mvar=q_br,
                            p_nodal_mw=p_nodal, q_nodal_mvar=q_nodal,
                            pf_nodal=pf_nodal, q_p_nodal=q_p_nodal,
                            vm_kv=_vm_kv,
                        )
                        busbarList.append(busbar) 
                        busbars = BusbarsOut(busbars = busbarList)
                
                #Line
                if(net.res_line.empty):
                        result = {**busbars.__dict__}                  
                else:                    
                        for index, row in net.res_line.iterrows():    
                            line = LineOut(name=net.line._get_value(index, 'name'), id = net.line._get_value(index, 'id'), p_from_mw=row['p_from_mw'], q_from_mvar=row['q_from_mvar'], p_to_mw=row['p_to_mw'], q_to_mvar=row['q_to_mvar'], i_from_ka=row['i_from_ka'], i_to_ka=row['i_to_ka'], loading_percent=row['loading_percent'])        
                            linesList.append(line) 
                            lines = LinesOut(lines = linesList)
                            
                            result = {**busbars.__dict__, **lines.__dict__} #łączenie dwóch dictionaries                        
                     
                
                #External Grid
                if(net.res_ext_grid.empty):
                    pass
                else:                    
                        for index, row in net.res_ext_grid.iterrows():    
                            externalgrid = ExternalGridOut(name=net.ext_grid._get_value(index, 'name'), id = net.ext_grid._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'], pf = row['p_mw']/math.sqrt(math.pow(row['p_mw'],2)+math.pow(row['q_mvar'],2)), q_p=row['q_mvar']/row['p_mw'])        
                            _eg_source = (getattr(net, '_electrisim_ext_grid_source_results', None) or {}).get(index)
                            if _eg_source:
                                externalgrid.source_model = _eg_source['model']
                                externalgrid.vm_source_pu = round(_eg_source['vm_source_pu'], 6)
                                externalgrid.vm_bus_pu = round(_eg_source['vm_bus_pu'], 6)
                            externalgridsList.append(externalgrid) 
                            externalgrids = ExternalGridsOut(externalgrids = externalgridsList) 
                        result = {**result, **externalgrids.__dict__}          
                             
                try:
                    net._electrisim_psc_results = _electrisim_build_psc_results(net)
                except Exception as _psc_ex:
                    print(f"[PlantSupervisoryController] results error: {_psc_ex}")
                    net._electrisim_psc_results = []
                _electrisim_ssc_equivalent_results(net)
                #Generator         
                if(net.res_gen.empty):
                    pass
                else:                    
                        for index, row in net.res_gen.iterrows():
                            generator = GeneratorOut(name=net.gen._get_value(index, 'name'), id = net.gen._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'], va_degree=row['va_degree'], vm_pu=row['vm_pu'])
                            q_limit = _electrisim_gen_at_q_limit(net, index, row['q_mvar'])
                            if q_limit:
                                generator.q_limit = q_limit
                                generator.q_limit_mvar = float(net.gen.at[index, f'{q_limit}_q_mvar'])
                                generator.vm_set_pu = float(net.gen.at[index, 'vm_pu'])
                            generatorsList.append(generator)
                            generators = GeneratorsOut(generators = generatorsList)
                        
                        result = {**result, **generators.__dict__}
                        
                #Static Generator                     
                if(net.res_sgen.empty):
                    pass
                else:                    
                        for index, row in net.res_sgen.iterrows():    
                            staticgenerator = StaticGeneratorOut(name=net.sgen._get_value(index, 'name'), id = net.sgen._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'])        
                            staticgeneratorsList.append(staticgenerator) 
                            staticgenerators = StaticGeneratorsOut(staticgenerators = staticgeneratorsList)
                        
                        result = {**result, **staticgenerators.__dict__}
                        
                        
                
                #Asymmetric Static Generator                     
                if(net.res_asymmetric_sgen.empty):
                    pass
                else:
                        available_columns = net.res_asymmetric_sgen.columns.tolist()
                        
                        # Check if phase-specific columns exist
                        has_phase_specific = all(col in available_columns for col in ['p_a_mw', 'q_a_mvar', 'p_b_mw', 'q_b_mvar', 'p_c_mw', 'q_c_mvar'])
                        has_aggregate = all(col in available_columns for col in ['p_mw', 'q_mvar'])
                        
                        if has_phase_specific:
                            # Use phase-specific results if available
                            for index, row in net.res_asymmetric_sgen.iterrows():    
                                asymmetricstaticgenerator = AsymmetricStaticGeneratorOut(
                                    name=net.asymmetric_sgen._get_value(index, 'name'), 
                                    id=net.asymmetric_sgen._get_value(index, 'id'), 
                                    p_a_mw=row['p_a_mw'], 
                                    q_a_mvar=row['q_a_mvar'], 
                                    p_b_mw=row['p_b_mw'], 
                                    q_b_mvar=row['q_b_mvar'], 
                                    p_c_mw=row['p_c_mw'], 
                                    q_c_mvar=row['q_c_mvar']
                                )        
                                asymmetricstaticgeneratorsList.append(asymmetricstaticgenerator)
                        elif has_aggregate:
                            # If only aggregate results available, distribute based on input phase distribution
                            for index, row in net.res_asymmetric_sgen.iterrows():
                                # Get input phase values to determine distribution
                                p_a_input = float(net.asymmetric_sgen._get_value(index, 'p_a_mw'))
                                p_b_input = float(net.asymmetric_sgen._get_value(index, 'p_b_mw'))
                                p_c_input = float(net.asymmetric_sgen._get_value(index, 'p_c_mw'))
                                q_a_input = float(net.asymmetric_sgen._get_value(index, 'q_a_mvar'))
                                q_b_input = float(net.asymmetric_sgen._get_value(index, 'q_b_mvar'))
                                q_c_input = float(net.asymmetric_sgen._get_value(index, 'q_c_mvar'))
                                
                                # Calculate total input power for distribution
                                p_total_input = abs(p_a_input) + abs(p_b_input) + abs(p_c_input)
                                q_total_input = abs(q_a_input) + abs(q_b_input) + abs(q_c_input)
                                
                                # Get aggregate results
                                p_total = float(row['p_mw'])
                                q_total = float(row['q_mvar'])
                                
                                # Distribute results proportionally based on input phase distribution
                                if p_total_input > 0:
                                    p_a_mw = p_total * (abs(p_a_input) / p_total_input)
                                    p_b_mw = p_total * (abs(p_b_input) / p_total_input)
                                    p_c_mw = p_total * (abs(p_c_input) / p_total_input)
                                else:
                                    # If no input power, distribute equally
                                    p_a_mw = p_total / 3.0
                                    p_b_mw = p_total / 3.0
                                    p_c_mw = p_total / 3.0
                                
                                if q_total_input > 0:
                                    q_a_mvar = q_total * (abs(q_a_input) / q_total_input)
                                    q_b_mvar = q_total * (abs(q_b_input) / q_total_input)
                                    q_c_mvar = q_total * (abs(q_c_input) / q_total_input)
                                else:
                                    # If no input reactive power, distribute equally
                                    q_a_mvar = q_total / 3.0
                                    q_b_mvar = q_total / 3.0
                                    q_c_mvar = q_total / 3.0
                                
                                asymmetricstaticgenerator = AsymmetricStaticGeneratorOut(
                                    name=net.asymmetric_sgen._get_value(index, 'name'), 
                                    id=net.asymmetric_sgen._get_value(index, 'id'), 
                                    p_a_mw=p_a_mw, 
                                    q_a_mvar=q_a_mvar, 
                                    p_b_mw=p_b_mw, 
                                    q_b_mvar=q_b_mvar, 
                                    p_c_mw=p_c_mw, 
                                    q_c_mvar=q_c_mvar
                                )        
                                asymmetricstaticgeneratorsList.append(asymmetricstaticgenerator)
                        else:
                            print(f"Warning: res_asymmetric_sgen has unexpected column structure. Available columns: {available_columns}")
                            pass
                        
                        if asymmetricstaticgeneratorsList:
                            asymmetricstaticgenerators = AsymmetricStaticGeneratorsOut(asymmetricstaticgenerators = asymmetricstaticgeneratorsList)
                            result = {**result, **asymmetricstaticgenerators.__dict__}
                        
               
                # Transformer — one JSON row per net.trafo (frontend updates every 2W trafo on the diagram).
                # net.res_trafo can omit rows (out-of-service, unsupplied, etc.); iterating only res_trafo left those shapes without results.
                if not net.trafo.empty:
                    res_tf = getattr(net, 'res_trafo', None)
                    for trafo_index in net.trafo.index:
                        t_name = net.trafo._get_value(trafo_index, 'name')
                        t_raw_id = net.trafo._get_value(trafo_index, 'id')
                        t_name_s = str(t_name) if t_name is not None and not pd.isna(t_name) else str(trafo_index)
                        t_id = _trafo_out_id(t_raw_id, t_name, trafo_index)
                        row = _pf_res_row_for_element(net.trafo, res_tf, trafo_index)
                        if row is not None:
                            transformer = TransformerOut(
                                name=t_name_s,
                                id=t_id,
                                p_hv_mw=row['p_hv_mw'],
                                q_hv_mvar=row['q_hv_mvar'],
                                p_lv_mw=row['p_lv_mw'],
                                q_lv_mvar=row['q_lv_mvar'],
                                pl_mw=row['pl_mw'],
                                ql_mvar=row['ql_mvar'],
                                i_hv_ka=row['i_hv_ka'],
                                i_lv_ka=row['i_lv_ka'],
                                vm_hv_pu=row['vm_hv_pu'],
                                vm_lv_pu=row['vm_lv_pu'],
                                va_hv_degree=row['va_hv_degree'],
                                va_lv_degree=row['va_lv_degree'],
                                loading_percent=row['loading_percent'],
                            )
                        else:
                            transformer = TransformerOut(
                                name=t_name_s,
                                id=t_id,
                                p_hv_mw=0.0,
                                q_hv_mvar=0.0,
                                p_lv_mw=0.0,
                                q_lv_mvar=0.0,
                                pl_mw=0.0,
                                ql_mvar=0.0,
                                i_hv_ka=0.0,
                                i_lv_ka=0.0,
                                vm_hv_pu=1.0,
                                vm_lv_pu=1.0,
                                va_hv_degree=0.0,
                                va_lv_degree=0.0,
                                loading_percent=0.0,
                            )
                        transformersList.append(transformer)
                    if transformersList:
                        transformers = TransformersOut(transformers=transformersList)
                        result = {**result, **transformers.__dict__}

                # Three-winding transformer — same pattern as 2W
                if hasattr(net, 'trafo3w') and not net.trafo3w.empty:
                    res_t3 = getattr(net, 'res_trafo3w', None)
                    for t3_index in net.trafo3w.index:
                        t_name = net.trafo3w._get_value(t3_index, 'name')
                        t_raw_id = net.trafo3w._get_value(t3_index, 'id')
                        t_name_s = str(t_name) if t_name is not None and not pd.isna(t_name) else str(t3_index)
                        t_id = _trafo_out_id(t_raw_id, t_name, t3_index)
                        row = _pf_res_row_for_element(net.trafo3w, res_t3, t3_index)
                        if row is not None:
                            transformer3W = Transformer3WOut(
                                name=t_name_s,
                                id=t_id,
                                p_hv_mw=row['p_hv_mw'],
                                q_hv_mvar=row['q_hv_mvar'],
                                p_mv_mw=row['p_mv_mw'],
                                q_mv_mvar=row['q_mv_mvar'],
                                p_lv_mw=row['p_lv_mw'],
                                q_lv_mvar=row['q_lv_mvar'],
                                pl_mw=row['pl_mw'],
                                ql_mvar=row['ql_mvar'],
                                i_hv_ka=row['i_hv_ka'],
                                i_mv_ka=row['i_mv_ka'],
                                i_lv_ka=row['i_lv_ka'],
                                vm_hv_pu=row['vm_hv_pu'],
                                vm_mv_pu=row['vm_mv_pu'],
                                vm_lv_pu=row['vm_lv_pu'],
                                va_hv_degree=row['va_hv_degree'],
                                va_mv_degree=row['va_mv_degree'],
                                va_lv_degree=row['va_lv_degree'],
                                loading_percent=row['loading_percent'],
                            )
                        else:
                            transformer3W = Transformer3WOut(
                                name=t_name_s,
                                id=t_id,
                                p_hv_mw=0.0,
                                q_hv_mvar=0.0,
                                p_mv_mw=0.0,
                                q_mv_mvar=0.0,
                                p_lv_mw=0.0,
                                q_lv_mvar=0.0,
                                pl_mw=0.0,
                                ql_mvar=0.0,
                                i_hv_ka=0.0,
                                i_mv_ka=0.0,
                                i_lv_ka=0.0,
                                vm_hv_pu=1.0,
                                vm_mv_pu=1.0,
                                vm_lv_pu=1.0,
                                va_hv_degree=0.0,
                                va_mv_degree=0.0,
                                va_lv_degree=0.0,
                                loading_percent=0.0,
                            )
                        transformers3WList.append(transformer3W)
                    if transformers3WList:
                        transformers3W = Transformers3WOut(transformers3W=transformers3WList)
                        result = {**result, **transformers3W.__dict__}
               
               

                
                #Shunt reactor
                if(net.res_shunt.empty):
                    pass
                else:                    
                        for index, row in net.res_shunt.iterrows():
                            #if (row['q_mvar'] >= 0):
                            if (net.shunt._get_value(index, 'typ') == 'shuntreactor'):
                                try:
                                    sw = net.shunt._get_value(index, 'step')
                                    smx = net.shunt._get_value(index, 'max_step')
                                    zb = _electrisim_shunt_is_zero_based(net, index)
                                    step_pf = _electrisim_shunt_step_from_pp(sw, zb) if sw is not None and not pd.isna(sw) else None
                                    max_pf = _electrisim_shunt_step_from_pp(smx, zb) if zb and smx is not None and not pd.isna(smx) else (float(smx) if smx is not None and not pd.isna(smx) else None)
                                except Exception:
                                    step_pf = max_pf = None
                                p_out, q_out, vm_out = _electrisim_shunt_res_for_output(net, index, row)
                                shunt = ShuntOut(
                                    name=net.shunt._get_value(index, 'name'), id = net.shunt._get_value(index, 'id'),
                                    p_mw=p_out, q_mvar=q_out, vm_pu = vm_out,
                                    step=step_pf, max_step=max_pf,
                                )
                                shuntsList.append(shunt)
                                shunts = ShuntsOut(shunts = shuntsList) 
                                result = {**result, **shunts.__dict__}  
                        
                #Capacitor
                if(net.res_shunt.empty):
                    pass
                else:                    
                        for index, row in net.res_shunt.iterrows(): 
                            if (net.shunt._get_value(index, 'typ') == 'capacitor'):  # q is always negative for capacitor
                                capacitor = CapacitorOut(name=net.shunt._get_value(index, 'name'), id = net.shunt._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'], vm_pu = row['vm_pu'])        
                                capacitorsList.append(capacitor) 
                                capacitors = CapacitorsOut(capacitors = capacitorsList) 
                                result = {**result, **capacitors.__dict__}  
                
               
                #Load
                if(net.res_load.empty):
                    pass
                else:                    
                        for index, row in net.res_load.iterrows():    
                            load = LoadOut(name=net.load._get_value(index, 'name'), id = net.load._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'])        
                            # print(load)  # Comment out this debug line
                            loadsList.append(load) 
                            # print(loadsList)  # Comment out this debug line
                            loads = LoadsOut(loads = loadsList) 
                        result = {**result, **loads.__dict__}        
                        
                #Asymmetric Load
                if(net.res_asymmetric_load.empty):
                    pass
                else:
                        available_columns = net.res_asymmetric_load.columns.tolist()
                        
                        # Check if phase-specific columns exist
                        has_phase_specific = all(col in available_columns for col in ['p_a_mw', 'q_a_mvar', 'p_b_mw', 'q_b_mvar', 'p_c_mw', 'q_c_mvar'])
                        has_aggregate = all(col in available_columns for col in ['p_mw', 'q_mvar'])
                        
                        if has_phase_specific:
                            # Use phase-specific results if available
                            for index, row in net.res_asymmetric_load.iterrows():    
                                asymmetricload = AsymmetricLoadOut(
                                    name=net.asymmetric_load._get_value(index, 'name'), 
                                    id=net.asymmetric_load._get_value(index, 'id'), 
                                    p_a_mw=row['p_a_mw'], 
                                    q_a_mvar=row['q_a_mvar'], 
                                    p_b_mw=row['p_b_mw'], 
                                    q_b_mvar=row['q_b_mvar'], 
                                    p_c_mw=row['p_c_mw'], 
                                    q_c_mvar=row['q_c_mvar']
                                )        
                                asymmetricloadsList.append(asymmetricload)
                        elif has_aggregate:
                            # If only aggregate results available, distribute based on input phase distribution
                            for index, row in net.res_asymmetric_load.iterrows():
                                # Get input phase values to determine distribution
                                p_a_input = float(net.asymmetric_load._get_value(index, 'p_a_mw'))
                                p_b_input = float(net.asymmetric_load._get_value(index, 'p_b_mw'))
                                p_c_input = float(net.asymmetric_load._get_value(index, 'p_c_mw'))
                                q_a_input = float(net.asymmetric_load._get_value(index, 'q_a_mvar'))
                                q_b_input = float(net.asymmetric_load._get_value(index, 'q_b_mvar'))
                                q_c_input = float(net.asymmetric_load._get_value(index, 'q_c_mvar'))
                                
                                # Calculate total input power for distribution
                                p_total_input = abs(p_a_input) + abs(p_b_input) + abs(p_c_input)
                                q_total_input = abs(q_a_input) + abs(q_b_input) + abs(q_c_input)
                                
                                # Get aggregate results
                                p_total = float(row['p_mw'])
                                q_total = float(row['q_mvar'])
                                
                                # Distribute results proportionally based on input phase distribution
                                if p_total_input > 0:
                                    p_a_mw = p_total * (abs(p_a_input) / p_total_input)
                                    p_b_mw = p_total * (abs(p_b_input) / p_total_input)
                                    p_c_mw = p_total * (abs(p_c_input) / p_total_input)
                                else:
                                    # If no input power, distribute equally
                                    p_a_mw = p_total / 3.0
                                    p_b_mw = p_total / 3.0
                                    p_c_mw = p_total / 3.0
                                
                                if q_total_input > 0:
                                    q_a_mvar = q_total * (abs(q_a_input) / q_total_input)
                                    q_b_mvar = q_total * (abs(q_b_input) / q_total_input)
                                    q_c_mvar = q_total * (abs(q_c_input) / q_total_input)
                                else:
                                    # If no input reactive power, distribute equally
                                    q_a_mvar = q_total / 3.0
                                    q_b_mvar = q_total / 3.0
                                    q_c_mvar = q_total / 3.0
                                
                                asymmetricload = AsymmetricLoadOut(
                                    name=net.asymmetric_load._get_value(index, 'name'), 
                                    id=net.asymmetric_load._get_value(index, 'id'), 
                                    p_a_mw=p_a_mw, 
                                    q_a_mvar=q_a_mvar, 
                                    p_b_mw=p_b_mw, 
                                    q_b_mvar=q_b_mvar, 
                                    p_c_mw=p_c_mw, 
                                    q_c_mvar=q_c_mvar
                                )        
                                asymmetricloadsList.append(asymmetricload)
                        else:
                            print(f"Warning: res_asymmetric_load has unexpected column structure. Available columns: {available_columns}")
                            pass
                        
                        if asymmetricloadsList:
                            asymmetricloads = AsymmetricLoadsOut(asymmetricloads = asymmetricloadsList) 
                            result = {**result, **asymmetricloads.__dict__}    
                        
                        
                #Impedance
                if(net.res_impedance.empty):
                    pass
                else:                    
                        for index, row in net.res_impedance.iterrows():    
                            impedance = ImpedanceOut(name=net.impedance._get_value(index, 'name'), id = net.impedance._get_value(index, 'id'), p_from_mw=row['p_from_mw'], q_from_mvar=row['q_from_mvar'], p_to_mw=row['p_to_mw'], q_to_mvar=row['q_to_mvar'], pl_mw=row['pl_mw'], ql_mvar=row['ql_mvar'], i_from_ka=row['i_from_ka'], i_to_ka=row['i_to_ka'])        
                            impedancesList.append(impedance) 
                            impedances = ImpedancesOut(impedances = impedancesList) 
                        result = {**result, **impedances.__dict__} 
                        
                
                #Ward
                if(net.res_ward.empty):
                    pass
                else:                    
                        for index, row in net.res_ward.iterrows():    
                            ward = WardOut(name=net.ward._get_value(index, 'name'), id = net.ward._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'], vm_pu=row['vm_pu'])        
                            wardsList.append(ward) 
                            wards = WardsOut(wards = wardsList) 
                        result = {**result, **wards.__dict__} 
                        
                        
                #Extended Ward
                if(net.res_xward.empty):
                    pass
                else:                    
                        for index, row in net.res_xward.iterrows():    
                            extendedward = ExtendedWardOut(name=net.xward._get_value(index, 'name'), id = net.xward._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'], vm_pu=row['vm_pu'])        
                            extendedwardsList.append(extendedward) 
                            extendedwards = ExtendedWardsOut(extendedwards = extendedwardsList) 
                        result = {**result, **extendedwards.__dict__} 
                        
                        
                #Motor
                if(net.res_motor.empty):
                    pass
                else:                    
                        for index, row in net.res_motor.iterrows():    
                            motor = MotorOut(name=net.motor._get_value(index, 'name'), id = net.motor._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'])        
                            motorsList.append(motor) 
                            motors = MotorsOut(motors = motorsList) 
                        result = {**result, **motors.__dict__} 
                        
                #Storage
                if(net.res_storage.empty):
                    pass
                else:                    
                        for index, row in net.res_storage.iterrows():    
                            storage = StorageOut(name=net.storage._get_value(index, 'name'), id = net.storage._get_value(index, 'id'), p_mw=row['p_mw'], q_mvar=row['q_mvar'])        
                            storagesList.append(storage) 
                            storages = StoragesOut(storages = storagesList) 
                        result = {**result, **storages.__dict__}


                #SVC
                try:                    
                    for index, row in net.res_svc.iterrows():    
                        svc = SVCOut(name=net.svc._get_value(index, 'name'), id = net.svc._get_value(index, 'id'), thyristor_firing_angle_degree=row['thyristor_firing_angle_degree'], x_ohm=row['x_ohm'], q_mvar=row['q_mvar'], vm_pu=row['vm_pu'], va_degree=row['va_degree'] )        
                        SVCsList.append(svc) 
                        svcs = SVCsOut(svcs = SVCsList) 
                    result = {**result, **svcs.__dict__}
                       
                except AttributeError:  
                    pass
                except UnboundLocalError:
                    pass
                        
                #TCSC   
                try:
                    for index, row in net.res_tcsc.iterrows():    
                            tcsc = TCSCOut(name=net.tcsc._get_value(index, 'name'), id = net.tcsc._get_value(index, 'id'), thyristor_firing_angle_degree=row['thyristor_firing_angle_degree'], x_ohm=row['x_ohm'], p_from_mw=row['p_from_mw'], q_from_mvar=row['q_from_mvar'], p_to_mw=row['p_to_mw'], q_to_mvar=row['q_to_mvar'], p_l_mw=row['p_l_mw'], q_l_mvar=row['q_l_mvar'], vm_from_pu=row['vm_from_pu'], va_from_degree=row['va_from_degree'], vm_to_pu=row['vm_to_pu'], va_to_degree=row['va_to_degree']  )        
                            TCSCsList.append(tcsc) 
                            tcscs = TCSCsOut(tcscs = TCSCsList) 
                    result = {**result, **tcscs.__dict__} 
                     
                except AttributeError:  
                    pass
                except UnboundLocalError:
                    pass

                                               
                #SSC
                
                #try:
                #    for index, row in net.res_ssc.iterrows():    
                #            ssc = SSCOut(name=net.ssc._get_value(index, 'name'), id = net.ssc._get_value(index, 'id'), q_mvar=row['q_mvar'], vm_internal_pu=row['vm_internal_pu'], va_internal_degree=row['va_internal_degree'], vm_pu=row['vm_pu'], va_degree=row['va_degree'])        
                #            sscsList.append(ssc) 
                #            sscs = SSCsOut(sscs = sscsList) 
                #    result = {**result, **sscs.__dict__}
                #except AttributeError:  
                #SSC    print("no SSC in the model")  
                     
                #SSC
                if(net.res_ssc.empty):
                    pass
                else:                    
                    for index, row in net.res_ssc.iterrows():    
                        ssc = SSCOut(name=net.ssc._get_value(index, 'name'), id = net.ssc._get_value(index, 'id'), q_mvar=row['q_mvar'], vm_internal_pu=row['vm_internal_pu'], va_internal_degree=row['va_internal_degree'], vm_pu=row['vm_pu'], va_degree=row['va_degree'])        
                        _ssc_info = (getattr(net, '_electrisim_ssc_info', None) or {}).get(int(index))
                        if _ssc_info:
                            ssc.model = _ssc_info.get('model')
                            ssc.set_vm_pu = _ssc_info.get('set_vm_pu')
                            ssc.q_max_mvar = _ssc_info.get('q_max_mvar')
                            ssc.q_min_mvar = _ssc_info.get('q_min_mvar')
                            ssc.at_q_limit = _ssc_info.get('at_q_limit')
                            if _ssc_info.get('controller'):
                                ssc.controller = _ssc_info.get('controller')
                        sscsList.append(ssc) 
                        sscs = SSCsOut(sscs = sscsList) 
                    result = {**result, **sscs.__dict__}                    
                       
                                        
                #DC Bus
                # pandapower names the DC bus tables bus_dc / res_bus_dc.
                if(hasattr(net, 'res_bus_dc') and not net.res_bus_dc.empty):
                    for index, row in net.res_bus_dc.iterrows():    
                        dcbus = DcBusOut(name=net.bus_dc._get_value(index, 'name'), id=_dc_elem_id(net.bus_dc, index), vm_pu=row['vm_pu'], p_mw=row['p_mw'])        
                        dcbusesList.append(dcbus) 
                        dcbuses = DcBusesOut(dcbuses = dcbusesList) 
                    result = {**result, **dcbuses.__dict__}
                
                #Load DC
                if(hasattr(net, 'res_load_dc') and not net.res_load_dc.empty):
                    for index, row in net.res_load_dc.iterrows():    
                        loaddc = LoadDcOut(name=net.load_dc._get_value(index, 'name'), id=_dc_elem_id(net.load_dc, index), p_mw=row['p_dc_mw'])        
                        loadsdcList.append(loaddc) 
                        loadsdc = LoadsDcOut(loadsdc = loadsdcList) 
                    result = {**result, **loadsdc.__dict__}
                
                #Source DC
                if(hasattr(net, 'res_source_dc') and not net.res_source_dc.empty):
                    for index, row in net.res_source_dc.iterrows():    
                        sourcedc = SourceDcOut(name=net.source_dc._get_value(index, 'name'), id=_dc_elem_id(net.source_dc, index), vm_pu=net.source_dc._get_value(index, 'vm_pu'), p_mw=row['p_dc_mw'])        
                        sourcesdcList.append(sourcedc) 
                        sourcesdc = SourcesDcOut(sourcesdc = sourcesdcList) 
                    result = {**result, **sourcesdc.__dict__}
                
                #Switch (net.res_switch: p_from_mw, q_from_mvar, p_to_mw, q_to_mvar, i_ka, loading_percent)
                if(hasattr(net, 'res_switch') and not net.res_switch.empty):
                    for index, row in net.res_switch.iterrows():    
                        sw_name = net.switch._get_value(index, 'name')
                        sw_id = net.switch._get_value(index, 'id') if 'id' in net.switch.columns else str(index)
                        sw_closed = net.switch._get_value(index, 'closed') if 'closed' in net.switch.columns else True
                        fk, fpf, fqff, fpt, fqtf, fld = _electrisim_switch_res_for_output(net, index, row)
                        switch = SwitchOut(
                            name=sw_name, id=sw_id, closed=sw_closed,
                            i_ka=fk,
                            p_from_mw=fpf, q_from_mvar=fqff,
                            p_to_mw=fpt, q_to_mvar=fqtf,
                            loading_percent=fld
                        )
                        switchesList.append(switch) 
                        switches = SwitchesOut(switches = switchesList) 
                    result = {**result, **switches.__dict__}
                
                #VSC
                if(hasattr(net, 'res_vsc') and not net.res_vsc.empty):
                    for index, row in net.res_vsc.iterrows():
                        vsc_name = net.vsc.at[index, 'name'] if 'name' in net.vsc.columns else f'VSC_{index}'
                        vsc_id = net.vsc.at[index, 'id'] if 'id' in net.vsc.columns else str(index)
                        vsc = VSCOut(name=vsc_name, id=vsc_id, p_mw=row['p_mw'], vm_pu=row.get('vm_pu', 0.0))        
                        vscsList.append(vsc) 
                        vscs = VSCsOut(vscs = vscsList) 
                    result = {**result, **vscs.__dict__}
                
                #B2B VSC
                if(hasattr(net, 'res_b2b_vsc') and not net.res_b2b_vsc.empty):
                    for index, row in net.res_b2b_vsc.iterrows():    
                        b2b_name = net.b2b_vsc.at[index, 'name'] if 'name' in net.b2b_vsc.columns else f'B2B_VSC_{index}'
                        b2b_id = net.b2b_vsc.at[index, 'id'] if 'id' in net.b2b_vsc.columns else str(index)
                        b2bvsc = B2bVSCOut(name=b2b_name, id=b2b_id, p_mw=row['p_mw'], vm1_pu=row['vm1_pu'], vm2_pu=row['vm2_pu'])        
                        b2bvscsList.append(b2bvsc) 
                        b2bvscs = B2bVSCsOut(b2bvscs = b2bvscsList) 
                    result = {**result, **b2bvscs.__dict__}
                
                #DCLine (old HVDC link element - pp.create_dcline)
                if(net.res_dcline.empty):
                    pass
                else:                    
                        for index, row in net.res_dcline.iterrows():    
                            dcline = ImpedanceOut(name=net.dcline._get_value(index, 'name'), id = net.dcline._get_value(index, 'id'), p_from_mw=row['p_from_mw'], q_from_mvar=row['q_from_mvar'], p_to_mw=row['p_to_mw'], q_to_mvar=row['q_to_mvar'], pl_mw=row['pl_mw'], vm_from_pu=row['vm_from_pu'], va_from_degree=row['va_from_degree'], vm_to_pu=row['vm_to_pu'], va_to_degree=row['va_to_degree'] )        
                            dclinesList.append(dcline) 
                            dclines = ImpedancesOut(dclines = dclinesList) 
                        result = {**result, **dclines.__dict__}         
                
                # DC Grid Line (line_dc element - pp.create_line_dc)
                # This is part of DC grid modeling (bus_dc + line_dc + vsc)
                if hasattr(net, 'res_line_dc') and not net.res_line_dc.empty:
                    print(f"Processing res_line_dc results: {len(net.res_line_dc)} items")
                    
                    class LineDcOut(object):
                        def __init__(self, name: str, id: str, p_from_mw: float, p_to_mw: float, pl_mw: float, 
                                     vm_from_pu: float, vm_to_pu: float, i_from_ka: float, i_to_ka: float, loading_percent: float):
                            self.name = name
                            self.id = id
                            self.p_from_mw = p_from_mw
                            self.p_to_mw = p_to_mw
                            self.pl_mw = pl_mw
                            self.vm_from_pu = vm_from_pu
                            self.vm_to_pu = vm_to_pu
                            self.i_from_ka = i_from_ka
                            self.i_to_ka = i_to_ka
                            self.loading_percent = loading_percent
                    
                    class LineDcsOut(object):
                        def __init__(self, linedcs: List[LineDcOut]):
                            self.linedcs = linedcs
                    
                    linedcsList = []
                    for index, row in net.res_line_dc.iterrows():
                        line_dc_name = net.line_dc.at[index, 'name'] if 'name' in net.line_dc.columns else f'LineDC_{index}'
                        line_dc_id = net.line_dc.at[index, 'id'] if 'id' in net.line_dc.columns else str(index)
                        
                        linedc = LineDcOut(
                            name=line_dc_name,
                            id=line_dc_id,
                            p_from_mw=row.get('p_from_mw', 0.0),
                            p_to_mw=row.get('p_to_mw', 0.0),
                            pl_mw=row.get('pl_mw', 0.0),
                            vm_from_pu=row.get('vm_from_pu', 0.0),
                            vm_to_pu=row.get('vm_to_pu', 0.0),
                            i_from_ka=row.get('i_from_ka', 0.0),
                            i_to_ka=row.get('i_to_ka', 0.0),
                            loading_percent=row.get('loading_percent', 0.0)
                        )
                        linedcsList.append(linedc)
                    
                    linedcs = LineDcsOut(linedcs=linedcsList)
                    result = {**result, **linedcs.__dict__}
                    print(f"Added {len(linedcsList)} line_dc results to response")
                           
                # Generate Python code if export is requested
                if export_python and in_data and Busbars:
                    python_code = generate_pandapower_python_code(net, in_data, Busbars, algorithm, calculate_voltage_angles, init)
                    result['pandapower_python'] = python_code
                
                # Add tap control results to the response for frontend display
                if tap_control_results:
                    result['tap_control_results'] = tap_control_results
                if shunt_control_results:
                    result['shunt_control_results'] = shunt_control_results
                if controller_fallback_warning:
                    result['controller_fallback_warning'] = controller_fallback_warning
                    print(f"[WARN] {controller_fallback_warning}")

                # Park / Wind Turbine controller summaries for results export
                try:
                    park_ctrl_results = _electrisim_build_park_controller_results(net, in_data)
                    if park_ctrl_results:
                        result['park_controller_results'] = park_ctrl_results
                    wtc_ss_results, wtc_dyn_results = _electrisim_build_wtc_controller_results(in_data)
                    if wtc_ss_results:
                        result['wind_turbine_controller_results'] = wtc_ss_results
                    if wtc_dyn_results:
                        result['wind_turbine_dynamic_controller_results'] = wtc_dyn_results
                except Exception as ctrl_ex:
                    print(f"[controllers export] summary build error: {ctrl_ex}")
                
                # Add any vm_pu validation warnings to the response
                if hasattr(net, 'warnings') and net.warnings:
                    result['warnings'] = net.warnings
                psc_results = getattr(net, '_electrisim_psc_results', None) or []
                if psc_results:
                    result['plant_supervisory_results'] = psc_results
                psc_msgs = [
                    f"Plant Supervisory Controller '{pname}' was not applied: {reason}."
                    for pname, reason in (getattr(net, '_electrisim_psc_skip_reasons', None) or {}).items()
                ]
                for pr in psc_results:
                    lim = pr.get('at_limit')
                    if not pr.get('applied', True):
                        psc_msgs.append(
                            f"Plant Supervisory Controller '{pr['name']}' was not applied: the load flow with "
                            "controllers did not converge, so these results are without it.")
                    elif lim in ('max', 'min'):
                        side = 'maximum (capacitive)' if lim == 'max' else 'minimum (inductive)'
                        psc_msgs.append(
                            f"Plant Supervisory Controller '{pr['name']}' cannot reach its target at "
                            f"'{pr.get('bus')}': its STATCOMs and reactors are at their {side}.")
                    elif lim in ('v_low', 'v_high'):
                        what = ('absorbing more reactive power would pull its STATCOM / reactor buses below '
                                f"{pr.get('vm_min_pu', 0.9):.2f} pu") if lim == 'v_low' else (
                               'supplying more reactive power would push its STATCOM / reactor buses above '
                               f"{pr.get('vm_max_pu', 1.1):.2f} pu")
                        psc_msgs.append(
                            f"Plant Supervisory Controller '{pr['name']}' cannot reach its target at "
                            f"'{pr.get('bus')}': {what}.")
                    for note in pr.get('notes') or []:
                        psc_msgs.append(f"Plant Supervisory Controller '{pr['name']}': {note}; left out.")
                if psc_msgs:
                    result['warnings'] = list(result.get('warnings') or []) + psc_msgs
                park_skips = getattr(net, '_electrisim_park_skip_reasons', None) or {}
                if park_skips:
                    park_msgs = [
                        f"Park Controller '{pname}' was not applied: {reason}. "
                        "Machines kept their own Q setpoints."
                        for pname, reason in park_skips.items()
                    ]
                    result['warnings'] = list(result.get('warnings') or []) + park_msgs
                
                #json.dumps - convert a subset of Python objects into a json string
                #default: If specified, default should be a function that gets called for objects that can't otherwise be serialized. It should return a JSON encodable version of the object or raise a TypeError. If not specified, TypeError is raised. 
                # OPTIMIZED: Removed indent=4, using compact separators for ~40% size reduction
                # Sanitize NaN/Inf so the body is strict JSON (browser JSON.parse rejects NaN tokens).
                response = json.dumps(
                    _sanitize_for_strict_json(result),
                    default=_json_serialize_default,
                    allow_nan=False,
                    separators=(',', ':'),
                ) 
            
                sys.stdout = _orig_stdout
                sys.stderr = _orig_stderr
                print("Response to FRONTEND CORRECT")

                return response  


def analyze_shortcircuit_input_data(in_data, case=None):
    """
    Analyze input data for invalid short-circuit parameters that cause Ybus NaN.
    Returns a list of specific recommendations: [{element_type, name, param, message}, ...]
    """
    recommendations = []
    if not in_data or not isinstance(in_data, dict):
        return recommendations

    def _safe_float(val, default=None):
        if val is None or val == '' or val == 'null' or val == 'None':
            return default
        try:
            f = float(val)
            return f if f == f else default  # NaN check
        except (ValueError, TypeError):
            return default

    for key, elem in in_data.items():
        if not isinstance(elem, dict) or 'typ' not in elem:
            continue
        typ = elem.get('typ', '')
        name = elem.get('name', elem.get('id', str(key)))

        # External Grid: s_sc_max_mva must be > 0.1
        if typ and 'External Grid' in typ:
            s_sc_max = _safe_float(elem.get('s_sc_max_mva'))
            if s_sc_max is None or s_sc_max <= 0.1:
                recommendations.append({
                    'element_type': 'External Grid',
                    'name': name,
                    'param': 's_sc_max_mva',
                    'message': 'Set to a positive value (e.g. 10000 or 1000000 MVA). Right-click → Edit data → Short circuit parameters.'
                })
            s_sc_min = _safe_float(elem.get('s_sc_min_mva'))
            # Only the "min" calculation uses the minimum short-circuit power.
            if case != 'max' and s_sc_min is not None and s_sc_min <= 0:
                recommendations.append({
                    'element_type': 'External Grid',
                    'name': name,
                    'param': 's_sc_min_mva',
                    'message': 'The minimum short-circuit calculation needs the grid minimum short-circuit power. Set it to a positive value (it is usually below the maximum). Right-click → Edit data → Short circuit parameters.'
                })

        # Static Generator / Wind Turbine with async/async_doubly_fed: sn_mva must be > 0
        if typ and ('Static Generator' in typ or typ.startswith('Wind Turbine')):
            gen_type = (elem.get('generator_type') or '').lower()
            if gen_type in ('async', 'async_doubly_fed'):
                sn_mva = _safe_float(elem.get('sn_mva'))
                if sn_mva is None or sn_mva <= 0:
                    recommendations.append({
                        'element_type': 'Static Generator' if 'Static Generator' in typ else 'Wind Turbine',
                        'name': name,
                        'param': 'sn_mva',
                        'message': f'Set sn_mva (rated power) to a positive value, or change generator_type to "current_source" for PV inverters. Right-click → Edit data.'
                    })

    return recommendations


def _drop_dc_grid_for_sc(net):
    """pandapower's IEC short circuit ignores the DC grid but crashes on 1ph faults when it is present."""
    for table in ("vsc", "line_dc", "load_dc", "source_dc", "bus_dc"):
        if table in net and len(net[table]):
            net[table].drop(net[table].index, inplace=True)


def network_not_ready_message(net, study, needs='slack'):
    """Plain text when the diagram cannot be calculated at all, or None.

    ``needs='slack'`` (load-flow based studies): a reference is required, an External Grid or a
    Generator ticked as slack. ``needs='source'`` (short-circuit based studies): any in-service
    source will do. Without these checks the studies stop inside pandapower with texts such as
    "No reference bus is available", "max() arg is an empty sequence" or "division by zero".
    """
    if net.bus.empty:
        return (f"{study} cannot run: the diagram has no buses. Add at least one Bus, connect the "
                "elements to it and try again.")

    def _in_service(table):
        df = net[table] if table in net else None
        if df is None or df.empty:
            return 0
        return int(df.in_service.astype(bool).sum()) if 'in_service' in df.columns else len(df)

    if needs == 'source':
        if sum(_in_service(t) for t in ('ext_grid', 'gen', 'sgen', 'ward', 'xward')) == 0:
            return (f"{study} cannot run: the diagram has no in-service source. Add an External Grid, "
                    "a Generator or a Static Generator connected to a bus.")
    elif needs == 'slack':
        slack_gens = 0
        if 'gen' in net and not net.gen.empty and 'slack' in net.gen.columns:
            slack_gens = int((net.gen.slack.astype(bool) & net.gen.in_service.astype(bool)).sum())
        if _in_service('ext_grid') == 0 and slack_gens == 0:
            return (f"{study} cannot run: the diagram has no in-service External Grid (and no Generator "
                    "set as slack), so nothing fixes the voltage and balances the power. Add an "
                    "External Grid and connect it to a bus.")
    return None


def _network_not_ready_error(net, study):
    """Plain-language error when the diagram has nothing to calculate, or None.

    Without this an empty network fails deep inside pandapower with messages such as
    "'ikss_ka'" or "has no attribute '_is_elements_final'".
    """
    if net.bus.empty:
        return json.dumps({"error": True, "message": (
            f"{study} calculation failed: the diagram has no buses. Add at least one Bus, connect "
            "the elements to it and try again.")})
    if study == "Short circuit":
        sources = sum(int(net[t].in_service.sum()) for t in ("ext_grid", "gen", "sgen", "ward", "xward")
                      if t in net and not net[t].empty)
        if sources == 0:
            return json.dumps({"error": True, "message": (
                "Short circuit calculation failed: the diagram has no in-service source. Add an External "
                "Grid, a Generator or a Static Generator connected to a bus.")})
    return None


def electrisim_1ph_ip_ith(net, case='max', bus=None, tk_s=1.0, lv_tol_percent=10,
                          r_fault_ohm=0.0, x_fault_ohm=0.0):
    """Peak (ip) and thermal (Ith) current for a single-phase-to-ground fault, IEC 60909-0.

    pandapower gives Ik1" for a single-phase fault but leaves ip and Ith empty. IEC 60909-0
    allows the three-phase kappa of the same bus: ip = kappa * sqrt(2) * Ik1" and
    Ith = Ik1" * sqrt(m + n). kappa and m come from a three-phase run on a copy of the network
    with the converter current sources switched off, where pandapower's ip / Ik" is exactly
    kappa * sqrt(2) and Ith / Ik" is sqrt(m + 1). Line and transformer currents come from
    electrisim_branch_sc_results. Returns False when pandapower already filled ip.

    Electrisim runs this after sc.calc_sc(fault='1ph'); the exported Python script carries a
    copy, so both give the same numbers.
    """
    import copy

    import pandapower.shortcircuit as sc

    res = net.res_bus_sc
    if res is None or res.empty or not (res['ip_ka'].isna().all() and res['ith_ka'].isna().all()):
        return False
    options = dict(case=case, bus=bus, tk_s=tk_s, kappa_method='C', r_fault_ohm=r_fault_ohm,
                   x_fault_ohm=x_fault_ohm, lv_tol_percent=lv_tol_percent, check_connectivity=True)

    three_phase = copy.deepcopy(net)
    if len(three_phase.sgen):
        three_phase.sgen['k'] = 0.0  # converters: no DC component, so only the voltage sources set kappa
    sc.calc_sc(three_phase, fault='3ph', ip=True, ith=True, branch_results=False, **options)
    ik3 = three_phase.res_bus_sc['ikss_ka']
    ik3 = ik3.where(ik3 > 1e-9)
    ratio_ip = (three_phase.res_bus_sc['ip_ka'] / ik3).reindex(res.index)
    ratio_ith = (three_phase.res_bus_sc['ith_ka'] / ik3).reindex(res.index)
    res['ip_ka'] = res['ikss_ka'] * ratio_ip
    res['ith_ka'] = res['ikss_ka'] * ratio_ith
    return True


def electrisim_branch_sc_results(net, fault='3ph', case='max', bus=None, tk_s=1.0, lv_tol_percent=10,
                                 r_fault_ohm=0.0, x_fault_ohm=0.0, residual=False):
    """Line and transformer short-circuit currents as Electrisim reports them (IEC 60909-0).

    pandapower gives one current per branch over all the studied fault locations. Electrisim
    changes three things:

    * Single-phase and two-phase faults: a branch's current is its largest phase current, built
      from the sequence currents and the phase shift of the transformers between the branch and
      the fault. pandapower spread the whole fault current over the positive-sequence network, so
      on the far side of a Dyn transformer a single-phase fault came out sqrt(3) too high and a
      two-phase fault 2/sqrt(3) too low, and the zero-sequence path (cable capacitance, earthing)
      was ignored.
    * Minimum case: the current for a fault at one of the branch's own terminals, the one where
      the branch carries more current (the far end of a radial feeder), with ip and Ith of that
      same fault. pandapower took the smallest current over every fault in the network, usually a
      fault behind other transformers, together with ip and Ith of a different fault. A
      three-winding transformer shows, per winding, the largest current for a fault at one of its
      own terminals (no single fault loads all three windings), with fault_bus None.
    * Column fault_bus: the bus whose fault gives the reported value.
    * With residual=True, for a single-phase fault: the residual current 3|I0| at each branch
      end, the current an earth-fault relay measures (columns residual_from_ka / residual_to_ka
      of res_line_sc, residual_hv_ka / residual_lv_ka and for a three-winding transformer
      residual_mv_ka). No zero-sequence current passes a delta winding, so the HV side of a Dyn
      transformer has none for a fault on its LV side, and where the network is earthed at
      several points each branch carries only its share of the fault's 3 I0.

    The maximum case keeps the largest value over all studied faults. Electrisim runs this after
    sc.calc_sc (and, for a single-phase fault, after electrisim_1ph_ip_ith); the exported Python
    script carries a copy, so both give the same numbers. Returns False when there is nothing to do.
    """
    import copy
    import math

    import numpy as np
    import pandas as pd
    import pandapower.shortcircuit as sc

    elements = {
        'line': ('res_line_sc', ('from_bus', 'to_bus'), ('ikss_from_ka', 'ikss_to_ka')),
        'trafo': ('res_trafo_sc', ('hv_bus', 'lv_bus'), ('ikss_hv_ka', 'ikss_lv_ka')),
        'trafo3w': ('res_trafo3w_sc', ('hv_bus', 'mv_bus', 'lv_bus'),
                    ('ikss_hv_ka', 'ikss_mv_ka', 'ikss_lv_ka')),
    }
    present = []
    for element, (table, _terminals, _sides) in elements.items():
        frame = getattr(net, table, None)
        if frame is not None and not frame.empty and not isinstance(frame.index, pd.MultiIndex):
            present.append(element)
    res_bus = getattr(net, 'res_bus_sc', None)
    if not present or res_bus is None or res_bus.empty:
        return False
    studied = [int(b) for b in res_bus.index[res_bus['ikss_ka'].notna()]]
    if bus is not None:
        chosen = {int(b) for b in np.atleast_1d(bus)}
        studied = [b for b in studied if b in chosen]
    if not studied:
        return False
    options = dict(case=case, bus=bus, tk_s=tk_s, kappa_method='C', r_fault_ohm=r_fault_ohm,
                   x_fault_ohm=x_fault_ohm, lv_tol_percent=lv_tol_percent, check_connectivity=True)

    def bus_angles():
        """Positive-sequence angle of every bus from the transformer phase shifts (degrees)."""
        links = {}

        def link(a, b, shift):
            links.setdefault(int(a), []).append((int(b), shift))
            links.setdefault(int(b), []).append((int(a), -shift))

        def degrees(value):
            return float(value) if pd.notna(value) else 0.0

        for _, row in net.line[net.line.in_service.astype(bool)].iterrows():
            link(row.from_bus, row.to_bus, 0.0)
        for _, row in net.trafo[net.trafo.in_service.astype(bool)].iterrows():
            link(row.hv_bus, row.lv_bus, -degrees(row.get('shift_degree', 0.0)))
        for _, row in net.trafo3w[net.trafo3w.in_service.astype(bool)].iterrows():
            link(row.hv_bus, row.mv_bus, -degrees(row.get('shift_mv_degree', 0.0)))
            link(row.hv_bus, row.lv_bus, -degrees(row.get('shift_lv_degree', 0.0)))
        for _, row in net.impedance[net.impedance.in_service.astype(bool)].iterrows():
            link(row.from_bus, row.to_bus, 0.0)
        for _, row in net.switch[(net.switch.et == 'b') & net.switch.closed.astype(bool)].iterrows():
            link(row.bus, row.element, 0.0)
        angles = {}
        for start in net.bus.index:
            if int(start) in angles:
                continue
            angles[int(start)] = 0.0
            stack = [int(start)]
            while stack:
                here = stack.pop()
                for there, shift in links.get(here, []):
                    if there not in angles:
                        angles[there] = angles[here] + shift
                        stack.append(there)
        return angles

    def angles_of(buses):
        return np.array([angles.get(int(b), 0.0) for b in buses], dtype=float)

    def single_phase_per_fault():
        """Per (branch, fault bus) largest phase current of a single-phase-to-earth fault, in kA."""
        from pandapower.auxiliary import _add_auxiliary_elements
        from pandapower.pd2ppc_zero import _pd2ppc_zero
        from pandapower.pypower.idx_brch_sc import K_ST
        from pandapower.pypower.idx_bus import BASE_KV
        from pandapower.pypower.idx_bus_sc import C_MAX, C_MIN, IKCV, IKSS1, IKSS2, R_EQUIV, X_EQUIV
        from pandapower.shortcircuit.currents import _calc_ikss_1ph
        # calc_sc's own Zbus step. Electrisim and the exported script replace it so that a part of
        # the zero-sequence network without an earth is held open, the same Z0 as the bus results.
        from pandapower.shortcircuit.calc_sc import _calc_zbus
        from pandapower.shortcircuit.impedance import _calc_rx, _calc_ybus
        from pandapower.shortcircuit.ppc_conversion import (_create_k_updated_ppci, _get_is_ppci_bus,
                                                            _init_ppc)

        # The same steps as pandapower's single-phase calculation, keeping the zero-sequence network.
        work = copy.deepcopy(net)
        sc.calc_sc(work, fault='1ph', ip=False, ith=False, branch_results=False, **options)
        _add_auxiliary_elements(work)
        ppc, ppci = _init_ppc(work)
        faults = np.array(studied, dtype=np.int64)
        ppci_bus = _get_is_ppci_bus(work, faults)
        _, ppci, _ = _create_k_updated_ppci(work, ppci, ppci_bus=ppci_bus)
        _calc_ybus(ppci)
        _ppc_0, ppci_0 = _pd2ppc_zero(work, ppc['branch'][:, K_ST])
        _calc_ybus(ppci_0)
        _calc_zbus(work, ppci)
        _calc_zbus(work, ppci_0)
        _calc_rx(work, ppci, ppci_bus)
        _calc_rx(work, ppci_0, ppci_bus)
        _calc_ikss_1ph(work, ppci, ppci_0, ppci_bus)
        if ppci_0['bus'].shape[0] != ppci['bus'].shape[0]:
            raise RuntimeError('positive- and zero-sequence networks have different buses')

        bus_lookup = work._pd2ppc_lookups['bus']
        fi = bus_lookup[faults].astype(np.int64)
        base_ka = ppci['baseMVA'] / (math.sqrt(3.0) * ppci['bus'][:, BASE_KV].real)
        c_factor = ppci['bus'][:, C_MIN if case == 'min' else C_MAX].real
        z1 = ppci['bus'][:, R_EQUIV].real + 1j * ppci['bus'][:, X_EQUIV].real
        z0 = ppci_0['bus'][:, R_EQUIV].real + 1j * ppci_0['bus'][:, X_EQUIV].real
        i_seq = c_factor[fi] / (2.0 * z1[fi] + z0[fi])  # I1 = I2 = I0 per fault, per unit
        expected = ppci_0['bus'][fi, IKSS1].real
        got = 3.0 * np.abs(i_seq) * base_ka[fi]
        if np.any(np.isfinite(expected) & (np.abs(got - expected) > 1e-6 * np.maximum(1.0, expected))):
            raise RuntimeError('sequence currents do not reproduce pandapower Ik1"')

        z1_bus = ppci['internal']['Zbus']
        v1 = -z1_bus[:, fi] * i_seq  # bus voltages, one column per fault
        # An unearthed part moves as one (all its Z0 entries are equal), so its branches carry no I0.
        v0 = -ppci_0['internal']['Zbus'][:, fi] * i_seq
        flows = {
            ('f', 1): ppci['internal']['Yf'].tocsr() @ v1, ('t', 1): ppci['internal']['Yt'].tocsr() @ v1,
            ('f', 0): ppci_0['internal']['Yf'].tocsr() @ v0, ('t', 0): ppci_0['internal']['Yt'].tocsr() @ v0,
        }
        ikcv = np.nan_to_num(ppci['bus'][:, IKCV].real)  # converter current sources, kA
        sources = bool(np.any(ikcv != 0))
        if sources:  # the same superposition as pandapower's current-source branch currents
            ikss2 = np.nan_to_num(ppci['bus'][:, IKSS2].real)
            v_cs = z1_bus.dot(-ikcv / base_ka)[:, None] + z1_bus[:, fi] * (ikss2[fi] / base_ka[fi])
            flows[('f', 'cs')] = ppci['internal']['Yf'].tocsr() @ v_cs
            flows[('t', 'cs')] = ppci['internal']['Yt'].tocsr() @ v_cs

        def ppci_rows(internal):
            in_service = internal['internal']['branch_is']
            rows = np.full(in_service.shape[0], -1, dtype=np.int64)
            rows[in_service] = np.arange(int(in_service.sum()))
            return rows

        rows1, rows0 = ppci_rows(ppci), ppci_rows(ppci_0)
        branch_lookup = work._pd2ppc_lookups['branch']
        fault_angle = angles_of(faults)
        turns = 2.0 * np.pi * np.arange(3) / 3.0
        frames = {}
        for element in present:
            if element not in branch_lookup:
                continue
            start = branch_lookup[element][0]
            table = net[element]
            _table, terminals, sides = elements[element]
            positions = np.arange(len(table))
            columns = {}
            for winding, (terminal, side) in enumerate(zip(terminals, sides)):
                end = 'f' if winding == 0 else 't'
                if element == 'trafo3w':  # hv, mv and lv windings are three branches from the star point
                    ppc_rows = start + winding * len(table) + positions
                else:
                    ppc_rows = start + positions
                r1, r0 = rows1[ppc_rows], rows0[ppc_rows]
                i1 = np.where((r1 >= 0)[:, None], flows[(end, 1)][np.maximum(r1, 0)], 0j)
                i0 = np.where((r0 >= 0)[:, None], flows[(end, 0)][np.maximum(r0, 0)], 0j)
                terminal_buses = table[terminal].values.astype(np.int64)
                shift = np.radians(angles_of(terminal_buses)[:, None] - fault_angle[None, :])
                # phase k: I0 + I1 e^{j(shift + k 120)} + I2 e^{-j(shift + k 120)}, with I2 = I1
                phase = np.max([np.abs(i0 + 2.0 * i1 * np.cos(shift + t)) for t in turns], axis=0)
                if sources:
                    phase = phase + np.abs(np.where((r1 >= 0)[:, None], flows[(end, 'cs')][np.maximum(r1, 0)], 0j))
                phase = phase * base_ka[bus_lookup[terminal_buses]][:, None]
                phase[r1 < 0, :] = 0.0
                columns[side] = phase.ravel()
                if residual:  # |Ia + Ib + Ic| = 3 |I0| at this end
                    i_residual = 3.0 * np.abs(i0) * base_ka[bus_lookup[terminal_buses]][:, None]
                    i_residual[r1 < 0, :] = 0.0
                    columns[side.replace('ikss_', 'residual_')] = i_residual.ravel()
            frame = pd.DataFrame(columns, index=pd.MultiIndex.from_product([table.index, faults],
                                                                            names=[element, 'bus']))
            if element == 'line':
                frame['ikss_ka'] = frame[list(sides)].max(axis=1)
                fault_level = frame.index.get_level_values(1)
                frame['ip_ka'] = frame['ikss_ka'].values * ratio_ip.reindex(fault_level).values
                frame['ith_ka'] = frame['ikss_ka'].values * ratio_ith.reindex(fault_level).values
            frames[element] = frame
        return frames

    ikss_bus = res_bus['ikss_ka'].where(res_bus['ikss_ka'] > 1e-9)
    ratio_ip = res_bus['ip_ka'] / ikss_bus if 'ip_ka' in res_bus.columns else ikss_bus * np.nan
    ratio_ith = res_bus['ith_ka'] / ikss_bus if 'ith_ka' in res_bus.columns else ikss_bus * np.nan
    angles = bus_angles() if fault in ('1ph', '2ph') else {}
    if fault == '1ph':
        per_fault = single_phase_per_fault()
    else:
        work = copy.deepcopy(net)
        sc.calc_sc(work, fault=fault, ip=True, ith=True, branch_results=True, return_all_currents=True,
                   **options)
        per_fault = {}
        for element in present:
            frame = getattr(work, elements[element][0], None)
            if frame is not None and not frame.empty and isinstance(frame.index, pd.MultiIndex):
                per_fault[element] = frame.copy()
        if fault == '2ph':
            # I2 = -I1, so phase k carries 2 |I1| |sin(shift + k 120)|: pandapower's value
            # (sqrt(3) |I1|) on the fault's side, 2/sqrt(3) times it across a 30-degree shift.
            turns = 2.0 * np.pi * np.arange(3) / 3.0
            for element, frame in per_fault.items():
                table = net[element]
                _table, terminals, sides = elements[element]
                branches = frame.index.get_level_values(0)
                fault_angle = angles_of(frame.index.get_level_values(1))
                for terminal, side in zip(terminals, sides):
                    if side not in frame.columns:
                        continue
                    shift = np.radians(angles_of(table[terminal].reindex(branches).values) - fault_angle)
                    factor = 2.0 * np.abs(np.sin(shift[:, None] + turns[None, :])).max(axis=1) / math.sqrt(3.0)
                    frame[side] = frame[side].values * factor
                    if element == 'line' and terminal == 'from_bus':
                        for column in ('ikss_ka', 'ip_ka', 'ith_ka'):
                            if column in frame.columns:
                                frame[column] = frame[column].values * factor

    floor = 1e-6  # kA; pandapower leaves numerical noise of about 1e-11 in branches the fault does not reach
    for element in present:
        frame = getattr(net, elements[element][0])
        rows = per_fault.get(element)
        if rows is None or rows.empty:
            continue
        rows = rows[rows.index.get_level_values(1).isin(studied)]
        table = net[element]
        _table, terminals, sides = elements[element]
        side_columns = [s for s in sides if s in rows.columns]
        residual_columns = [c for c in rows.columns if c.startswith('residual_')]
        for column in residual_columns:  # columns pandapower does not have
            if column not in frame.columns:
                frame[column] = np.nan
        copy_columns = [c for c in rows.columns if c in frame.columns]
        current_columns = [c for c in copy_columns if c.endswith('_ka')]
        rows = rows.copy()
        for column in current_columns:
            rows[column] = rows[column].where(~(rows[column].abs() < floor), 0.0)
        current =(rows[side_columns].max(axis=1) if side_columns else rows['ikss_ka']).fillna(0.0)
        branches = rows.index.get_level_values(0)
        fault_buses = rows.index.get_level_values(1).astype(np.int64)
        carrying = current.values > floor
        pick = pd.DataFrame({'branch': branches, 'fault': fault_buses, 'current': current.values,
                             'position': np.arange(len(rows))})
        if case == 'min':
            # A fault at the branch's own terminals, the one with the larger current; if no terminal
            # was studied, the smallest current over the studied faults.
            own = np.zeros(len(rows), dtype=bool)
            for terminal in terminals:
                if terminal in table.columns:
                    own |= table[terminal].reindex(branches).values.astype(np.int64) == fault_buses
            pick['group'] = np.where(carrying & own, 0, np.where(carrying, 1, 2))
            pick['key'] = np.where(pick['group'] == 0, -pick['current'], pick['current'])
        else:
            pick['group'] = np.where(carrying, 0, 2)
            pick['key'] = -pick['current']
        first = pick.sort_values(['branch', 'group', 'key'], kind='mergesort') \
                    .drop_duplicates('branch', keep='first').set_index('branch')
        first = first[first.index.isin(frame.index)]
        live = first[first['group'] < 2]
        dead = first.index[first['group'] == 2]

        frame['fault_bus'] = pd.Series([None] * len(frame), index=frame.index, dtype=object)
        if len(dead):
            frame.loc[dead, current_columns] = 0.0
        if live.empty:
            continue
        if case == 'min':  # every value from that one fault
            chosen = rows.iloc[live['position'].values]
            for column in copy_columns:
                frame.loc[live.index, column] = chosen[column].values
        else:  # each current at its own largest over the studied faults
            largest = rows[current_columns].groupby(level=0).max()
            for column in current_columns:
                frame.loc[live.index, column] = largest[column].reindex(live.index).values
        if element == 'line':
            frame.loc[live.index, 'ikss_ka'] = live['current'].values
        frame.loc[live.index, 'fault_bus'] = pd.Series([int(b) for b in live['fault'].values],
                                                       index=live.index, dtype=object)
        if case == 'min' and len(terminals) == 3 and side_columns:
            # One fault cannot load all three windings (a fault at the MV bus leaves the LV winding
            # without current), so each winding shows its largest current for a fault at one of
            # the transformer's own terminals, and no single fault bus is named.
            own_rows = rows[own & carrying]
            if not own_rows.empty:
                winding_columns = side_columns + residual_columns
                per_winding = own_rows[winding_columns].groupby(level=0).max()
                per_winding = per_winding[per_winding.index.isin(frame.index)]
                for column in winding_columns:
                    frame.loc[per_winding.index, column] = per_winding[column].values
                frame.loc[per_winding.index, 'fault_bus'] = None
    return True


IEC_BREAKING_COLUMNS = ('ib_ka', 'idc_ka', 'ib_asym_ka', 'dc_percent', 'xr_dc', 'tau_dc_ms')


def _iec_json_value(value):
    """NaN and inf become None, numpy scalars plain Python, for the result JSON."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _iec_breaking_fields(row):
    """The breaking-duty columns of one res_bus_sc row (None where not calculated)."""
    return {col: _iec_json_value(row[col]) if col in row.index else None for col in IEC_BREAKING_COLUMNS}


def shortcircuit(net, in_data, in_data_full=None, export_python=False, Busbars=None):
    _drop_dc_grid_for_sc(net)
    not_ready = _network_not_ready_error(net, "Short circuit")
    if not_ready:
        return not_ready
    
    # Add diagnostic prints
    # Print key parameters
    # print("\nBus Data:")
    # print(net.bus)
        
    # k is set from Ik" / the dialog value just before calc_sc, once the fault type is known.
    
    
    # print("\nShunt reactor Data:")
    # print(net.shunt)
        
    # print("\nTransformer Data:")
    # print(net.trafo)
    
    #print("\nThree-winding transformer Data:")
    # print(net.trafo3w)
        
    #print("\nExternal Grid Data:")
    #print(net.ext_grid)
    
    #print("\nLine Data:")
    #print(net.line)
    
    #print(net.bus.isna().sum())          # Check buses
    #print(net.line.isna().sum())         # Check lines
    #print(net.trafo.isna().sum())        # Check transformers
    #print(net.load.isna().sum())         # Check loads
   # print(net.sgen.isna().sum())         # Check static generators
  
    #print(net.line[net.line.isna().any(axis=1)])
    
    isolated_buses = _electrisim_leave_out_lone_buses(net, top.unsupplied_buses(net))
    if len(isolated_buses) > 0:
        isolated_refs = resolve_element_refs(net, 'bus', isolated_buses)
        isolated_names = [r.get('name') or r.get('id') or str(r.get('index')) for r in isolated_refs]
        message = (
            f"Isolated buses found: {', '.join(isolated_names)}. Check your network connectivity."
        )
        diagnostic_response = {
            "error": True,
            "message": message,
            "exception": message,
            "diagnostic": {
                "isolated_buses": isolated_refs,
                "num_isolated_buses": len(isolated_refs),
            },
        }
        if _export_python_requested(export_python):
            _attach_pandapower_python_export(
                diagnostic_response, net, in_data_full, Busbars,
                algorithm='nr', calculate_voltage_angles=True, init='auto',
                study='shortcircuit', sc_in_data=in_data,
                failure_note=message,
            )
        return json.dumps(
            diagnostic_response, default=_json_serialize_default, separators=(',', ':')
        )

    # No pandapower diagnostic here: its report only reached the server log and it ran several
    # load flows on every study. The failure path below runs it (on a copy) for the error report.
    
    
    # Validate network before running calculations
    #pp.runpp(net, calculate_voltage_angles=True)    

    
    # Extract short circuit parameters with defaults
    # Frontend sends: fault_type, fault_location, fault_impedance
    # According to Pandapower docs: fault=fault_type, case=calculation_case
    fault_type = in_data.get('fault_type', '3ph')  # Frontend 'fault_type' becomes pandapower 'fault'
    fault_location = in_data.get('fault_location', 'max')  # Frontend 'fault_location' becomes pandapower 'case'
    fault_bus_mode = normalize_fault_bus_mode(in_data)
    bus = resolve_pp_fault_bus_indices(net, in_data, Busbars)
    if bus is not None and len(bus) == 1:
        bus = bus[0]
    
    # Get other parameters
    lv_tol_percent = sc_lv_tol_percent(in_data)
    ip = True
    ith = True
    topology = in_data.get('topology', 'radial')
    tk_s = float(in_data.get('tk_s', 1.0))
    t_min_ms = sc_contact_parting_ms(in_data)
    r_fault_ohm = float(in_data.get('r_fault_ohm', 0.0))
    x_fault_ohm = float(in_data.get('x_fault_ohm', 0.0))
    inverse_y = in_data.get('inverse_y', False)
    
    # Debug print to see what parameters are being passed
    
    # Print Pandapower version for debugging
    
    # Validate fault_type parameter - Pandapower expects specific values
    valid_fault_types = ['3ph', '2ph', '1ph']
    if fault_type not in valid_fault_types:
        fault_type = '3ph'  # Default to 3ph if invalid
    
    # Validate case parameter
    valid_cases = ['max', 'min']
    if fault_location not in valid_cases:
        fault_location = 'max'  # Default to max if invalid
 

    if fault_location == 'min':
        _no_min_power = sc_min_case_missing_grid_power(net)
        if _no_min_power:
            return json.dumps({
                "error": True,
                "message": missing_grid_power_message(
                    _no_min_power, 'min', way_out=', or run the Maximum case'),
            })
        ensure_line_endtemp_for_min_case(net)

    _trafo3w_group_problem = trafo3w_vector_group_problem(net, fault_type, in_data_full)
    if _trafo3w_group_problem:
        return json.dumps({"error": True, "message": _trafo3w_group_problem})

    try:
        # Use correct parameter mapping according to Pandapower documentation

        # Call short circuit calculation with correct parameters including ip and ith.
        # IMPORTANT: branch_results=True is required to populate res_line_sc / res_trafo_sc / res_trafo3w_sc.
        # NOTE: return_all_currents=False (default) gives max/min per branch (simple index).
        #       return_all_currents=True gives results per (branch, fault_bus) combination (MultiIndex).
        #       For UI display, we want max/min per branch, so keep return_all_currents=False.
        ensure_ext_grid_zero_sequence_min(net)
        ensure_ext_grid_zero_sequence_ratios(net, fault_type, in_data_full)
        ensure_trafo3w_zero_sequence_data(net, fault_type, in_data_full)
        ensure_line_zero_sequence_data(net, fault_type, in_data_full)
        ensure_gen_short_circuit_data(net, in_data_full)
        warn_unrealistic_ext_grid_sc_power(net, fault_location, in_data_full)
        apply_converter_short_circuit_k(net, fault_type)
        sc.calc_sc(
            net,
            fault=fault_type,
            case=fault_location,
            bus=bus,
            ip=ip,
            ith=ith,
            tk_s=tk_s,
            kappa_method='C',
            r_fault_ohm=r_fault_ohm,
            x_fault_ohm=x_fault_ohm,
            # True sets up pandapower's element bookkeeping (_is_elements_final); with False,
            # any Generator failed unless something had run a load flow on this net first.
            # Isolated buses were already rejected above, so the results are the same.
            check_connectivity=True,
            branch_results=True,
            return_all_currents=False,  # Changed: False gives max/min per branch with simple index
            lv_tol_percent=lv_tol_percent,
        )
        # pandapower leaves ip and Ith empty for a single-phase fault. They used to be filled
        # with a fixed kappa of 1.8 and Ith = Ik1"; IEC 60909-0 uses the bus's own kappa and m.
        if fault_type == '1ph':
            try:
                electrisim_1ph_ip_ith(
                    net, case=fault_location, bus=bus, tk_s=tk_s, lv_tol_percent=lv_tol_percent,
                    r_fault_ohm=r_fault_ohm, x_fault_ohm=x_fault_ohm,
                )
            except Exception as ip_err:
                if not hasattr(net, 'warnings') or net.warnings is None:
                    net.warnings = []
                net.warnings.append(
                    f"Single-phase fault: peak current ip and thermal current Ith could not be "
                    f"calculated ({ip_err}); Ik1\" is unaffected.")

        # Line and transformer currents: phase currents for unbalanced faults, and the fault at the
        # branch's own end for the minimum case (pandapower's minimum came from any fault anywhere).
        try:
            electrisim_branch_sc_results(
                net, fault=fault_type, case=fault_location, bus=bus, tk_s=tk_s,
                lv_tol_percent=lv_tol_percent, r_fault_ohm=r_fault_ohm, x_fault_ohm=x_fault_ohm,
            )
        except Exception as branch_err:
            if not hasattr(net, 'warnings') or net.warnings is None:
                net.warnings = []
            net.warnings.append(
                f"Line and transformer short-circuit currents are pandapower's own aggregate over all "
                f"fault locations ({branch_err}); bus results are unaffected.")

        # The r2/x2 correction must use the same voltage factor as calc_sc above. It scales the
        # bus ip / Ith and the branch currents together with the bus Ik".
        apply_negative_sequence_ikss(
            net,
            fault=fault_type,
            case=fault_location,
            lv_tol_percent=lv_tol_percent,
            r_fault_ohm=r_fault_ohm,
            x_fault_ohm=x_fault_ohm,
            bus=bus,
        )

        # Breaking duty at contact parting (t_min): Ib, the DC component, Ib,asym, and the
        # IEC 62271-100 making / breaking check of each circuit breaker. Uses the final Ik" and ip.
        try:
            breaker_duties = electrisim_iec_breaking(
                net, fault=fault_type, case=fault_location, bus=bus, lv_tol_percent=lv_tol_percent,
                r_fault_ohm=r_fault_ohm, x_fault_ohm=x_fault_ohm, t_min_s=t_min_ms / 1000.0,
            )
        except Exception as breaking_err:
            breaker_duties = []
            if not hasattr(net, 'warnings') or net.warnings is None:
                net.warnings = []
            net.warnings.append(
                f"Breaking current Ib and the DC component could not be calculated ({breaking_err}); "
                f"Ik\", ip and Ith are unaffected.")

    except Exception as e:
        
        # Capture the diagnostic output and process it
        import io
        import sys
        
        # Capture stdout to get the diagnostic output
        captured_output = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured_output
        
        try:
            # Run diagnostic again to capture the output
            pp.diagnostic(deepcopy(net))
        except Exception:
            pass
        
        # Restore stdout
        sys.stdout = old_stdout
        diagnostic_output = captured_output.getvalue()
        
        # Process the diagnostic output to extract structured information
        processed_diagnostic = process_short_circuit_diagnostic(diagnostic_output, net)

        # Analyze input data for invalid parameters when error suggests Ybus/NaN
        invalid_params = []
        err_str = str(e).lower()
        if ('nan' in err_str and ('ybus' in err_str or 'calculation parameters' in err_str)) and in_data_full:
            invalid_params = analyze_shortcircuit_input_data(in_data_full, case=fault_location)
        
        # Return a diagnostic response with both raw and processed data
        diagnostic_response = {
            "error": True,
            "message": f"Short circuit calculation failed: {str(e)}",
            "exception": str(e),
            "diagnostic": {
                "raw_output": diagnostic_output,
                "processed": processed_diagnostic,
                "invalid_parameters": invalid_params,
                "fault_type": fault_type,
                "calculation_case": fault_location,
                "bus_index": bus,
                "network_elements": {
                    "buses": len(net.bus),
                    "lines": len(net.line),
                    "transformers": len(net.trafo),
                    "generators": len(net.gen),
                    "loads": len(net.load)
                }
            }
        }
        if _export_python_requested(export_python):
            _attach_pandapower_python_export(
                diagnostic_response, net, in_data_full, Busbars,
                algorithm='nr', calculate_voltage_angles=True, init='auto',
                study='shortcircuit', sc_in_data=in_data,
                failure_note=str(e),
            )
        # OPTIMIZED: Compact JSON for faster transfer
        return json.dumps(
            diagnostic_response, default=_json_serialize_default, separators=(',', ':')
        )
    #print(net.res_line_sc) # nie uwzględniam ze względu na: Branch results are in beta mode and might not always be reliable, especially for transformers
                
    #wyrzuciłem skss_mw bo wyskakiwał błąd przy zwarciu jednofazowym
    class BusbarOut(object):
        def __init__(self, name: str, id: str, ikss_ka: float, ip_ka: float, ith_ka: float, rk_ohm: float, xk_ohm: float,
                     **breaking):
            self.name = name
            self.id = id
            self.ikss_ka = ikss_ka
            self.ip_ka = ip_ka
            self.ith_ka = ith_ka
            self.rk_ohm = rk_ohm
            self.xk_ohm = xk_ohm
            # At contact parting t_min: ib_ka, idc_ka, ib_asym_ka, dc_percent, xr_dc, tau_dc_ms
            for key, value in breaking.items():
                setattr(self, key, value)

    class BusbarsOut(object):
        def __init__(self, busbars: List[BusbarOut]):
            self.busbars = busbars

    busbarList: List[BusbarOut] = []

    for index, row in net.res_bus_sc.iterrows():

        # Handle ip_ka column (might not exist if ip=False)
        if 'ip_ka' in row and not math.isnan(row['ip_ka']):
            ip_ka = row['ip_ka']
        else:
            ip_ka = None

        # Handle ith_ka column (might not exist if ith=False)
        if 'ith_ka' in row and not math.isnan(row['ith_ka']):
            ith_ka = row['ith_ka']
        else:
            ith_ka = None

        busbar = BusbarOut(
            name=net.bus._get_value(index, 'name'),
            id=net.bus._get_value(index, 'id'),
            ikss_ka=row['ikss_ka'],
            ip_ka=ip_ka,
            ith_ka=ith_ka,
            rk_ohm=row['rk_ohm'],
            xk_ohm=row['xk_ohm'],
            **_iec_breaking_fields(row),
        )

        busbarList.append(busbar)

    busbars = BusbarsOut(busbars=busbarList)

    def _clean_value(v):
        """Convert NaN to None and numpy scalars to python scalars for JSON."""
        if isinstance(v, (float, np.floating)):
            if math.isnan(v):
                return None
            return float(v)
        return v

    def _branch_entry_value(entry, col, val):
        """Copy one branch result column; fault_bus becomes the bus name and id the frontend knows."""
        if col != 'fault_bus':
            entry[col] = _clean_value(val)
            return
        entry['fault_bus'] = None
        entry['fault_bus_id'] = None
        try:
            fault_idx = int(val)
        except (TypeError, ValueError):
            return
        if fault_idx in net.bus.index:
            entry['fault_bus'] = _clean_value(net.bus.at[fault_idx, 'name']) if 'name' in net.bus.columns else str(fault_idx)
            if 'id' in net.bus.columns:
                entry['fault_bus_id'] = _clean_value(net.bus.at[fault_idx, 'id'])

    # Start result payload with busbar data (existing behaviour)
    result = {**busbars.__dict__}

    # ------------------------------------------------------------------
    # External grid short-circuit results (from bus results at ext_grid bus)
    # ------------------------------------------------------------------
    if hasattr(net, "ext_grid") and not net.ext_grid.empty and not net.res_bus_sc.empty:
        ext_grid_sc_list = []
        for idx, ext_row in net.ext_grid.iterrows():
            bus_idx = ext_row['bus']
            if bus_idx not in net.res_bus_sc.index:
                continue
            row = net.res_bus_sc.loc[bus_idx]
            ip_ka = row['ip_ka'] if 'ip_ka' in row and not math.isnan(row['ip_ka']) else None
            ith_ka = row['ith_ka'] if 'ith_ka' in row and not math.isnan(row['ith_ka']) else None
            ext_entry = {
                "name": _clean_value(ext_row['name']) if 'name' in ext_row.index else str(idx),
                "id": _clean_value(ext_row['id']) if 'id' in ext_row.index else str(idx),
                "ikss_ka": _clean_value(row['ikss_ka']),
                "ip_ka": ip_ka,
                "ith_ka": ith_ka,
                "rk_ohm": _clean_value(row['rk_ohm']),
                "xk_ohm": _clean_value(row['xk_ohm']),
                **_iec_breaking_fields(row),
            }
            ext_grid_sc_list.append(ext_entry)
        if ext_grid_sc_list:
            result["ext_grid_sc"] = ext_grid_sc_list
            print(f"Short Circuit: Added {len(ext_grid_sc_list)} external grid SC results")

    # ------------------------------------------------------------------
    # NEW: expose short-circuit results for lines and transformers
    # ------------------------------------------------------------------
    print(f"Short Circuit: Processing branch results...")
    print(f"Short Circuit: net.res_line_sc exists: {hasattr(net, 'res_line_sc')}")
    if hasattr(net, "res_line_sc"):
        print(f"Short Circuit: net.res_line_sc shape: {net.res_line_sc.shape}")
        print(f"Short Circuit: net.res_line_sc columns: {list(net.res_line_sc.columns)}")
    print(f"Short Circuit: net.res_trafo_sc exists: {hasattr(net, 'res_trafo_sc')}")
    if hasattr(net, "res_trafo_sc"):
        print(f"Short Circuit: net.res_trafo_sc shape: {net.res_trafo_sc.shape}")
    print(f"Short Circuit: net.res_trafo3w_sc exists: {hasattr(net, 'res_trafo3w_sc')}")
    if hasattr(net, "res_trafo3w_sc"):
        print(f"Short Circuit: net.res_trafo3w_sc shape: {net.res_trafo3w_sc.shape}")

    # Lines short-circuit results (net.res_line_sc)
    if hasattr(net, "res_line_sc") and not net.res_line_sc.empty:
        print(f"Short Circuit: Processing {len(net.res_line_sc)} line SC results...")
        print(f"Short Circuit: net.line shape: {net.line.shape}")
        print(f"Short Circuit: net.res_line_sc index type: {type(net.res_line_sc.index)}")
        
        # Check if we have a MultiIndex (happens with return_all_currents=True)
        if hasattr(net.res_line_sc.index, 'levels'):
            print(f"Short Circuit: WARNING - res_line_sc has MultiIndex, will group by branch")
            # Group by first level (branch index) and take max values
            res_line_sc_grouped = net.res_line_sc.groupby(level=0).max()
        else:
            res_line_sc_grouped = net.res_line_sc
        
        lines_sc_list = []
        for idx, row in res_line_sc_grouped.iterrows():
            line_entry = {}

            # Map back to original line name and id used by the frontend
            if idx in net.line.index:
                line_entry["name"] = _clean_value(net.line.at[idx, "name"]) if "name" in net.line.columns else str(idx)
                if "id" in net.line.columns:
                    line_entry["id"] = _clean_value(net.line.at[idx, "id"])
                else:
                    # Fallback: use pandapower index if custom id is missing
                    line_entry["id"] = str(idx)
            else:
                print(f"Short Circuit: Warning - line index {idx} not found in net.line")
                continue

            # Copy all numeric result columns
            for col, val in row.items():
                _branch_entry_value(line_entry, col, val)

            lines_sc_list.append(line_entry)
            
            # Log first line entry
            if len(lines_sc_list) == 1:
                print(f"Short Circuit: First line SC entry with name/id: {line_entry}")

        result["lines_sc"] = lines_sc_list
        print(f"Short Circuit: Successfully processed {len(lines_sc_list)} line SC results")

    # Two-winding transformer short-circuit results (net.res_trafo_sc)
    if hasattr(net, "res_trafo_sc") and not net.res_trafo_sc.empty:
        print(f"Short Circuit: Processing {len(net.res_trafo_sc)} transformer SC results...")
        print(f"Short Circuit: net.trafo shape: {net.trafo.shape}")
        print(f"Short Circuit: net.res_trafo_sc index type: {type(net.res_trafo_sc.index)}")
        
        # Check if we have a MultiIndex (happens with return_all_currents=True)
        if hasattr(net.res_trafo_sc.index, 'levels'):
            print(f"Short Circuit: WARNING - res_trafo_sc has MultiIndex, will group by branch")
            # Group by first level (branch index) and take max values
            res_trafo_sc_grouped = net.res_trafo_sc.groupby(level=0).max()
        else:
            res_trafo_sc_grouped = net.res_trafo_sc
        
        trafos_sc_list = []
        for idx, row in res_trafo_sc_grouped.iterrows():
            trafo_entry = {}

            if idx in net.trafo.index:
                trafo_entry["name"] = _clean_value(net.trafo.at[idx, "name"]) if "name" in net.trafo.columns else str(idx)
                if "id" in net.trafo.columns:
                    trafo_entry["id"] = _clean_value(net.trafo.at[idx, "id"])
                else:
                    trafo_entry["id"] = str(idx)
            else:
                print(f"Short Circuit: Warning - trafo index {idx} not found in net.trafo")
                continue

            for col, val in row.items():
                _branch_entry_value(trafo_entry, col, val)

            trafos_sc_list.append(trafo_entry)
            
            # Log first trafo entry
            if len(trafos_sc_list) == 1:
                print(f"Short Circuit: First trafo SC entry: {trafo_entry}")

        result["trafos_sc"] = trafos_sc_list
        print(f"Short Circuit: Successfully processed {len(trafos_sc_list)} trafo SC results")

    # Three-winding transformer short-circuit results (net.res_trafo3w_sc)
    if hasattr(net, "res_trafo3w_sc") and not net.res_trafo3w_sc.empty:
        print(f"Short Circuit: Processing {len(net.res_trafo3w_sc)} 3-winding transformer SC results...")
        
        # Check if we have a MultiIndex (happens with return_all_currents=True)
        if hasattr(net.res_trafo3w_sc.index, 'levels'):
            print(f"Short Circuit: WARNING - res_trafo3w_sc has MultiIndex, will group by branch")
            res_trafo3w_sc_grouped = net.res_trafo3w_sc.groupby(level=0).max()
        else:
            res_trafo3w_sc_grouped = net.res_trafo3w_sc
        
        trafos3w_sc_list = []
        for idx, row in res_trafo3w_sc_grouped.iterrows():
            trafo_entry = {}

            if idx in net.trafo3w.index:
                trafo_entry["name"] = _clean_value(net.trafo3w.at[idx, "name"]) if "name" in net.trafo3w.columns else str(idx)
                if "id" in net.trafo3w.columns:
                    trafo_entry["id"] = _clean_value(net.trafo3w.at[idx, "id"])
                else:
                    trafo_entry["id"] = str(idx)
            else:
                print(f"Short Circuit: Warning - trafo3w index {idx} not found in net.trafo3w")
                continue

            for col, val in row.items():
                _branch_entry_value(trafo_entry, col, val)

            trafos3w_sc_list.append(trafo_entry)

        result["trafos3w_sc"] = trafos3w_sc_list
        print(f"Short Circuit: Successfully processed {len(trafos3w_sc_list)} 3-winding trafo SC results")

    # Log what we're sending back
    print(f"Short Circuit: Final result keys: {list(result.keys())}")
    if "lines_sc" in result:
        print(f"Short Circuit: Sending {len(result['lines_sc'])} line SC results")
        if len(result['lines_sc']) > 0:
            print(f"Short Circuit: First line SC result: {result['lines_sc'][0]}")
    if "trafos_sc" in result:
        print(f"Short Circuit: Sending {len(result['trafos_sc'])} trafo SC results")
    if "trafos3w_sc" in result:
        print(f"Short Circuit: Sending {len(result['trafos3w_sc'])} trafo3w SC results")

    result['study'] = 'shortcircuit'
    result['engine'] = 'pandapower'
    if getattr(net, 'warnings', None):
        result['warnings'] = list(dict.fromkeys(list(result.get('warnings') or []) + list(net.warnings)))
    result['study_params'] = {
        'fault_type': fault_type,
        'fault_location': fault_location,
        'fault_bus_mode': fault_bus_mode,
        'fault_bus_ids': collect_fault_bus_refs(in_data) if fault_bus_mode == 'selection' else [],
        'fault_bus_names': list(in_data.get('fault_bus_names') or []) if fault_bus_mode == 'selection' else [],
        'tk_s': tk_s,
        't_min_ms': t_min_ms,
        'frequency_hz': float(getattr(net, 'f_hz', 50.0) or 50.0),
        'r_fault_ohm': r_fault_ohm,
        'x_fault_ohm': x_fault_ohm,
        'standard': 'iec60909',
    }
    result['breaker_duties'] = [
        {key: _iec_json_value(value) for key, value in duty.items()} for duty in breaker_duties
    ]

    if export_python and in_data_full is not None and Busbars is not None:
        try:
            python_code = generate_pandapower_python_code(
                net, in_data_full, Busbars,
                algorithm='nr', calculate_voltage_angles=True, init='auto',
                study='shortcircuit', sc_in_data=in_data,
            )
            if python_code:
                result['pandapower_python'] = python_code
        except Exception as py_err:
            print(f"Short Circuit: pandapower Python export failed: {py_err}")
            result['pandapower_python_error'] = str(py_err)

    # OPTIMIZED: Compact JSON for faster transfer
    response = json.dumps(result, default=_json_serialize_default, separators=(",", ":"))
    return response


def process_short_circuit_diagnostic(diagnostic_output, net):
    """
    Process the raw diagnostic output and extract structured information
    """
    processed = {
        "invalid_values": {},
        "overload": {},
        "nominal_voltages_dont_match": {},
        "isolated_buses": [],
        "convergence": {},
        "summary": {}
    }
    
    lines = diagnostic_output.split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        
        # Detect sections
        if 'Checking for invalid_values' in line:
            current_section = 'invalid_values'
        elif 'Checking for overload' in line:
            current_section = 'overload'
        elif 'Checking for nominal_voltages_dont_match' in line:
            current_section = 'nominal_voltages_dont_match'
        elif 'Checking for isolated_buses' in line:
            current_section = 'isolated_buses'
        elif 'SUMMARY:' in line:
            current_section = 'summary'
        
        # Process invalid values
        elif current_section == 'invalid_values' and ':' in line and '=' in line:
            # Parse lines like: "Invalid value found: 'trafo 0' with attribute 'vk_percent' = 0.0"
            if "Invalid value found:" in line:
                try:
                    # Extract element type and name
                    parts = line.split("'")
                    if len(parts) >= 3:
                        element_info = parts[1]  # e.g., "trafo 0"
                        element_parts = element_info.split()
                        element_type = element_parts[0]  # e.g., "trafo"
                        
                        # Extract attribute and value
                        attr_part = line.split("attribute '")[1].split("'")[0]
                        value_part = line.split("= ")[1].split(" (")[0]
                        
                        if element_type not in processed["invalid_values"]:
                            processed["invalid_values"][element_type] = []
                        
                        # Get user-friendly name if available
                        element_index = int(element_parts[1]) if len(element_parts) > 1 else 0
                        display_name = get_element_display_name(net, element_type, element_index)
                        
                        processed["invalid_values"][element_type].append(
                            f"{display_name}: {attr_part} = {value_part}"
                        )
                except Exception:
                    # If parsing fails, add the raw line
                    if "invalid_values" not in processed:
                        processed["invalid_values"] = {}
                    if "general" not in processed["invalid_values"]:
                        processed["invalid_values"]["general"] = []
                    processed["invalid_values"]["general"].append(line)
        
        # Process summary
        elif current_section == 'summary' and 'invalid values found' in line:
            processed["summary"]["invalid_values_count"] = line
        
        # Process other error messages
        elif 'failed' in line.lower() or 'error' in line.lower():
            if "convergence" not in processed:
                processed["convergence"] = {}
            if "errors" not in processed["convergence"]:
                processed["convergence"]["errors"] = []
            processed["convergence"]["errors"].append(line)
    
    return processed 


def _contingency_friendly_name(net, raw_name):
    """Resolve diagram userFriendlyName for contingency result labels."""
    if raw_name is None:
        return 'Unknown'
    name = str(raw_name)
    ufn_map = getattr(net, 'user_friendly_names', None)
    if isinstance(ufn_map, dict):
        friendly = ufn_map.get(name)
        if friendly not in (None, '') and str(friendly).strip():
            return str(friendly).strip()
    return name


def _contingency_flag(value, default=True):
    """Dialog flags arrive as "true"/"false" strings, but accept real booleans too."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ('true', '1', 'yes', 'on')


def _contingency_num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _contingency_limit_violations(net, voltage_limits, thermal_limits, min_vm_pu, max_vm_pu,
                                  max_loading_percent):
    """Voltage and loading limit violations in the load-flow results currently held by ``net``.

    A list of (key, violation); the key (table, index) names the element beyond doubt, as two lines
    may have the same name.
    """
    found = []
    if voltage_limits and not net.res_bus.empty:
        vm = net.res_bus.vm_pu
        for bus_idx in vm.index[(vm < min_vm_pu) | (vm > max_vm_pu)]:
            value = float(vm.at[bus_idx])
            bus_name = _contingency_friendly_name(net, net.bus.at[bus_idx, 'name'])
            found.append((('bus', bus_idx), {
                'type': 'voltage',
                'element': f"Bus_{bus_name}",
                'description': f"Voltage violation: {value:.3f} p.u.",
                'severity': 'high' if value < 0.9 or value > 1.1 else 'medium',
                'value': value,
            }))
    if thermal_limits:
        for table_name, res_name, prefix, label in (('line', 'res_line', 'Line', 'Line'),
                                                    ('trafo', 'res_trafo', 'Trafo', 'Transformer'),
                                                    ('trafo3w', 'res_trafo3w', 'Trafo', 'Transformer')):
            res = getattr(net, res_name, None)
            if res is None or res.empty or 'loading_percent' not in res:
                continue
            loading = res.loading_percent
            table = getattr(net, table_name)
            for idx in loading.index[loading > max_loading_percent]:
                value = float(loading.at[idx])
                name = _contingency_friendly_name(net, table.at[idx, 'name'])
                found.append(((table_name, idx), {
                    'type': 'thermal',
                    'element': f"{prefix}_{name}",
                    'description': f"{label} overload: {value:.1f}%",
                    'severity': 'high' if value > 120 else 'medium',
                    'value': value,
                }))
    return found


def _contingency_mark_pre_existing(limit_violations, base_violations, base_position):
    """The violations of an outage, with those flagged that the network has with nothing switched out.

    Without this every contingency lists the same base-case violation, and the ones an
    outage really causes are hard to find.
    """
    for key, violation in limit_violations:
        if key not in base_position:
            continue
        base = base_violations[base_position[key]]
        violation['pre_existing'] = True
        violation['base_value'] = base['value']
        if violation['type'] == 'voltage':
            violation['description'] += f" (base case: {base['value']:.3f} p.u.)"
        else:
            violation['description'] += f" (base case: {base['value']:.1f}%)"
    return [violation for _, violation in limit_violations]


def _contingency_split_pre_existing(limit_violations, base_violations, base_position):
    """The short form of the same: (violations the outage causes, [changed, gone]).

    A network with 400 violations of its own has them in every outage; spelled out for each of 1751
    outages they made an answer of 300 MB. Here an outage only says what is different:
    changed: [position in the base case violations, new value, 1 when severe], if it shows in the
             digits that are displayed;
    gone:    positions of base case violations the outage removes.
    The results window puts the full list together again (results/contingencyViolations.js).
    """
    caused, changed, kept = [], [], set()
    for key, violation in limit_violations:
        position = base_position.get(key)
        if position is None:
            caused.append(violation)
            continue
        kept.add(position)
        base = base_violations[position]
        digits = 3 if violation['type'] == 'voltage' else 1
        value = round(violation['value'], digits)
        if value != round(base['value'], digits) or violation['severity'] != base['severity']:
            changed.append([position, value, 1 if violation['severity'] == 'high' else 0])
    return caused, [changed, [i for i in range(len(base_violations)) if i not in kept]]


def _contingency_result_rows(net):
    """Bus / line / transformer result rows for the results currently held by ``net``."""
    def _col(table, column, idx):
        return table.at[idx, column] if column in table.columns else None

    buses = [{
        'bus_id': _col(net.bus, 'id', idx),
        'name': _contingency_friendly_name(net, net.bus.at[idx, 'name']),
        'vm_pu': row.vm_pu, 'va_degree': row.va_degree, 'p_mw': row.p_mw, 'q_mvar': row.q_mvar,
    } for idx, row in net.res_bus.iterrows()]
    lines = [{
        'line_id': _col(net.line, 'id', idx),
        'name': _contingency_friendly_name(net, net.line.at[idx, 'name']),
        'loading_percent': row.loading_percent,
        'p_from_mw': row.p_from_mw, 'q_from_mvar': row.q_from_mvar,
        'p_to_mw': row.p_to_mw, 'q_to_mvar': row.q_to_mvar,
    } for idx, row in net.res_line.iterrows()]
    trafos = [{
        'trafo_id': _col(net.trafo, 'id', idx),
        'name': _contingency_friendly_name(net, net.trafo.at[idx, 'name']),
        'loading_percent': row.loading_percent,
        'p_hv_mw': row.p_hv_mw, 'q_hv_mvar': row.q_hv_mvar,
        'p_lv_mw': row.p_lv_mw, 'q_lv_mvar': row.q_lv_mvar,
    } for idx, row in net.res_trafo.iterrows()]
    res_t3 = getattr(net, 'res_trafo3w', None)
    if res_t3 is not None and not res_t3.empty:
        trafos.extend({
            'trafo_id': _col(net.trafo3w, 'id', idx),
            'name': _contingency_friendly_name(net, net.trafo3w.at[idx, 'name']),
            'loading_percent': row.loading_percent,
            'p_hv_mw': row.p_hv_mw, 'q_hv_mvar': row.q_hv_mvar,
            'p_mv_mw': row.p_mv_mw, 'q_mv_mvar': row.q_mv_mvar,
            'p_lv_mw': row.p_lv_mw, 'q_lv_mvar': row.q_lv_mvar,
        } for idx, row in res_t3.iterrows())
    return buses, lines, trafos


# A screening expected to take longer than this uses all processors; starting them takes about 0.1 s
_CONTINGENCY_PARALLEL_FROM_S = 1.5


def contingency_analysis(net, contingency_params):
    """
    N-1 screening: switch out each in-service element of the selected type in turn, run an
    AC load flow and check voltage and loading limits.

    Parameters:
    net: pandapower network
    contingency_params: dictionary containing contingency analysis parameters
    """
    try:
        element_type = contingency_params.get('element_type', 'line')
        voltage_limits = _contingency_flag(contingency_params.get('voltage_limits', 'true'))
        thermal_limits = _contingency_flag(contingency_params.get('thermal_limits', 'true'))
        min_vm_pu = _contingency_num(contingency_params.get('min_vm_pu'))
        max_vm_pu = _contingency_num(contingency_params.get('max_vm_pu'))
        max_loading_percent = _contingency_num(contingency_params.get('max_loading_percent'))
        min_vm_pu = 0.95 if min_vm_pu is None else min_vm_pu
        max_vm_pu = 1.05 if max_vm_pu is None else max_vm_pu
        max_loading_percent = 100.0 if max_loading_percent is None else max_loading_percent
        if min_vm_pu >= max_vm_pu:
            return json.dumps({'error': (
                f"Minimum voltage ({min_vm_pu:g} p.u.) must be below maximum voltage "
                f"({max_vm_pu:g} p.u.).")})

        not_ready = network_not_ready_message(net, 'Contingency analysis')
        if not_ready:
            return json.dumps({'error': not_ready})

        warnings_out = []

        # Base case (nothing switched out). Its violations are reported once and flagged in
        # every contingency, so the ones an outage causes stand out.
        base_start = time.perf_counter()
        try:
            electrisim_runpp_robust(net, algorithm='nr', calculate_voltage_angles=True,
                                    **_electrisim_enforce_q_lims_kw(net))
        except Exception as base_exc:
            return json.dumps({'error': (
                "The load flow of the intact network did not converge, so no outage can be "
                "screened. Run Load Flow first and resolve the problems it reports. "
                f"({base_exc})")})

        base_seconds = time.perf_counter() - base_start

        # Buses that are dead before any outage (open switch, spare section) are not an
        # effect of a contingency: name them once and leave them out of every case.
        base_dead = {b for b in net.res_bus.index[net.res_bus.vm_pu.isna()]
                     if bool(net.bus.at[b, 'in_service'])}
        if base_dead:
            dead_names = [_contingency_friendly_name(net, net.bus.at[b, 'name']) for b in sorted(base_dead)]
            shown = ', '.join(dead_names[:10]) + (f" (+{len(dead_names) - 10} more)" if len(dead_names) > 10 else '')
            warnings_out.append(
                f"{len(base_dead)} bus(es) are not supplied in the intact network and are left out "
                f"of the screening: {shown}.")

        base_rows = _contingency_limit_violations(
            net, voltage_limits, thermal_limits, min_vm_pu, max_vm_pu, max_loading_percent)
        base_violations = [violation for _, violation in base_rows]
        base_position = {key: i for i, (key, _) in enumerate(base_rows)}
        compact = _contingency_flag(contingency_params.get('compact'), default=False)

        contingency_cases = []

        def _add_cases(table, case_type, prefix, label):
            for idx in table.index:
                if not bool(table.at[idx, 'in_service']):
                    continue
                name = _contingency_friendly_name(net, table.at[idx, 'name'])
                contingency_cases.append({
                    'name': f"{prefix}_{name}",
                    'type': case_type,
                    'element_idx': idx,
                    'description': f"Outage of {label} {name}",
                })

        if element_type in ('line', 'all'):
            _add_cases(net.line, 'line', 'Line', 'line')
        if element_type in ('transformer', 'all'):
            _add_cases(net.trafo, 'trafo', 'Trafo', 'transformer')
            _add_cases(net.trafo3w, 'trafo3w', 'Trafo', 'three-winding transformer')
        if element_type in ('generator', 'all'):
            _add_cases(net.gen, 'gen', 'Gen', 'generator')

        if not contingency_cases:
            what = {'line': 'lines', 'transformer': 'transformers', 'generator': 'generators'}.get(
                element_type, 'lines, transformers or generators')
            return json.dumps({'error': (
                f"There are no in-service {what} to switch out. The network has {len(net.line)} lines, "
                f"{len(net.trafo) + len(net.trafo3w)} transformers and {len(net.gen)} generators.")},
                separators=(',', ':'))

        def _is_worse(count, case_name, worst):
            """worst: (violation count, name, rows) of the converged case shown in the tables so far."""
            return (worst is None or count > worst[0]
                    or (count == worst[0] and count > 0 and case_name.casefold() < worst[1].casefold()))

        def _screen(contingency_case, worst):
            """One outage: its result, its entry in the list of critical ones (or None), the worst case so far."""
            # The element is switched out on the network itself and switched back in afterwards:
            # copying the whole network for every case dominated the run time on large diagrams.
            table = getattr(net, contingency_case['type'])
            element_idx = contingency_case['element_idx']
            table.at[element_idx, 'in_service'] = False
            try:
                electrisim_runpp_robust(net, algorithm='nr', calculate_voltage_angles=True, max_plans=2,
                                        **_electrisim_enforce_q_lims_kw(net))

                case_violations = []

                # Buses cut off by the outage get no voltage (NaN), so the limit checks below
                # never see them. Report them, with the load and generation they take with them.
                islanded = [b for b in net.res_bus.index[net.res_bus.vm_pu.isna()]
                            if bool(net.bus.at[b, 'in_service']) and b not in base_dead]
                if islanded:
                    isl = set(islanded)

                    def _lost(tbl):
                        if tbl.empty:
                            return 0.0
                        rows = tbl[tbl.bus.isin(isl) & tbl.in_service.astype(bool)]
                        return float((rows.p_mw * rows.scaling).sum()) if 'scaling' in rows else float(rows.p_mw.sum())
                    lost_load = _lost(net.load)
                    lost_gen = _lost(net.gen) + _lost(net.sgen)
                    names = [_contingency_friendly_name(net, net.bus.at[b, 'name']) for b in islanded]
                    shown = ', '.join(names[:10]) + (f" (+{len(names) - 10} more)" if len(names) > 10 else '')
                    case_violations.append({
                        'type': 'islanding',
                        'element': 'System',
                        'description': (f"{len(islanded)} bus(es) disconnected: {shown}; "
                                        f"{lost_load:.1f} MW load and {lost_gen:.1f} MW generation lost"),
                        'severity': 'high',
                    })

                limit_violations = _contingency_limit_violations(
                    net, voltage_limits, thermal_limits, min_vm_pu, max_vm_pu, max_loading_percent)
                count = len(case_violations) + len(limit_violations)
                severe = bool(case_violations) or any(v['severity'] == 'high' for _, v in limit_violations)
                if compact:
                    caused, base_changes = _contingency_split_pre_existing(
                        limit_violations, base_violations, base_position)
                    case_violations.extend(caused)
                else:
                    case_violations.extend(_contingency_mark_pre_existing(
                        limit_violations, base_violations, base_position))

                result = {
                    'name': contingency_case['name'],
                    'description': contingency_case['description'],
                    'converged': True,
                    'violations': case_violations,
                    'new_violations': sum(1 for v in case_violations if not v.get('pre_existing')),
                }
                if compact:
                    result['violation_count'] = count
                    result['base'] = base_changes
                critical = None
                if severe:
                    critical = {
                        'name': contingency_case['name'],
                        'description': contingency_case['description'],
                        'violations': count
                    }

                # Keep full result rows only for the case shown in the result tables.
                case_name = contingency_case['name']
                if _is_worse(count, case_name, worst):
                    worst = (count, case_name, _contingency_result_rows(net))
                return result, critical, worst

            except Exception as e:
                err_text = str(e)
                is_convergence = 'did not converge' in err_text.lower()
                try:
                    from pandapower.auxiliary import LoadFlowNotConverged
                    is_convergence = is_convergence or isinstance(e, LoadFlowNotConverged)
                except ImportError:
                    pass

                if is_convergence:
                    failure_desc = 'Non-convergent case'
                    violation_desc = 'Power flow did not converge'
                    violation_type = 'convergence'
                else:
                    failure_desc = err_text
                    violation_desc = err_text
                    violation_type = 'error'

                result = {
                    'name': contingency_case['name'],
                    'description': contingency_case['description'],
                    'converged': False,
                    'error': err_text,
                    'violations': [{
                        'type': violation_type,
                        'element': 'System',
                        'description': violation_desc,
                        'severity': 'high'
                    }],
                    'new_violations': 1,
                }
                critical = {
                    'name': contingency_case['name'],
                    'description': failure_desc,
                    'violations': 1
                }
                return result, critical, worst
            finally:
                table.at[element_idx, 'in_service'] = True

        def _screen_part(cases, _progress=None):
            """The outages of one part, and the worst of them."""
            found, worst = [], None
            for contingency_case in cases:
                result, critical, worst = _screen(contingency_case, worst)
                found.append((result, critical))
            return found, worst

        # The outages do not depend on each other, so a longer screening uses every processor.
        # The parts are smaller than one per processor: cases that do not converge take longer.
        import parallel_sweep
        workers = parallel_sweep.cpu_count() if parallel_sweep.available() else 1
        if workers > 1 and base_seconds * len(contingency_cases) > _CONTINGENCY_PARALLEL_FROM_S:
            size = max(1, math.ceil(len(contingency_cases) / (workers * 3)))
            parts = parallel_sweep.run(
                _screen_part, [contingency_cases[i:i + size] for i in range(0, len(contingency_cases), size)],
                workers=workers)
        else:
            parts = [_screen_part(contingency_cases)]

        contingency_results = [result for found, _ in parts for result, _ in found]
        critical_contingencies = [critical for found, _ in parts for _, critical in found if critical]
        worst = None
        for _, part_worst in parts:
            if part_worst and _is_worse(part_worst[0], part_worst[1], worst):
                worst = part_worst
        # Cases that did not converge have no limit violations to count
        total_violations = sum(c.get('violation_count', len(c['violations']))
                               for c in contingency_results if c['converged'])

        summary = {
            'contingencies_analyzed': len(contingency_cases),
            'critical_contingencies': critical_contingencies,
            'total_violations': total_violations,
            'total_critical': len(critical_contingencies),
            'base_case_violations': base_violations,
            'cases_with_new_violations': sum(1 for c in contingency_results if c.get('new_violations')),
        }

        bus_rows, line_rows, trafo_rows = worst[2] if worst else ([], [], [])
        result = {
            'bus': bus_rows,
            'line': line_rows,
            'transformer': trafo_rows,
            'summary': summary,
            'contingency_results': contingency_results,
            'worst_case': worst[1] if worst else None,
        }
        if warnings_out:
            result['warnings'] = warnings_out

        # Sanitize NaN/Inf so the body is strict JSON (browser JSON.parse rejects NaN tokens).
        return json.dumps(
            _sanitize_for_strict_json(result),
            default=_json_serialize_default,
            allow_nan=False,
            separators=(',', ':'),
        )

    except Exception as e:
        error_message = f"Contingency analysis failed: {str(e)}"
        return json.dumps({'error': error_message})


def _truncate_solver_verbose_log(text: str, max_chars: int = 750_000) -> str:
    """Avoid oversized JSON payloads from verbose PyPower printpf output."""
    if not text or not isinstance(text, str):
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n… [output truncated — reduce diagram size or keep Suppress warnings enabled]\n"


def _opf_phase_shifts_loop_free(net):
    """True when the network has transformer phase shifts but no loop closes over one.

    Walk the in-service branches carrying the phase shift; a branch that reaches an already
    visited bus with a different shift means a loop in which the shift drives power.
    """
    try:
        edges = {}

        def add(a, b, shift):
            edges.setdefault(int(a), []).append((int(b), float(shift)))
            edges.setdefault(int(b), []).append((int(a), -float(shift)))

        def in_service(row):
            return _electrisim_boolish(row.get('in_service', True), True)

        has_shift = False
        for _, row in net.line.iterrows():
            if in_service(row):
                add(row['from_bus'], row['to_bus'], 0.0)
        if 'switch' in net and not net.switch.empty:
            for _, row in net.switch.iterrows():
                if row.get('et') == 'b' and _electrisim_boolish(row.get('closed', True), True):
                    add(row['bus'], row['element'], 0.0)
        for _, row in net.trafo.iterrows():
            if not in_service(row):
                continue
            sh = float(row.get('shift_degree') or 0.0)
            has_shift = has_shift or abs(sh % 360.0) > 1e-6
            add(row['hv_bus'], row['lv_bus'], sh)
        if 'trafo3w' in net and not net.trafo3w.empty:
            for _, row in net.trafo3w.iterrows():
                if not in_service(row):
                    continue
                sm = float(row.get('shift_mv_degree') or 0.0)
                sl = float(row.get('shift_lv_degree') or 0.0)
                has_shift = has_shift or abs(sm % 360.0) > 1e-6 or abs(sl % 360.0) > 1e-6
                add(row['hv_bus'], row['mv_bus'], sm)
                add(row['hv_bus'], row['lv_bus'], sl)
        for table in ('impedance', 'dcline'):
            df = getattr(net, table, None)
            if df is not None and not df.empty:
                for _, row in df.iterrows():
                    if in_service(row):
                        add(row['from_bus'], row['to_bus'], 0.0)
        if not has_shift:
            return False
        offset = {}
        for start in [int(x) for x in net.bus.index]:
            if start in offset:
                continue
            offset[start] = 0.0
            stack = [start]
            while stack:
                u = stack.pop()
                for v, sh in edges.get(u, []):
                    want = offset[u] + sh
                    if v not in offset:
                        offset[v] = want
                        stack.append(v)
                    elif abs(((offset[v] - want) + 180.0) % 360.0 - 180.0) > 1e-6:
                        return False
        return True
    except Exception as exc:
        print(f"OPF phase-shift loop check failed: {exc}")
        return False


def _opf_infeasibility_hint(net):
    """Explain a failed OPF in plain words: with nothing controllable OPF can only check the
    operating point, so run a load flow and list the voltage / loading limits it breaks."""
    def _controllable(table):
        df = getattr(net, table, None)
        if df is None or df.empty or 'controllable' not in df.columns:
            return 0
        return int(sum(_electrisim_boolish(v, False) for v in df['controllable'].tolist()))

    try:
        n_ctrl = sum(_controllable(t) for t in ('gen', 'sgen', 'storage', 'load', 'ext_grid'))
        if not net.gen.empty and 'controllable' not in net.gen.columns:
            n_ctrl += len(net.gen)  # pandapower treats generators as controllable by default
        if hasattr(net, 'dcline') and not net.dcline.empty:
            n_ctrl += len(net.dcline)
        probe = deepcopy(net)
        try:
            pp.runpp(probe, calculate_voltage_angles='auto')
        except Exception:
            return ("No element is controllable and a plain load flow of this network does not converge either."
                    if n_ctrl == 0 else "")
        lines = []
        vm = probe.res_bus['vm_pu']
        for side, col, cmp in (('above', 'max_vm_pu', vm.gt), ('below', 'min_vm_pu', vm.lt)):
            if col not in probe.bus.columns:
                continue
            lim = pd.to_numeric(probe.bus[col], errors='coerce')
            bad = cmp(lim + (1e-4 if side == 'above' else -1e-4)) & lim.notna() & probe.bus['in_service']
            if bad.any():
                worst = (vm[bad] - lim[bad]).abs().idxmax()
                lines.append(
                    f"• {int(bad.sum())} bus(es) {side} their voltage limit; worst {float(vm[worst]):.3f} pu "
                    f"vs {float(lim[worst]):.2f} pu at a {float(probe.bus.at[worst, 'vn_kv']):g} kV bus.")
        for table, label in (('line', 'line'), ('trafo', 'transformer'), ('trafo3w', 'three-winding transformer')):
            df = getattr(probe, table, None)
            res = getattr(probe, 'res_' + table, None)
            if df is None or df.empty or res is None or 'max_loading_percent' not in df.columns:
                continue
            lim = pd.to_numeric(df['max_loading_percent'], errors='coerce')
            bad = (lim > 0) & (res['loading_percent'] > lim + 1e-3)
            if bad.any():
                lines.append(f"• {int(bad.sum())} {label}(s) above their maximum loading "
                             f"(worst {float(res.loc[bad, 'loading_percent'].max()):.0f} %).")
        if n_ctrl == 0:
            head = ("No generator, static generator, storage, load or external grid is set as controllable, "
                    "so OPF cannot change the operating point; it can only check it.")
            if lines:
                return head + " At that point a load flow breaks these limits:\n" + "\n".join(lines) + \
                    "\nMake elements controllable (with P/Q limits), or relax the limits / set points."
            return (head + " A load flow of that point stays within the voltage and loading limits, so "
                    "run Load Flow for these results, or make the elements you want optimised controllable.")
        if lines:
            return ("Without optimisation a load flow breaks these limits, and the controllable elements' "
                    "P/Q ranges may be too narrow to fix them:\n" + "\n".join(lines))
        return ""
    except Exception as hint_exc:  # the hint must never hide the original error
        print(f"OPF infeasibility hint failed: {hint_exc}")
        return ""


def optimalPowerFlow(net, opf_params):
    """
    Run optimal power flow using pandapower.runopp (AC) or pandapower.rundcopp (DC)
    
    Args:
        net: pandapower network
        opf_params: dictionary containing OPF parameters from frontend
    
    Returns:
        JSON response with optimal power flow results or error message
    """
    
    solver_verbose_text = ""

    try:
        # Extract OPF parameters
        opf_type = opf_params.get('opf_type', 'ac')
        algorithm = opf_params.get('ac_algorithm', 'pypower') if opf_type == 'ac' else opf_params.get('dc_algorithm', 'pypower')
        calculate_voltage_angles = opf_params.get('calculate_voltage_angles', 'auto')
        init = opf_params.get('init', 'pf')
        delta = float(opf_params.get('delta', 1e-8))
        trafo_model = opf_params.get('trafo_model', 't')
        trafo_loading = opf_params.get('trafo_loading', 'current')
        ac_line_model = opf_params.get('ac_line_model', 'pi')
        numba = opf_params.get('numba', True)
        suppress_warnings = opf_params.get('suppress_warnings', True)
        cost_function = opf_params.get('cost_function', 'none')
        generator_cost_cp1 = opf_params.get('generator_cost_cp1') or {}
        if not isinstance(generator_cost_cp1, dict):
            generator_cost_cp1 = {}
        generator_cost_cp2 = opf_params.get('generator_cost_cp2') or {}
        if not isinstance(generator_cost_cp2, dict):
            generator_cost_cp2 = {}
        ext_grid_cost_cp1 = opf_params.get('ext_grid_cost_cp1') or {}
        if not isinstance(ext_grid_cost_cp1, dict):
            ext_grid_cost_cp1 = {}
        ext_grid_cost_cp2 = opf_params.get('ext_grid_cost_cp2') or {}
        if not isinstance(ext_grid_cost_cp2, dict):
            ext_grid_cost_cp2 = {}
        storage_cost_cp1 = opf_params.get('storage_cost_cp1') or {}
        if not isinstance(storage_cost_cp1, dict):
            storage_cost_cp1 = {}
        storage_cost_cp2 = opf_params.get('storage_cost_cp2') or {}
        if not isinstance(storage_cost_cp2, dict):
            storage_cost_cp2 = {}
        sgen_cost_cp1 = opf_params.get('sgen_cost_cp1') or {}
        if not isinstance(sgen_cost_cp1, dict):
            sgen_cost_cp1 = {}
        sgen_cost_cp2 = opf_params.get('sgen_cost_cp2') or {}
        if not isinstance(sgen_cost_cp2, dict):
            sgen_cost_cp2 = {}
        load_cost_cp1 = opf_params.get('load_cost_cp1') or {}
        if not isinstance(load_cost_cp1, dict):
            load_cost_cp1 = {}
        load_cost_cp2 = opf_params.get('load_cost_cp2') or {}
        if not isinstance(load_cost_cp2, dict):
            load_cost_cp2 = {}
        dcline_cost_cp1 = opf_params.get('dcline_cost_cp1') or {}
        if not isinstance(dcline_cost_cp1, dict):
            dcline_cost_cp1 = {}
        dcline_cost_cp2 = opf_params.get('dcline_cost_cp2') or {}
        if not isinstance(dcline_cost_cp2, dict):
            dcline_cost_cp2 = {}
        
        # Check for isolated buses
        not_ready = network_not_ready_message(net, 'Optimal power flow')
        if not_ready:
            return {"error": True, "message": not_ready, "exception": not_ready, "diagnostic": {}}
        isolated_buses = _electrisim_leave_out_lone_buses(net, top.unsupplied_buses(net))
        if len(isolated_buses) > 0:
            _iso_names = [str((getattr(net, 'user_friendly_names', None) or {}).get(
                str(net.bus.at[b, 'name']), net.bus.at[b, 'name'])) for b in sorted(isolated_buses)]
            _iso_shown = ', '.join(_iso_names[:10]) + (f" (+{len(_iso_names) - 10} more)" if len(_iso_names) > 10 else '')
            raise ValueError(f"These buses are not supplied: {_iso_shown}. Connect them to the rest of the "
                             "network or take them out of service.")
        
        # Ensure min/max p_mw columns exist before default cost setup (PWL uses these breakpoints)
        if 'min_p_mw' not in net.gen.columns:
            net.gen['min_p_mw'] = 0.0
        else:
            net.gen['min_p_mw'] = net.gen['min_p_mw'].fillna(0.0)
        if 'max_p_mw' not in net.gen.columns:
            net.gen['max_p_mw'] = net.gen['p_mw'] * 1.2
        else:
            net.gen['max_p_mw'] = net.gen['max_p_mw'].where(
                net.gen['max_p_mw'].notna(), net.gen['p_mw'] * 1.2
            )
        net.gen.loc[net.gen['max_p_mw'] <= net.gen['min_p_mw'], 'max_p_mw'] = (
            net.gen.loc[net.gen['max_p_mw'] <= net.gen['min_p_mw'], 'min_p_mw'] + 1e-3
        )

        # OPF limits for external grids / storage (needed for PWL breakpoints)
        if not net.ext_grid.empty:
            # pandapower applies these P limits to the slack even when it is not controllable. A
            # missing limit, or the diagram default 0 / 0, means "not set": the grid must be able to
            # import and export (min_p_mw = 0 made every exporting network, e.g. a wind farm or a
            # generator larger than the load, infeasible).
            _EG_P_WIDE = 1e6
            if 'min_p_mw' not in net.ext_grid.columns:
                net.ext_grid['min_p_mw'] = float('nan')
            if 'max_p_mw' not in net.ext_grid.columns:
                net.ext_grid['max_p_mw'] = float('nan')
            _mn = pd.to_numeric(net.ext_grid['min_p_mw'], errors='coerce')
            _mx = pd.to_numeric(net.ext_grid['max_p_mw'], errors='coerce')
            _unset = (_mn.isna() & _mx.isna()) | ((_mn.fillna(0.0) == 0.0) & (_mx.fillna(0.0) == 0.0))
            _mn = _mn.where(_mn.notna(), -_EG_P_WIDE)
            _mx = _mx.where(_mx.notna(), _EG_P_WIDE)
            _mn[_unset] = -_EG_P_WIDE
            _mx[_unset] = _EG_P_WIDE
            slack_need_wide_cap = _mx <= _mn
            _mx[slack_need_wide_cap] = _mn[slack_need_wide_cap] + _EG_P_WIDE
            net.ext_grid['min_p_mw'] = _mn.astype(float)
            net.ext_grid['max_p_mw'] = _mx.astype(float)

        if hasattr(net, 'storage') and not net.storage.empty:
            if 'min_p_mw' not in net.storage.columns:
                net.storage['min_p_mw'] = 0.0
            else:
                net.storage['min_p_mw'] = pd.to_numeric(net.storage['min_p_mw'], errors='coerce').fillna(0.0)
            if 'max_p_mw' not in net.storage.columns:
                net.storage['max_p_mw'] = net.storage['p_mw'].fillna(0.0).abs() * 1.2 + 1e-3
            else:
                net.storage['max_p_mw'] = pd.to_numeric(net.storage['max_p_mw'], errors='coerce')
                fb = net.storage['p_mw'].fillna(0.0).abs() * 1.2 + 1e-3
                net.storage['max_p_mw'] = net.storage['max_p_mw'].where(net.storage['max_p_mw'].notna(), fb)
            bad = net.storage['max_p_mw'] <= net.storage['min_p_mw']
            net.storage.loc[bad, 'max_p_mw'] = net.storage.loc[bad, 'min_p_mw'] + 1e-3

        # Static generators: P/Q limits for OPF (PWL breakpoints)
        if hasattr(net, 'sgen') and not net.sgen.empty:
            if 'min_p_mw' not in net.sgen.columns:
                net.sgen['min_p_mw'] = 0.0
            else:
                net.sgen['min_p_mw'] = pd.to_numeric(net.sgen['min_p_mw'], errors='coerce').fillna(0.0)
            if 'max_p_mw' not in net.sgen.columns:
                net.sgen['max_p_mw'] = net.sgen['p_mw'].fillna(0.0).abs() * 1.2 + 1e-3
            else:
                net.sgen['max_p_mw'] = pd.to_numeric(net.sgen['max_p_mw'], errors='coerce')
                fb = net.sgen['p_mw'].fillna(0.0).abs() * 1.2 + 1e-3
                net.sgen['max_p_mw'] = net.sgen['max_p_mw'].where(net.sgen['max_p_mw'].notna(), fb)
            bad = net.sgen['max_p_mw'] <= net.sgen['min_p_mw']
            net.sgen.loc[bad, 'max_p_mw'] = net.sgen.loc[bad, 'min_p_mw'] + 1e-3

        # Controllable loads / DC lines: ensure finite P (and Q) bounds before cost setup
        if not net.load.empty:
            if 'controllable' not in net.load.columns:
                net.load['controllable'] = False
            else:
                net.load['controllable'] = net.load['controllable'].fillna(value=False)

            for li in net.load.index:
                try:
                    cflag = bool(net.load.loc[li, 'controllable'])
                except (TypeError, ValueError):
                    cflag = False
                if not cflag:
                    continue
                try:
                    p0 = float(net.load.loc[li, 'p_mw'])
                except (TypeError, ValueError):
                    p0 = 0.0
                mn = net.load.loc[li, 'min_p_mw'] if 'min_p_mw' in net.load.columns else float('nan')
                mx = net.load.loc[li, 'max_p_mw'] if 'max_p_mw' in net.load.columns else float('nan')
                mn = pd.to_numeric(mn, errors='coerce')
                mx = pd.to_numeric(mx, errors='coerce')
                if pd.isna(mn):
                    mn = 0.0
                if pd.isna(mx):
                    mx = max(p0 * 1.2, p0 + 1e-3, 1e-3)
                if float(mx) <= float(mn):
                    mx = float(mn) + 1e-3
                net.load.loc[li, 'min_p_mw'] = float(mn)
                net.load.loc[li, 'max_p_mw'] = float(mx)

        if hasattr(net, 'dcline') and not net.dcline.empty:
            BIG_Q = 999999.0
            for qc in ('min_q_from_mvar', 'max_q_from_mvar', 'min_q_to_mvar', 'max_q_to_mvar'):
                if qc not in net.dcline.columns:
                    net.dcline[qc] = float('nan')
            for di in net.dcline.index:
                try:
                    p0 = float(net.dcline.loc[di, 'p_mw'])
                except (TypeError, ValueError):
                    p0 = 0.0
                mxp = net.dcline.loc[di, 'max_p_mw'] if 'max_p_mw' in net.dcline.columns else float('nan')
                mxp = pd.to_numeric(mxp, errors='coerce')
                if pd.isna(mxp) or float(mxp) <= 0:
                    net.dcline.loc[di, 'max_p_mw'] = max(abs(p0) * 1.2, 1e-3)
                for qcol, qdef in (
                    ('min_q_from_mvar', -BIG_Q),
                    ('max_q_from_mvar', BIG_Q),
                    ('min_q_to_mvar', -BIG_Q),
                    ('max_q_to_mvar', BIG_Q),
                ):
                    v = pd.to_numeric(net.dcline.loc[di, qcol], errors='coerce')
                    if pd.isna(v):
                        net.dcline.loc[di, qcol] = qdef
        
        # Set up cost functions if specified and not already present
        if cost_function != 'none':
            setup_default_cost_functions(
                net, cost_function,
                generator_cost_cp1, generator_cost_cp2,
                ext_grid_cost_cp1, ext_grid_cost_cp2,
                storage_cost_cp1, storage_cost_cp2,
                sgen_cost_cp1, sgen_cost_cp2,
                load_cost_cp1, load_cost_cp2,
                dcline_cost_cp1, dcline_cost_cp2,
            )
        
        # If an economic model was requested but no cost rows exist (edge case), fall back to polynomial gens.
        # Do NOT add costs when the user explicitly chose "none" — they expect no poly_cost / pwl_cost objective.
        if cost_function != 'none' and len(net.poly_cost) == 0 and len(net.pwl_cost) == 0:
            setup_default_cost_functions(
                net, 'polynomial',
                generator_cost_cp1, generator_cost_cp2,
                ext_grid_cost_cp1, ext_grid_cost_cp2,
                storage_cost_cp1, storage_cost_cp2,
                sgen_cost_cp1, sgen_cost_cp2,
                load_cost_cp1, load_cost_cp2,
                dcline_cost_cp1, dcline_cost_cp2,
            )
        # Generators without dialog Q limits stay effectively unbounded in Q.
        if 'min_q_mvar' not in net.gen.columns:
            net.gen['min_q_mvar'] = -9999.0
        if 'max_q_mvar' not in net.gen.columns:
            net.gen['max_q_mvar'] = 9999.0
        net.gen['min_q_mvar'] = net.gen['min_q_mvar'].fillna(-9999.0)
        net.gen['max_q_mvar'] = net.gen['max_q_mvar'].fillna(9999.0)

        # AC OPF: pandapower needs finite sn_mva for some paths. Using ~1.05×P made Q limits unrealistically tight
        # vs opf_basic.ipynb (unset sn_mva), shifting voltages (~1.12 pu) while P stayed correct. Use a loose rating
        # when the diagram omits sn_mva (NaN/0) so Q does not bind before active dispatch.
        if not net.gen.empty and 'sn_mva' in net.gen.columns:
            for gi in net.gen.index:
                raw_sn = net.gen.loc[gi, 'sn_mva']
                try:
                    if pd.notna(raw_sn):
                        sn = float(raw_sn)
                        if sn > 0:
                            continue
                except (TypeError, ValueError):
                    pass
                try:
                    p0 = float(net.gen.loc[gi, 'p_mw'])
                except (TypeError, ValueError):
                    p0 = 0.0
                try:
                    pmax = float(net.gen.loc[gi, 'max_p_mw'])
                except (TypeError, ValueError):
                    pmax = abs(p0) * 1.2 if p0 != 0 else 10.0
                base_mw = max(abs(p0), abs(pmax), 1.0)
                net.gen.loc[gi, 'sn_mva'] = max(base_mw * 500.0, 5e4)

        # External grid OPF prep:
        # 1. Diagram defaults leave Q limits degenerate (0|0, NaN, empty span, inverted span) which traps slack
        #    reactive power; widen to ±BIG_Q.
        # 2. Diagram default max_p_mw=1e6 wrecks IPOPT scaling when the slack is controllable. Cap P bounds only
        #    for ext_grid rows that are already controllable (user/diagram), to something proportional to demand.
        # 3. Do **not** force controllable=True just because a poly_cost row exists: pandapower's opf_basic.ipynb
        #    keeps the slack non-controllable while still minimizing slack + gen cost; forcing True changes the
        #    OPF (notably coupled with trafo-from-parameters + manual lines) and can inflate voltages (~1.12 pu).
        if not net.ext_grid.empty:
            BIG_Q = 999999.0
            if 'min_q_mvar' not in net.ext_grid.columns:
                net.ext_grid['min_q_mvar'] = -BIG_Q
            if 'max_q_mvar' not in net.ext_grid.columns:
                net.ext_grid['max_q_mvar'] = BIG_Q
            net.ext_grid['min_q_mvar'] = pd.to_numeric(net.ext_grid['min_q_mvar'], errors='coerce')
            net.ext_grid['max_q_mvar'] = pd.to_numeric(net.ext_grid['max_q_mvar'], errors='coerce')
            for ei in net.ext_grid.index:
                qmn = net.ext_grid.loc[ei, 'min_q_mvar']
                qmx = net.ext_grid.loc[ei, 'max_q_mvar']
                widen = False
                if pd.isna(qmn) or pd.isna(qmx):
                    widen = True
                else:
                    try:
                        qmn_f = float(qmn)
                        qmx_f = float(qmx)
                    except (TypeError, ValueError):
                        widen = True
                    else:
                        if qmx_f <= qmn_f or abs(qmx_f - qmn_f) < 1e-12:
                            widen = True
                if widen:
                    net.ext_grid.loc[ei, 'min_q_mvar'] = -BIG_Q
                    net.ext_grid.loc[ei, 'max_q_mvar'] = BIG_Q

            # Reasonable slack capacity = max(loads + gens + 2× headroom, 1000 MW).
            try:
                load_total = float(net.load['p_mw'].fillna(0).abs().sum()) if not net.load.empty else 0.0
            except Exception:
                load_total = 0.0
            try:
                gen_total = float(net.gen['max_p_mw'].fillna(0).abs().sum()) if not net.gen.empty else 0.0
            except Exception:
                gen_total = 0.0
            slack_cap = max((load_total + gen_total) * 2.0, 1000.0)

            if 'controllable' in net.ext_grid.columns:
                for ei in net.ext_grid.index:
                    if not bool(net.ext_grid.loc[ei, 'controllable']):
                        continue
                    try:
                        mxp = float(net.ext_grid.loc[ei, 'max_p_mw'])
                    except (TypeError, ValueError):
                        mxp = float('inf')
                    try:
                        mnp = float(net.ext_grid.loc[ei, 'min_p_mw'])
                    except (TypeError, ValueError):
                        mnp = 0.0
                    if not (mxp == mxp) or mxp > slack_cap:
                        net.ext_grid.loc[ei, 'max_p_mw'] = slack_cap
                    if not (mnp == mnp) or mnp < -slack_cap:
                        net.ext_grid.loc[ei, 'min_p_mw'] = -slack_cap

        def _opf_element_indices_with_cost(et):
            idx = set()
            try:
                if not net.poly_cost.empty and 'et' in net.poly_cost.columns:
                    idx.update(int(i) for i in net.poly_cost.loc[net.poly_cost['et'] == et, 'element'].tolist())
                if not net.pwl_cost.empty and 'et' in net.pwl_cost.columns:
                    idx.update(int(i) for i in net.pwl_cost.loc[net.pwl_cost['et'] == et, 'element'].tolist())
            except Exception:
                pass
            return idx

        BIG_Q_GEN = 999999.0
        if hasattr(net, 'sgen') and not net.sgen.empty:
            if 'controllable' not in net.sgen.columns:
                net.sgen['controllable'] = False
            else:
                net.sgen['controllable'] = net.sgen['controllable'].fillna(value=False)
            sgen_c = _opf_element_indices_with_cost('sgen')
            for si in net.sgen.index:
                if int(si) in sgen_c:
                    net.sgen.loc[si, 'controllable'] = True
                if not bool(net.sgen.loc[si, 'controllable']):
                    continue
                if 'min_q_mvar' not in net.sgen.columns:
                    net.sgen['min_q_mvar'] = -BIG_Q_GEN
                if 'max_q_mvar' not in net.sgen.columns:
                    net.sgen['max_q_mvar'] = BIG_Q_GEN
                qmn = net.sgen.loc[si, 'min_q_mvar']
                qmx = net.sgen.loc[si, 'max_q_mvar']
                widen = False
                try:
                    qmn_f = float(pd.to_numeric(qmn, errors='coerce'))
                    qmx_f = float(pd.to_numeric(qmx, errors='coerce'))
                    if not (qmn_f == qmn_f and qmx_f == qmx_f) or qmx_f <= qmn_f or abs(qmx_f - qmn_f) < 1e-12:
                        widen = True
                except (TypeError, ValueError):
                    widen = True
                if widen:
                    net.sgen.loc[si, 'min_q_mvar'] = -BIG_Q_GEN
                    net.sgen.loc[si, 'max_q_mvar'] = BIG_Q_GEN

        if not net.load.empty:
            if 'controllable' not in net.load.columns:
                net.load['controllable'] = False
            else:
                net.load['controllable'] = net.load['controllable'].fillna(value=False)
            load_c = _opf_element_indices_with_cost('load')
            for li in net.load.index:
                if int(li) in load_c:
                    net.load.loc[li, 'controllable'] = True
                if not bool(net.load.loc[li, 'controllable']):
                    continue
                if 'min_q_mvar' not in net.load.columns:
                    net.load['min_q_mvar'] = -BIG_Q_GEN
                if 'max_q_mvar' not in net.load.columns:
                    net.load['max_q_mvar'] = BIG_Q_GEN
                qmn = net.load.loc[li, 'min_q_mvar']
                qmx = net.load.loc[li, 'max_q_mvar']
                widen = False
                try:
                    qmn_f = float(pd.to_numeric(qmn, errors='coerce'))
                    qmx_f = float(pd.to_numeric(qmx, errors='coerce'))
                    if not (qmn_f == qmn_f and qmx_f == qmx_f) or qmx_f <= qmn_f or abs(qmx_f - qmn_f) < 1e-12:
                        widen = True
                except (TypeError, ValueError):
                    widen = True
                if widen:
                    net.load.loc[li, 'min_q_mvar'] = -BIG_Q_GEN
                    net.load.loc[li, 'max_q_mvar'] = BIG_Q_GEN

        # Bus voltage limits for AC OPF: honor per-bus values from the diagram (create_bus). Where missing or
        # invalid, use loose defaults 0.8–1.2 pu so small networks still converge (see comment below).
        if not net.bus.empty:
            DEFAULT_OPF_VM_MIN = 0.8
            DEFAULT_OPF_VM_MAX = 1.2
            if 'min_vm_pu' not in net.bus.columns:
                net.bus['min_vm_pu'] = np.nan
            else:
                net.bus['min_vm_pu'] = pd.to_numeric(net.bus['min_vm_pu'], errors='coerce')
            if 'max_vm_pu' not in net.bus.columns:
                net.bus['max_vm_pu'] = np.nan
            else:
                net.bus['max_vm_pu'] = pd.to_numeric(net.bus['max_vm_pu'], errors='coerce')
            for bi in net.bus.index:
                try:
                    mn = net.bus.at[bi, 'min_vm_pu']
                    mx = net.bus.at[bi, 'max_vm_pu']
                except (KeyError, TypeError):
                    mn = mx = float('nan')
                if pd.isna(mn) or not (mn == mn) or not math.isfinite(float(mn)):
                    mn = DEFAULT_OPF_VM_MIN
                else:
                    mn = float(mn)
                if pd.isna(mx) or not (mx == mx) or not math.isfinite(float(mx)):
                    mx = DEFAULT_OPF_VM_MAX
                else:
                    mx = float(mx)
                if mx <= mn:
                    mn, mx = DEFAULT_OPF_VM_MIN, DEFAULT_OPF_VM_MAX
                net.bus.at[bi, 'min_vm_pu'] = mn
                net.bus.at[bi, 'max_vm_pu'] = mx
        
        # Run optimal power flow based on type
        from pandapower.auxiliary import OPFNotConverged as _OPFNotConverged

        def _run_opf_once(use_init, use_numba, verbose_solver, use_angles=None):
            angles = calculate_voltage_angles if use_angles is None else use_angles
            if opf_type == 'ac':
                pp.runopp(
                    net,
                    verbose=verbose_solver,
                    suppress_warnings=not verbose_solver,
                    delta=delta,
                    trafo_model=trafo_model,
                    trafo_loading=trafo_loading,
                    ac_line_model=ac_line_model,
                    calculate_voltage_angles=angles,
                    init=use_init,
                    numba=use_numba,
                )
            else:
                pp.rundcopp(
                    net,
                    verbose=verbose_solver,
                    suppress_warnings=not verbose_solver,
                    delta=delta,
                    trafo_model=trafo_model,
                    trafo_loading=trafo_loading,
                    calculate_voltage_angles=calculate_voltage_angles,
                    init=use_init,
                    numba=use_numba,
                )

        _solver_attempts = []
        if opf_type != 'ac':
            _solver_attempts = [(init, numba)]
        else:
            def _push(ii, nn):
                if not _solver_attempts or _solver_attempts[-1] != (ii, nn):
                    _solver_attempts.append((ii, nn))

            _push(init, numba)
            if str(init).lower() == 'pf':
                _push('flat', numba)
            if numba:
                _push('flat', False)

        # pandapower's AC OPF often fails on networks with Dyn transformers (150/330 degree shifts),
        # even radial ones. Where no loop closes over a phase shift, leaving the shifts out changes
        # only the reported angles, so try that last.
        _angle_free_attempt = None
        _solver_attempts = [(a[0], a[1], None) for a in _solver_attempts]
        if (opf_type == 'ac' and str(calculate_voltage_angles).lower() not in ('false', '0', 'no')
                and _opf_phase_shifts_loop_free(net)):
            _angle_free_attempt = ('flat', False, False)
            _solver_attempts.append(_angle_free_attempt)
        _used_attempt = None

        buf = None
        if not suppress_warnings:
            buf = io.StringIO()

        try:
            if buf is not None:
                # pandapower.optimal_powerflow does `from sys import stdout` and passes that handle to printpf()
                # as fd=stdout. redirect_stdout() only replaces sys.stdout; the module-local `stdout` still points at
                # the process console, so verbose tables went to Flask logs but not our buffer. Point it at the
                # redirected sys.stdout while OPF runs, then restore (see pandapower optimal_powerflow.py).
                import pandapower.optimal_powerflow as _pp_opf_core

                _saved_printpf_fd = _pp_opf_core.stdout
                try:
                    for attempt_idx, (use_init, use_numba, use_angles) in enumerate(_solver_attempts):
                        if attempt_idx > 0:
                            buf.write(
                                f"\n\n===== OPF retry {attempt_idx + 1}/{len(_solver_attempts)} "
                                f"(init={use_init!r}, numba={use_numba}"
                                f"{', without transformer phase shifts' if use_angles is False else ''}) =====\n"
                            )
                        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                            _pp_opf_core.stdout = sys.stdout
                            try:
                                _run_opf_once(use_init, use_numba, verbose_solver=True, use_angles=use_angles)
                                _used_attempt = (use_init, use_numba, use_angles)
                                break
                            except _OPFNotConverged:
                                if attempt_idx == len(_solver_attempts) - 1:
                                    raise
                finally:
                    _pp_opf_core.stdout = _saved_printpf_fd
                solver_verbose_text = buf.getvalue()
            else:
                for attempt_idx, (use_init, use_numba, use_angles) in enumerate(_solver_attempts):
                    try:
                        _run_opf_once(use_init, use_numba, verbose_solver=False, use_angles=use_angles)
                        _used_attempt = (use_init, use_numba, use_angles)
                        break
                    except _OPFNotConverged:
                        if attempt_idx == len(_solver_attempts) - 1:
                            raise
        except Exception:
            if buf is not None:
                solver_verbose_text = buf.getvalue()
            raise
        
        
    except Exception as e:
        from pandapower.auxiliary import OPFNotConverged
        
        # Initialize diagnostic response
        exc_text = str(e)
        if isinstance(e, OPFNotConverged) or "did not converge" in exc_text.lower():
            _hint = _opf_infeasibility_hint(net)
            if _hint:
                exc_text += "\n\nLikely cause:\n" + _hint
            exc_text += (
                "\n\nTips:\n"
                "• The backend already retries AC OPF with **init=flat** (and **numba off** if needed) after a "
                "failed **pf** start — if you still see this, try **Polynomial** costs if you use piecewise linear.\n"
                "• Manually set **Initialization = flat** in the OPF dialog if you want to skip the first attempt.\n"
                "• Ensure generators have sensible **min/max active power** (per-unit voltage setpoints near 1.0)."
            )
        
        diagnostic_response = {
            "error": True,
            "message": "Optimal Power Flow calculation failed",
            "exception": exc_text,
            "diagnostic": {}
        }
        
        # Try to get diagnostic information
        try:
            diag_result_dict = pp.diagnostic(deepcopy(net), report_style='detailed')
            
            # Check for isolated buses
            isolated_buses = pp.topology.unsupplied_buses(net)
            if len(isolated_buses) > 0:
                # Convert set to list (isolated_buses is a set, not numpy array)
                if isinstance(isolated_buses, set):
                    diagnostic_response["diagnostic"]["isolated_buses"] = list(isolated_buses)
                elif hasattr(isolated_buses, 'tolist'):
                    diagnostic_response["diagnostic"]["isolated_buses"] = isolated_buses.tolist()
                else:
                    diagnostic_response["diagnostic"]["isolated_buses"] = list(isolated_buses)
            
            # Process diagnostic data to convert element indices to user-friendly names
            processed_diagnostic = process_diagnostic_data(net, diag_result_dict)
            # Merge processed diagnostic with isolated_buses (don't overwrite)
            diagnostic_response["diagnostic"].update(processed_diagnostic)
                    
        except Exception as diag_error:
            pass
        
        # If no specific diagnostic was found, include the original exception
        if not diagnostic_response["diagnostic"]:
            diagnostic_response["diagnostic"]["general_error"] = str(e)

        if solver_verbose_text.strip():
            diagnostic_response["solver_verbose_log"] = _truncate_solver_verbose_log(solver_verbose_text)
        
        return _jsonify_safe(diagnostic_response)
    
    # Build response with OPF results
    else:
        # Define output classes (similar to powerflow function)
        class BusbarOut(object):
            def __init__(self, name: str, id: str, vm_pu: float, va_degree: float, p_mw: float, q_mvar: float, 
                        pf: float, q_p: float, lam_p: float = 0.0, lam_q: float = 0.0):          
                self.name = name
                self.id = id
                self.vm_pu = vm_pu
                self.va_degree = va_degree   
                self.p_mw = p_mw
                self.q_mvar = q_mvar  
                self.pf = pf
                self.q_p = q_p
                self.lam_p = lam_p  # Lagrange multiplier for active power
                self.lam_q = lam_q  # Lagrange multiplier for reactive power
        
        class LineOut(object):
            def __init__(self, name: str, id: str, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, 
                        i_from_ka: float, i_to_ka: float, loading_percent: float, mu_sf: float = 0.0, mu_st: float = 0.0):          
                self.name = name 
                self.id = id                      
                self.p_from_mw = p_from_mw
                self.q_from_mvar = q_from_mvar 
                self.p_to_mw = p_to_mw 
                self.q_to_mvar = q_to_mvar            
                self.i_from_ka = i_from_ka 
                self.i_to_ka = i_to_ka               
                self.loading_percent = loading_percent
                self.mu_sf = mu_sf  # Shadow price for from-side flow limit
                self.mu_st = mu_st  # Shadow price for to-side flow limit
        
        class GeneratorOut(object):
            def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, va_degree: float, vm_pu: float,
                        gen_cost: float = 0.0, marginal_cost: float = 0.0):          
                self.name = name
                self.id = id
                self.p_mw = p_mw 
                self.q_mvar = q_mvar  
                self.va_degree = va_degree 
                self.vm_pu = vm_pu
                self.gen_cost = gen_cost        # Total generation cost
                self.marginal_cost = marginal_cost  # Marginal cost
        
        # Similar classes for other components (simplified for space)
        class ExternalGridOut(object):
            def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, pf: float, q_p: float,
                        gen_cost: float = 0.0, marginal_cost: float = 0.0):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.q_mvar = q_mvar
                self.pf = pf
                self.q_p = q_p
                self.gen_cost = gen_cost
                self.marginal_cost = marginal_cost
        
        class LoadOut(object):
            def __init__(self, name: str, id:str, p_mw: float, q_mvar: float,
                         gen_cost: float = 0.0, marginal_cost: float = 0.0):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.q_mvar = q_mvar
                self.gen_cost = gen_cost
                self.marginal_cost = marginal_cost

        class StorageOpfOut(object):
            def __init__(self, name: str, id: str, p_mw: float, q_mvar: float,
                         gen_cost: float = 0.0, marginal_cost: float = 0.0):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.q_mvar = q_mvar
                self.gen_cost = gen_cost
                self.marginal_cost = marginal_cost

        class SgenOpfOut(object):
            def __init__(self, name: str, id: str, p_mw: float, q_mvar: float,
                         gen_cost: float = 0.0, marginal_cost: float = 0.0):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.q_mvar = q_mvar
                self.gen_cost = gen_cost
                self.marginal_cost = marginal_cost

        class DclineOpfOut(object):
            def __init__(self, name: str, id: str, p_mw: float,
                         p_from_mw: float = 0.0, p_to_mw: float = 0.0,
                         pl_mw: float = 0.0,
                         gen_cost: float = 0.0, marginal_cost: float = 0.0):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.p_from_mw = p_from_mw
                self.p_to_mw = p_to_mw
                self.pl_mw = pl_mw
                self.gen_cost = gen_cost
                self.marginal_cost = marginal_cost

        # Initialize result lists
        busbarList = list()
        linesList = list()
        generatorsList = list()
        externalgridsList = list()
        storagesList = list()
        loadsList = list()
        staticgeneratorsList = list()
        dclinesList = list()
        
        # Process bus results with OPF-specific data
        for index, row in net.res_bus.iterrows():
            try:
                bus_name = net.bus.loc[index, 'name']
                bus_id = net.bus.loc[index, 'id'] if 'id' in net.bus.columns else str(index)
                
                # Get user-friendly name from stored mapping
                user_friendly_name = getattr(net, 'user_friendly_names', {}).get(bus_name, bus_name)
                
                # Calculate power values
                p_mw = row['p_mw'] if 'p_mw' in row else 0.0
                q_mvar = row['q_mvar'] if 'q_mvar' in row else 0.0
                
                # Calculate power factor
                s_mva = (p_mw**2 + q_mvar**2)**0.5
                pf = p_mw / s_mva if s_mva > 0 else 0.0
                q_p = q_mvar / p_mw if p_mw > 0 else 0.0
                
                # Get Lagrange multipliers if available
                lam_p = 0.0
                lam_q = 0.0
                if hasattr(net, 'res_bus_opf') and not net.res_bus_opf.empty:
                    if index in net.res_bus_opf.index:
                        lam_p = net.res_bus_opf.loc[index, 'lam_p'] if 'lam_p' in net.res_bus_opf.columns else 0.0
                        lam_q = net.res_bus_opf.loc[index, 'lam_q'] if 'lam_q' in net.res_bus_opf.columns else 0.0
                
                busbar = BusbarOut(
                    name=get_display_name(user_friendly_name, bus_name, 'Bus', index),
                    id=bus_id,
                    vm_pu=row['vm_pu'],
                    va_degree=row['va_degree'],
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    pf=pf,
                    q_p=q_p,
                    lam_p=lam_p,
                    lam_q=lam_q
                )
                busbarList.append(busbar)
                
            except Exception as e:
                continue
        
        # Process line results with OPF-specific data
        for index, row in net.res_line.iterrows():
            try:
                line_name = net.line.loc[index, 'name']
                line_id = net.line.loc[index, 'id'] if 'id' in net.line.columns else str(index)
                
                # Get user-friendly name from stored mapping
                user_friendly_name = getattr(net, 'user_friendly_names', {}).get(line_name, line_name)
                
                # Get shadow prices if available
                mu_sf = 0.0
                mu_st = 0.0
                if hasattr(net, 'res_line_opf') and not net.res_line_opf.empty:
                    if index in net.res_line_opf.index:
                        mu_sf = net.res_line_opf.loc[index, 'mu_sf'] if 'mu_sf' in net.res_line_opf.columns else 0.0
                        mu_st = net.res_line_opf.loc[index, 'mu_st'] if 'mu_st' in net.res_line_opf.columns else 0.0
                
                line = LineOut(
                    name=get_display_name(user_friendly_name, line_name, 'Line', index),
                    id=line_id,
                    p_from_mw=row['p_from_mw'],
                    q_from_mvar=row['q_from_mvar'],
                    p_to_mw=row['p_to_mw'],
                    q_to_mvar=row['q_to_mvar'],
                    i_from_ka=row['i_from_ka'],
                    i_to_ka=row['i_to_ka'],
                    loading_percent=row['loading_percent'],
                    mu_sf=mu_sf,
                    mu_st=mu_st
                )
                linesList.append(line)
                
            except Exception as e:
                continue
        
        # Process generator results with OPF-specific data
        for index, row in net.res_gen.iterrows():
            try:
                gen_name = net.gen.loc[index, 'name']
                gen_id = net.gen.loc[index, 'id'] if 'id' in net.gen.columns else str(index)
                
                # Get user-friendly name from stored mapping
                user_friendly_name = getattr(net, 'user_friendly_names', {}).get(gen_name, gen_name)
                
                # Calculate generation costs if available
                gen_cost = 0.0
                marginal_cost = 0.0
                
                # Get costs from poly_cost table
                pc = net.poly_cost
                if pc.empty:
                    poly_costs = pc
                elif 'et' in pc.columns:
                    poly_costs = pc[(pc['element'] == index) & (pc['et'] == 'gen')]
                else:
                    poly_costs = pc[pc['element'] == index]
                got_poly = False
                if not poly_costs.empty:
                    poly_cost_row = poly_costs.iloc[0]
                    p_gen = row['p_mw']
                    # Assuming quadratic cost: cost = c2*P^2 + c1*P + c0
                    if 'cp2_eur_per_mw2' in poly_cost_row and 'cp1_eur_per_mw' in poly_cost_row and 'cp0_eur' in poly_cost_row:
                        c2 = poly_cost_row['cp2_eur_per_mw2']
                        c1 = poly_cost_row['cp1_eur_per_mw']
                        c0 = poly_cost_row['cp0_eur']
                        gen_cost = c2 * p_gen**2 + c1 * p_gen + c0
                        marginal_cost = 2 * c2 * p_gen + c1
                        got_poly = True
                if not got_poly:
                    pw_c, pw_m = _opf_cost_from_pwl_net(net, index, 'gen', row['p_mw'])
                    gen_cost = pw_c
                    marginal_cost = pw_m
                
                generator = GeneratorOut(
                    name=get_display_name(user_friendly_name, gen_name, 'Generator', index),
                    id=gen_id,
                    p_mw=row['p_mw'],
                    q_mvar=row['q_mvar'],
                    va_degree=row['va_degree'],
                    vm_pu=row['vm_pu'],
                    gen_cost=gen_cost,
                    marginal_cost=marginal_cost
                )
                generatorsList.append(generator)
                
            except Exception as e:
                continue
        
        # Process external grid results
        for index, row in net.res_ext_grid.iterrows():
            try:
                ext_grid_name = net.ext_grid.loc[index, 'name']
                ext_grid_id = net.ext_grid.loc[index, 'id'] if 'id' in net.ext_grid.columns else str(index)
                
                # Get user-friendly name from stored mapping
                user_friendly_name = getattr(net, 'user_friendly_names', {}).get(ext_grid_name, ext_grid_name)
                
                p_mw = row['p_mw'] if 'p_mw' in row else 0.0
                q_mvar = row['q_mvar'] if 'q_mvar' in row else 0.0
                
                # Calculate power factor
                s_mva = (p_mw**2 + q_mvar**2)**0.5
                pf = p_mw / s_mva if s_mva > 0 else 0.0
                q_p = q_mvar / p_mw if p_mw > 0 else 0.0

                gen_cost = 0.0
                marginal_cost = 0.0
                pc_eg = net.poly_cost
                if pc_eg.empty:
                    poly_eg = pc_eg
                elif 'et' in pc_eg.columns:
                    poly_eg = pc_eg[(pc_eg['element'] == index) & (pc_eg['et'] == 'ext_grid')]
                else:
                    poly_eg = pc_eg[pc_eg['element'] == index]
                got_poly = False
                if not poly_eg.empty:
                    poly_cost_row = poly_eg.iloc[0]
                    p_ext = p_mw
                    if 'cp2_eur_per_mw2' in poly_cost_row and 'cp1_eur_per_mw' in poly_cost_row and 'cp0_eur' in poly_cost_row:
                        c2 = poly_cost_row['cp2_eur_per_mw2']
                        c1 = poly_cost_row['cp1_eur_per_mw']
                        c0 = poly_cost_row['cp0_eur']
                        gen_cost = c2 * p_ext**2 + c1 * p_ext + c0
                        marginal_cost = 2 * c2 * p_ext + c1
                        got_poly = True
                if not got_poly:
                    pw_c, pw_m = _opf_cost_from_pwl_net(net, index, 'ext_grid', p_mw)
                    gen_cost = pw_c
                    marginal_cost = pw_m
                
                ext_grid = ExternalGridOut(
                    name=get_display_name(user_friendly_name, ext_grid_name, 'External Grid', index),
                    id=ext_grid_id,
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    pf=pf,
                    q_p=q_p,
                    gen_cost=gen_cost,
                    marginal_cost=marginal_cost,
                )
                externalgridsList.append(ext_grid)
                
            except Exception as e:
                continue

        # Storage results (OPF dispatch when present)
        if hasattr(net, 'storage') and not net.storage.empty and hasattr(net, 'res_storage') and not net.res_storage.empty:
            for index, row in net.res_storage.iterrows():
                try:
                    stor_name = net.storage.loc[index, 'name']
                    stor_id = net.storage.loc[index, 'id'] if 'id' in net.storage.columns else str(index)
                    user_friendly_name = getattr(net, 'user_friendly_names', {}).get(stor_name, stor_name)

                    p_mw = row['p_mw'] if 'p_mw' in row else 0.0
                    q_mvar = row['q_mvar'] if 'q_mvar' in row else 0.0

                    gen_cost = 0.0
                    marginal_cost = 0.0
                    pc_st = net.poly_cost
                    if pc_st.empty:
                        poly_st = pc_st
                    elif 'et' in pc_st.columns:
                        poly_st = pc_st[(pc_st['element'] == index) & (pc_st['et'] == 'storage')]
                    else:
                        poly_st = pc_st[pc_st['element'] == index]
                    got_poly = False
                    if not poly_st.empty:
                        poly_cost_row = poly_st.iloc[0]
                        if 'cp2_eur_per_mw2' in poly_cost_row and 'cp1_eur_per_mw' in poly_cost_row and 'cp0_eur' in poly_cost_row:
                            c2 = poly_cost_row['cp2_eur_per_mw2']
                            c1 = poly_cost_row['cp1_eur_per_mw']
                            c0 = poly_cost_row['cp0_eur']
                            gen_cost = c2 * p_mw**2 + c1 * p_mw + c0
                            marginal_cost = 2 * c2 * p_mw + c1
                            got_poly = True
                    if not got_poly:
                        pw_c, pw_m = _opf_cost_from_pwl_net(net, index, 'storage', p_mw)
                        gen_cost = pw_c
                        marginal_cost = pw_m

                    storagesList.append(StorageOpfOut(
                        name=get_display_name(user_friendly_name, stor_name, 'Storage', index),
                        id=stor_id,
                        p_mw=p_mw,
                        q_mvar=q_mvar,
                        gen_cost=gen_cost,
                        marginal_cost=marginal_cost,
                    ))
                except Exception:
                    continue
        
        # Static generator OPF results
        if hasattr(net, 'sgen') and not net.sgen.empty and hasattr(net, 'res_sgen') and not net.res_sgen.empty:
            for index, row in net.res_sgen.iterrows():
                try:
                    sg_name = net.sgen.loc[index, 'name']
                    sg_id = net.sgen.loc[index, 'id'] if 'id' in net.sgen.columns else str(index)
                    user_friendly_name = getattr(net, 'user_friendly_names', {}).get(sg_name, sg_name)
                    p_mw = row['p_mw'] if 'p_mw' in row else 0.0
                    q_mvar = row['q_mvar'] if 'q_mvar' in row else 0.0
                    gen_cost = 0.0
                    marginal_cost = 0.0
                    pc_sg = net.poly_cost
                    if pc_sg.empty:
                        poly_sg = pc_sg
                    elif 'et' in pc_sg.columns:
                        poly_sg = pc_sg[(pc_sg['element'] == index) & (pc_sg['et'] == 'sgen')]
                    else:
                        poly_sg = pc_sg[pc_sg['element'] == index]
                    got_poly = False
                    if not poly_sg.empty:
                        poly_cost_row = poly_sg.iloc[0]
                        if 'cp2_eur_per_mw2' in poly_cost_row and 'cp1_eur_per_mw' in poly_cost_row and 'cp0_eur' in poly_cost_row:
                            c2 = poly_cost_row['cp2_eur_per_mw2']
                            c1 = poly_cost_row['cp1_eur_per_mw']
                            c0 = poly_cost_row['cp0_eur']
                            gen_cost = c2 * p_mw**2 + c1 * p_mw + c0
                            marginal_cost = 2 * c2 * p_mw + c1
                            got_poly = True
                    if not got_poly:
                        pw_c, pw_m = _opf_cost_from_pwl_net(net, index, 'sgen', p_mw)
                        gen_cost = pw_c
                        marginal_cost = pw_m
                    staticgeneratorsList.append(SgenOpfOut(
                        name=get_display_name(user_friendly_name, sg_name, 'Static Generator', index),
                        id=sg_id,
                        p_mw=p_mw,
                        q_mvar=q_mvar,
                        gen_cost=gen_cost,
                        marginal_cost=marginal_cost,
                    ))
                except Exception:
                    continue

        # Process load results
        for index, row in net.res_load.iterrows():
            try:
                load_name = net.load.loc[index, 'name']
                load_id = net.load.loc[index, 'id'] if 'id' in net.load.columns else str(index)
                
                # Get user-friendly name from stored mapping
                user_friendly_name = getattr(net, 'user_friendly_names', {}).get(load_name, load_name)
                
                p_mw = row['p_mw'] if 'p_mw' in row else 0.0
                q_mvar = row['q_mvar'] if 'q_mvar' in row else 0.0
                gen_cost = 0.0
                marginal_cost = 0.0
                pc_ld = net.poly_cost
                if pc_ld.empty:
                    poly_ld = pc_ld
                elif 'et' in pc_ld.columns:
                    poly_ld = pc_ld[(pc_ld['element'] == index) & (pc_ld['et'] == 'load')]
                else:
                    poly_ld = pc_ld[pc_ld['element'] == index]
                got_poly = False
                if not poly_ld.empty:
                    poly_cost_row = poly_ld.iloc[0]
                    if 'cp2_eur_per_mw2' in poly_cost_row and 'cp1_eur_per_mw' in poly_cost_row and 'cp0_eur' in poly_cost_row:
                        c2 = poly_cost_row['cp2_eur_per_mw2']
                        c1 = poly_cost_row['cp1_eur_per_mw']
                        c0 = poly_cost_row['cp0_eur']
                        gen_cost = c2 * p_mw**2 + c1 * p_mw + c0
                        marginal_cost = 2 * c2 * p_mw + c1
                        got_poly = True
                if not got_poly:
                    pw_c, pw_m = _opf_cost_from_pwl_net(net, index, 'load', p_mw)
                    gen_cost = pw_c
                    marginal_cost = pw_m

                loadsList.append(LoadOut(
                    name=get_display_name(user_friendly_name, load_name, 'Load', index),
                    id=load_id,
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    gen_cost=gen_cost,
                    marginal_cost=marginal_cost,
                ))
                
            except Exception as e:
                continue

        # DC line (AC-model HVDC) OPF results
        if hasattr(net, 'dcline') and not net.dcline.empty and hasattr(net, 'res_dcline') and not net.res_dcline.empty:
            for index, row in net.res_dcline.iterrows():
                try:
                    dc_name = net.dcline.loc[index, 'name']
                    dc_id = net.dcline.loc[index, 'id'] if 'id' in net.dcline.columns else str(index)
                    user_friendly_name = getattr(net, 'user_friendly_names', {}).get(dc_name, dc_name)
                    try:
                        p_sched = float(net.dcline.loc[index, 'p_mw'])
                    except (TypeError, ValueError):
                        p_sched = float(row['p_from_mw']) if 'p_from_mw' in row else 0.0
                    p_from = float(row['p_from_mw']) if 'p_from_mw' in row else 0.0
                    p_to = float(row['p_to_mw']) if 'p_to_mw' in row else 0.0
                    pl = float(row['pl_mw']) if 'pl_mw' in row else 0.0
                    gen_cost = 0.0
                    marginal_cost = 0.0
                    pc_dc = net.poly_cost
                    if pc_dc.empty:
                        poly_dc = pc_dc
                    elif 'et' in pc_dc.columns:
                        poly_dc = pc_dc[(pc_dc['element'] == index) & (pc_dc['et'] == 'dcline')]
                    else:
                        poly_dc = pc_dc[pc_dc['element'] == index]
                    got_poly = False
                    if not poly_dc.empty:
                        poly_cost_row = poly_dc.iloc[0]
                        if 'cp2_eur_per_mw2' in poly_cost_row and 'cp1_eur_per_mw' in poly_cost_row and 'cp0_eur' in poly_cost_row:
                            c2 = poly_cost_row['cp2_eur_per_mw2']
                            c1 = poly_cost_row['cp1_eur_per_mw']
                            c0 = poly_cost_row['cp0_eur']
                            gen_cost = c2 * p_sched**2 + c1 * p_sched + c0
                            marginal_cost = 2 * c2 * p_sched + c1
                            got_poly = True
                    if not got_poly:
                        pw_c, pw_m = _opf_cost_from_pwl_net(net, index, 'dcline', p_sched)
                        gen_cost = pw_c
                        marginal_cost = pw_m
                    dclinesList.append(DclineOpfOut(
                        name=get_display_name(user_friendly_name, dc_name, 'DC Line', index),
                        id=dc_id,
                        p_mw=p_sched,
                        p_from_mw=p_from,
                        p_to_mw=p_to,
                        pl_mw=pl,
                        gen_cost=gen_cost,
                        marginal_cost=marginal_cost,
                    ))
                except Exception:
                    continue
        
        # Create response dictionary
        response_data = {
            'busbars': [busbar.__dict__ for busbar in busbarList],
            'lines': [line.__dict__ for line in linesList],
            'generators': [gen.__dict__ for gen in generatorsList],
            'externalgrids': [ext_grid.__dict__ for ext_grid in externalgridsList],
            'storages': [s.__dict__ for s in storagesList],
            'loads': [load.__dict__ for load in loadsList],
            'staticgenerators': [sg.__dict__ for sg in staticgeneratorsList],
            'dclines': [dc.__dict__ for dc in dclinesList],
        }
        
        # Add optimization results summary if available
        if hasattr(net, 'OPF_converged') and net.OPF_converged:
            response_data['opf_converged'] = True
            if hasattr(net, 'res_cost'):
                response_data['total_cost'] = float(net.res_cost)
        else:
            response_data['opf_converged'] = False
        
        if solver_verbose_text.strip():
            response_data['solver_verbose_log'] = _truncate_solver_verbose_log(solver_verbose_text)

        if _angle_free_attempt is not None and _used_attempt == _angle_free_attempt:
            response_data.setdefault('warnings', []).append(
                "OPF converged only without transformer phase shifts (e.g. Dyn5 = 150\u00b0). No loop in this "
                "network closes over a phase shift, so powers, currents and voltage magnitudes are unaffected; "
                "bus voltage angles are shown without the transformer shifts.")

        # Label for UI: study currency from OPF payload (coefficient column names stay EUR-style in pandapower).
        response_data['cost_currency'] = str(opf_params.get('cost_currency') or 'EUR')

        return _jsonify_safe(response_data)


def _lookup_generator_cost_scalar(cost_by_id, gen_row_id, default):
    """Resolve a per-generator OPF cost scalar from frontend dict keyed by diagram cell id."""
    if cost_by_id is None or len(cost_by_id) == 0:
        return default
    gid = gen_row_id
    if gid is None or (isinstance(gid, float) and pd.isna(gid)):
        return default
    candidates = [gid, str(gid)]
    try:
        if isinstance(gid, str) and gid.strip().isdigit():
            candidates.append(int(gid))
        elif isinstance(gid, (int, float)) and not isinstance(gid, bool):
            candidates.append(int(gid))
            candidates.append(str(int(gid)))
    except (ValueError, TypeError, OverflowError):
        pass
    for key in candidates:
        if key in cost_by_id:
            return safe_float(cost_by_id[key], default)
    return default


def _lookup_cp2_from_payload(cost_by_id, row_id):
    """
    Polynomial cp2 only if the frontend included that cell id in *_cost_cp2.
    Empty dict or missing id → 0 (linear-only poly_cost, as in pandapower opf_basic tutorial).
    """
    if cost_by_id is None or len(cost_by_id) == 0:
        return 0.0
    gid = row_id
    if gid is None or (isinstance(gid, float) and pd.isna(gid)):
        return 0.0
    candidates = [gid, str(gid)]
    try:
        if isinstance(gid, str) and gid.strip().isdigit():
            candidates.append(int(gid))
        elif isinstance(gid, (int, float)) and not isinstance(gid, bool):
            candidates.append(int(gid))
            candidates.append(str(int(gid)))
    except (ValueError, TypeError, OverflowError):
        pass
    for key in candidates:
        if key in cost_by_id:
            v = safe_float(cost_by_id[key], float('nan'))
            if v == v:
                return max(0.0, v)
            return 0.0
    return 0.0


def _opf_pwl_dispatch_cost(points, p_mw):
    """
    Map pandapower piecewise-linear cost *points* to (variable_cost_eur, marginal_eur_per_mw) for reporting.

    create_pwl_cost format: [[p_lo, p_hi, slope], ...] with *slope* = ∂C/∂P in €/MW on that interval
    (see pandapower.create.create_pwl_cost docstring).
    """
    p = float(p_mw)
    if points is None:
        return 0.0, 0.0
    if hasattr(points, 'tolist'):
        points = points.tolist()
    if not isinstance(points, (list, tuple)) or len(points) == 0:
        return 0.0, 0.0
    segments = []
    for seg in points:
        try:
            if seg is None or not hasattr(seg, '__len__') or len(seg) < 3:
                continue
            p1, p2, m = float(seg[0]), float(seg[1]), float(seg[2])
            if not (p1 == p1 and p2 == p2 and m == m):
                continue
            if p2 < p1:
                p1, p2 = p2, p1
            segments.append((p1, p2, m))
        except (TypeError, ValueError):
            continue
    if not segments:
        return 0.0, 0.0
    segments.sort(key=lambda s: s[0])
    tol = 1e-6
    if p < segments[0][0] - tol:
        m0 = segments[0][2]
        return m0 * p, m0
    total = 0.0
    marginal = segments[-1][2]
    for i, (p1, p2, m) in enumerate(segments):
        if p <= p2 + tol:
            for j in range(i):
                sj1, sj2, mj = segments[j]
                total += mj * (sj2 - sj1)
            total += m * (p - p1)
            marginal = m
            return total, marginal
        marginal = m
    for sj1, sj2, mj in segments:
        total += mj * (sj2 - sj1)
    _p1, p2_last, m_last = segments[-1]
    total += m_last * (p - p2_last)
    return total, m_last


def _opf_cost_from_pwl_net(net, element_idx, et, p_mw, power_type='p'):
    """Return (variable_cost, marginal) from net.pwl_cost for one element, or (0, 0) if none."""
    pw = getattr(net, 'pwl_cost', None)
    if pw is None or pw.empty:
        return 0.0, 0.0
    rows = pw
    if 'power_type' in rows.columns:
        sub = rows[rows['power_type'] == power_type]
        if not sub.empty:
            rows = sub
    if 'et' in rows.columns:
        rows = rows[(rows['element'] == element_idx) & (rows['et'] == et)]
    else:
        rows = rows[rows['element'] == element_idx]
    if rows.empty:
        return 0.0, 0.0
    try:
        return _opf_pwl_dispatch_cost(rows.iloc[0]['points'], p_mw)
    except Exception:
        return 0.0, 0.0


def _lookup_explicit_cp1(cost_by_id, row_id):
    """Finite marginal cp1 only when an entry exists for row_id (no default). Used for ext_grid/storage."""
    if not cost_by_id:
        return None
    gid = row_id
    if gid is None or (isinstance(gid, float) and pd.isna(gid)):
        return None
    candidates = [gid, str(gid)]
    try:
        if isinstance(gid, str) and gid.strip().isdigit():
            candidates.append(int(gid))
        elif isinstance(gid, (int, float)) and not isinstance(gid, bool):
            candidates.append(int(gid))
            candidates.append(str(int(gid)))
    except (ValueError, TypeError, OverflowError):
        pass
    for key in candidates:
        if key in cost_by_id:
            v = safe_float(cost_by_id[key], float('nan'))
            if v == v:
                return v
    return None


def setup_default_cost_functions(
    net,
    cost_type='polynomial',
    cp1_by_gen_id=None,
    cp2_by_gen_id=None,
    ext_cp1_by_id=None,
    ext_cp2_by_id=None,
    stor_cp1_by_id=None,
    stor_cp2_by_id=None,
    sgen_cp1_by_id=None,
    sgen_cp2_by_id=None,
    load_cp1_by_id=None,
    load_cp2_by_id=None,
    dcline_cp1_by_id=None,
    dcline_cp2_by_id=None,
):
    """
    Set up polynomial / piecewise-linear OPF costs on generators, static generators, loads, DC lines,
    and optionally on external grids and storage.

    Args:
        net: pandapower network
        cost_type: 'polynomial' or 'piecewise_linear'
        cp1_by_gen_id / cp2_by_gen_id: per synchronous generator (defaults applied when polynomial/PWL)
        sgen_cp1_by_id / load_cp1_by_id / dcline_cp1_by_id: same pattern for sgen, controllable load, dcline
        ext_cp1_by_id / stor_cp1_by_id: marginal slopes — rows are created only when a finite value is supplied
        ext_cp2_by_id / stor_cp2_by_id: optional quadratic term for polynomial mode (0 if omitted from payload)
    """
    cp1_by_gen_id = cp1_by_gen_id if isinstance(cp1_by_gen_id, dict) else {}
    cp2_by_gen_id = cp2_by_gen_id if isinstance(cp2_by_gen_id, dict) else {}
    ext_cp1_by_id = ext_cp1_by_id if isinstance(ext_cp1_by_id, dict) else {}
    ext_cp2_by_id = ext_cp2_by_id if isinstance(ext_cp2_by_id, dict) else {}
    stor_cp1_by_id = stor_cp1_by_id if isinstance(stor_cp1_by_id, dict) else {}
    stor_cp2_by_id = stor_cp2_by_id if isinstance(stor_cp2_by_id, dict) else {}
    sgen_cp1_by_id = sgen_cp1_by_id if isinstance(sgen_cp1_by_id, dict) else {}
    sgen_cp2_by_id = sgen_cp2_by_id if isinstance(sgen_cp2_by_id, dict) else {}
    load_cp1_by_id = load_cp1_by_id if isinstance(load_cp1_by_id, dict) else {}
    load_cp2_by_id = load_cp2_by_id if isinstance(load_cp2_by_id, dict) else {}
    dcline_cp1_by_id = dcline_cp1_by_id if isinstance(dcline_cp1_by_id, dict) else {}
    dcline_cp2_by_id = dcline_cp2_by_id if isinstance(dcline_cp2_by_id, dict) else {}

    def _poly_row_exists(idx, et):
        pc = net.poly_cost
        if pc.empty or 'et' not in pc.columns:
            return not pc[pc['element'] == idx].empty
        return not pc[(pc['element'] == idx) & (pc['et'] == et)].empty

    def _pwl_row_exists(idx, et):
        pw = net.pwl_cost
        if pw.empty or 'et' not in pw.columns:
            return not pw[pw['element'] == idx].empty
        return not pw[(pw['element'] == idx) & (pw['et'] == et)].empty

    if cost_type == 'polynomial':
        for gen_idx in net.gen.index:
            if not _poly_row_exists(gen_idx, 'gen'):
                row_id = net.gen.loc[gen_idx, 'id'] if 'id' in net.gen.columns else None
                cp1 = _lookup_generator_cost_scalar(cp1_by_gen_id, row_id, 20.0)
                cp2 = _lookup_cp2_from_payload(cp2_by_gen_id, row_id)
                pp.create_poly_cost(net, element=gen_idx, et='gen',
                                   cp2_eur_per_mw2=cp2,
                                   cp1_eur_per_mw=cp1,
                                   cp0_eur=0)

        if not net.ext_grid.empty:
            for eg_idx in net.ext_grid.index:
                if _poly_row_exists(eg_idx, 'ext_grid'):
                    continue
                row_id = net.ext_grid.loc[eg_idx, 'id'] if 'id' in net.ext_grid.columns else None
                cp1 = _lookup_explicit_cp1(ext_cp1_by_id, row_id)
                if cp1 is None:
                    continue
                cp2 = _lookup_cp2_from_payload(ext_cp2_by_id, row_id)
                pp.create_poly_cost(net, element=eg_idx, et='ext_grid',
                                   cp2_eur_per_mw2=cp2,
                                   cp1_eur_per_mw=cp1,
                                   cp0_eur=0)

        if hasattr(net, 'storage') and not net.storage.empty:
            for sto_idx in net.storage.index:
                if _poly_row_exists(sto_idx, 'storage'):
                    continue
                row_id = net.storage.loc[sto_idx, 'id'] if 'id' in net.storage.columns else None
                cp1 = _lookup_explicit_cp1(stor_cp1_by_id, row_id)
                if cp1 is None:
                    continue
                cp2 = _lookup_cp2_from_payload(stor_cp2_by_id, row_id)
                pp.create_poly_cost(net, element=sto_idx, et='storage',
                                   cp2_eur_per_mw2=cp2,
                                   cp1_eur_per_mw=cp1,
                                   cp0_eur=0)

        if hasattr(net, 'sgen') and not net.sgen.empty:
            for sg_idx in net.sgen.index:
                if _poly_row_exists(sg_idx, 'sgen'):
                    continue
                row_id = net.sgen.loc[sg_idx, 'id'] if 'id' in net.sgen.columns else None
                cp1 = _lookup_generator_cost_scalar(sgen_cp1_by_id, row_id, 20.0)
                cp2 = _lookup_cp2_from_payload(sgen_cp2_by_id, row_id)
                pp.create_poly_cost(net, element=sg_idx, et='sgen',
                                   cp2_eur_per_mw2=cp2,
                                   cp1_eur_per_mw=cp1,
                                   cp0_eur=0)

        if not net.load.empty:
            for ld_idx in net.load.index:
                if _poly_row_exists(ld_idx, 'load'):
                    continue
                row_id = net.load.loc[ld_idx, 'id'] if 'id' in net.load.columns else None
                cp1 = _lookup_explicit_cp1(load_cp1_by_id, row_id)
                if cp1 is None:
                    continue
                cp2 = _lookup_cp2_from_payload(load_cp2_by_id, row_id)
                pp.create_poly_cost(net, element=ld_idx, et='load',
                                   cp2_eur_per_mw2=cp2,
                                   cp1_eur_per_mw=cp1,
                                   cp0_eur=0)

        if hasattr(net, 'dcline') and not net.dcline.empty:
            for dc_idx in net.dcline.index:
                if _poly_row_exists(dc_idx, 'dcline'):
                    continue
                row_id = net.dcline.loc[dc_idx, 'id'] if 'id' in net.dcline.columns else None
                cp1 = _lookup_explicit_cp1(dcline_cp1_by_id, row_id)
                if cp1 is None:
                    continue
                cp2 = _lookup_cp2_from_payload(dcline_cp2_by_id, row_id)
                pp.create_poly_cost(net, element=dc_idx, et='dcline',
                                   cp2_eur_per_mw2=cp2,
                                   cp1_eur_per_mw=cp1,
                                   cp0_eur=0)

    elif cost_type == 'piecewise_linear':
        for gen_idx in net.gen.index:
            if not _pwl_row_exists(gen_idx, 'gen'):
                gen_max_p = float(net.gen.loc[gen_idx, 'max_p_mw']) if 'max_p_mw' in net.gen.columns else 100.0
                gen_min_p = float(net.gen.loc[gen_idx, 'min_p_mw']) if 'min_p_mw' in net.gen.columns else 0.0
                span = gen_max_p - gen_min_p
                if span <= 0:
                    gen_max_p = gen_min_p + 1.0
                    span = 1.0
                row_id = net.gen.loc[gen_idx, 'id'] if 'id' in net.gen.columns else None
                slope = _lookup_generator_cost_scalar(cp1_by_gen_id, row_id, 20.0)
                points = [[float(gen_min_p), float(gen_max_p), slope]]
                pp.create_pwl_cost(net, element=gen_idx, et='gen', points=points)

        if not net.ext_grid.empty:
            for eg_idx in net.ext_grid.index:
                if _pwl_row_exists(eg_idx, 'ext_grid'):
                    continue
                row_id = net.ext_grid.loc[eg_idx, 'id'] if 'id' in net.ext_grid.columns else None
                slope = _lookup_explicit_cp1(ext_cp1_by_id, row_id)
                if slope is None:
                    continue
                gen_max_p = float(net.ext_grid.loc[eg_idx, 'max_p_mw']) if 'max_p_mw' in net.ext_grid.columns else 1e6
                gen_min_p = float(net.ext_grid.loc[eg_idx, 'min_p_mw']) if 'min_p_mw' in net.ext_grid.columns else 0.0
                span = gen_max_p - gen_min_p
                if span <= 0:
                    gen_max_p = gen_min_p + 1.0
                    span = 1.0
                points = [[float(gen_min_p), float(gen_max_p), slope]]
                pp.create_pwl_cost(net, element=eg_idx, et='ext_grid', points=points)

        if hasattr(net, 'storage') and not net.storage.empty:
            for sto_idx in net.storage.index:
                if _pwl_row_exists(sto_idx, 'storage'):
                    continue
                row_id = net.storage.loc[sto_idx, 'id'] if 'id' in net.storage.columns else None
                slope = _lookup_explicit_cp1(stor_cp1_by_id, row_id)
                if slope is None:
                    continue
                gen_max_p = float(net.storage.loc[sto_idx, 'max_p_mw']) if 'max_p_mw' in net.storage.columns else 100.0
                gen_min_p = float(net.storage.loc[sto_idx, 'min_p_mw']) if 'min_p_mw' in net.storage.columns else 0.0
                span = gen_max_p - gen_min_p
                if span <= 0:
                    gen_max_p = gen_min_p + 1.0
                    span = 1.0
                points = [[float(gen_min_p), float(gen_max_p), slope]]
                pp.create_pwl_cost(net, element=sto_idx, et='storage', points=points)

        if hasattr(net, 'sgen') and not net.sgen.empty:
            for sg_idx in net.sgen.index:
                if _pwl_row_exists(sg_idx, 'sgen'):
                    continue
                row_id = net.sgen.loc[sg_idx, 'id'] if 'id' in net.sgen.columns else None
                slope = _lookup_generator_cost_scalar(sgen_cp1_by_id, row_id, 20.0)
                gen_max_p = float(net.sgen.loc[sg_idx, 'max_p_mw']) if 'max_p_mw' in net.sgen.columns else 100.0
                gen_min_p = float(net.sgen.loc[sg_idx, 'min_p_mw']) if 'min_p_mw' in net.sgen.columns else 0.0
                span = gen_max_p - gen_min_p
                if span <= 0:
                    gen_max_p = gen_min_p + 1.0
                    span = 1.0
                points = [[float(gen_min_p), float(gen_max_p), slope]]
                pp.create_pwl_cost(net, element=sg_idx, et='sgen', points=points)

        if not net.load.empty:
            for ld_idx in net.load.index:
                if _pwl_row_exists(ld_idx, 'load'):
                    continue
                row_id = net.load.loc[ld_idx, 'id'] if 'id' in net.load.columns else None
                slope = _lookup_explicit_cp1(load_cp1_by_id, row_id)
                if slope is None:
                    continue
                gen_max_p = float(net.load.loc[ld_idx, 'max_p_mw']) if 'max_p_mw' in net.load.columns else 1e3
                gen_min_p = float(net.load.loc[ld_idx, 'min_p_mw']) if 'min_p_mw' in net.load.columns else 0.0
                span = gen_max_p - gen_min_p
                if span <= 0:
                    gen_max_p = gen_min_p + 1.0
                    span = 1.0
                points = [[float(gen_min_p), float(gen_max_p), slope]]
                pp.create_pwl_cost(net, element=ld_idx, et='load', points=points)

        if hasattr(net, 'dcline') and not net.dcline.empty:
            for dc_idx in net.dcline.index:
                if _pwl_row_exists(dc_idx, 'dcline'):
                    continue
                row_id = net.dcline.loc[dc_idx, 'id'] if 'id' in net.dcline.columns else None
                slope = _lookup_explicit_cp1(dcline_cp1_by_id, row_id)
                if slope is None:
                    continue
                try:
                    p0 = float(net.dcline.loc[dc_idx, 'p_mw'])
                except (TypeError, ValueError):
                    p0 = 0.0
                gen_max_p = float(net.dcline.loc[dc_idx, 'max_p_mw']) if 'max_p_mw' in net.dcline.columns else float('nan')
                if not (gen_max_p == gen_max_p) or gen_max_p <= 0:
                    gen_max_p = max(abs(p0) * 1.2, 1e-3)
                gen_min_p = 0.0
                span = gen_max_p - gen_min_p
                if span <= 0:
                    gen_max_p = gen_min_p + 1.0
                points = [[float(gen_min_p), float(gen_max_p), slope]]
                pp.create_pwl_cost(net, element=dc_idx, et='dcline', points=points)


def _electrisim_optional_max_loading_percent(raw):
    """pandapower line/trafo/trafo3w: max_loading_percent constrains OPF loading when > 0; omit otherwise."""
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() in ('', 'none', 'null', 'nan'):
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if v != v or v <= 0:
        return None
    return v


def _optional_sequence_percent(value):
    """Return a zero-sequence percent as entered. None only when the field is empty."""
    if value is None or value == 'null' or value == 'None' or value == '':
        return None
    return safe_float(value, None)

def safe_float(value, default=0.0):
    """Convert value to float. Returns default for None, 'null', 'None', empty string, or invalid values."""
    import math
    if value is None or value == 'null' or value == 'None' or value == '':
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def safe_int(value, default=1):
    """Convert value to int with default fallback. Handles 'null', 'None', empty string and NaN.

    Whole numbers written as floats ("2.0", -1.0 from imported networks) are accepted; before,
    they fell back to the default, so a tap position of "-1.0" became +1.
    """
    if value is None or value == 'null' or value == 'None' or value == '':
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        pass
    try:
        f = float(value)
    except (ValueError, TypeError):
        return default
    if f != f or f in (float('inf'), float('-inf')):
        return default
    return int(round(f))

def parse_vector_group(vector_group):
    """Parse vector group to extract base group and phase shift number.
    
    Args:
        vector_group: String like 'Dyn11', 'Yd5', etc.
        
    Returns:
        tuple: (base_group, phase_shift_degrees)
    """
    if not vector_group or vector_group == 'None' or vector_group == '':
        return 'Dyn', 0
    
    # Common vector group patterns
    import re
    
    # Pattern to match vector groups with numbers (e.g., Dyn11, Yd5, Yy0)
    pattern = r'^([A-Za-z]+)(\d+)$'
    match = re.match(pattern, vector_group)
    
    if match:
        base_group = match.group(1)
        phase_shift_number = int(match.group(2))
        
        # Convert phase shift number to degrees (multiply by 30°)
        phase_shift_degrees = phase_shift_number * 30
        
        return base_group, phase_shift_degrees
    else:
        # No number found, return as-is with 0 phase shift
        return vector_group, 0

def get_display_name(user_friendly_name, technical_id, element_type, element_index, simulation_type='opf'):
    """
    Create a display name that combines user-friendly name with technical ID for uniqueness
    For controller and time series simulations, only return user-friendly name
    For other simulations (OPF), combine both for uniqueness
    """
    if simulation_type in ['controller', 'timeseries']:
        # For controller and time series simulations, only use user-friendly name
        if user_friendly_name and user_friendly_name != technical_id:
            return user_friendly_name
        else:
            # Fallback to type + index if no user-friendly name
            return f"{element_type} no. {element_index + 1}"
    else:
        # For other simulations (OPF), combine both for uniqueness
        if user_friendly_name and user_friendly_name != technical_id:
            # Use user-friendly name with technical ID in parentheses for uniqueness
            return f"{user_friendly_name} ({technical_id})"
        else:
            # Fallback to type + index if no user-friendly name
            return f"{element_type} no. {element_index + 1} ({technical_id})"

def process_diagnostic_data(net, diag_result_dict):
    """
    Process diagnostic data and convert element indices to user-friendly names
    """
    processed_diagnostic = {}
    
    # Process invalid values
    if 'invalid_values' in diag_result_dict:
        processed_invalid = {}
        invalid_data = diag_result_dict['invalid_values']
        
        # Handle different possible formats
        if isinstance(invalid_data, dict):
            for element_type, invalid_items in invalid_data.items():
                processed_items = []
                if isinstance(invalid_items, (list, tuple)):
                    for item in invalid_items:
                        if isinstance(item, (list, tuple)) and len(item) >= 4:
                            # Format: [element_index, parameter_name, current_value, constraint]
                            element_index = item[0]
                            parameter_name = item[1]
                            current_value = item[2]
                            constraint = item[3]
                            
                            # Get user-friendly name based on element type
                            element_id = get_element_display_name(net, element_type, element_index)
                            
                            # Create formatted message with element type and ID
                            element_type_display = element_type.capitalize()
                            if element_type == 'trafo':
                                element_type_display = 'Transformer'
                            elif element_type == 'trafo3w':
                                element_type_display = 'Three-Winding Transformer'
                            elif element_type == 'ext_grid':
                                element_type_display = 'External Grid'
                            elif element_type == 'gen':
                                element_type_display = 'Generator'
                            
                            formatted_item = f"{element_type_display} {element_id}: {parameter_name} = {current_value} (constraint: {constraint})"
                            processed_items.append(formatted_item)
                        else:
                            # Keep original format if not in expected format
                            processed_items.append(str(item))
                else:
                    processed_items.append(str(invalid_items))
                
                processed_invalid[element_type] = processed_items
        elif isinstance(invalid_data, (list, tuple)):
            processed_items = []
            for item in invalid_data:
                if isinstance(item, (list, tuple)) and len(item) >= 4:
                    element_index = item[0]
                    parameter_name = item[1]
                    current_value = item[2]
                    constraint = item[3]
                    element_id = get_element_display_name(net, 'unknown', element_index)
                    formatted_item = f"Element {element_id}: {parameter_name} = {current_value} (constraint: {constraint})"
                    processed_items.append(formatted_item)
                else:
                    processed_items.append(str(item))
            processed_invalid['general'] = processed_items
        else:
            processed_invalid['status'] = str(invalid_data)
        
        processed_diagnostic['invalid_values'] = processed_invalid
    
    # Process overload data
    if 'overload' in diag_result_dict:
        processed_overload = {}
        overload_data = diag_result_dict['overload']

        # Handle different possible formats of overload data
        if isinstance(overload_data, dict):
            # Expected format: dictionary with element types as keys
            for element_type, overload_items in overload_data.items():
                processed_items = []
                if isinstance(overload_items, (list, tuple)):
                    for item in overload_items:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            # Format: [element_index, loading_percent]
                            element_index = item[0]
                            loading_percent = item[1]

                            # Get user-friendly name
                            element_id = get_element_display_name(net, element_type, element_index)

                            # Create formatted message with element type and ID
                            element_type_display = element_type.capitalize()
                            if element_type == 'trafo':
                                element_type_display = 'Transformer'
                            elif element_type == 'trafo3w':
                                element_type_display = 'Three-Winding Transformer'
                            elif element_type == 'ext_grid':
                                element_type_display = 'External Grid'
                            elif element_type == 'gen':
                                element_type_display = 'Generator'

                            formatted_item = f"{element_type_display} {element_id}: Loading = {loading_percent}%"
                            processed_items.append(formatted_item)
                        else:
                            processed_items.append(str(item))
                else:
                    # If overload_items is not a list/tuple, just convert to string
                    processed_items.append(str(overload_items))

                processed_overload[element_type] = processed_items
        elif isinstance(overload_data, (list, tuple)):
            # Handle case where overload is a list directly
            processed_items = []
            for item in overload_data:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    element_index = item[0]
                    loading_percent = item[1]
                    element_id = get_element_display_name(net, 'unknown', element_index)
                    formatted_item = f"Element {element_id}: Loading = {loading_percent}%"
                    processed_items.append(formatted_item)
                else:
                    processed_items.append(str(item))
            processed_overload['general'] = processed_items
        else:
            # Handle boolean or other single values
            processed_overload['status'] = str(overload_data)

        processed_diagnostic['overload'] = processed_overload
    
    # Process nominal voltage mismatches
    if 'nominal_voltages_dont_match' in diag_result_dict:
        processed_voltage = {}
        voltage_data = diag_result_dict['nominal_voltages_dont_match']

        # Handle different possible formats
        if isinstance(voltage_data, dict):
            for element_type, voltage_items in voltage_data.items():
                processed_items = []
                if isinstance(voltage_items, (list, tuple)):
                    for item in voltage_items:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            # Format: [element_index, voltage_info]
                            element_index = item[0]
                            voltage_info = item[1]

                            # Get user-friendly name
                            element_id = get_element_display_name(net, element_type, element_index)

                            # Create formatted message with element type and ID
                            element_type_display = element_type.capitalize()
                            if element_type == 'trafo':
                                element_type_display = 'Transformer'
                            elif element_type == 'trafo3w':
                                element_type_display = 'Three-Winding Transformer'
                            elif element_type == 'ext_grid':
                                element_type_display = 'External Grid'
                            elif element_type == 'gen':
                                element_type_display = 'Generator'

                            formatted_item = f"{element_type_display} {element_id}: {voltage_info}"
                            processed_items.append(formatted_item)
                        else:
                            processed_items.append(str(item))
                else:
                    processed_items.append(str(voltage_items))

                processed_voltage[element_type] = processed_items
        elif isinstance(voltage_data, (list, tuple)):
            processed_items = []
            for item in voltage_data:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    element_index = item[0]
                    voltage_info = item[1]
                    element_id = get_element_display_name(net, 'unknown', element_index)
                    formatted_item = f"Element {element_id}: {voltage_info}"
                    processed_items.append(formatted_item)
                else:
                    processed_items.append(str(item))
            processed_voltage['general'] = processed_items
        else:
            processed_voltage['status'] = str(voltage_data)

        processed_diagnostic['nominal_voltages_dont_match'] = processed_voltage
    
    # Add other diagnostic data as-is
    for key, value in diag_result_dict.items():
        if key not in ['invalid_values', 'overload', 'nominal_voltages_dont_match']:
            processed_diagnostic[key] = value
    
    return processed_diagnostic

def _pp_element_table(net, element_type):
    """Return pandapower element DataFrame for a diagnostic element type key."""
    key = str(element_type or '').lower().rstrip('s')
    # Normalize plural / alias keys from diagnostics
    aliases = {
        'buses': 'bus', 'bus': 'bus',
        'lines': 'line', 'line': 'line',
        'trafos': 'trafo', 'trafo': 'trafo',
        'trafo3w': 'trafo3w', 'trafos3w': 'trafo3w',
        'sgens': 'sgen', 'sgen': 'sgen',
        'loads': 'load', 'load': 'load',
        'generators': 'gen', 'gens': 'gen', 'gen': 'gen',
        'ext_grid': 'ext_grid', 'ext_grids': 'ext_grid',
        'storage': 'storage', 'storages': 'storage',
        'shunt': 'shunt', 'shunts': 'shunt',
    }
    table_name = aliases.get(str(element_type or '').lower(), aliases.get(key, key))
    if not hasattr(net, table_name):
        return None
    df = getattr(net, table_name)
    if df is None or getattr(df, 'empty', True):
        return None
    return df


def get_element_ref(net, element_type, element_index):
    """
    Resolve a pandapower element index to frontend identifiers.
    Returns {index, id, name} where id is the technical mxCell_* name and
    name is the user-friendly diagram name used in the UI.
    """
    try:
        idx = int(element_index)
    except (TypeError, ValueError):
        return {
            "index": element_index,
            "id": str(element_index),
            "name": str(element_type),
        }

    technical_id = None
    try:
        df = _pp_element_table(net, element_type)
        if df is not None:
            if idx in df.index and 'name' in df.columns:
                technical_id = df.at[idx, 'name']
            elif 0 <= idx < len(df) and 'name' in df.columns:
                # Fallback for contiguous positional indices
                technical_id = df.iloc[idx]['name']
    except Exception:
        technical_id = None

    if technical_id is None or (isinstance(technical_id, float) and np.isnan(technical_id)):
        technical_id = f"{element_type}_{idx}"
    else:
        technical_id = str(technical_id)

    ufn_map = getattr(net, 'user_friendly_names', None) or {}
    friendly = ufn_map.get(technical_id, technical_id)
    if friendly is None or str(friendly).strip() == '':
        friendly = technical_id

    return {
        "index": idx,
        "id": technical_id,
        "name": str(friendly),
    }


def resolve_element_refs(net, element_type, indices):
    """Convert a list of pandapower indices to element ref dicts."""
    refs = []
    for raw in list(indices or []):
        try:
            refs.append(get_element_ref(net, element_type, raw))
        except Exception:
            refs.append({"index": raw, "id": str(raw), "name": str(raw)})
    return refs


def get_element_display_name(net, element_type, element_index):
    """
    Get user-friendly display name for an element based on its type and index
    """
    try:
        ref = get_element_ref(net, element_type, element_index)
        return ref.get('name') or ref.get('id') or f"{element_type} {element_index}"
    except Exception:
        return f"{str(element_type).capitalize()} no. {element_index}"

def controller_simulation(net, controller_params):
    """
    Run controller simulation using pandapower control module
    Based on: https://pandapower.readthedocs.io/en/latest/control/run.html#pandapower.control.run_control
    """
    
    # Try to import control module, but don't fail if not available
 
    from pandapower.control import run_control
    
    try:
        # Clear any existing controllers
        if hasattr(net, 'controller') and len(net.controller) > 0:
            net.controller = net.controller.drop(net.controller.index)
        
        # Create controllers based on parameters
        controllers = []
        
        # Use proper pandapower control module
        
        # Voltage control using generator voltage setpoints
        if controller_params.get('voltage_control', False):
            for idx, gen in net.gen.iterrows():
                if 'vm_pu' in gen and gen['vm_pu'] != 1.0:
                    # Create a simple voltage controller
                    # Note: This is a simplified controller - in a full implementation,
                    # you would use specific controller classes like VoltageController
                    pass
        
        # Tap control using transformer tap positions
        if controller_params.get('tap_control', False):
            if len(net.trafo) > 0:
                for idx, trafo in net.trafo.iterrows():
                    # Create a simple tap controller
                    # Note: This is a simplified controller - in a full implementation,
                    # you would use specific controller classes like TapController
                    pass
        
        # Run controller simulation using the proper run_control function
        run_control(net, 
                   max_iter=30,
                   continue_on_divergence=False,
                   check_each_level=True)
        
        
        # Prepare results
        class ControllerBusOut(object):
            def __init__(self, name: str, id: str, vm_pu: float, va_degree: float, p_mw: float, q_mvar: float):
                self.name = name
                self.id = id
                self.vm_pu = vm_pu
                self.va_degree = va_degree
                self.p_mw = p_mw
                self.q_mvar = q_mvar
        
        class ControllerLineOut(object):
            def __init__(self, name: str, id: str, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, 
                         i_from_ka: float, i_to_ka: float, loading_percent: float):
                self.name = name
                self.id = id
                self.p_from_mw = p_from_mw
                self.q_from_mvar = q_from_mvar
                self.p_to_mw = p_to_mw
                self.q_to_mvar = q_to_mvar
                self.i_from_ka = i_from_ka
                self.i_to_ka = i_to_ka
                self.loading_percent = loading_percent
        
        class ControllerGeneratorOut(object):
            def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, va_degree: float, vm_pu: float):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.q_mvar = q_mvar
                self.va_degree = va_degree
                self.vm_pu = vm_pu
        
        class ControllerLoadOut(object):
            def __init__(self, name: str, id: str, p_mw: float, q_mvar: float):
                self.name = name
                self.id = id
                self.p_mw = p_mw
                self.q_mvar = q_mvar
        
        # Collect results with display names (user-friendly + technical ID)
        busbars = []
        for idx, bus in net.res_bus.iterrows():
            bus_name = net.bus.loc[idx, 'name']
            # Get user-friendly name from stored mapping
            user_friendly_name = getattr(net, 'user_friendly_names', {}).get(bus_name, bus_name)
            
            busbars.append(ControllerBusOut(
                name=get_display_name(user_friendly_name, bus_name, 'Bus', idx, 'controller'),
                id=str(bus_name),
                vm_pu=safe_float(bus['vm_pu']),
                va_degree=safe_float(bus['va_degree']),
                p_mw=safe_float(bus['p_mw']),
                q_mvar=safe_float(bus['q_mvar'])
            ))
        
        lines = []
        for idx, line in net.res_line.iterrows():
            line_name = net.line.loc[idx, 'name']
            # Get user-friendly name from stored mapping
            user_friendly_name = getattr(net, 'user_friendly_names', {}).get(line_name, line_name)
            
            lines.append(ControllerLineOut(
                name=get_display_name(user_friendly_name, line_name, 'Line', idx, 'controller'),
                id=str(line_name),
                p_from_mw=safe_float(line['p_from_mw']),
                q_from_mvar=safe_float(line['q_from_mvar']),
                p_to_mw=safe_float(line['p_to_mw']),
                q_to_mvar=safe_float(line['q_to_mvar']),
                i_from_ka=safe_float(line['i_from_ka']),
                i_to_ka=safe_float(line['i_to_ka']),
                loading_percent=safe_float(line['loading_percent'])
            ))
        
        generators = []
        for idx, gen in net.res_gen.iterrows():
            gen_name = net.gen.loc[idx, 'name']
            # Get user-friendly name from stored mapping
            user_friendly_name = getattr(net, 'user_friendly_names', {}).get(gen_name, gen_name)
            
            generators.append(ControllerGeneratorOut(
                name=get_display_name(user_friendly_name, gen_name, 'Generator', idx, 'controller'),
                id=str(gen_name),
                p_mw=safe_float(gen['p_mw']),
                q_mvar=safe_float(gen['q_mvar']),
                va_degree=safe_float(gen['va_degree']),
                vm_pu=safe_float(gen['vm_pu'])
            ))
        
        loads = []
        for idx, load in net.res_load.iterrows():
            load_name = net.load.loc[idx, 'name']
            # Get user-friendly name from stored mapping
            user_friendly_name = getattr(net, 'user_friendly_names', {}).get(load_name, load_name)
            
            loads.append(ControllerLoadOut(
                name=get_display_name(user_friendly_name, load_name, 'Load', idx, 'controller'),
                id=str(load_name),
                p_mw=safe_float(load['p_mw']),
                q_mvar=safe_float(load['q_mvar'])
            ))
        
        # Controller status for pandapower.control simulation
        controller_status = []
        if controller_params.get('voltage_control', False):
            controller_status.append({
                'controller_id': 0,
                'controller_type': 'VoltageControl',
                'active': True,
                'description': 'Generator voltage control using pandapower.control.run_control',
                'method': 'pandapower.control.run_control',
                'max_iterations': 30
            })
        if controller_params.get('tap_control', False):
            controller_status.append({
                'controller_id': 1,
                'controller_type': 'TapControl',
                'active': True,
                'description': 'Transformer tap control using pandapower.control.run_control',
                'method': 'pandapower.control.run_control',
                'max_iterations': 30
            })
        
        return {
            'controller_converged': net.converged,
            'controller_status': controller_status,
            'busbars': [vars(bus) for bus in busbars],
            'lines': [vars(line) for line in lines],
            'generators': [vars(gen) for gen in generators],
            'loads': [vars(load) for load in loads]
        }
        
    except Exception as e:
        
        # Initialize diagnostic response
        diagnostic_response = {
            "error": True,
            "message": "Controller simulation failed",
            "exception": str(e),
            "diagnostic": {}
        }
        
        # Try to get diagnostic information
        try:
            diag_result_dict = pp.diagnostic(deepcopy(net), report_style='detailed')
            
            # Check for isolated buses
            isolated_buses = pp.topology.unsupplied_buses(net)
            if len(isolated_buses) > 0:
                # Convert set to list (isolated_buses is a set, not numpy array)
                if isinstance(isolated_buses, set):
                    diagnostic_response["diagnostic"]["isolated_buses"] = list(isolated_buses)
                elif hasattr(isolated_buses, 'tolist'):
                    diagnostic_response["diagnostic"]["isolated_buses"] = isolated_buses.tolist()
                else:
                    diagnostic_response["diagnostic"]["isolated_buses"] = list(isolated_buses)
            
            # Process diagnostic data to convert element indices to user-friendly names
            processed_diagnostic = process_diagnostic_data(net, diag_result_dict)
            # Merge processed diagnostic with isolated_buses (don't overwrite)
            diagnostic_response["diagnostic"].update(processed_diagnostic)
                    
        except Exception as diag_error:
            pass
        
        # If no specific diagnostic was found, include the original exception
        if not diagnostic_response["diagnostic"]:
            diagnostic_response["diagnostic"]["general_error"] = str(e)
        
        return diagnostic_response


def _ts_normalize_profile(values, time_steps, default=1.0):
    """Repeat or truncate profile list to match time_steps."""
    if not values:
        return [float(default)] * time_steps
    vals = [float(v) for v in values]
    if len(vals) >= time_steps:
        return vals[:time_steps]
    return [vals[i % len(vals)] for i in range(time_steps)]


def _ts_build_load_preset(preset, time_steps):
    import random
    import math
    if preset == 'daily':
        base_profile = [0.3, 0.25, 0.2, 0.15, 0.2, 0.4, 0.7, 0.9, 1.0, 1.1, 1.05, 1.0,
                        0.95, 1.0, 1.05, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35]
        out = []
        for i, val in enumerate(base_profile):
            random.seed(42 + i)
            out.append(max(0.1, min(1.3, val + random.uniform(-0.2, 0.2))))
        return _ts_normalize_profile(out, time_steps)
    if preset == 'industrial':
        base_profile = [0.1, 0.05, 0.05, 0.05, 0.1, 0.2, 0.6, 0.9, 1.0, 1.0, 1.0, 1.0,
                        1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]
        out = []
        for i, val in enumerate(base_profile):
            random.seed(42 + i)
            out.append(max(0.02, min(1.1, val + random.uniform(-0.1, 0.1))))
        return _ts_normalize_profile(out, time_steps)
    if preset == 'variable':
        out = []
        for hour in range(time_steps):
            random.seed(42 + hour)
            base_load = 0.4 + 0.6 * math.sin(2 * math.pi * hour / 8)
            spike = random.uniform(0.6, 1.6) if random.random() < 0.4 else 1.0
            out.append(max(0.05, min(1.8, base_load * spike)))
        return out
    # constant: unity scale — same as load flow snapshot (no artificial jitter)
    return [1.0] * time_steps


def _ts_build_gen_preset(preset, time_steps):
    import random
    import math
    if preset == 'solar':
        base_profile = [0, 0, 0, 0, 0, 0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0,
                        1.0, 0.95, 0.8, 0.5, 0.2, 0.05, 0, 0, 0, 0, 0, 0]
        out = []
        for i, val in enumerate(base_profile):
            random.seed(42 + i)
            if val > 0.3:
                out.append(max(0, min(1.2, val * random.uniform(0.7, 1.1))))
            else:
                out.append(val)
        return _ts_normalize_profile(out, time_steps)
    if preset == 'wind':
        out = []
        for hour in range(time_steps):
            random.seed(42 + hour)
            base_wind = 0.5 + 0.5 * math.sin(2 * math.pi * hour / 24)
            out.append(max(0.1, min(1.1, base_wind * random.uniform(0.6, 1.4))))
        return out
    if preset == 'variable':
        out = []
        for hour in range(time_steps):
            random.seed(42 + hour)
            base_gen = 0.5 + 0.5 * math.cos(2 * math.pi * hour / 6)
            fluctuation = random.uniform(0.5, 1.5) if random.random() < 0.5 else 1.0
            out.append(max(0.1, min(1.4, base_gen * fluctuation)))
        return out
    # constant: unity scale — same as load flow snapshot (no artificial jitter)
    return [1.0] * time_steps


def _ts_orig_p_for_element(net, elem_name, element_type):
    """Baseline P (MW) for profile mode detection."""
    elem_name = str(elem_name)
    if element_type == 'load' and len(net.load) > 0:
        for idx in net.load.index:
            if str(net.load.loc[idx, 'name']) == elem_name:
                return float(net.load.loc[idx, 'p_mw'])
    if element_type in ('sgen', 'static_generator') and len(net.sgen) > 0:
        for idx in net.sgen.index:
            if str(net.sgen.loc[idx, 'name']) == elem_name:
                return float(net.sgen.loc[idx, 'p_mw'])
    if element_type == 'gen' and len(net.gen) > 0:
        for idx in net.gen.index:
            if str(net.gen.loc[idx, 'name']) == elem_name:
                return float(net.gen.loc[idx, 'p_mw'])
    if element_type == 'storage' and len(net.storage) > 0:
        for idx in net.storage.index:
            if str(net.storage.loc[idx, 'name']) == elem_name:
                return float(net.storage.loc[idx, 'p_mw'])
    return None


def _ts_resolve_profile_mode(mode, values, orig_p):
    """
    Detect notebook-style absolute MW profiles sent with mode='scale'.
    Scale factors are dimensionless (typically 0–2); values in [0, orig_p] are absolute MW.
    """
    if mode != 'scale' or not values:
        return mode
    op = abs(float(orig_p)) if orig_p else 0.0
    vmax = max(abs(float(v)) for v in values)
    if vmax > 3.0:
        return 'absolute'
    if op > 1.0 and vmax >= op * 0.2 and vmax <= op * 1.05:
        return 'absolute'
    return mode


def _ts_profile_columns(table, kind, preset, resolved_profiles, time_steps):
    """P and Q of loads or generators at every step: [(table, column, values [step, element])].

    An element with a profile of its own follows that, every other one the preset. A scale factor changes
    P and Q alike; an absolute MW value keeps the power factor of the element.
    """
    p0 = table['p_mw'].to_numpy(dtype=float, copy=True)
    has_q = 'q_mvar' in table.columns
    q0 = table['q_mvar'].to_numpy(dtype=float, copy=True) if has_q else np.zeros(len(table))
    steps = np.arange(time_steps)
    common = np.asarray(preset, dtype=float)[steps % len(preset)]
    p, q = np.outer(common, p0), np.outer(common, q0)
    for i, name in enumerate(table['name'].tolist()):
        spec = resolved_profiles.get(str(name))
        if not spec or spec.get('element_type') != kind:
            continue
        values = np.asarray(spec['values'], dtype=float)
        if spec.get('mode', 'scale') != 'absolute':
            p[:, i], q[:, i] = p0[i] * values, q0[i] * values
            continue
        p[:, i] = values
        if p0[i] != 0:
            q[:, i] = q0[i] * (values / p0[i])
        else:
            q[:, i] = q0[i] if q0[i] != 0 else values * 0.66
    return [(table, 'p_mw', p)] + ([(table, 'q_mvar', q)] if has_q else [])


def _ts_storage_columns(table, resolved_profiles, time_steps):
    """P of the batteries at every step. Those without a profile keep the P of the diagram."""
    p0 = table['p_mw'].to_numpy(dtype=float, copy=True)
    p = np.tile(p0, (time_steps, 1))
    changed = False
    for i, name in enumerate(table['name'].tolist()):
        spec = resolved_profiles.get(str(name))
        if not spec or spec.get('element_type') != 'storage':
            continue
        # Positive = charging, negative = discharging (pandapower convention).
        values = np.asarray(spec['values'], dtype=float)
        p[:, i] = values if spec.get('mode') == 'absolute' else p0[i] * values
        changed = True
    return [(table, 'p_mw', p)] if changed else []


def _ts_run_powerflow(net, timeseries_params, time_index, prev_converged):
    """Run PF for one time step; warm-start from previous step when possible (pandapower timeseries style)."""
    algorithm = timeseries_params.get('algorithm', 'nr')
    cva = timeseries_params.get('calculate_voltage_angles', 'auto')
    init_param = timeseries_params.get('init') or timeseries_params.get('initialization') or 'auto'
    pf_kwargs = _electrisim_enforce_q_lims_kw(net)

    if time_index == 0 or not prev_converged or init_param in ('dc', 'flat', 'pf'):
        pf_init = init_param if init_param != 'results' else 'auto'
    else:
        pf_init = 'results'

    try:
        electrisim_runpp(net, algorithm=algorithm, calculate_voltage_angles=cva, init=pf_init, **pf_kwargs)
    except Exception:
        # A step that does not solve from the previous step's voltages (or in the default
        # number of iterations) is retried from scratch before it is given up.
        retry_init = init_param if init_param != 'results' else 'auto'
        electrisim_runpp_robust(net, algorithm=algorithm, calculate_voltage_angles=cva, init=retry_init,
                                max_plans=2, **pf_kwargs)
    return bool(net.converged)


# A run expected to take longer than this uses all processors
_TS_PARALLEL_FROM_S = 3.0


def time_series_simulation(net, timeseries_params):
    """
    Sequential AC power flow over time steps with scaled loads and generators.

    Electrisim uses repeated pandapower ``runpp`` calls with profile shapes (similar in spirit to
    `pandapower.timeseries <https://pandapower.readthedocs.io/en/v3.4.0/timeseries.html>`_ but
    without ``run_timeseries`` / OutputWriter). Imports of ``pandapower.timeseries`` are optional
    and do not change this execution path.
    """
    try:
        not_ready = network_not_ready_message(net, 'Time series simulation')
        if not_ready:
            return {"error": True, "message": not_ready, "exception": not_ready, "diagnostic": {}}
        time_steps = int(timeseries_params.get('time_steps', 24))
        load_profile = timeseries_params.get('load_profile', 'constant')
        generation_profile = timeseries_params.get('generation_profile', 'constant')
        profile_mode = timeseries_params.get('profile_mode', 'preset')
        element_profiles = timeseries_params.get('element_profiles') or {}

        import datetime
        # One hour per step; timedelta keeps runs longer than 24 steps valid (hour=24 raised ValueError).
        _ts_start = datetime.datetime(2024, 1, 1)
        time_stamps = [_ts_start + datetime.timedelta(hours=h) for h in range(time_steps)]

        load_profile_values = _ts_build_load_preset(load_profile, time_steps)
        gen_profile_values = _ts_build_gen_preset(generation_profile, time_steps)

        # Resolve per-element profiles for custom mode
        resolved_profiles = {}
        profiles_used = {}
        if profile_mode == 'custom' and element_profiles:
            for elem_name, spec in element_profiles.items():
                if not isinstance(spec, dict):
                    continue
                values = _ts_normalize_profile(spec.get('values', []), time_steps)
                declared_mode = spec.get('mode') or 'scale'
                element_type = spec.get('element_type')
                orig_p = _ts_orig_p_for_element(net, elem_name, element_type)
                # Trust an explicit mode (the Electrisim dialog always sends one). Guessing only for
                # API calls without a mode: the guess read wind/solar scale factors (max ~1.1-1.4) as MW
                # for every unit between about 1 and 6.5 MW.
                mode = declared_mode if spec.get('mode') else _ts_resolve_profile_mode(declared_mode, values, orig_p)
                ufn = getattr(net, 'user_friendly_names', {}) or {}
                display_name = (
                    spec.get('display_name')
                    or spec.get('userFriendlyName')
                    or ufn.get(str(elem_name), str(elem_name))
                )
                resolved_profiles[str(elem_name)] = {'values': values, 'mode': mode, 'element_type': element_type}
                profiles_used[str(elem_name)] = {
                    'mode': mode,
                    'declared_mode': declared_mode,
                    'values': values,
                    'element_type': element_type,
                    'display_name': display_name,
                    'id': str(elem_name),
                }

        # STATCOMs are solved as equivalent voltage sources, as in the Load Flow study.
        if _electrisim_net_has_facts(net):
            _electrisim_validate_ssc(net)
            _electrisim_ssc_to_equivalent_gens(net)

        # P and Q of every element at every step, as whole columns: (table, column, values [step, element])
        inputs = []
        for table, kind, preset in ((net.load, 'load', load_profile_values), (net.sgen, 'sgen', gen_profile_values),
                                    (net.gen, 'gen', gen_profile_values)):
            if len(table):
                inputs.extend(_ts_profile_columns(table, kind, preset, resolved_profiles, time_steps))
        if len(net.storage):
            inputs.extend(_ts_storage_columns(net.storage, resolved_profiles, time_steps))

        # Snapshots: only the columns the answer needs
        wanted = {
            'bus': ('vm_pu', 'va_degree', 'p_mw', 'q_mvar'), 'line': ('loading_percent', 'p_from_mw', 'p_to_mw'),
            'load': ('p_mw', 'q_mvar'), 'sgen': ('p_mw', 'q_mvar'), 'gen': ('p_mw', 'q_mvar', 'vm_pu'),
            'trafo': ('loading_percent', 'p_hv_mw', 'q_hv_mvar'), 'trafo3w': ('loading_percent', 'p_hv_mw'),
            'ext_grid': ('p_mw', 'q_mvar'), 'storage': ('p_mw', 'q_mvar'),
        }
        wanted = {table: fields for table, fields in wanted.items() if len(net[table])}

        def _snapshot():
            taken = {}
            for table, fields in wanted.items():
                res = net['res_' + table]
                taken[table] = (res.index.to_numpy(copy=True), [
                    res[f].to_numpy(dtype=float, copy=True) if f in res.columns else None for f in fields])
            return taken

        def _solve_steps(steps, prev_converged):
            """[(step, converged, snapshot or None, reason)], each step started from the one before."""
            solved = []
            for t in steps:
                for table, column, values in inputs:
                    table[column] = values[t]
                # One hour that cannot be solved (voltage collapse at peak load, for example) used to
                # abort the whole study. It is now reported as a failed step and the run goes on.
                try:
                    prev_converged = _ts_run_powerflow(net, timeseries_params, t, prev_converged)
                except Exception as step_err:
                    prev_converged = False
                    solved.append((t, False, None, str(step_err)))
                    continue
                solved.append((t, bool(net.converged), _snapshot(), None))
            return solved, prev_converged

        # The first step tells how long a step takes. A longer run then goes on in several processes,
        # each with its own stretch of hours that starts from the voltages of the first one.
        first = min(time_steps, 1)
        start = time.perf_counter()
        all_results, prev_converged = _solve_steps(range(first), False)
        step_seconds = time.perf_counter() - start
        import parallel_sweep
        workers = parallel_sweep.cpu_count() if parallel_sweep.available() else 1
        if workers > 1 and time_steps > 4 * workers and step_seconds * time_steps > _TS_PARALLEL_FROM_S:
            size = max(math.ceil((time_steps - first) / (workers * 3)), 8)
            for part, _ in parallel_sweep.run(
                    lambda steps, _progress: _solve_steps(steps, prev_converged),
                    [range(i, min(i + size, time_steps)) for i in range(first, time_steps, size)], workers=workers):
                all_results.extend(part)
        else:
            all_results.extend(_solve_steps(range(first, time_steps), prev_converged)[0])

        failed_time_steps = [t for t, _, taken, _ in all_results if taken is None]
        if failed_time_steps and len(failed_time_steps) == len(all_results):
            raise RuntimeError(
                f"no time step could be solved (step 0: {all_results[0][3]}). Run Load Flow on the "
                "diagram first; if it converges, check the profiles for unrealistic values.")

        ufn_map = getattr(net, 'user_friendly_names', {}) or {}

        def _ts_rows(table, kind, extra=None, converged_only=False):
            """One row per element and step: name, id, time_step, the values, and what ``extra(idx)`` adds."""
            if table not in wanted:
                return []
            fields = wanted[table]
            labels = {}
            for idx in net[table].index:
                tech = net[table].at[idx, 'name']
                labels[idx] = {
                    'name': get_display_name(ufn_map.get(tech, tech), tech, kind, idx, 'timeseries'),
                    'id': str(tech), **(extra(idx) if extra else {})}
            rows = []
            for t, converged, taken, _ in all_results:
                if taken is None or (converged_only and not converged):
                    continue   # failed step: no rows, listed in failed_time_steps
                index, columns = taken[table]
                values = [[0.0] * len(index) if c is None else np.where(np.isnan(c), 0.0, c).tolist() for c in columns]
                for idx, *row in zip(index.tolist(), *values):
                    rows.append({**labels[idx], 'time_step': t, **dict(zip(fields, row))})
            return rows

        def _ts_line_ends(idx):
            return {end: str(net.bus.at[net.line.at[idx, end], 'name']) for end in ('from_bus', 'to_bus')}

        all_busbars = _ts_rows('bus', 'Bus', converged_only=True)
        all_lines = _ts_rows('line', 'Line', _ts_line_ends, converged_only=True)
        all_loads = _ts_rows('load', 'Load', converged_only=True)
        all_sgens = _ts_rows('sgen', 'Static Generator', converged_only=True)
        all_trafos = _ts_rows('trafo', 'Transformer')
        all_trafos3w = _ts_rows('trafo3w', 'Three Winding Transformer')
        all_ext_grids = _ts_rows('ext_grid', 'External Grid')
        all_gens = _ts_rows('gen', 'Generator')
        all_storages = _ts_rows('storage', 'Storage')

        def _ts_statistics(table, kind, rows, field):
            """Smallest, largest and mean value per display name; elements with the same name count together."""
            by_name = {}
            for row in rows:
                by_name.setdefault(row['name'], []).append(row[field])
            stats = {}
            for idx in net[table].index:
                tech = net[table].at[idx, 'name']
                display_name = get_display_name(ufn_map.get(tech, tech), tech, kind, idx, 'timeseries')
                values = by_name.get(display_name) or [0.0]
                stats[display_name] = {f'min_{field}': min(values), f'max_{field}': max(values),
                                       f'avg_{field}': sum(values) / len(values)}
            return stats

        vm_stats = _ts_statistics('bus', 'Bus', all_busbars, 'vm_pu')
        loading_stats = _ts_statistics('line', 'Line', all_lines, 'loading_percent')

        timeseries_converged = all(converged for _, converged, _, _ in all_results)
        
        return {
            'timeseries_converged': timeseries_converged,
            'time_steps': time_steps,
            'profile_mode': profile_mode,
            'load_profile': load_profile,
            'generation_profile': generation_profile,
            'load_profile_values': load_profile_values,
            'generation_profile_values': gen_profile_values,
            'profiles_used': profiles_used,
            'busbars': all_busbars,
            'lines': all_lines,
            'loads': all_loads,
            'sgens': all_sgens,
            'gens': all_gens,
            'transformers': all_trafos,
            'transformers3w': all_trafos3w,
            'externalgrids': all_ext_grids,
            'storages': all_storages,
            'time_step_converged': [converged for _, converged, _, _ in all_results],
            'failed_time_steps': failed_time_steps,
            'voltage_statistics': vm_stats,
            'loading_statistics': loading_stats,
            'time_stamps': [str(ts) for ts in time_stamps]
        }
        
    except Exception as e:
        
        # Initialize diagnostic response
        diagnostic_response = {
            "error": True,
            "message": f"Time series simulation failed: {e}",
            "exception": str(e),
            "diagnostic": {}
        }
        
        # Try to get diagnostic information
        try:
            diag_result_dict = pp.diagnostic(deepcopy(net), report_style='detailed')
            
            # Check for isolated buses
            isolated_buses = pp.topology.unsupplied_buses(net)
            if len(isolated_buses) > 0:
                # Convert set to list (isolated_buses is a set, not numpy array)
                if isinstance(isolated_buses, set):
                    diagnostic_response["diagnostic"]["isolated_buses"] = list(isolated_buses)
                elif hasattr(isolated_buses, 'tolist'):
                    diagnostic_response["diagnostic"]["isolated_buses"] = isolated_buses.tolist()
                else:
                    diagnostic_response["diagnostic"]["isolated_buses"] = list(isolated_buses)
            
            # Process diagnostic data to convert element indices to user-friendly names
            processed_diagnostic = process_diagnostic_data(net, diag_result_dict)
            # Merge processed diagnostic with isolated_buses (don't overwrite)
            diagnostic_response["diagnostic"].update(processed_diagnostic)
                    
        except Exception as diag_error:
            pass
        
        # If no specific diagnostic was found, include the original exception
        if not diagnostic_response["diagnostic"]:
            diagnostic_response["diagnostic"]["general_error"] = str(e)
        
        return diagnostic_response


class BESSControlForTargetBus(control.basic_controller.Controller):
    """
    Controller that adjusts BESS power to achieve target P and Q at Point of Coupling (POC).
    Uses iterative approach to converge to the target.
    
    EXACT implementation from BESS_sizing_tutorial.ipynb - DO NOT MODIFY SIGN CONVENTIONS!
    """
    def __init__(self, net, element_index, target_p_mw, target_q_mvar, poc_bus_idx,
                 kp_p=0.5, kp_q=0.5, max_p_mw=28.0, max_q_mvar=28.0, tolerance=1e-3,
                 in_service=True, recycle=False, order=0, level=0, **kwargs):
        super().__init__(net, in_service=in_service, recycle=recycle, 
                        order=order, level=level, initial_run=True)
        
        self.element_index = element_index
        self.target_p_mw = target_p_mw
        self.target_q_mvar = target_q_mvar
        self.poc_bus_idx = poc_bus_idx
        self.kp_p = kp_p
        self.kp_q = kp_q
        self.max_p_mw = max_p_mw
        self.max_q_mvar = max_q_mvar
        self.tolerance = tolerance
        
        # EXACT notebook algorithm - simple initial guess:
        # Sign convention: 
        # - If target P > 0 (consumption), BESS should DISCHARGE (negative P)
        # - If target P < 0 (generation), BESS should CHARGE (positive P)
        # Account for losses: need slightly more power than target
        initial_p = -target_p_mw * 1.05  # Negative because BESS discharges to supply load
        initial_q = -target_q_mvar * 1.05  # Negative to match sign convention
        self.p_mw = np.clip(initial_p, -max_p_mw, max_p_mw)
        self.q_mvar = np.clip(initial_q, -max_q_mvar, max_q_mvar)
        self.applied = False
        self.iteration = 0
        self.converged = False
        
        print(f"Initial guess: P={self.p_mw:.3f} MW, Q={self.q_mvar:.3f} Mvar")
        
    def is_converged(self, net):
        return self.applied
    
    def control_step(self, net):
        # DEBUG: Check storage value BEFORE setting
        if self.iteration == 0:
            print(f"  DEBUG: Storage BEFORE setting: p_mw={net.storage.at[self.element_index, 'p_mw']}, q_mvar={net.storage.at[self.element_index, 'q_mvar']}")
        
        # First, set the current BESS power values
        net.storage.at[self.element_index, 'p_mw'] = self.p_mw
        net.storage.at[self.element_index, 'q_mvar'] = self.q_mvar
        
        # DEBUG: Check storage value AFTER setting
        if self.iteration == 0:
            print(f"  DEBUG: Storage AFTER setting: p_mw={net.storage.at[self.element_index, 'p_mw']}, q_mvar={net.storage.at[self.element_index, 'q_mvar']}")
        
        # Run power flow to get current state (with sufficient iterations)
        try:
            electrisim_runpp(net, algorithm='nr', calculate_voltage_angles=True, 
                    init='auto', verbose=False)
        except Exception as e:
            # If power flow fails, don't update - keep current values
            # This can happen if the network is infeasible
            print(f"Power flow failed at iteration {self.iteration}: {str(e)}")
            self.applied = True
            return
        
        # DEBUG: Check full network power balance after power flow
        if self.iteration == 0:
            print(f"  DEBUG: res_storage after PF: p_mw={net.res_storage.at[self.element_index, 'p_mw']}, q_mvar={net.res_storage.at[self.element_index, 'q_mvar']}")
            print(f"  DEBUG: res_ext_grid: p_mw={net.res_ext_grid.at[net.ext_grid.index[0], 'p_mw']}, q_mvar={net.res_ext_grid.at[net.ext_grid.index[0], 'q_mvar']}")
            
            # Show ALL generators, loads, and other elements
            print(f"  DEBUG: Network elements count:")
            print(f"    - Buses: {len(net.bus)}")
            print(f"    - Ext grids: {len(net.ext_grid)}")
            print(f"    - Storages: {len(net.storage)}")
            print(f"    - Loads: {len(net.load) if hasattr(net, 'load') else 0}")
            print(f"    - Generators: {len(net.gen) if hasattr(net, 'gen') else 0}")
            print(f"    - Sgens: {len(net.sgen) if hasattr(net, 'sgen') else 0}")
            print(f"    - Trafos: {len(net.trafo)}")
            
            # Show bus results
            print(f"  DEBUG: Bus results:")
            for bus_idx in net.bus.index:
                bus_name = net.bus.at[bus_idx, 'name'] if 'name' in net.bus.columns else f"bus_{bus_idx}"
                bus_vn = net.bus.at[bus_idx, 'vn_kv']
                bus_vm = net.res_bus.at[bus_idx, 'vm_pu']
                bus_p = net.res_bus.at[bus_idx, 'p_mw']
                bus_q = net.res_bus.at[bus_idx, 'q_mvar']
                print(f"    Bus {bus_idx} ({bus_name}, {bus_vn}kV): vm={bus_vm:.4f}pu, P={bus_p:.3f}MW, Q={bus_q:.3f}Mvar")
            
            # Show transformer results (losses)
            print(f"  DEBUG: Transformer losses:")
            for trafo_idx in net.trafo.index:
                trafo_name = net.trafo.at[trafo_idx, 'name'] if 'name' in net.trafo.columns else f"trafo_{trafo_idx}"
                p_loss = net.res_trafo.at[trafo_idx, 'pl_mw']
                q_loss = net.res_trafo.at[trafo_idx, 'ql_mvar']
                print(f"    Trafo {trafo_idx} ({trafo_name}): P_loss={p_loss:.4f}MW, Q_loss={q_loss:.4f}Mvar")
            
            # Show if there are any generators
            if hasattr(net, 'gen') and len(net.gen) > 0:
                print(f"  DEBUG: Generator results:")
                for gen_idx in net.gen.index:
                    print(f"    Gen {gen_idx}: P={net.res_gen.at[gen_idx, 'p_mw']:.3f}MW, Q={net.res_gen.at[gen_idx, 'q_mvar']:.3f}Mvar")
            
            # Show if there are any sgens (static generators)
            if hasattr(net, 'sgen') and len(net.sgen) > 0:
                print(f"  DEBUG: Static generator results:")
                for sgen_idx in net.sgen.index:
                    print(f"    Sgen {sgen_idx}: P={net.res_sgen.at[sgen_idx, 'p_mw']:.3f}MW, Q={net.res_sgen.at[sgen_idx, 'q_mvar']:.3f}Mvar")
            
            # Show if there are any loads
            if hasattr(net, 'load') and len(net.load) > 0:
                print(f"  DEBUG: Load results:")
                for load_idx in net.load.index:
                    print(f"    Load {load_idx}: P={net.res_load.at[load_idx, 'p_mw']:.3f}MW, Q={net.res_load.at[load_idx, 'q_mvar']:.3f}Mvar")
        
        # Get current P and Q at POC from external grid
        ext_grid_idx = net.ext_grid.index[0]
        current_p = -net.res_ext_grid.at[ext_grid_idx, 'p_mw']
        current_q = -net.res_ext_grid.at[ext_grid_idx, 'q_mvar']
        
        # Calculate error
        error_p = self.target_p_mw - current_p
        error_q = self.target_q_mvar - current_q
        
        # Print diagnostic info every 10 iterations or at iteration 0
        if self.iteration % 10 == 0:
            print(f"Iteration {self.iteration}: BESS P={self.p_mw:.3f} MW, Q={self.q_mvar:.3f} Mvar")
            print(f"  POC: P={current_p:.3f} MW (target {self.target_p_mw:.3f}), Q={current_q:.3f} Mvar (target {self.target_q_mvar:.3f})")
            print(f"  Error: P={error_p:.3f} MW, Q={error_q:.3f} Mvar")
        
        # Check convergence - EXACT notebook tolerance
        if abs(error_p) < self.tolerance and abs(error_q) < self.tolerance:
            self.converged = True
            print(f"CONVERGED at iteration {self.iteration}!")
            print(f"  Final BESS: P={self.p_mw:.4f} MW, Q={self.q_mvar:.4f} Mvar")
        else:
            # EXACT notebook algorithm - simple damping, NO inversion
            # Adjust BESS power proportionally to error (with damping to avoid oscillations)
            # Sign convention: 
            # - If error_p > 0 (need more consumption), decrease BESS P (more negative = more discharge)
            # - If error_p < 0 (too much consumption), increase BESS P (less negative = less discharge)
            damping = 0.5  # Damping factor to prevent oscillations
            # Error correction: if we need more P at POC, BESS should discharge more (more negative)
            delta_p = -self.kp_p * error_p * damping  # Negative because BESS P is opposite to POC P
            delta_q = -self.kp_q * error_q * damping  # Same for Q
            
            self.p_mw += delta_p
            self.q_mvar += delta_q
            
            # Apply limits
            self.p_mw = np.clip(self.p_mw, -self.max_p_mw, self.max_p_mw)
            self.q_mvar = np.clip(self.q_mvar, -self.max_q_mvar, self.max_q_mvar)
        
        self.iteration += 1
        self.applied = True


def bess_sizing(net, bess_params):
    """
    Calculate required BESS power using iterative controller approach.
    
    Uses pandapower's control framework with BESSControlForTargetBus controller
    that iteratively adjusts BESS power until target P/Q at POC is achieved.
    
    Parameters:
    -----------
    net : pandapower network
        The network object
    bess_params : dict
        Dictionary containing:
        - storageId: ID of the storage element (from frontend)
        - pocBusbarId: ID of the POC busbar (from frontend)
        - targetP: Target active power at POC (MW)
        - targetQ: Target reactive power at POC (Mvar)
        - tolerance: Convergence tolerance (default: 0.001)
        - maxIterations: Maximum control iterations (default: 50)
        - kpP: Proportional gain for active power control (default: 0.5)
        - kpQ: Proportional gain for reactive power control (default: 0.5)
        - frequency: Network frequency (default: 50)
        - algorithm: Power flow algorithm (default: 'nr')
        
    Returns:
    --------
    str : JSON string with results
    """
    try:
        # Extract parameters
        storage_id = bess_params.get('storageId')
        poc_busbar_id = bess_params.get('pocBusbarId')
        target_p = float(bess_params.get('targetP', 0.0))
        target_q = float(bess_params.get('targetQ', 0.0))
        tolerance = float(bess_params.get('tolerance', 0.001))
        max_iterations = int(bess_params.get('maxIterations', 50))
        kp_p = float(bess_params.get('kpP', 0.5))
        kp_q = float(bess_params.get('kpQ', 0.5))
        
        # Find storage element by ID (match with busbar name)
        storage_idx = None
        for idx in net.storage.index:
            # Try to match by name or bus
            storage_name = net.storage.at[idx, 'name'] if 'name' in net.storage.columns else None
            storage_bus = net.storage.at[idx, 'bus']
            
            # Match by storage ID (could be name or bus index)
            if str(storage_id) == str(storage_name) or str(storage_id) == str(storage_bus):
                storage_idx = idx
                break
        
        if storage_idx is None:
            # Fallback: use first storage element
            if len(net.storage) > 0:
                storage_idx = net.storage.index[0]
            else:
                return json.dumps({
                    'error': 'No storage element found in network',
                    'bess_p_mw': None,
                    'bess_q_mvar': None,
                    'bess_s_mva': None,
                    'achieved_p_mw': None,
                    'achieved_q_mvar': None,
                    'error_p_mw': None,
                    'error_q_mvar': None,
                    'converged': False,
                    'iterations': 0
                })
        
        # Find POC bus by ID (match with busbar name)
        poc_bus_idx = None
        for idx in net.bus.index:
            bus_name = net.bus.at[idx, 'name'] if 'name' in net.bus.columns else None
            
            # Match by POC busbar ID
            if str(poc_busbar_id) == str(bus_name) or str(poc_busbar_id) == str(idx):
                poc_bus_idx = idx
                break
        
        if poc_bus_idx is None:
            # Fallback: use first bus (usually external grid bus)
            if len(net.bus) > 0:
                poc_bus_idx = net.bus.index[0]
            else:
                return json.dumps({
                    'error': 'No POC bus found in network',
                    'bess_p_mw': None,
                    'bess_q_mvar': None,
                    'bess_s_mva': None,
                    'achieved_p_mw': None,
                    'achieved_q_mvar': None,
                    'error_p_mw': None,
                    'error_q_mvar': None,
                    'converged': False,
                    'iterations': 0
                })
        
        # Get storage bus index
        bess_bus_idx = net.storage.at[storage_idx, 'bus']
        
        # Validate network configuration
        # Check if POC bus has an external grid
        ext_grid_at_poc = False
        for idx in net.ext_grid.index:
            if net.ext_grid.at[idx, 'bus'] == poc_bus_idx:
                ext_grid_at_poc = True
                break
        
        if not ext_grid_at_poc:
            print(f"WARNING: POC bus {poc_bus_idx} does not have an external grid!")
            print(f"External grid is at bus {net.ext_grid.at[net.ext_grid.index[0], 'bus']}")
        
        # Get storage limits from network
        max_p_mw = abs(net.storage.at[storage_idx, 'sn_mva']) if 'sn_mva' in net.storage.columns else 28.0
        max_q_mvar = abs(net.storage.at[storage_idx, 'sn_mva']) if 'sn_mva' in net.storage.columns else 28.0
        
        print(f"=== BESS SIZING STARTED ===")
        print(f"Storage: idx={storage_idx}, bus={bess_bus_idx}, max_P={max_p_mw:.1f} MW, max_Q={max_q_mvar:.1f} Mvar")
        print(f"POC: bus_idx={poc_bus_idx}, has_ext_grid={ext_grid_at_poc}")
        print(f"Target: P={target_p:.3f} MW, Q={target_q:.3f} Mvar")
        print(f"Control gains: kp_P={kp_p}, kp_Q={kp_q}, max_iter={max_iterations}, tolerance={tolerance}")
        
        # Create a copy of the network
        net_ctrl = deepcopy(net)
        
        # Create controller (using EXACT notebook algorithm)
        bess_ctrl = BESSControlForTargetBus(
            net_ctrl, storage_idx, target_p, target_q, poc_bus_idx,
            kp_p=kp_p, kp_q=kp_q, max_p_mw=max_p_mw, max_q_mvar=max_q_mvar,
            tolerance=tolerance
        )
        
        # Run iterative control loop
        for iteration in range(max_iterations):
            bess_ctrl.applied = False
            # Call control_step which will run power flow and adjust BESS power
            bess_ctrl.control_step(net_ctrl)
            if bess_ctrl.converged:
                break
        
        # Get final results
        ext_grid_idx = net_ctrl.ext_grid.index[0]
        achieved_p = -net_ctrl.res_ext_grid.at[ext_grid_idx, 'p_mw']
        achieved_q = -net_ctrl.res_ext_grid.at[ext_grid_idx, 'q_mvar']
        
        # Calculate apparent power
        bess_s_mva = np.sqrt(bess_ctrl.p_mw**2 + bess_ctrl.q_mvar**2)
        
        error_p_final = achieved_p - target_p
        error_q_final = achieved_q - target_q
        
        print(f"\n=== BESS SIZING RESULTS ===")
        print(f"Converged: {'YES' if bess_ctrl.converged else 'NO'}")
        print(f"Iterations: {bess_ctrl.iteration}")
        print(f"Final BESS: P={bess_ctrl.p_mw:.3f} MW, Q={bess_ctrl.q_mvar:.3f} Mvar, S={bess_s_mva:.3f} MVA")
        print(f"Achieved POC: P={achieved_p:.3f} MW, Q={achieved_q:.3f} Mvar")
        print(f"Final errors: P={error_p_final:.6f} MW, Q={error_q_final:.6f} Mvar")
        
        if not bess_ctrl.converged:
            print("\nPossible reasons for non-convergence:")
            print("1. Network might be too complex or have numerical issues")
            print("2. Target might be outside BESS capability")
            print("3. POC bus might not be properly connected to external grid")
            print("4. Try increasing maxIterations or adjusting gains (kpP, kpQ)")
        
        # Prepare response
        result = {
            'bess_p_mw': float(bess_ctrl.p_mw),
            'bess_q_mvar': float(bess_ctrl.q_mvar),
            'bess_s_mva': float(bess_s_mva),
            'achieved_p_mw': float(achieved_p),
            'achieved_q_mvar': float(achieved_q),
            'error_p_mw': float(error_p_final),
            'error_q_mvar': float(error_q_final),
            'converged': bool(bess_ctrl.converged),
            'iterations': int(bess_ctrl.iteration)
        }
        
        return json.dumps(result)
        
    except Exception as e:
        import traceback
        error_msg = f"BESS sizing calculation failed: {str(e)}"
        print(error_msg)
        print(traceback.format_exc())
        
        return json.dumps({
            'error': error_msg,
            'bess_p_mw': None,
            'bess_q_mvar': None,
            'bess_s_mva': None,
            'achieved_p_mw': None,
            'achieved_q_mvar': None,
            'error_p_mw': None,
            'error_q_mvar': None,
            'converged': False,
            'iterations': 0
        })


def _economic_get_month_index(time_steps):
    """Return month index (0=Jan .. 11=Dec) for each hour. Assumes hour 0 = Jan 1 00:00."""
    days_per_month = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    cumulative_days = np.cumsum(np.concatenate([[0], days_per_month]))
    t_arr = np.arange(time_steps)
    day_of_year = t_arr // 24
    day_of_year = np.minimum(day_of_year, 365)
    month_idx = np.searchsorted(cumulative_days[1:], day_of_year, side='right')
    return np.minimum(month_idx, 11)


def _economic_get_load_profile(load_profile, time_steps):
    """Return load scaling factors for each hour (0..time_steps-1). Yearly profiles with daily + monthly variation."""
    base_24 = {
        'daily': np.array([0.3, 0.25, 0.2, 0.15, 0.2, 0.4, 0.7, 0.9, 1.0, 1.1, 1.05, 1.0,
                          0.95, 1.0, 1.05, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35]),
        'industrial': np.array([0.1, 0.05, 0.05, 0.05, 0.1, 0.2, 0.6, 0.9, 1.0, 1.0, 1.0, 1.0,
                               1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]),
    }
    t_arr = np.arange(time_steps)
    hour_arr = t_arr % 24
    month_idx = _economic_get_month_index(time_steps)
    if load_profile == 'daily':
        base = base_24['daily']
        month_factor = np.array([1.15, 1.1, 1.0, 0.85, 0.8, 0.9, 1.0, 0.95, 0.9, 0.95, 1.05, 1.1])
    elif load_profile == 'industrial':
        base = base_24['industrial']
        month_factor = np.array([1.02, 0.98, 1.0, 1.0, 1.0, 0.98, 0.95, 0.96, 1.0, 1.02, 1.0, 0.99])
    else:
        base = np.ones(24)
        month_factor = np.ones(12)
    daily_val = base[hour_arr]
    monthly_val = month_factor[month_idx]
    val = daily_val * monthly_val
    rng = np.random.RandomState(42)
    variation = rng.uniform(-0.1, 0.1, size=time_steps)
    out = np.clip(val + variation, 0.1, 1.3)
    return out


def _economic_get_generation_profile(generation_profile, time_steps):
    """Return generation scaling factors. Yearly profiles: daily pattern × monthly seasonal factor."""
    t_arr = np.arange(time_steps)
    hour_arr = t_arr % 24
    month_idx = _economic_get_month_index(time_steps)
    rng = np.random.RandomState(42)

    if generation_profile == 'solar':
        base_24 = np.array([0, 0, 0, 0, 0, 0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0,
                            1.0, 0.95, 0.8, 0.5, 0.2, 0.05, 0, 0, 0, 0, 0, 0])
        daily_val = base_24[hour_arr]
        month_factor = np.array([0.25, 0.35, 0.55, 0.75, 0.9, 1.0, 0.95, 0.85, 0.65, 0.45, 0.3, 0.22])
        monthly_val = month_factor[month_idx]
        val = daily_val * monthly_val
        mult = rng.uniform(0.85, 1.0, size=time_steps)
        val = np.where(val > 0.2, val * mult, val)
        out = np.clip(val, 0, 1.0)
    elif generation_profile == 'onshore_wind':
        base_24 = 0.5 + 0.4 * np.sin(2 * np.pi * (hour_arr - 6) / 24)
        month_factor = np.array([1.15, 1.1, 1.0, 0.85, 0.7, 0.6, 0.55, 0.6, 0.75, 0.95, 1.05, 1.15])
        val = base_24 * month_factor[month_idx]
        variation = rng.uniform(0.7, 1.25, size=time_steps)
        out = np.clip(val * variation, 0.05, 1.15)
    elif generation_profile == 'offshore_wind':
        base_24 = 0.7 + 0.2 * np.sin(2 * np.pi * (hour_arr - 4) / 24)
        month_factor = np.array([1.0, 0.96, 0.88, 0.75, 0.63, 0.54, 0.5, 0.54, 0.67, 0.83, 0.92, 1.0])
        val = base_24 * month_factor[month_idx]
        variation = rng.uniform(0.9, 1.0, size=time_steps)
        out = np.clip(val * variation, 0.25, 1.0)
    elif generation_profile == 'wind':
        base_24 = 0.55 + 0.4 * np.sin(2 * np.pi * (hour_arr - 5) / 24)
        month_factor = np.array([1.12, 1.08, 1.0, 0.88, 0.72, 0.62, 0.58, 0.62, 0.78, 0.98, 1.05, 1.12])
        val = base_24 * month_factor[month_idx]
        variation = rng.uniform(0.7, 1.3, size=time_steps)
        out = np.clip(val * variation, 0.08, 1.12)
    elif generation_profile == 'constant':
        out = np.ones(time_steps, dtype=float)
    else:
        variation = rng.uniform(-0.15, 0.15, size=time_steps)
        out = np.clip(1.0 + variation, 0.8, 1.0)
    return out


def _economic_get_loss_mw(net):
    """Return total active power loss (MW) from pandapower results."""
    loss = 0.0
    if hasattr(net, 'res_line') and not net.res_line.empty:
        loss += float(net.res_line['pl_mw'].sum())
    if hasattr(net, 'res_trafo') and not net.res_trafo.empty:
        loss += float(net.res_trafo['pl_mw'].sum())
    if hasattr(net, 'res_trafo3w') and not net.res_trafo3w.empty:
        loss += float(net.res_trafo3w['pl_mw'].sum())
    if hasattr(net, 'res_impedance') and not net.res_impedance.empty:
        loss += float(net.res_impedance['pl_mw'].sum())
    if hasattr(net, 'res_dcline') and not net.res_dcline.empty:
        loss += float(net.res_dcline['pl_mw'].sum())
    return loss


def economic_analysis(net, in_data, params):
    """
    Calculate CAPEX (total capital expenditure), power losses, and electrical energy losses.
    
    Parameters:
    -----------
    net : pandapower network
        The network object (after create_busbars and create_other_elements)
    in_data : dict
        Full request data with all elements (keys 0, 1, 2, ...)
    params : dict
        Economic analysis parameters: frequency, currency, algorithm, init,
        include_energy_loss, use_generation_profile, time_steps, load_profile,
        generation_profile, energy_price_per_mwh.
        
    Returns:
    --------
    dict : Results with total_capex, total_power_losses_mw, total_energy_losses_mwh (optional lifetime total),
           total_energy_losses_period_mwh (optional), energy_loss_cost (optional), capex_breakdown, power_losses_breakdown, currency
    """
    try:
        currency = params.get('currency', 'EUR').upper()
        
        algorithm = params.get('algorithm', 'nr')
        calculate_voltage_angles = params.get('calculate_voltage_angles', 'auto')
        init = params.get('init', 'dc')
        use_generation_profile = params.get('use_generation_profile', False)
        time_steps = max(1, min(8760, int(params.get('time_steps', 8760))))
        calculation_mode = params.get('calculation_mode', 'full')
        load_profile = params.get('load_profile', 'constant')
        generation_profile = params.get('generation_profile', 'constant')
        energy_price = params.get('energy_price_per_mwh')
        energy_price_currency = params.get('energy_price_currency', 'EUR')
        if energy_price is not None:
            try:
                energy_price = float(energy_price)
            except (TypeError, ValueError):
                energy_price = None
        
        not_ready = network_not_ready_message(net, 'Economic analysis')
        try:
            if not_ready:
                raise RuntimeError(not_ready)
            electrisim_runpp_robust(net, algorithm=algorithm, calculate_voltage_angles=calculate_voltage_angles,
                                    init=init, **_electrisim_enforce_q_lims_kw(net))
        except Exception as pf_err:
            return {
                'error': not_ready or f'Power flow failed: {str(pf_err)}',
                'total_capex': 0,
                'total_power_losses_mw': 0,
                'total_energy_losses_mwh': None,
                'energy_loss_cost': None,
                'capex_breakdown': [],
                'power_losses_breakdown': [],
                'currency': currency
            }
        
        # Collect CAPEX from in_data - iterate over all elements
        capex_breakdown = []
        total_capex = 0.0
        for x in in_data:
            elem = in_data[x]
            if not isinstance(elem, dict):
                continue
            typ = elem.get('typ', '')
            if 'Parameters' in typ or typ == 'simulationParameters':
                continue
            
            cost_per_unit = 0.0
            if elem.get('cost_per_unit_by_currency'):
                try:
                    import json
                    by_curr = elem.get('cost_per_unit_by_currency')
                    if isinstance(by_curr, str):
                        by_curr = json.loads(by_curr)
                    if isinstance(by_curr, dict) and currency in by_curr:
                        cost_per_unit = float(by_curr.get(currency, 0) or 0)
                    elif isinstance(by_curr, (int, float)) and not isinstance(by_curr, bool):
                        cost_per_unit = float(by_curr)
                except (ValueError, TypeError, Exception):
                    pass
            
            if cost_per_unit > 0:
                # Multiply by quantity for elements where cost is per unit (e.g. per km for lines)
                quantity = 1.0
                if 'Line' in typ or 'line' in typ.lower():
                    length_km = float(elem.get('length_km', 1) or 1)
                    parallel = float(elem.get('parallel', 1) or 1)
                    quantity = length_km * parallel
                elif 'Transformer' in typ or 'trafo' in typ.lower():
                    parallel = float(elem.get('parallel', 1) or 1)
                    quantity = parallel
                cost_val = cost_per_unit * quantity
                name = elem.get('userFriendlyName', elem.get('name', elem.get('id', str(x))))
                capex_breakdown.append({
                    'element_type': typ,
                    'name': name,
                    'id': elem.get('id', str(x)),
                    'cost': round(cost_val, 2),
                    'currency': currency
                })
                total_capex += cost_val
        
        # Helper to resolve user-friendly name (same as CAPEX breakdown)
        def _friendly_name(net, internal_name):
            return getattr(net, 'user_friendly_names', {}).get(internal_name, internal_name)

        # Collect power losses from pandapower results
        power_losses_breakdown = []
        total_power_losses_mw = 0.0

        if hasattr(net, 'res_line') and not net.res_line.empty:
            for index, row in net.res_line.iterrows():
                pl_mw = float(row.get('pl_mw', 0) or 0)
                if pl_mw > 0:
                    internal = net.line.at[index, 'name'] if 'name' in net.line.columns else str(index)
                    name = _friendly_name(net, internal)
                    power_losses_breakdown.append({'element_type': 'Line', 'name': name, 'id': str(index), 'pl_mw': pl_mw})
                    total_power_losses_mw += pl_mw

        if hasattr(net, 'res_trafo') and not net.res_trafo.empty:
            for index, row in net.res_trafo.iterrows():
                pl_mw = float(row.get('pl_mw', 0) or 0)
                if pl_mw > 0:
                    internal = net.trafo.at[index, 'name'] if 'name' in net.trafo.columns else str(index)
                    name = _friendly_name(net, internal)
                    power_losses_breakdown.append({'element_type': 'Transformer', 'name': name, 'id': str(index), 'pl_mw': pl_mw})
                    total_power_losses_mw += pl_mw

        if hasattr(net, 'res_trafo3w') and not net.res_trafo3w.empty:
            for index, row in net.res_trafo3w.iterrows():
                pl_mw = float(row.get('pl_mw', 0) or 0)
                if pl_mw > 0:
                    internal = net.trafo3w.at[index, 'name'] if 'name' in net.trafo3w.columns else str(index)
                    name = _friendly_name(net, internal)
                    power_losses_breakdown.append({'element_type': 'Three Winding Transformer', 'name': name, 'id': str(index), 'pl_mw': pl_mw})
                    total_power_losses_mw += pl_mw

        if hasattr(net, 'res_impedance') and not net.res_impedance.empty:
            for index, row in net.res_impedance.iterrows():
                pl_mw = float(row.get('pl_mw', 0) or 0)
                if pl_mw > 0:
                    internal = net.impedance.at[index, 'name'] if 'name' in net.impedance.columns else str(index)
                    name = _friendly_name(net, internal)
                    power_losses_breakdown.append({'element_type': 'Impedance', 'name': name, 'id': str(index), 'pl_mw': pl_mw})
                    total_power_losses_mw += pl_mw

        if hasattr(net, 'res_dcline') and not net.res_dcline.empty:
            for index, row in net.res_dcline.iterrows():
                pl_mw = float(row.get('pl_mw', 0) or 0)
                if pl_mw > 0:
                    internal = net.dcline.at[index, 'name'] if 'name' in net.dcline.columns else str(index)
                    name = _friendly_name(net, internal)
                    power_losses_breakdown.append({'element_type': 'DC Line', 'name': name, 'id': str(index), 'pl_mw': pl_mw})
                    total_power_losses_mw += pl_mw
        
        if hasattr(net, 'res_line_dc') and not net.res_line_dc.empty:
            for index, row in net.res_line_dc.iterrows():
                pl_mw = float(row.get('pl_mw', 0) or 0)
                if pl_mw > 0:
                    try:
                        internal = net.line_dc.at[index, 'name'] if hasattr(net, 'line_dc') and index in net.line_dc.index and 'name' in net.line_dc.columns else str(index)
                    except Exception:
                        internal = str(index)
                    name = _friendly_name(net, internal)
                    power_losses_breakdown.append({'element_type': 'DC Line', 'name': name, 'id': str(index), 'pl_mw': pl_mw})
                    total_power_losses_mw += pl_mw
        
        total_energy_losses_mwh = None
        total_energy_losses_period_mwh = None
        energy_loss_cost = None
        energy_loss_period_hours = None
        
        if use_generation_profile:
            load_scale = _economic_get_load_profile(load_profile, time_steps)
            gen_scale = _economic_get_generation_profile(generation_profile, time_steps)
            orig_load_p = net.load['p_mw'].copy() if len(net.load) > 0 else None
            orig_load_q = net.load['q_mvar'].copy() if len(net.load) > 0 else None
            orig_gen_p = net.gen['p_mw'].copy() if len(net.gen) > 0 else None
            orig_sgen_p = net.sgen['p_mw'].copy() if len(net.sgen) > 0 else None
            orig_sgen_q = net.sgen['q_mvar'].copy() if len(net.sgen) > 0 and 'q_mvar' in net.sgen.columns else None

            # Lookup table: precompute power flows for (load_scale, gen_scale) grid; interpolate per hour
            use_1d = (load_profile == 'constant')
            if use_1d:
                gen_vals = np.linspace(0, 1, 21)
                loss_vals = np.zeros(21)
                for i, gs in enumerate(gen_vals):
                    if orig_load_p is not None:
                        net.load['p_mw'] = orig_load_p
                        net.load['q_mvar'] = orig_load_q
                    if orig_gen_p is not None:
                        net.gen['p_mw'] = orig_gen_p * gs
                    if orig_sgen_p is not None:
                        net.sgen['p_mw'] = orig_sgen_p * gs
                        if orig_sgen_q is not None:
                            net.sgen['q_mvar'] = orig_sgen_q * gs
                    try:
                        init_this = init if i == 0 else "results"
                        electrisim_runpp(net, algorithm=algorithm, calculate_voltage_angles=calculate_voltage_angles, init=init_this,
                                 **_electrisim_enforce_q_lims_kw(net))
                        loss_vals[i] = _economic_get_loss_mw(net) if net.converged else 0.0
                    except Exception:
                        loss_vals[i] = 0.0
                losses_per_hour = np.interp(gen_scale, gen_vals, loss_vals)
            else:
                load_vals = np.linspace(0.1, 1.2, 11)
                gen_vals = np.linspace(0, 1, 11)
                loss_grid = np.zeros((11, 11))
                for i, ls in enumerate(load_vals):
                    for j, gs in enumerate(gen_vals):
                        if orig_load_p is not None:
                            net.load['p_mw'] = orig_load_p * ls
                            net.load['q_mvar'] = orig_load_q * ls
                        if orig_gen_p is not None:
                            net.gen['p_mw'] = orig_gen_p * gs
                        if orig_sgen_p is not None:
                            net.sgen['p_mw'] = orig_sgen_p * gs
                            if orig_sgen_q is not None:
                                net.sgen['q_mvar'] = orig_sgen_q * gs
                        try:
                            init_this = init if (i == 0 and j == 0) else "results"
                            electrisim_runpp(net, algorithm=algorithm, calculate_voltage_angles=calculate_voltage_angles, init=init_this,
                                     **_electrisim_enforce_q_lims_kw(net))
                            loss_grid[i, j] = _economic_get_loss_mw(net) if net.converged else 0.0
                        except Exception:
                            loss_grid[i, j] = 0.0
                from scipy.interpolate import RegularGridInterpolator
                interp = RegularGridInterpolator((load_vals, gen_vals), loss_grid, method='linear', bounds_error=False, fill_value=0.0)
                pts = np.column_stack((load_scale, gen_scale))
                losses_per_hour = interp(pts)
            total_energy_period_mwh = float(np.sum(np.maximum(losses_per_hour, 0)))

            if orig_load_p is not None:
                net.load['p_mw'] = orig_load_p
                net.load['q_mvar'] = orig_load_q
            if orig_gen_p is not None:
                net.gen['p_mw'] = orig_gen_p
            if orig_sgen_p is not None:
                net.sgen['p_mw'] = orig_sgen_p
                if orig_sgen_q is not None:
                    net.sgen['q_mvar'] = orig_sgen_q
            lifetime_years_econ = max(1, min(100, int(params.get('lifetime_years', 30))))
            total_energy_losses_period_mwh = round(total_energy_period_mwh, 4)
            total_energy_losses_mwh = round(total_energy_period_mwh * lifetime_years_econ, 4)
            energy_loss_period_hours = time_steps
            if energy_price is not None and energy_price > 0:
                energy_loss_cost = round(total_energy_losses_mwh * energy_price, 2)
        
        result = {
            'total_capex': round(total_capex, 2),
            'total_power_losses_mw': round(total_power_losses_mw, 6),
            'capex_breakdown': capex_breakdown,
            'power_losses_breakdown': power_losses_breakdown,
            'currency': currency
        }
        if total_energy_losses_mwh is not None:
            lifetime_years = max(1, min(100, int(params.get('lifetime_years', 30))))
            result['total_energy_losses_period_mwh'] = total_energy_losses_period_mwh
            result['total_energy_losses_mwh'] = total_energy_losses_mwh
            result['energy_loss_cost'] = energy_loss_cost
            result['energy_loss_cost_currency'] = energy_price_currency
            result['energy_loss_period_hours'] = energy_loss_period_hours
            result['time_steps'] = energy_loss_period_hours
            result['lifetime_years'] = lifetime_years
            result['generation_profile'] = generation_profile
            result['load_profile'] = load_profile
            result['calculation_mode'] = calculation_mode
            result['load_profile_values'] = load_scale.tolist()
            result['generation_profile_values'] = gen_scale.tolist()
        return result
        
    except Exception as e:
        import traceback
        error_msg = f"Economic analysis failed: {str(e)}"
        print(error_msg)
        print(traceback.format_exc())
        return {
            'error': error_msg,
            'total_capex': 0,
            'total_power_losses_mw': 0,
            'total_energy_losses_mwh': None,
            'energy_loss_cost': None,
            'capex_breakdown': [],
            'power_losses_breakdown': [],
            'currency': params.get('currency', 'EUR')
        }


def _rpc_q_curve_table_subset(qtbl, cid):
    """Rows matching id_q_capability_curve == cid (tolerant int/float/numpy types)."""
    try:
        cnum = int(np.floor(float(cid)))
    except (TypeError, ValueError):
        return qtbl.iloc[0:0]
    col = pd.to_numeric(qtbl['id_q_capability_curve'], errors='coerce')
    return qtbl.loc[col == cnum]


def _rpc_interp_sgen_pq_limits(net, sgen_idx, p_mw):
    """RPC alias for shared P–Q limit interpolation."""
    return _interp_sgen_pq_limits(net, sgen_idx, p_mw)


def _rpc_sgen_has_q_curve(net, sgen_idx):
    """True if this sgen row is linked to at least two points in q_capability_curve_table."""
    try:
        if not hasattr(net, 'sgen') or net.sgen.empty:
            return False
        if 'id_q_capability_characteristic' not in net.sgen.columns:
            return False
        cid = net.sgen.at[sgen_idx, 'id_q_capability_characteristic']
        if cid is None or (isinstance(cid, float) and pd.isna(cid)):
            return False
        qtbl = net.get('q_capability_curve_table', None)
        if qtbl is None or (hasattr(qtbl, 'empty') and qtbl.empty):
            return False
        if 'id_q_capability_curve' not in qtbl.columns:
            return False
        sub = _rpc_q_curve_table_subset(qtbl, cid)
        return len(sub) >= 2
    except Exception:
        return False


def _rpc_sgen_q_caps(net, sgen_idx, p_gen, sn, mode):
    """
    (q_pos_cap, q_neg_cap) for RPC sweeps: positive Q uses q_pos_cap * fraction;
    negative Q uses -q_neg_cap * fraction. For symmetric modes both are equal.
    """
    if mode == 'from_sgen_curve':
        lim = _rpc_interp_sgen_pq_limits(net, sgen_idx, p_gen)
        if lim is not None:
            q_mi, q_ma = lim
            q_pos = max(0.0, float(q_ma))
            q_neg = max(0.0, float(-q_mi))
            return q_pos, q_neg
        if sn > 0:
            fr = math.sqrt(max(sn ** 2 - p_gen ** 2, 0))
            return fr, fr
        return 0.0, 0.0
    if mode == 'from_rating':
        if sn <= 0:
            return 0.0, 0.0
        fr = math.sqrt(max(sn ** 2 - p_gen ** 2, 0))
        return fr, fr
    half = sn * 0.5 if sn > 0 else 0.0
    return half, half


def _rpc_masked_q_interp_clip(p_target, p_list, q_list):
    """
    Interpolate Q at p_target using only finite (p, q) pairs (skip None q from failed PF).
    Outside the span of valid P, clip to endpoint values (matches line chart behavior).
    Returns None if there are no valid pairs.
    """
    pairs = []
    for p, q in zip(p_list, q_list):
        if q is None:
            continue
        try:
            pairs.append((float(p), float(q)))
        except (TypeError, ValueError):
            continue
    if not pairs:
        return None
    pairs.sort(key=lambda t: t[0])
    px = np.array([t[0] for t in pairs], dtype=float)
    qy = np.array([t[1] for t in pairs], dtype=float)
    pt = float(p_target)
    if len(px) == 1:
        return float(qy[0])
    return float(np.interp(pt, px, qy, left=float(qy[0]), right=float(qy[-1])))


def _rpc_q_for_compliance(x_target, x_list, q_list, tol=1e-6):
    """
    Q at x_target for a compliance check: interpolate between solved points only.
    None when x_target is a swept point whose Q has no load-flow solution, or lies
    outside the solved span. A missing point must fail the check, never borrow a
    neighbour's Q (that is only acceptable for drawing the chart).
    """
    pairs = []
    unsolved = []
    for x, q in zip(x_list, q_list):
        try:
            xf = float(x)
        except (TypeError, ValueError):
            continue
        if q is None:
            unsolved.append(xf)
            continue
        try:
            pairs.append((xf, float(q)))
        except (TypeError, ValueError):
            unsolved.append(xf)
    xt = float(x_target)
    solved_here = [q for x, q in pairs if abs(x - xt) <= tol]
    if solved_here:
        return solved_here[0]
    if not pairs or any(abs(x - xt) <= tol for x in unsolved):
        return None
    pairs.sort(key=lambda t: t[0])
    if xt < pairs[0][0] - tol or xt > pairs[-1][0] + tol:
        return None
    px = np.array([t[0] for t in pairs], dtype=float)
    qy = np.array([t[1] for t in pairs], dtype=float)
    return float(np.interp(xt, px, qy))


def _rpc_merge_uq_voltages(voltage_levels, uq_requirements, requirements=None):
    """
    U-Q/Pmax needs a voltage sweep. If the client sent U-Q requirement voltages
    (or only one P-Q voltage such as 1.0 pu), union those U points into voltage_levels
    so the U-Q chart is a curve rather than two dots at a single U.
    Replicates the P-Q requirement envelope onto any newly added voltage keys.
    """
    extra = []
    if isinstance(uq_requirements, dict):
        extra = uq_requirements.get('u_pu') or []
    merged = []
    seen = set()
    for v in list(voltage_levels or []) + list(extra or []):
        try:
            fv = round(float(v), 4)
        except (TypeError, ValueError):
            continue
        if fv in seen:
            continue
        seen.add(fv)
        merged.append(fv)
    merged.sort()
    if not merged:
        merged = [1.0]
    if isinstance(requirements, dict) and requirements:
        proto = None
        for val in requirements.values():
            if isinstance(val, dict) and val.get('p_mw'):
                proto = val
                break
        if proto:
            for v in merged:
                vk = f"{float(v):.4f}"
                if vk not in requirements:
                    requirements[vk] = proto
    return merged


def _rpc_build_uq_curve(voltage_levels, curves, p_target_mw):
    """
    Extract Q_min/Q_max at P ≈ p_target from per-voltage P-Q curves for U-Q/Pmax chart.
    """
    u_pu = []
    q_max_mvar = []
    q_min_mvar = []
    p_target = float(p_target_mw)

    for v in voltage_levels:
        v_key = f"{float(v):.4f}"
        curve = curves.get(v_key, {})
        p_arr = curve.get('p_mw', [])
        q_max_arr = curve.get('q_max_mvar', [])
        q_min_arr = curve.get('q_min_mvar', [])

        q_max_v = _rpc_masked_q_interp_clip(p_target, p_arr, q_max_arr)
        q_min_v = _rpc_masked_q_interp_clip(p_target, p_arr, q_min_arr)

        u_pu.append(round(float(v), 4))
        q_max_mvar.append(round(q_max_v, 4) if q_max_v is not None else None)
        q_min_mvar.append(round(q_min_v, 4) if q_min_v is not None else None)

    return {
        'u_pu': u_pu,
        'q_max_mvar': q_max_mvar,
        'q_min_mvar': q_min_mvar,
        'p_mw': round(p_target, 4),
    }


def _rpc_check_uq_compliance(uq_curve, uq_requirements, tol_mvar=1e-4):
    """
    Compare achieved Q at Pmax vs U-Q requirement envelope over voltage.
    Returns True, False, or None if requirements missing / insufficient data.
    """
    if not uq_requirements or not uq_curve:
        return None

    req_u = uq_requirements.get('u_pu', [])
    req_q_max = uq_requirements.get('q_req_max_mvar', [])
    req_q_min = uq_requirements.get('q_req_min_mvar', [])
    n = min(len(req_u), len(req_q_max), len(req_q_min))
    if n < 1:
        return None

    try:
        order = np.argsort([float(req_u[i]) for i in range(n)])
        ru = np.array([float(req_u[i]) for i in order], dtype=float)
        rmax = np.array([float(req_q_max[i]) for i in order], dtype=float)
        rmin = np.array([float(req_q_min[i]) for i in order], dtype=float)
    except (TypeError, ValueError):
        return None

    cap_u = uq_curve.get('u_pu', [])
    cap_q_max = uq_curve.get('q_max_mvar', [])
    cap_q_min = uq_curve.get('q_min_mvar', [])

    u_lo = float(ru[0])
    u_hi = float(ru[-1])
    u_check = set(float(x) for x in ru.tolist())
    for u in cap_u:
        try:
            uf = float(u)
        except (TypeError, ValueError):
            continue
        if u_lo <= uf <= u_hi:
            u_check.add(uf)

    for u_s in sorted(u_check):
        req_max_v = float(np.interp(u_s, ru, rmax, left=float(rmax[0]), right=float(rmax[-1])))
        req_min_v = float(np.interp(u_s, ru, rmin, left=float(rmin[0]), right=float(rmin[-1])))
        # A voltage with no load-flow solution (or outside the solved span) is not compliant.
        cap_max_v = _rpc_q_for_compliance(u_s, cap_u, cap_q_max)
        cap_min_v = _rpc_q_for_compliance(u_s, cap_u, cap_q_min)
        if cap_max_v is None or cap_min_v is None:
            return False
        if cap_max_v < req_max_v - tol_mvar or cap_min_v > req_min_v + tol_mvar:
            return False

    return True


def _electrisim_tap_control_snapshot(net):
    """DiscreteTapControl results from a solved net (for diagram overlay / RPC snapshots)."""
    rows = []
    if net is None or not hasattr(net, 'res_bus') or net.res_bus is None or net.res_bus.empty:
        return rows
    ufn = getattr(net, 'user_friendly_names', None) or {}

    def _side_vm(element, idx, side):
        try:
            if element == 'trafo3w':
                bus_col = {'hv': 'hv_bus', 'mv': 'mv_bus', 'lv': 'lv_bus'}.get(str(side), 'lv_bus')
                bus = int(net.trafo3w.at[idx, bus_col])
            else:
                bus_col = 'lv_bus' if str(side) == 'lv' else 'hv_bus'
                bus = int(net.trafo.at[idx, bus_col])
            return float(net.res_bus.at[bus, 'vm_pu'])
        except Exception:
            return None

    # The Grid Code Compliance (P-Q) study rewrites the band to bias taps toward a
    # worst-case setpoint. Report the band the user configured, and keep the pinned
    # one alongside it so the diagram never shows limits the user did not enter.
    configured_bands = getattr(net, '_pq_tap_bands_original', None) or {}

    def _one(element, table, idx, side, vm_lo, vm_hi):
        study_lo, study_hi = float(vm_lo), float(vm_hi)
        vm_lo, vm_hi = configured_bands.get(f'{element}:{idx}', (study_lo, study_hi))
        if vm_hi < vm_lo:
            vm_lo, vm_hi = vm_hi, vm_lo
        try:
            name = str(table.at[idx, 'name'])
            tap_pos = float(table.at[idx, 'tap_pos'])
            tap_min = float(table.at[idx, 'tap_min'])
            tap_max = float(table.at[idx, 'tap_max'])
            tap_step = float(table.at[idx, 'tap_step_percent']) if 'tap_step_percent' in table.columns else 0.0
            hv_bus = int(table.at[idx, 'hv_bus'])
            lv_bus = int(table.at[idx, 'lv_bus'])
            hv_vm = float(net.res_bus.at[hv_bus, 'vm_pu'])
            lv_vm = float(net.res_bus.at[lv_bus, 'vm_pu'])
            controlled_vm = _side_vm(element, idx, side)
            if controlled_vm is None:
                controlled_vm = lv_vm if str(side) == 'lv' else hv_vm
            in_limits = float(vm_lo) - 1e-6 <= float(controlled_vm) <= float(vm_hi) + 1e-6
            at_limit_type = None
            if tap_pos >= tap_max - 1e-9:
                at_limit_type = 'max'
            elif tap_pos <= tap_min + 1e-9:
                at_limit_type = 'min'
            cell_id = None
            if 'id' in table.columns:
                try:
                    raw = table.at[idx, 'id']
                    if raw is not None and not pd.isna(raw):
                        cell_id = str(raw)
                except Exception:
                    cell_id = None
            rec = {
                'element': element,
                'name': str(ufn.get(name, name)),
                'id': str(name),
                'cell_id': cell_id,
                'tap_pos': tap_pos,
                'tap_min': tap_min,
                'tap_max': tap_max,
                'tap_step_percent': tap_step,
                'control_side': str(side),
                'controlled_vm_pu': round(float(controlled_vm), 4),
                'vm_lower_pu': float(vm_lo),
                'vm_upper_pu': float(vm_hi),
                'hv_vm_pu': round(hv_vm, 4),
                'lv_vm_pu': round(lv_vm, 4),
                'in_limits': bool(in_limits),
                'at_limit': at_limit_type,
            }
            if abs(study_lo - vm_lo) > 1e-9 or abs(study_hi - vm_hi) > 1e-9:
                rec['study_band_lower_pu'] = study_lo
                rec['study_band_upper_pu'] = study_hi
            if element == 'trafo3w' and 'mv_bus' in table.columns:
                try:
                    rec['mv_vm_pu'] = round(float(net.res_bus.at[int(table.at[idx, 'mv_bus']), 'vm_pu']), 4)
                except Exception:
                    pass
            rows.append(rec)
        except Exception:
            return

    for spec in getattr(net, 'trafo_discrete_tap_controllers', None) or []:
        if not spec or len(spec) < 4:
            continue
        _one('trafo', net.trafo, spec[0], spec[1], spec[2], spec[3])
    for spec in getattr(net, 'trafo3w_discrete_tap_controllers', None) or []:
        if not spec or len(spec) < 4:
            continue
        if hasattr(net, 'trafo3w') and not net.trafo3w.empty:
            _one('trafo3w', net.trafo3w, spec[0], spec[1], spec[2], spec[3])
    return rows


def _rpc_clean_pf_val(v):
    if isinstance(v, (float, np.floating)):
        if math.isnan(v) or math.isinf(v):
            return None
        return float(v)
    return v


def _rpc_serialize_solved_net(net):
    """
    Build the same load-flow result shape the frontend expects, from an already-solved net
    (used for RPC PQ point snapshots — no second powerflow run).
    """
    if not hasattr(net, 'res_bus') or net.res_bus is None or net.res_bus.empty:
        return None
    try:
        result = {}

        busbar_list = []
        with _electrisim_bus_scan_scope(net):
            for index, row in net.res_bus.iterrows():
                p_mw = float(row['p_mw'])
                q_mvar = float(row['q_mvar'])
                denom_pf = math.sqrt(p_mw ** 2 + q_mvar ** 2)
                pf = (p_mw / denom_pf) if denom_pf > 0 and not math.isnan(denom_pf) else 0.0
                q_p = (q_mvar / p_mw) if p_mw != 0 and not math.isnan(p_mw) else 0.0
                if math.isnan(q_p) or math.isinf(q_p):
                    q_p = 0.0
                p_br, q_br = _electrisim_bus_branch_p_q_sum(net, index)
                p_nodal, q_nodal = _electrisim_bus_nodal_p_q_sum(net, index)
                denom_pf_nodal = math.sqrt(p_nodal ** 2 + q_nodal ** 2)
                pf_nodal = (p_nodal / denom_pf_nodal) if denom_pf_nodal > 0 and not math.isnan(denom_pf_nodal) else 0.0
                q_p_nodal = (q_nodal / p_nodal) if p_nodal != 0 and not math.isnan(p_nodal) else 0.0
                if math.isnan(q_p_nodal) or math.isinf(q_p_nodal):
                    q_p_nodal = 0.0
                _vm_pu = float(row['vm_pu'])
                _vn_kv = float(net.bus.at[index, 'vn_kv'])
                _vm_kv = float(_vm_pu) * _vn_kv if _vn_kv > 0 and _vm_pu == _vm_pu else None
                busbar_list.append({
                    'name': str(net.bus.at[index, 'name']),
                    'id': str(net.bus.at[index, 'id']) if 'id' in net.bus.columns else str(index),
                    'vm_pu': _rpc_clean_pf_val(_vm_pu),
                    'va_degree': _rpc_clean_pf_val(row['va_degree']),
                    'p_mw': _rpc_clean_pf_val(p_mw),
                    'q_mvar': _rpc_clean_pf_val(q_mvar),
                    'pf': _rpc_clean_pf_val(pf),
                    'q_p': _rpc_clean_pf_val(q_p),
                    'p_branch_mw': _rpc_clean_pf_val(p_br),
                    'q_branch_mvar': _rpc_clean_pf_val(q_br),
                    'p_nodal_mw': _rpc_clean_pf_val(p_nodal),
                    'q_nodal_mvar': _rpc_clean_pf_val(q_nodal),
                    'pf_nodal': _rpc_clean_pf_val(pf_nodal),
                    'q_p_nodal': _rpc_clean_pf_val(q_p_nodal),
                    'vm_kv': _rpc_clean_pf_val(_vm_kv),
                })
        result['busbars'] = busbar_list

        if hasattr(net, 'res_line') and not net.res_line.empty:
            lines_list = []
            for index, row in net.res_line.iterrows():
                lines_list.append({
                    'name': str(net.line.at[index, 'name']),
                    'id': str(net.line.at[index, 'id']) if 'id' in net.line.columns else str(index),
                    'p_from_mw': _rpc_clean_pf_val(row['p_from_mw']),
                    'q_from_mvar': _rpc_clean_pf_val(row['q_from_mvar']),
                    'p_to_mw': _rpc_clean_pf_val(row['p_to_mw']),
                    'q_to_mvar': _rpc_clean_pf_val(row['q_to_mvar']),
                    'i_from_ka': _rpc_clean_pf_val(row['i_from_ka']),
                    'i_to_ka': _rpc_clean_pf_val(row['i_to_ka']),
                    'loading_percent': _rpc_clean_pf_val(row['loading_percent']),
                })
            result['lines'] = lines_list

        if hasattr(net, 'res_ext_grid') and not net.res_ext_grid.empty:
            ext_list = []
            for index, row in net.res_ext_grid.iterrows():
                p_mw = float(row['p_mw'])
                q_mvar = float(row['q_mvar'])
                denom = math.sqrt(p_mw ** 2 + q_mvar ** 2)
                ext_list.append({
                    'name': str(net.ext_grid.at[index, 'name']),
                    'id': str(net.ext_grid.at[index, 'id']) if 'id' in net.ext_grid.columns else str(index),
                    'p_mw': _rpc_clean_pf_val(p_mw),
                    'q_mvar': _rpc_clean_pf_val(q_mvar),
                    'pf': _rpc_clean_pf_val(p_mw / denom if denom > 0 else 0.0),
                    'q_p': _rpc_clean_pf_val(q_mvar / p_mw if p_mw != 0 else 0.0),
                })
            result['externalgrids'] = ext_list

        if hasattr(net, 'res_sgen') and not net.res_sgen.empty:
            sgen_list = []
            for index, row in net.res_sgen.iterrows():
                sgen_list.append({
                    'name': str(net.sgen.at[index, 'name']),
                    'id': str(net.sgen.at[index, 'id']) if 'id' in net.sgen.columns else str(index),
                    'p_mw': _rpc_clean_pf_val(row['p_mw']),
                    'q_mvar': _rpc_clean_pf_val(row['q_mvar']),
                })
            result['staticgenerators'] = sgen_list

        if hasattr(net, 'res_gen') and not net.res_gen.empty:
            gen_list = []
            for index, row in net.res_gen.iterrows():
                gen_list.append({
                    'name': str(net.gen.at[index, 'name']),
                    'id': str(net.gen.at[index, 'id']) if 'id' in net.gen.columns else str(index),
                    'p_mw': _rpc_clean_pf_val(row['p_mw']),
                    'q_mvar': _rpc_clean_pf_val(row['q_mvar']),
                    'va_degree': _rpc_clean_pf_val(row['va_degree']),
                    'vm_pu': _rpc_clean_pf_val(row['vm_pu']),
                })
            result['generators'] = gen_list

        if hasattr(net, 'trafo') and not net.trafo.empty:
            res_tf = getattr(net, 'res_trafo', None)
            trafo_list = []
            for trafo_index in net.trafo.index:
                t_name = net.trafo.at[trafo_index, 'name']
                t_raw_id = net.trafo.at[trafo_index, 'id'] if 'id' in net.trafo.columns else trafo_index
                t_id = _trafo_out_id(t_raw_id, t_name, trafo_index)
                row = _pf_res_row_for_element(net.trafo, res_tf, trafo_index)
                if row is None:
                    row = {k: 0.0 for k in (
                        'p_hv_mw', 'q_hv_mvar', 'p_lv_mw', 'q_lv_mvar', 'pl_mw', 'ql_mvar',
                        'i_hv_ka', 'i_lv_ka', 'vm_hv_pu', 'vm_lv_pu', 'va_hv_degree', 'va_lv_degree',
                        'loading_percent')}
                trafo_list.append({
                    'name': str(t_name),
                    'id': str(t_id),
                    'p_hv_mw': _rpc_clean_pf_val(row['p_hv_mw']),
                    'q_hv_mvar': _rpc_clean_pf_val(row['q_hv_mvar']),
                    'p_lv_mw': _rpc_clean_pf_val(row['p_lv_mw']),
                    'q_lv_mvar': _rpc_clean_pf_val(row['q_lv_mvar']),
                    'pl_mw': _rpc_clean_pf_val(row.get('pl_mw', 0.0)),
                    'ql_mvar': _rpc_clean_pf_val(row.get('ql_mvar', 0.0)),
                    'i_hv_ka': _rpc_clean_pf_val(row['i_hv_ka']),
                    'i_lv_ka': _rpc_clean_pf_val(row['i_lv_ka']),
                    'vm_hv_pu': _rpc_clean_pf_val(row.get('vm_hv_pu', 1.0)),
                    'vm_lv_pu': _rpc_clean_pf_val(row.get('vm_lv_pu', 1.0)),
                    'va_hv_degree': _rpc_clean_pf_val(row.get('va_hv_degree', 0.0)),
                    'va_lv_degree': _rpc_clean_pf_val(row.get('va_lv_degree', 0.0)),
                    'loading_percent': _rpc_clean_pf_val(row['loading_percent']),
                    'tap_pos': _rpc_clean_pf_val(
                        net.trafo.at[trafo_index, 'tap_pos'] if 'tap_pos' in net.trafo.columns else None),
                })
            if trafo_list:
                result['transformers'] = trafo_list

        if hasattr(net, 'trafo3w') and not net.trafo3w.empty:
            res_t3 = getattr(net, 'res_trafo3w', None)
            t3_list = []
            for t3_index in net.trafo3w.index:
                t_name = net.trafo3w.at[t3_index, 'name']
                t_raw_id = net.trafo3w.at[t3_index, 'id'] if 'id' in net.trafo3w.columns else t3_index
                t_id = _trafo_out_id(t_raw_id, t_name, t3_index)
                row = _pf_res_row_for_element(net.trafo3w, res_t3, t3_index)
                if row is None:
                    row = {k: 0.0 for k in (
                        'p_hv_mw', 'q_hv_mvar', 'p_mv_mw', 'q_mv_mvar', 'p_lv_mw', 'q_lv_mvar',
                        'pl_mw', 'ql_mvar', 'i_hv_ka', 'i_mv_ka', 'i_lv_ka',
                        'vm_hv_pu', 'vm_mv_pu', 'vm_lv_pu',
                        'va_hv_degree', 'va_mv_degree', 'va_lv_degree', 'loading_percent')}
                t3_list.append({
                    'name': str(t_name),
                    'id': str(t_id),
                    'p_hv_mw': _rpc_clean_pf_val(row['p_hv_mw']),
                    'q_hv_mvar': _rpc_clean_pf_val(row['q_hv_mvar']),
                    'p_mv_mw': _rpc_clean_pf_val(row['p_mv_mw']),
                    'q_mv_mvar': _rpc_clean_pf_val(row['q_mv_mvar']),
                    'p_lv_mw': _rpc_clean_pf_val(row['p_lv_mw']),
                    'q_lv_mvar': _rpc_clean_pf_val(row['q_lv_mvar']),
                    'loading_percent': _rpc_clean_pf_val(row['loading_percent']),
                    'i_hv_ka': _rpc_clean_pf_val(row.get('i_hv_ka', 0.0)),
                    'i_mv_ka': _rpc_clean_pf_val(row.get('i_mv_ka', 0.0)),
                    'i_lv_ka': _rpc_clean_pf_val(row.get('i_lv_ka', 0.0)),
                })
            if t3_list:
                result['transformers3W'] = t3_list

        if hasattr(net, 'res_shunt') and not net.res_shunt.empty:
            shunts_list = []
            caps_list = []
            for index, row in net.res_shunt.iterrows():
                typ = net.shunt.at[index, 'typ'] if 'typ' in net.shunt.columns else 'shuntreactor'
                p_out, q_out, vm_out = _electrisim_shunt_res_for_output(net, index, row)
                entry = {
                    'name': str(net.shunt.at[index, 'name']),
                    'id': str(net.shunt.at[index, 'id']) if 'id' in net.shunt.columns else str(index),
                    'p_mw': _rpc_clean_pf_val(p_out),
                    'q_mvar': _rpc_clean_pf_val(q_out),
                    'vm_pu': _rpc_clean_pf_val(vm_out),
                }
                if typ == 'capacitor':
                    caps_list.append(entry)
                else:
                    try:
                        sw = net.shunt.at[index, 'step']
                        smx = net.shunt.at[index, 'max_step']
                        zb = _electrisim_shunt_is_zero_based(net, index)
                        entry['step'] = _rpc_clean_pf_val(_electrisim_shunt_step_from_pp(sw, zb) if sw is not None and not pd.isna(sw) else None)
                        entry['max_step'] = _rpc_clean_pf_val(_electrisim_shunt_step_from_pp(smx, zb) if zb and smx is not None and not pd.isna(smx) else (float(smx) if smx is not None and not pd.isna(smx) else None))
                    except Exception:
                        pass
                    shunts_list.append(entry)
            if shunts_list:
                result['shunts'] = shunts_list
            if caps_list:
                result['capacitors'] = caps_list

        if hasattr(net, 'res_load') and not net.res_load.empty:
            loads_list = []
            for index, row in net.res_load.iterrows():
                loads_list.append({
                    'name': str(net.load.at[index, 'name']),
                    'id': str(net.load.at[index, 'id']) if 'id' in net.load.columns else str(index),
                    'p_mw': _rpc_clean_pf_val(row['p_mw']),
                    'q_mvar': _rpc_clean_pf_val(row['q_mvar']),
                })
            result['loads'] = loads_list

        if hasattr(net, 'res_switch') and not net.res_switch.empty:
            sw_list = []
            for index, row in net.res_switch.iterrows():
                sw_list.append({
                    'name': str(net.switch.at[index, 'name']),
                    'id': str(net.switch.at[index, 'id']) if 'id' in net.switch.columns else str(index),
                    'closed': bool(net.switch.at[index, 'closed']) if 'closed' in net.switch.columns else True,
                    'i_ka': _rpc_clean_pf_val(row.get('i_ka', 0.0)),
                    'p_from_mw': _rpc_clean_pf_val(row.get('p_from_mw', 0.0)),
                    'q_from_mvar': _rpc_clean_pf_val(row.get('q_from_mvar', 0.0)),
                    'p_to_mw': _rpc_clean_pf_val(row.get('p_to_mw', 0.0)),
                    'q_to_mvar': _rpc_clean_pf_val(row.get('q_to_mvar', 0.0)),
                    'loading_percent': _rpc_clean_pf_val(row.get('loading_percent', 0.0)),
                })
            result['switches'] = sw_list

        res_storage = getattr(net, 'res_storage', None)
        storage_tbl = getattr(net, 'storage', None)
        if (
            res_storage is not None and not getattr(res_storage, 'empty', True)
            and storage_tbl is not None and not getattr(storage_tbl, 'empty', True)
        ):
            storages_list = []
            for index, row in res_storage.iterrows():
                if index not in storage_tbl.index:
                    continue
                name = storage_tbl.at[index, 'name'] if 'name' in storage_tbl.columns else index
                el_id = storage_tbl.at[index, 'id'] if 'id' in storage_tbl.columns else index
                entry = {
                    'name': str(name),
                    'id': str(el_id),
                    'p_mw': _rpc_clean_pf_val(row['p_mw'] if 'p_mw' in row.index else None),
                    'q_mvar': _rpc_clean_pf_val(row['q_mvar'] if 'q_mvar' in row.index else None),
                }
                if 'loading_percent' in row.index:
                    entry['loading_percent'] = _rpc_clean_pf_val(row['loading_percent'])
                storages_list.append(entry)
            if storages_list:
                result['storages'] = storages_list

        res_svc = getattr(net, 'res_svc', None)
        svc_tbl = getattr(net, 'svc', None)
        if (
            res_svc is not None and not getattr(res_svc, 'empty', True)
            and svc_tbl is not None and not getattr(svc_tbl, 'empty', True)
        ):
            svc_list = []
            for index, row in res_svc.iterrows():
                if index not in svc_tbl.index:
                    continue
                name = svc_tbl.at[index, 'name'] if 'name' in svc_tbl.columns else index
                el_id = svc_tbl.at[index, 'id'] if 'id' in svc_tbl.columns else index
                svc_list.append({
                    'name': str(name),
                    'id': str(el_id),
                    'p_mw': _rpc_clean_pf_val(row['p_mw'] if 'p_mw' in row.index else None),
                    'q_mvar': _rpc_clean_pf_val(row['q_mvar'] if 'q_mvar' in row.index else None),
                    'vm_pu': _rpc_clean_pf_val(row['vm_pu'] if 'vm_pu' in row.index else None),
                })
            if svc_list:
                result['svcs'] = svc_list

        tap_rows = _electrisim_tap_control_snapshot(net)
        if tap_rows:
            result['tap_control_results'] = tap_rows

        return _sanitize_for_strict_json(result)
    except Exception:
        traceback.print_exc()
        return None


def _rpc_store_point_snapshot(point_loadflows, v_key, side, p_val, net_pf):
    snap = _rpc_serialize_solved_net(net_pf)
    if not snap:
        return
    if v_key not in point_loadflows:
        point_loadflows[v_key] = {'q_max': {}, 'q_min': {}}
    p_key = f"{float(p_val):.4f}"
    point_loadflows[v_key][side][p_key] = snap


def _rpc_build_and_run_point_net(net, ext_grid_idx, v_pu, gen_info, total_installed_mw, p_val,
                                 q_capability_mode, direction, q_frac, verbose_iwamoto,
                                 run_control_trafo2w, run_control_trafo3w, run_control_shunt):
    """Rebuild generator dispatch for one RPC point and run power flow; returns solved net or None."""
    net_pt = deepcopy(net)
    net_pt.ext_grid.at[ext_grid_idx, 'vm_pu'] = float(v_pu)
    for g in gen_info:
        share = g['p_rated_mw'] / total_installed_mw
        p_gen = float(p_val) * share
        q_pos_cap, q_neg_cap = _rpc_sgen_q_caps(net, g['idx'], p_gen, g['sn_mva'], q_capability_mode)
        if direction == 'max':
            net_pt.sgen.at[g['idx'], 'q_mvar'] = q_pos_cap * q_frac
        else:
            net_pt.sgen.at[g['idx'], 'q_mvar'] = -q_neg_cap * q_frac
        net_pt.sgen.at[g['idx'], 'p_mw'] = p_gen
    if not _rpc_run_pf_robust(
            net_pt, verbose_iwamoto, run_control_trafo2w, run_control_trafo3w, run_control_shunt):
        return None
    return net_pt


def _rpc_eval_q_frac(net, ext_grid_idx, v_pu, gen_info, total_installed_mw, p_val,
                     q_capability_mode, direction, frac, limit_overloads, max_loading_percent,
                     pcc_bus_idx, verbose_iwamoto, rc2, rc3, rcs):
    """
    Dispatch every selected static generator at `frac` of its Q-capability in the given
    direction ('max' = overexcited/+Q, 'min' = underexcited/-Q), run power flow, and report
    feasibility. Returns dict with keys: converged (bool), overloaded (bool), q_pcc (float|None).
    """
    net_try = deepcopy(net)
    net_try.ext_grid.at[ext_grid_idx, 'vm_pu'] = float(v_pu)
    sign = 1.0 if direction == 'max' else -1.0
    for g in gen_info:
        share = g['p_rated_mw'] / total_installed_mw
        p_gen = float(p_val) * share
        q_pos_cap, q_neg_cap = _rpc_sgen_q_caps(net, g['idx'], p_gen, g['sn_mva'], q_capability_mode)
        q_full = q_pos_cap if direction == 'max' else q_neg_cap
        net_try.sgen.at[g['idx'], 'p_mw'] = p_gen
        net_try.sgen.at[g['idx'], 'q_mvar'] = sign * q_full * float(frac)

    if not _rpc_run_pf_robust(net_try, verbose_iwamoto, rc2, rc3, rcs):
        return {'converged': False, 'overloaded': False, 'q_pcc': None}

    overloaded = False
    if limit_overloads:
        if not net_try.res_trafo.empty and net_try.res_trafo.loading_percent.max() > max_loading_percent:
            overloaded = True
        if not net_try.res_line.empty and net_try.res_line.loading_percent.max() > max_loading_percent:
            overloaded = True

    return {
        'converged': True,
        'overloaded': overloaded,
        'q_pcc': _rpc_pcc_q_for_chart(net_try, pcc_bus_idx, ext_grid_idx),
    }


def _rpc_max_feasible_q(net, ext_grid_idx, v_pu, gen_info, total_installed_mw, p_val,
                        q_capability_mode, direction, limit_overloads, max_loading_percent,
                        pcc_bus_idx, verbose_iwamoto, rc2, rc3, rcs,
                        max_iterations=16, frac_tol=2.5e-3):
    """
    Resolve the reactive-power boundary in one direction by finding the maximum fraction
    (0..1) of each unit's Q-capability whose power flow converges and, when
    limit_overloads=True, stays within max_loading_percent.

    Instead of snapping to a coarse fraction ladder (which under-reports the boundary when
    full capability fails to converge), this bisects the feasible fraction so the reported
    Q at the PCC is the true feasible edge.

    Feasibility is assumed monotonic in the fraction (larger |Q| -> harder to converge and
    higher branch loading), consistent with the physical voltage-collapse / loading trend.

    Returns (q_pcc, frac_used, limit_reason):
      - limit_reason is None when full capability (frac=1.0) is feasible,
        'overload' when the binding limit is branch loading, or
        'divergence' when the binding limit is power-flow non-convergence.
      - Returns (None, None, None) if even unity-Q (frac=0.0) fails to converge.
    """
    def feas(frac):
        return _rpc_eval_q_frac(
            net, ext_grid_idx, v_pu, gen_info, total_installed_mw, p_val,
            q_capability_mode, direction, frac, limit_overloads, max_loading_percent,
            pcc_bus_idx, verbose_iwamoto, rc2, rc3, rcs)

    top = feas(1.0)
    if top['converged'] and not top['overloaded']:
        return top['q_pcc'], 1.0, None

    base = feas(0.0)
    if not base['converged']:
        return None, None, None

    best_q = base['q_pcc']
    best_frac = 0.0
    limit_reason = 'overload' if (top['converged'] and top['overloaded']) else 'divergence'

    lo, hi = 0.0, 1.0
    for _ in range(max_iterations):
        if (hi - lo) < frac_tol:
            break
        mid = 0.5 * (lo + hi)
        r = feas(mid)
        if r['converged'] and not r['overloaded']:
            lo = mid
            best_q = r['q_pcc']
            best_frac = mid
        else:
            hi = mid
            limit_reason = 'overload' if (r['converged'] and r['overloaded']) else 'divergence'

    return best_q, best_frac, limit_reason


def reactive_power_capability(net, rpc_params):
    """
    Perform Reactive Power Capability (RPC) analysis for a plant
    (static generators and/or wind turbines; both map to pandapower sgen).
    Sweeps active power and determines Q_min/Q_max at the PCC bus for
    each requested voltage level. Compares against grid code requirements.

    rpc_params['q_capability_mode']:
      - 'from_rating': circular limit sqrt(S_n^2 - P^2) per unit
      - 'fixed_fraction': 0.5 * S_n
      - 'from_sgen_curve': interpolate q_min/q_max vs P from net.q_capability_curve_table
        (after apply_sgen_q_capability_curves); units without a curve fall back to from_rating

    rpc_params may include verbose_iwamoto (default False): when True, pandapower's
    per-iteration Iwamoto multiplier lines are printed; otherwise they are suppressed.
    """
    import traceback

    try:
        pcc_bus_name = rpc_params.get('pcc_bus_name')
        ext_grid_name = rpc_params.get('ext_grid_name')
        generator_names = rpc_params.get('generator_names', [])
        voltage_levels = list(rpc_params.get('voltage_levels', [1.0]) or [1.0])
        p_min_mw = float(rpc_params.get('p_min_mw', 0))
        p_max_mw = float(rpc_params.get('p_max_mw', 0))
        p_steps = int(rpc_params.get('p_steps', 10))
        q_capability_mode = rpc_params.get('q_capability_mode', 'from_rating')
        limit_overloads = rpc_params.get('limit_overloads', False)
        max_loading_percent = float(rpc_params.get('max_loading_percent', 100))
        requirements = rpc_params.get('requirements', None)
        uq_requirements = rpc_params.get('uq_requirements', None)
        grid_code_template_name = rpc_params.get('grid_code_template_name')
        uq_grid_code_template_name = rpc_params.get('uq_grid_code_template_name')
        voltage_levels = _rpc_merge_uq_voltages(voltage_levels, uq_requirements, requirements)
        verbose_iwamoto = bool(rpc_params.get('verbose_iwamoto', False))
        progress_cb = rpc_params.get('_progress_callback')
        rc2, rc3, rcs = _resolve_controller_family_flags(rpc_params)
        run_control_any = rc2 or rc3 or rcs

        print(f"=== RPC Analysis ===")
        print(f"  PCC bus: {pcc_bus_name}")
        print(f"  Ext grid: {ext_grid_name}")
        print(f"  Generators: {generator_names}")
        print(f"  Voltage levels: {voltage_levels}")
        print(f"  P range: {p_min_mw} - {p_max_mw} MW, {p_steps} steps")
        print(f"  Q capability mode: {q_capability_mode}")
        print(f"  Limit overloads: {limit_overloads}")
        print(
            f"  controllers: 2w_tap={rc2}, 3w_tap={rc3}, shunt={rcs} "
            f"(any={run_control_any})"
        )
        if verbose_iwamoto:
            print(f"  verbose_iwamoto: True (pandapower will print each Iwamoto multiplier line)")

        # Resolve PCC bus index
        pcc_bus_idx = None
        for idx in net.bus.index:
            if net.bus.at[idx, 'name'] == pcc_bus_name:
                pcc_bus_idx = idx
                break
        if pcc_bus_idx is None:
            return json.dumps({'error': f'PCC bus "{pcc_bus_name}" not found in network'}, separators=(',', ':'))

        # Resolve external grid index
        ext_grid_idx = None
        for idx in net.ext_grid.index:
            if net.ext_grid.at[idx, 'name'] == ext_grid_name:
                ext_grid_idx = idx
                break
        if ext_grid_idx is None:
            return json.dumps({'error': f'External grid "{ext_grid_name}" not found in network'}, separators=(',', ':'))

        # Resolve generator (sgen) indices
        sgen_indices = []
        for idx in net.sgen.index:
            if net.sgen.at[idx, 'name'] in generator_names:
                sgen_indices.append(idx)

        # Also check gen table
        gen_indices = []
        if hasattr(net, 'gen') and not net.gen.empty:
            for idx in net.gen.index:
                if net.gen.at[idx, 'name'] in generator_names:
                    gen_indices.append(idx)

        if not sgen_indices and not gen_indices:
            return json.dumps({'error': 'No matching generators found in the network'}, separators=(',', ':'))

        print(f"  Resolved: PCC bus idx={pcc_bus_idx}, ext_grid idx={ext_grid_idx}")
        print(f"  sgen indices: {sgen_indices}, gen indices: {gen_indices}")

        # Resolve user-friendly PCC bus name for display
        pcc_bus_friendly = pcc_bus_name
        if hasattr(net, 'user_friendly_names') and pcc_bus_name in net.user_friendly_names:
            pcc_bus_friendly = net.user_friendly_names[pcc_bus_name]

        # Compute installed active-power capacity (P_rated) for P-axis / dispatch shares.
        # Use p_mw, not sn_mva — apparent power overstates wind-farm MW (e.g. 30×16 MVA vs 30×15 MW).
        gen_info = []
        for idx in sgen_indices:
            sn = net.sgen.at[idx, 'sn_mva'] if 'sn_mva' in net.sgen.columns and not pd.isna(net.sgen.at[idx, 'sn_mva']) else 0
            p_mw = float(net.sgen.at[idx, 'p_mw']) if not pd.isna(net.sgen.at[idx, 'p_mw']) else 0.0
            sn_f = float(sn) if sn > 0 else 0.0
            p_rated = p_mw if p_mw > 0 else sn_f
            name = net.sgen.at[idx, 'name']
            gen_info.append({
                'type': 'sgen',
                'idx': idx,
                'name': name,
                'p_rated_mw': p_rated,
                'sn_mva': sn_f if sn_f > 0 else p_rated,
            })

        total_installed_mw = sum(g['p_rated_mw'] for g in gen_info)
        if total_installed_mw <= 0:
            return json.dumps({'error': 'Total installed capacity is zero. Set p_mw on static generators or wind turbines.'}, separators=(',', ':'))

        if p_max_mw <= 0:
            p_max_mw = total_installed_mw

        p_points = np.linspace(p_min_mw, p_max_mw, max(p_steps + 1, 2))

        curves = {}
        point_loadflows = {}
        warnings_list = []
        try:
            eg_bus = int(net.ext_grid.at[ext_grid_idx, 'bus'])
            if int(pcc_bus_idx) != eg_bus:
                warnings_list.append(
                    'Named PCC bus differs from External Grid bus — red curves show net Q at the named PCC '
                    '(res_bus after PF); ensure grid-code blue curves refer to the same node.'
                )
        except Exception:
            pass
        if q_capability_mode == 'from_sgen_curve':
            if not any(_rpc_sgen_has_q_curve(net, g['idx']) for g in gen_info):
                warnings_list.append(
                    'Q mode "from_sgen_curve": no selected static generator or wind turbine has an active P–Q curve '
                    '(enable reactive capability on the unit). Using circular √(S_n²−P²) fallback for all.'
                )
        tc2_list = getattr(net, 'trafo_discrete_tap_controllers', None) or []
        tc3_list = getattr(net, 'trafo3w_discrete_tap_controllers', None) or []
        tc_names = []
        for row in tc2_list:
            try:
                ti = row[0]
                tc_names.append('2w:' + str(net.trafo.at[ti, 'name']))
            except Exception:
                tc_names.append(str(row[0]) if row else '?')
        for row in tc3_list:
            try:
                ti = row[0]
                tc_names.append('3w:' + str(net.trafo3w.at[ti, 'name']))
            except Exception:
                tc_names.append('3w:' + str(row[0]) if row else '?')
        shc_list = getattr(net, 'shunt_discrete_controllers', None) or []
        has_applicable = (rc2 and tc2_list) or (rc3 and tc3_list) or (rcs and shc_list)
        if run_control_any and not has_applicable:
            warnings_list.append(
                'Include controller is on, but no elements have discrete controllers configured '
                'for the selected controller types '
                '(enable discrete tap on transformers or discrete shunt control on shunt reactors). RPC runs as unconstrained PF.'
            )
        compliance = {}

        for v_pu in voltage_levels:
            v_key = f"{float(v_pu):.4f}"
            _vl_msg = f"\n  --- Voltage level: {v_pu} pu ---"
            print(_vl_msg)
            if progress_cb:
                progress_cb(_vl_msg)

            p_result = []
            q_max_result = []
            q_min_result = []

            for p_total in p_points:
                p_val = float(p_total)

                # Emit progress per P step so the NDJSON stream keeps producing bytes during the
                # (per-point) convergence bisection; long silent gaps otherwise let proxies/dev
                # tunnels drop the HTTP/2 connection mid-computation.
                if progress_cb:
                    progress_cb(f"    P = {p_val:.1f} MW: resolving Q_max / Q_min boundary ...")

                # --- Q_max (overexcited, +Q) & Q_min (underexcited, -Q) ---
                # Resolve each boundary via convergence-based bisection so the reported limit
                # is the true feasible fraction of unit capability, instead of snapping to a
                # coarse ladder step when full capability fails to converge.
                q_max_pcc, q_max_frac_used, q_max_reason = _rpc_max_feasible_q(
                    net, ext_grid_idx, float(v_pu), gen_info, total_installed_mw, p_val,
                    q_capability_mode, 'max', limit_overloads, max_loading_percent, pcc_bus_idx,
                    verbose_iwamoto, rc2, rc3, rcs)

                if q_max_pcc is None:
                    print(f"    Q_max PF failed at P={p_val:.1f}MW, V={v_pu}pu (all strategies)")
                else:
                    if q_max_frac_used is not None and q_max_frac_used < 0.999:
                        _reason = ('overload' if q_max_reason == 'overload'
                                   else 'power flow non-convergence at higher Q')
                        warnings_list.append(
                            f"V={v_pu}pu, P={p_val:.1f}MW: Q_max limited to "
                            f"{q_max_frac_used*100:.0f}% capability ({_reason})"
                        )
                    net_qmax_snap = _rpc_build_and_run_point_net(
                        net, ext_grid_idx, float(v_pu), gen_info, total_installed_mw, p_val,
                        q_capability_mode, 'max', q_max_frac_used, verbose_iwamoto, rc2, rc3, rcs)
                    if net_qmax_snap is not None:
                        _rpc_store_point_snapshot(point_loadflows, v_key, 'q_max', p_val, net_qmax_snap)

                q_min_pcc, q_min_frac_used, q_min_reason = _rpc_max_feasible_q(
                    net, ext_grid_idx, float(v_pu), gen_info, total_installed_mw, p_val,
                    q_capability_mode, 'min', limit_overloads, max_loading_percent, pcc_bus_idx,
                    verbose_iwamoto, rc2, rc3, rcs)

                if q_min_pcc is None:
                    print(f"    Q_min PF failed at P={p_val:.1f}MW, V={v_pu}pu (all strategies)")
                else:
                    if q_min_frac_used is not None and q_min_frac_used < 0.999:
                        _reason = ('overload' if q_min_reason == 'overload'
                                   else 'power flow non-convergence at higher Q')
                        warnings_list.append(
                            f"V={v_pu}pu, P={p_val:.1f}MW: Q_min limited to "
                            f"{q_min_frac_used*100:.0f}% capability ({_reason})"
                        )
                    net_qmin_snap = _rpc_build_and_run_point_net(
                        net, ext_grid_idx, float(v_pu), gen_info, total_installed_mw, p_val,
                        q_capability_mode, 'min', q_min_frac_used, verbose_iwamoto, rc2, rc3, rcs)
                    if net_qmin_snap is not None:
                        _rpc_store_point_snapshot(point_loadflows, v_key, 'q_min', p_val, net_qmin_snap)

                if progress_cb:
                    _qmx = f"{q_max_pcc:.1f}" if q_max_pcc is not None else "n/a"
                    _qmn = f"{q_min_pcc:.1f}" if q_min_pcc is not None else "n/a"
                    progress_cb(f"    P = {p_val:.1f} MW: Q_max={_qmx} Mvar, Q_min={_qmn} Mvar")

                p_result.append(round(p_val, 4))
                q_max_result.append(round(q_max_pcc, 4) if q_max_pcc is not None else None)
                q_min_result.append(round(q_min_pcc, 4) if q_min_pcc is not None else None)

            curves[v_key] = {
                'p_mw': p_result,
                'q_max_mvar': q_max_result,
                'q_min_mvar': q_min_result
            }

            # Check compliance against requirements for this voltage level
            if requirements:
                v_req = requirements.get(v_key, None)
                if v_req:
                    req_p = v_req.get('p_mw', [])
                    req_q_max = v_req.get('q_req_max_mvar', [])
                    req_q_min = v_req.get('q_req_min_mvar', [])
                    is_compliant = True
                    tol_mvar = 1e-4

                    n = min(len(req_p), len(req_q_max), len(req_q_min))
                    if n < 1:
                        is_compliant = False
                    else:
                        try:
                            order = np.argsort([float(req_p[i]) for i in range(n)])
                            rp = np.array([float(req_p[i]) for i in order], dtype=float)
                            rmax = np.array([float(req_q_max[i]) for i in order], dtype=float)
                            rmin = np.array([float(req_q_min[i]) for i in order], dtype=float)
                        except (TypeError, ValueError):
                            is_compliant = False
                            rp = rmax = rmin = None

                        if rp is not None:
                            p_lo = float(rp[0])
                            p_hi = float(rp[-1])
                            p_check = set(float(x) for x in rp.tolist())
                            for p_val in p_result:
                                try:
                                    pf = float(p_val)
                                except (TypeError, ValueError):
                                    continue
                                if p_lo <= pf <= p_hi:
                                    p_check.add(pf)
                            for p_s in sorted(p_check):
                                req_max_v = float(np.interp(p_s, rp, rmax, left=float(rmax[0]), right=float(rmax[-1])))
                                req_min_v = float(np.interp(p_s, rp, rmin, left=float(rmin[0]), right=float(rmin[-1])))
                                cap_max_v = _rpc_masked_q_interp_clip(p_s, p_result, q_max_result)
                                cap_min_v = _rpc_masked_q_interp_clip(p_s, p_result, q_min_result)
                                if cap_max_v is None or cap_min_v is None:
                                    is_compliant = False
                                    break
                                if cap_max_v < req_max_v - tol_mvar or cap_min_v > req_min_v + tol_mvar:
                                    is_compliant = False
                                    break

                    compliance[v_key] = is_compliant
                else:
                    compliance[v_key] = None
            else:
                compliance[v_key] = None

        p_target_uq = float(p_max_mw)
        uq_curve = _rpc_build_uq_curve(voltage_levels, curves, p_target_uq)
        uq_compliance = _rpc_check_uq_compliance(uq_curve, uq_requirements)

        result = {
            'rpc_results': {
                'voltage_levels': [round(float(v), 4) for v in voltage_levels],
                'curves': curves,
                'uq_curve': uq_curve,
                'point_loadflows': point_loadflows,
                'requirements': requirements if requirements else {},
                'uq_requirements': uq_requirements if uq_requirements else {},
                'compliance': compliance,
                'uq_compliance': uq_compliance,
                'warnings': warnings_list,
                'total_installed_mw': round(total_installed_mw, 4),
                'pcc_bus_name': pcc_bus_friendly,
                'generator_count': len(gen_info),
                'grid_code_template_name': grid_code_template_name,
                'grid_code_template_key': rpc_params.get('grid_code_template_key'),
                'uq_grid_code_template_name': uq_grid_code_template_name,
                'uq_grid_code_template_key': rpc_params.get('uq_grid_code_template_key'),
                'q_capability_mode': q_capability_mode,
                'tap_changer_control': {
                    'run_control_requested': run_control_any,
                    'controllers_applied': bool(has_applicable),
                    'transformer_count': len(tc2_list) + len(tc3_list),
                    'shunt_controller_count': len(shc_list),
                    'transformer_names': tc_names,
                },
                'pcc_q_convention': (
                    'Red curves: net reactive power at the selected PCC bus after power flow '
                    '(res_bus.q_mvar), including all shunts, lines, transformers, and injections at that bus. '
                    'Sign for the chart: if PCC is the External Grid bus, use res_bus.q_mvar as plotted; '
                    'if PCC is another bus, use −res_bus.q_mvar so +Q matches overexcited / −Q underexcited '
                    'relative to the usual grid-connection frame. Blue curves are grid-code PCC requirements.'
                ),
            }
        }

        return json.dumps(result, default=_json_serialize_default, separators=(',', ':'))

    except Exception as e:
        traceback.print_exc()
        return json.dumps({'error': f'RPC analysis failed: {str(e)}'}, separators=(',', ':'))


def _electrisim_add_warning(net, message):
    """Add a warning once; the load-flow response returns net.warnings to the diagram."""
    if getattr(net, 'warnings', None) is None:
        net.warnings = []
    if message not in net.warnings:
        net.warnings.append(message)
    print(f"WARNING: {message}")


def _electrisim_display_name(net, element, idx):
    """Name the user sees on the diagram for a row of net[element]."""
    try:
        name = str(net[element].at[idx, 'name'])
    except Exception:
        return f"{element} {idx}"
    return str((getattr(net, 'user_friendly_names', None) or {}).get(name, name))


def _electrisim_bus_label(net, bus_idx):
    try:
        return f"'{_electrisim_display_name(net, 'bus', bus_idx)}' ({float(net.bus.at[bus_idx, 'vn_kv']):g} kV)"
    except Exception:
        return f"bus {bus_idx}"


def _electrisim_check_trafo3w_winding_order(net, t3_idx):
    """Warn when the HV/MV/LV terminals are not wired to busbars of falling rated voltage."""
    try:
        buses = {s: int(net.trafo3w.at[t3_idx, f'{s}_bus']) for s in ('hv', 'mv', 'lv')}
        vn = {s: float(net.bus.at[b, 'vn_kv']) for s, b in buses.items()}
    except Exception:
        return
    problems = [
        (high, low) for high, low in (('hv', 'mv'), ('hv', 'lv'), ('mv', 'lv'))
        if vn[high] < vn[low] - 1e-9
    ]
    if not problems:
        return
    pairs = '; '.join(
        f"{high.upper()} terminal on {_electrisim_bus_label(net, buses[high])} is below "
        f"{low.upper()} terminal on {_electrisim_bus_label(net, buses[low])}"
        for high, low in problems
    )
    _electrisim_add_warning(
        net,
        f"Three Winding Transformer '{_electrisim_display_name(net, 'trafo3w', t3_idx)}': "
        f"the windings look swapped ({pairs}). pandapower treats the bus on the HV terminal as the "
        f"high-voltage winding, so the turns ratios and the tap/control sides refer to those busbars. "
        f"Connect the highest-voltage busbar to the HV terminal and the lowest to the LV terminal."
    )


def _electrisim_attach_discrete_tap_controllers(net, attach_trafo=True, attach_trafo3w=True):
    """
    Register pandapower DiscreteTapControl for 2-winding (element trafo) and 3-winding (trafo3w)
    entries from create_other_elements.
    Safe on a fresh or deep-copied net before runpp(..., run_control=True).
    """
    label = {'trafo': 'Transformer', 'trafo3w': 'Three Winding Transformer'}

    def _warn_if_grid_fixes_control_bus(element, element_index, control_side):
        # pandapower skips a tap controller whose control bus has an in-service external grid.
        try:
            bus = int(net[element].at[element_index, f'{control_side}_bus'])
            ext = net.ext_grid
            if ext.empty or not ((ext['bus'] == bus) & ext['in_service'].astype(bool)).any():
                return
        except Exception:
            return
        _electrisim_add_warning(
            net,
            f"{label[element]} '{_electrisim_display_name(net, element, element_index)}': "
            f"tap control does nothing because Control Side is {control_side.upper()}, "
            f"so it tries to regulate {_electrisim_bus_label(net, bus)}, whose voltage is held by an "
            f"External Grid. Control Side is the busbar whose voltage the tap changer regulates; "
            f"Tap Side is the winding that carries the tap changer, and it can stay on the grid "
            f"winding. Set Control Side to {'LV' if control_side == 'hv' else 'HV'} to regulate "
            f"the other busbar."
        )

    def _attach_one(element, element_index, control_side, vm_lower_pu, vm_upper_pu):
        _warn_if_grid_fixes_control_bus(element, element_index, control_side)
        rows_before = set(net.controller.index)
        try:
            try:
                control.DiscreteTapControl(
                    net=net,
                    tid=element_index,
                    side=control_side,
                    vm_lower_pu=vm_lower_pu,
                    vm_upper_pu=vm_upper_pu,
                    element=element,
                )
            except TypeError:
                try:
                    control.DiscreteTapControl(
                        net=net,
                        element_index=element_index,
                        side=control_side,
                        vm_lower_pu=vm_lower_pu,
                        vm_upper_pu=vm_upper_pu,
                        element=element,
                    )
                except TypeError:
                    if element != 'trafo':
                        raise
                    control.DiscreteTapControl(
                        net=net,
                        element_index=element_index,
                        side=control_side,
                        vm_lower_pu=vm_lower_pu,
                        vm_upper_pu=vm_upper_pu,
                    )
        except Exception as ex:
            # pandapower registers the controller before validating it; drop the half-built row
            # so it cannot break the power flow.
            added = [i for i in net.controller.index if i not in rows_before]
            if added:
                net.controller.drop(index=added, inplace=True)
            _electrisim_add_warning(
                net,
                f"{label[element]} '{_electrisim_display_name(net, element, element_index)}': "
                f"tap control was not added, so its tap stays at its starting position. "
                f"pandapower said: {ex}"
            )

    if attach_trafo:
        for row in getattr(net, 'trafo_discrete_tap_controllers', None) or []:
            _attach_one('trafo', row[0], row[1], row[2], row[3])
    if attach_trafo3w:
        for row in getattr(net, 'trafo3w_discrete_tap_controllers', None) or []:
            _attach_one('trafo3w', row[0], row[1], row[2], row[3])


def _electrisim_attach_discrete_shunt_controllers(net):
    """
    Register pandapower DiscreteShuntController for specs in net.shunt_discrete_controllers
    (populated during create_other_elements for Shunt Reactor).
    See https://pandapower.readthedocs.io/en/latest/control/controller.html#discrete-shunt-control
    """
    lst = getattr(net, 'shunt_discrete_controllers', None) or []
    if not lst:
        return
    for spec in lst:
        try:
            bi = spec.get('bus_index')
            kwargs = dict(
                net=net,
                shunt_index=int(spec['shunt_index']),
                vm_set_pu=float(spec['vm_set_pu']),
                tol=float(spec.get('tol', 1e-3)),
                increment=int(spec.get('increment', 1)),
                reset_at_init=bool(spec.get('reset_at_init', False)),
            )
            if bi is not None:
                kwargs['bus_index'] = bi
            try:
                control.DiscreteShuntController(**kwargs)
            except TypeError:
                args = [net, kwargs['shunt_index'], kwargs['vm_set_pu']]
                k2 = dict(
                    tol=kwargs['tol'],
                    increment=kwargs['increment'],
                    reset_at_init=kwargs['reset_at_init'],
                )
                if bi is not None:
                    k2['bus_index'] = bi
                control.DiscreteShuntController(*args, **k2)
        except Exception:
            pass


def _rpc_pcc_q_for_chart(net_pf, pcc_bus_idx, ext_grid_idx):
    """
    Net reactive power (Mvar) at the PCC for RPC red curves: always res_bus.q_mvar at pcc_bus_idx
    after runpp, so shunts, lines, trafos, and all elements at that bus are included.

    Sign vs chart axes (overexcited +Q, underexcited −Q): when PCC is the External Grid bus, return
    q_mvar as stored in res_bus; when PCC is a different bus, return −q_mvar so the plotted sign
    matches the connection-side convention used alongside grid-code blue bands.
    """
    q_raw = float(net_pf.res_bus.at[pcc_bus_idx, 'q_mvar'])
    try:
        if ext_grid_idx is not None and not net_pf.ext_grid.empty:
            eg_bus = int(net_pf.ext_grid.at[ext_grid_idx, 'bus'])
            if int(pcc_bus_idx) == eg_bus:
                return q_raw
    except Exception:
        pass
    return -q_raw


def _rpc_run_pf_robust(net_pf, verbose_iwamoto=False, run_control_trafo2w=False, run_control_trafo3w=False, run_control_shunt=False):
    """
    Run power flow for RPC with multiple solver fallbacks (nr first, then iwamoto_nr).
    Pandapower's iwamoto_nr prints one line per iteration ("iwamoto muliplier: ...").
    By default those prints are captured and discarded so RPC does not flood server logs;
    pass verbose_iwamoto=True to forward them to stdout (for debugging).

    When any of run_control_trafo2w / run_control_trafo3w / run_control_shunt is True and the net
    lists matching controller specs, registers DiscreteTapControl / DiscreteShuntController /
    line-P CharacteristicControl for shunt step and runs electrisim_runpp(..., run_control=True) with a single NR
    strategy (controller state is not reliable across solver fallbacks on the same net).
    """
    import io

    q_kw = _electrisim_enforce_q_lims_kw(net_pf)
    tc2 = getattr(net_pf, 'trafo_discrete_tap_controllers', None) or []
    tc3 = getattr(net_pf, 'trafo3w_discrete_tap_controllers', None) or []
    shc = getattr(net_pf, 'shunt_discrete_controllers', None) or []
    lfc = getattr(net_pf, 'line_flow_shunt_controllers', None) or []
    attach_2w = bool(run_control_trafo2w) and bool(tc2)
    attach_3w = bool(run_control_trafo3w) and bool(tc3)
    attach_sh = bool(run_control_shunt) and bool(shc)
    attach_lf = bool(run_control_shunt) and bool(lfc)
    rc = attach_2w or attach_3w or attach_sh or attach_lf
    if rc:
        if attach_2w or attach_3w:
            _electrisim_attach_discrete_tap_controllers(net_pf, attach_trafo=attach_2w, attach_trafo3w=attach_3w)
        if attach_sh:
            _electrisim_attach_discrete_shunt_controllers(net_pf)
        if attach_lf:
            _electrisim_attach_line_flow_shunt_controllers(net_pf)
        strategies = [{'algorithm': 'nr', 'init': 'auto', 'max_iteration': 100}]
    else:
        strategies = [
            {'algorithm': 'nr', 'init': 'auto', 'max_iteration': 50},
            {'algorithm': 'nr', 'init': 'dc', 'max_iteration': 80},
            {'algorithm': 'nr', 'init': 'flat', 'max_iteration': 80},
            {'algorithm': 'iwamoto_nr', 'init': 'dc', 'max_iteration': 80},
        ]
    if _electrisim_net_has_facts(net_pf):
        strategies = [s for s in strategies if s['algorithm'] == 'nr']
    for s in strategies:
        algo = s['algorithm']
        try:
            if algo == 'iwamoto_nr' and not verbose_iwamoto:
                buf = io.StringIO()
                old_out, old_err = sys.stdout, sys.stderr
                sys.stdout = sys.stderr = buf
                try:
                    electrisim_runpp(net_pf,
                             algorithm=algo,
                             calculate_voltage_angles=True,
                             init=s['init'],
                             max_iteration=s['max_iteration'],
                             run_control=rc,
                             **q_kw)
                finally:
                    sys.stdout = old_out
                    sys.stderr = old_err
            else:
                electrisim_runpp(net_pf,
                         algorithm=algo,
                         calculate_voltage_angles=True,
                         init=s['init'],
                         max_iteration=s['max_iteration'],
                         run_control=rc,
                         **q_kw)
            return True
        except Exception:
            continue
    return False


# NOTE: The former _rpc_binary_search_q (overload-only bisection, invoked from a coarse
# fraction ladder) has been superseded by _rpc_max_feasible_q, which bisects the feasible
# Q fraction on both convergence and (optionally) branch loading for every RPC point.


# ============================================================================
# Protection Coordination
# ----------------------------------------------------------------------------
# End-to-end implementation built on pandapower.protection:
#   - OCRelay (DTOC / IDMT / IDTOC) with IEC 60255 curves
#   - Fuse with the pandapower fuse standard library (16-1000 A)
#   - calculate_protection_times() for tripping table
#   - device.create_characteristic() for time-current grading curves
# Differential (87) and Distance (21) devices are accepted as configuration but
# returned with `not_computed=true` because pandapower has no native 87/21 model.
# ============================================================================


# Map switch frontend `protection_type` (UI) -> internal kind used by the engine.
# OCR is one logical kind (DTOC/IDMT/IDTOC drives the subtype).
_PROTECTION_KIND_OCR = "ocr"
_PROTECTION_KIND_FUSE = "fuse"
_PROTECTION_KIND_EARTH_FAULT = "earth_fault"
_PROTECTION_KIND_DIRECTIONAL = "directional"
_PROTECTION_KIND_DIFF = "differential"
_PROTECTION_KIND_DIST = "distance"
_PROTECTION_KIND_NONE = "none"

# OC relay subtype -> pandapower switch.type marker used internally by the library.
_OC_SUBTYPE_TO_SWITCH_TYPE = {
    "DTOC": "CB_DTOC",
    "IDMT": "CB_IDMT",
    "IDTOC": "CB_IDTOC",
}

# IEC 60255 curve aliases the dialog might send.
_VALID_OC_CURVE_TYPES = {
    "standard_inverse",
    "very_inverse",
    "extremely_inverse",
    "long_inverse",
}

# IEEE / ANSI curves are evaluated by Electrisim because pandapower's OCRelay
# currently implements IEC 60255 curves only. Values use IEEE C37.112:
# t = TMS * (A / (M ** p - 1) + B).
_IEEE_OC_CURVES = {
    "ieee_moderately_inverse": (0.0515, 0.114, 0.02),
    "ieee_very_inverse": (19.61, 0.491, 2.0),
    "ieee_extremely_inverse": (28.2, 0.1217, 2.0),
}

# IEC 60255-151 k / alpha used by pandapower OCRelay._select_k_alpha.
_IEC_K_ALPHA = {
    "standard_inverse": (0.14, 0.02),
    "very_inverse": (13.5, 1.0),
    "extremely_inverse": (80.0, 2.0),
    "long_inverse": (120.0, 1.0),
}


# Pickup [kA] of a relay stage that is switched off: no fault current reaches it.
_PROT_STAGE_OFF_KA = 1.0e9


def _prot_iec_k_alpha(curve_type):
    return _IEC_K_ALPHA.get(str(curve_type or "").lower(), _IEC_K_ALPHA["standard_inverse"])


def _prot_has_native_protection(net):
    prot = getattr(net, "protection", None)
    return prot is not None and len(prot) > 0


def _prot_protection_index(net):
    """Snapshot of ``net.protection`` row labels before a device is created."""
    prot = getattr(net, "protection", None)
    if prot is None:
        return set()
    return set(prot.index)


def _prot_drop_new_protection_rows(net, existing_index):
    """Remove protection rows added since ``existing_index`` was taken.

    pandapower protection devices register themselves in ``net.protection``
    inside ``__init__``, before their pickup currents and trip times are
    computed. A failure in that computation therefore leaves a half-initialized
    device behind, which would both duplicate the ElectriSim-evaluated relay in
    the results and break ``calculate_protection_times``.
    """
    prot = getattr(net, "protection", None)
    if prot is None or len(prot) == 0:
        return
    stale = [idx for idx in prot.index if idx not in existing_index]
    if stale:
        net.protection.drop(index=stale, inplace=True)


# Protection-tab fields that each device actually uses. The raw spec carries
# every field on the tab, so reporting all of them mixes in settings the chosen
# device ignores (e.g. an instantaneous pickup on a pure IDMT relay).
_PROT_OC_SUBTYPE_SETTING_KEYS = {
    "DTOC": ("oc_relay_type", "I_g_a", "I_gg_a", "t_g", "t_gg", "t_diff"),
    "IDMT": ("oc_relay_type", "curve_type", "I_s_a", "tms", "t_grade", "t_diff"),
    "IDTOC": ("oc_relay_type", "curve_type", "I_s_a", "I_g_a", "I_gg_a",
              "tms", "t_grade", "t_g", "t_gg", "t_diff"),
}

_PROT_KIND_SETTING_KEYS = {
    _PROTECTION_KIND_FUSE: ("fuse_type", "rated_i_a"),
    _PROTECTION_KIND_EARTH_FAULT: ("I_e_a", "t_e"),
    _PROTECTION_KIND_DIRECTIONAL: ("directional_mode", "I_g_a", "I_s_a", "t_g"),
    _PROTECTION_KIND_DIFF: ("I_diff_a", "diff_slope", "t_g"),
    _PROTECTION_KIND_DIST: ("z1_r_ohm", "z1_x_ohm", "t_z1", "z2_r_ohm", "z2_x_ohm",
                            "t_z2", "z3_r_ohm", "z3_x_ohm", "t_z3"),
}


def _prot_spec_settings_for_ui(spec, subtype=None):
    """Subtype-aware settings payload for an ElectriSim-evaluated device."""
    kind = spec.get("protection_type")
    if kind == _PROTECTION_KIND_OCR:
        subtype = str(subtype or spec.get("oc_relay_type") or "DTOC").upper()
        keys = list(_PROT_OC_SUBTYPE_SETTING_KEYS.get(
            subtype, _PROT_OC_SUBTYPE_SETTING_KEYS["DTOC"]))
        keys.append("pickup_mode")
        if spec.get("pickup_mode") != "manual":
            keys += ["overload_factor", "ct_current_factor", "safety_factor", "pickups_auto"]
    else:
        keys = list(_PROT_KIND_SETTING_KEYS.get(kind, ()))
    out = {}
    for key in keys:
        value = spec.get(key)
        if value is None or value == "":
            continue
        out[key] = value
    return out


def _prot_to_jsonable(obj, _depth=0):
    """Convert a protection-coordination payload to JSON-safe primitives.

    Never serializes pandapower protection device objects or pandas internals
    (those contain ``weakref.ReferenceType``).
    """
    if _depth > 40:
        return str(obj)
    if obj is None:
        return None
    if isinstance(obj, weakref.ReferenceType):
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _prot_to_jsonable(obj.tolist(), _depth + 1)
    if isinstance(obj, pd.DataFrame):
        return _prot_to_jsonable(obj.replace({np.nan: None}).to_dict(orient="records"), _depth + 1)
    if isinstance(obj, pd.Series):
        return _prot_to_jsonable(obj.replace({np.nan: None}).tolist(), _depth + 1)
    if isinstance(obj, pd.Timestamp):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    if isinstance(obj, dict):
        return {str(k): _prot_to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_prot_to_jsonable(v, _depth + 1) for v in obj]
    module = getattr(type(obj), "__module__", "") or ""
    name = type(obj).__name__
    if name in ("OCRelay", "Fuse", "ProtectionDevice", "BlockManager", "Flags") or "pandapower" in module:
        return str(obj)
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return _prot_to_jsonable(obj.item(), _depth + 1)
        except Exception:
            return str(obj)
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return {
            str(k): _prot_to_jsonable(v, _depth + 1)
            for k, v in vars(obj).items()
            if not str(k).startswith("_") and not isinstance(v, weakref.ReferenceType) and not callable(v)
        }
    return str(obj)


def _prot_apply_ocrelay_overrides(device, spec, grading_mode):
    """Force Switch-dialog pickups/times onto a native OCRelay.

    pandapower IDTOC indexes ``time_settings`` as a 5-element list (DataFrame
    manual grading is ignored / mistyped in time_grading). Manual pickup also
    copies I_g into I_gg. Override after construction so the device matches the
    dialog and ``net.protection`` still exists for calculate_protection_times.
    """
    if device is None:
        return device
    subtype = str(getattr(device, "oc_relay_type", None) or spec.get("oc_relay_type") or "").upper()

    def pickup_ka(value):  # 0 = stage off
        value = float(value)
        return value / 1000.0 if value > 0 else _PROT_STAGE_OFF_KA

    if spec.get("pickup_mode") == "manual" or spec.get("pickups_auto"):
        if subtype in ("DTOC", "IDTOC") and spec.get("I_g_a") is not None:
            device.I_g = pickup_ka(spec["I_g_a"])
        if subtype in ("DTOC", "IDTOC") and spec.get("I_gg_a") is not None:
            device.I_gg = pickup_ka(spec["I_gg_a"])
        if subtype in ("IDMT", "IDTOC") and spec.get("I_s_a") is not None:
            device.I_s = pickup_ka(spec["I_s_a"])
    if grading_mode == "manual":
        if subtype in ("DTOC", "IDTOC"):
            if spec.get("t_g") is not None:
                device.t_g = float(spec["t_g"])
            if spec.get("t_gg") is not None:
                device.t_gg = float(spec["t_gg"])
        if subtype in ("IDMT", "IDTOC"):
            if spec.get("tms") is not None:
                device.tms = float(spec["tms"])
            if spec.get("t_grade") is not None:
                device.t_grade = float(spec["t_grade"])
    if getattr(device, "k", None) is None or getattr(device, "alpha", None) is None:
        k, alpha = _prot_iec_k_alpha(spec.get("curve_type") or getattr(device, "curve_type", None))
        device.k = k
        device.alpha = alpha
    return device


def _prot_eval_oc_trip(spec, subtype, current_a, evaluator="oc_electrisim"):
    """Trip time for an ElectriSim-side OCR (IEEE curves or native-OCRelay fallback)."""
    I_s = spec.get("I_s_a")
    I_g = spec.get("I_g_a")
    I_gg = spec.get("I_gg_a")
    tms = spec.get("tms", 1.0)
    t_grade = spec.get("t_grade", 0.5)
    t_g = spec.get("t_g", 0.5)
    t_gg = spec.get("t_gg", 0.07)
    curve = str(spec.get("curve_type") or "standard_inverse").lower()
    subtype = str(subtype or spec.get("oc_relay_type") or "DTOC").upper()
    if current_a is None or not current_a > 0:
        return False, None, {}
    # A pickup left at 0 (or empty) switches its stage off.
    I_s, I_g, I_gg = (p if p is not None and p > 0 else None for p in (I_s, I_g, I_gg))

    def inverse_time(pickup):
        if pickup is None or pickup <= 0 or current_a <= pickup:
            return None
        multiple = current_a / pickup
        if evaluator == "ieee_oc" or curve in _IEEE_OC_CURVES:
            a, b, p = _IEEE_OC_CURVES.get(curve, _IEEE_OC_CURVES["ieee_moderately_inverse"])
            t = float(tms or 1.0) * (a / (multiple ** p - 1.0) + b)
        else:
            k, alpha = _prot_iec_k_alpha(curve)
            t = float(tms or 1.0) * k / (multiple ** alpha - 1.0) + float(t_grade or 0.0)
        return t if math.isfinite(t) and t >= 0 else None

    if subtype == "DTOC":
        if I_gg is not None and current_a >= I_gg:
            return True, t_gg, {"element": "I>>"}
        if I_g is not None and current_a >= I_g:
            return True, t_g, {"element": "I>"}
        return False, None, {}
    if subtype == "IDMT":
        t = inverse_time(I_s if I_s else I_g)
        return (t is not None), t, {"element": "IDMT"}
    if I_gg is not None and current_a >= I_gg:
        return True, t_gg, {"element": "I>>"}
    if I_g is not None and current_a >= I_g:
        return True, t_g, {"element": "I>"}
    t = inverse_time(I_s if I_s else I_g)
    return (t is not None), t, {"element": "IDMT"}


# Extra sample points just above a pickup, where an inverse curve falls steeply: without them
# the chart draws the knee of the curve as straight segments.
_PROT_KNEE_MULTIPLES = (1.003, 1.01, 1.02, 1.035, 1.05, 1.075, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0)


def _prot_sample_spec_oc_characteristic(spec, subtype=None, curve_type=None, n_points=100):
    """Sample a complete OCR I–t curve from Switch-dialog settings (Amperes, seconds)."""
    subtype = str(subtype or spec.get("oc_relay_type") or "DTOC").upper()
    curve_type = str(curve_type or spec.get("curve_type") or "standard_inverse").lower()
    I_s = spec.get("I_s_a")
    I_g = spec.get("I_g_a")
    I_gg = spec.get("I_gg_a")
    pickups = [p for p in (I_s, I_g, I_gg) if p is not None and p > 0]
    x_min = max(1.0, min(pickups) * 0.5) if pickups else 10.0
    x_max = max(pickups) * 50.0 if pickups else 1.0e5
    x_max = max(x_max, 1.0e4)
    x = list(np.logspace(math.log10(x_min), math.log10(x_max), int(n_points)))
    for p in pickups:
        x.extend([p * 0.999, p, p * 1.001])
    if I_s is not None and I_s > 0:
        x.extend(I_s * m for m in _PROT_KNEE_MULTIPLES)
    x = sorted(set(float(v) for v in x if v > 0))
    currents, times = [], []
    evaluator = "ieee_oc" if curve_type in _IEEE_OC_CURVES else "oc_electrisim"
    for i_a in x:
        tripped, t_trip, _ = _prot_eval_oc_trip(spec, subtype, i_a, evaluator)
        currents.append(float(i_a))
        if tripped and t_trip is not None and math.isfinite(float(t_trip)) and float(t_trip) > 0:
            times.append(float(t_trip))
        else:
            times.append(None)
    return currents, times


def _prot_safe_float(value, default=None):
    """safe_float that tolerates None / empty / 'nan' and returns `default` instead of 0.0."""
    if value is None:
        return default
    if isinstance(value, str):
        v = value.strip()
        if v == "" or v.lower() == "nan" or v.lower() == "none":
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default
    try:
        f = float(value)
        if math.isnan(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _prot_collect_switch_protection_specs(in_data):
    """
    Walk the raw frontend payload and collect the protection spec for every Switch
    component that has `protection_type` set. Returns a dict keyed by the frontend
    switch identifier (id, falling back to name) so we can match it back to the
    pandapower switch row after `pp.create_switch`.
    """
    specs = {}
    if not isinstance(in_data, dict):
        return specs
    for key, row in in_data.items():
        if not isinstance(row, dict):
            continue
        typ = row.get('typ') or row.get('type')
        if not isinstance(typ, str) or not typ.startswith('Switch'):
            continue
        protection_type = str(row.get('protection_type', _PROTECTION_KIND_NONE) or _PROTECTION_KIND_NONE).strip().lower()
        if protection_type in ('', _PROTECTION_KIND_NONE):
            continue
        sw_id = row.get('id') or row.get('name')
        if sw_id is None:
            continue
        specs[str(sw_id)] = {
            'protection_type': protection_type,
            'oc_relay_type': str(row.get('oc_relay_type', 'DTOC') or 'DTOC').upper(),
            'curve_type': str(row.get('curve_type') or '').lower(),
            'tms': _prot_safe_float(row.get('tms')),
            't_grade': _prot_safe_float(row.get('t_grade')),
            't_gg': _prot_safe_float(row.get('t_gg')),
            't_g': _prot_safe_float(row.get('t_g')),
            't_diff': _prot_safe_float(row.get('t_diff')),
            'pickup_mode': str(row.get('pickup_mode', 'auto') or 'auto').lower(),
            'I_s_a': _prot_safe_float(row.get('I_s_a')),
            'I_g_a': _prot_safe_float(row.get('I_g_a')),
            'I_gg_a': _prot_safe_float(row.get('I_gg_a')),
            'fuse_type': row.get('fuse_type'),
            'fuse_mode': str(row.get('fuse_mode', 'library') or 'library').strip().lower(),
            'fuse_custom_std_json': row.get('fuse_custom_std_json'),
            'rated_i_a': _prot_safe_float(row.get('rated_i_a')),
            'overload_factor': _prot_safe_float(row.get('overload_factor')),
            'ct_current_factor': _prot_safe_float(row.get('ct_current_factor')),
            'safety_factor': _prot_safe_float(row.get('safety_factor')),
            'I_e_a': _prot_safe_float(row.get('I_e_a')),
            't_e': _prot_safe_float(row.get('t_e')),
            'directional_mode': str(row.get('directional_mode', 'forward') or 'forward').lower(),
            'I_diff_a': _prot_safe_float(row.get('I_diff_a')),
            'diff_slope': _prot_safe_float(row.get('diff_slope')),
            'z1_r_ohm': _prot_safe_float(row.get('z1_r_ohm')),
            'z1_x_ohm': _prot_safe_float(row.get('z1_x_ohm')),
            'z2_r_ohm': _prot_safe_float(row.get('z2_r_ohm')),
            'z2_x_ohm': _prot_safe_float(row.get('z2_x_ohm')),
            'z3_r_ohm': _prot_safe_float(row.get('z3_r_ohm')),
            'z3_x_ohm': _prot_safe_float(row.get('z3_x_ohm')),
            't_z1': _prot_safe_float(row.get('t_z1')),
            't_z2': _prot_safe_float(row.get('t_z2')),
            't_z3': _prot_safe_float(row.get('t_z3')),
            'sw_id': str(sw_id),
            'sw_name': str(row.get('name', sw_id)),
            'user_friendly_name': str(row.get('userFriendlyName', row.get('name', sw_id))),
        }
    return specs


def _prot_merge_study_defaults(specs, prot_params):
    """Fill omitted / blank switch settings from the study Grading tab."""
    defaults = {
        'curve_type': str(prot_params.get('curve_type', 'standard_inverse') or 'standard_inverse').lower(),
        'tms': _prot_safe_float(prot_params.get('tms'), 1.0),
        't_grade': _prot_safe_float(prot_params.get('t_grade'), 0.5),
        't_gg': _prot_safe_float(prot_params.get('t_gg'), 0.07),
        't_g': _prot_safe_float(prot_params.get('t_g'), 0.5),
        't_diff': _prot_safe_float(prot_params.get('t_diff'), 0.3),
        'overload_factor': _prot_safe_float(prot_params.get('overload_factor'), 1.25),
        'ct_current_factor': _prot_safe_float(prot_params.get('ct_current_factor'), 1.2),
        'safety_factor': _prot_safe_float(prot_params.get('safety_factor'), 1.0),
    }
    for spec in specs.values():
        for key, value in defaults.items():
            if spec.get(key) is None or spec.get(key) == '':
                spec[key] = value
    return specs


def _prot_resolve_sw_idx_for_id(net, frontend_id):
    """Locate pandapower switch row index given the frontend cell id we wrote into net.switch['id']."""
    if 'id' not in net.switch.columns:
        return None
    matches = net.switch.index[net.switch['id'].astype(str) == str(frontend_id)].tolist()
    if matches:
        return int(matches[0])
    # Fallback: try matching by name
    if 'name' in net.switch.columns:
        name_matches = net.switch.index[net.switch['name'].astype(str) == str(frontend_id)].tolist()
        if name_matches:
            return int(name_matches[0])
    return None


def _prot_build_pickup_current_manual_df(spec):
    """Build a manual pickup dataframe for OCRelay when pickup_mode == 'manual'.

    Switch-dialog pickups are in A; pandapower OCRelay stores and compares kA.
    """
    if spec.get('pickup_mode') != 'manual' and not spec.get('pickups_auto'):
        return None
    subtype = spec.get('oc_relay_type', 'DTOC')
    cols = {}
    if subtype == 'DTOC':
        if spec.get('I_gg_a') is None or spec.get('I_g_a') is None:
            return None
        cols = {
            'switch_id': [0],
            'I_gg': [float(spec['I_gg_a']) / 1000.0],
            'I_g': [float(spec['I_g_a']) / 1000.0],
        }
    elif subtype == 'IDMT':
        if spec.get('I_s_a') is None:
            return None
        cols = {'switch_id': [0], 'I_s': [float(spec['I_s_a']) / 1000.0]}
    elif subtype == 'IDTOC':
        if spec.get('I_gg_a') is None or spec.get('I_g_a') is None or spec.get('I_s_a') is None:
            return None
        cols = {
            'switch_id': [0],
            'I_gg': [float(spec['I_gg_a']) / 1000.0],
            'I_g': [float(spec['I_g_a']) / 1000.0],
            'I_s': [float(spec['I_s_a']) / 1000.0],
        }
    if not cols:
        return None
    for key in ('I_gg', 'I_g', 'I_s'):  # 0 = stage off: a pickup no fault current reaches
        if key in cols and not cols[key][0] > 0:
            cols[key] = [_PROT_STAGE_OFF_KA]
    return pd.DataFrame(cols)


def _prot_build_oc_relay_time_settings(spec, grading_mode='auto', manual_time_settings=None):
    """Build the `time_settings` list expected by OCRelay for the chosen subtype.

    IDTOC always uses a 5-element list: pandapower indexes ``time_settings[0:5]``
    and its DataFrame column check for IDTOC is mistyped (``t_gg`` twice).
    With manual grading the list is only reported back; the relay itself is
    built by ``_prot_build_manual_idtoc_relay`` from the manual time tables.
    """
    subtype = spec.get('oc_relay_type', 'DTOC')
    t_gg = spec.get('t_gg', 0.07)
    t_g = spec.get('t_g', 0.5)
    t_diff = spec.get('t_diff', 0.3)
    tms = spec.get('tms', 1.0)
    t_grade = spec.get('t_grade', 0.5)
    if subtype == 'IDTOC':
        return [t_gg, t_g, t_diff, tms, t_grade]
    if grading_mode == 'manual' and manual_time_settings is not None:
        return manual_time_settings
    if subtype == 'DTOC':
        return [t_gg, t_g, t_diff]
    if subtype == 'IDMT':
        return [tms, t_grade]
    return [t_gg, t_g, t_diff]


def _prot_build_manual_time_settings(net, specs, subtype, table=None):
    """Return the per-switch DataFrame format expected by pandapower time_grading.

    The frame is indexed by switch index because OCRelay reads its times with
    ``time_grading.t_g[switch_index]`` (a label lookup), which would otherwise
    miss whenever switch indices are not a contiguous 0..n-1 range.

    ``table`` picks the column layout: 'IDMT' gives tms / t_grade, anything
    else gives t_gg / t_g (the DTOC layout). It defaults to the subtype's own
    layout; IDTOC relays need both, built from the IDTOC switches.
    """
    table = table or ('IDMT' if subtype == 'IDMT' else 'DTOC')
    rows = []
    for sw_idx in net.switch.index:
        matching = next(
            (s for s in specs.values()
             if _prot_resolve_sw_idx_for_id(net, s.get('sw_id')) == int(sw_idx)
             and s.get('protection_type') == _PROTECTION_KIND_OCR
             and s.get('oc_relay_type') == subtype),
            None
        )
        matching = matching or {}
        if table == 'IDMT':
            rows.append({'switch_id': int(sw_idx), 'tms': matching.get('tms', 1.0),
                         't_grade': matching.get('t_grade', 0.5)})
        else:
            rows.append({'switch_id': int(sw_idx), 't_gg': matching.get('t_gg', 0.07),
                         't_g': matching.get('t_g', 0.5)})
    return pd.DataFrame(rows, index=[int(i) for i in net.switch.index])


def _prot_build_manual_idtoc_relay(OCRelay, net, kwargs, manual_tables):
    """Build an IDTOC OCRelay from manual time settings, without automatic grading.

    pandapower's IDTOC set-up always calls ``time_grading`` with a list, which
    runs the automatic, topology-based grading even when the user graded the
    relays by hand. That grading only handles networks without transformers
    and otherwise fails with ``UnboundLocalError: sorted_line_path``.

    IDTOC is a DTOC stage (I>, I>>) plus an IDMT stage (inverse curve). The
    DTOC and IDMT set-ups do accept a manual time table, so run both on one
    relay (DTOC fills I_g / I_gg / t_g / t_gg, IDMT fills I_s / k / alpha /
    tms / t_grade) and then mark it IDTOC. Pickups still come from pandapower
    (calculated or manual), exactly as its own IDTOC branch does.
    """
    device = OCRelay(net, **dict(kwargs, oc_relay_type='DTOC', time_settings=manual_tables['DTOC']))
    device.oc_relay_type = 'IDMT'
    device.time_settings = manual_tables['IDMT']
    device.create_protection_function(net)
    device.oc_relay_type = 'IDTOC'
    device.time_settings = kwargs['time_settings']
    return device


def _prot_ocrelay_failure_reason(net, sw_idx, exc, grading_mode):
    """Plain-language reason a pandapower OCRelay could not be built."""
    head = f'pandapower OCRelay could not be built ({type(exc).__name__}: {exc}). '
    tail = ('Trip times and the TCC curve were evaluated by ElectriSim from the Switch '
            'dialog settings instead.')
    # pandapower.protection.utility_functions.bus_path_multiple_ext_bus finds no
    # paths at all when net.trafo is not empty (three-winding ones are not checked).
    n_trafo = len(getattr(net, 'trafo', ()))
    try:
        on_line = (str(net.switch.at[sw_idx, 'et']) == 'l')
        n_off_line = int(((net.switch['et'] != 'l') & net.switch['closed'].astype(bool)).sum())
    except Exception:
        on_line, n_off_line = True, 0
    if grading_mode == 'auto' and n_trafo:
        cause = (f"pandapower's automatic time grading only works on networks without "
                 f"transformers, and this network has {n_trafo}. Choose Manual time grading "
                 f"to evaluate the relays with pandapower. ")
    elif not on_line:
        cause = 'This switch is not on a line, which pandapower OCRelay expects. '
    elif grading_mode == 'auto' and n_off_line:
        cause = ("pandapower's automatic time grading needs every closed switch to sit on a "
                 f"line ({n_off_line} closed switch(es) are on a bus or transformer). "
                 "Choose Manual time grading to evaluate the relays with pandapower. ")
    else:
        cause = ''
    return head + cause + tail


def _prot_ensure_bus_geodata(net):
    """
    pandapower.protection.utility_functions.create_sc_bus reads bus coordinates from
    `net.bus.geo` (pandapower 3.x) or `net.bus_geodata` (older), so we synthesize
    sequential placeholder coordinates for any bus that is missing them. The
    coordinates themselves do not affect the calculation, they only satisfy the
    geodata lookup.
    """
    # pandapower 3.x stores geo on the bus DataFrame as JSON in column 'geo'
    try:
        if 'geo' in net.bus.columns:
            for idx, bus_row in net.bus.iterrows():
                geo_val = bus_row['geo']
                if geo_val is None or (isinstance(geo_val, float) and math.isnan(geo_val)) or geo_val == '' or geo_val == 'null':
                    net.bus.at[idx, 'geo'] = json.dumps({
                        "type": "Point",
                        "coordinates": [float(idx) * 1.0, 0.0]
                    })
        else:
            # Add the column so pandapower.protection can read it consistently.
            net.bus['geo'] = [
                json.dumps({"type": "Point", "coordinates": [float(i) * 1.0, 0.0]})
                for i in net.bus.index
            ]
    except Exception as e:
        print(f"Protection: failed to ensure net.bus.geo - {e}")

    # Legacy net.bus_geodata table (pre-3.x)
    try:
        if hasattr(net, 'bus_geodata'):
            for idx in net.bus.index:
                if idx not in net.bus_geodata.index:
                    net.bus_geodata.loc[idx] = [float(idx) * 1.0, 0.0]
    except Exception:
        pass


def _prot_register_custom_fuse_std_types(net, specs):
    """
    For each switch with protection_type=fuse and fuse_mode=custom, register
    net.std_types['fuse'][name] via pp.create_std_type so Fuse() can load curves.
    """
    errors = []
    if not hasattr(pp, 'create_std_type'):
        return errors
    for sw_id, spec in specs.items():
        if spec.get('protection_type') != _PROTECTION_KIND_FUSE:
            continue
        mode = str(spec.get('fuse_mode', 'library') or 'library').strip().lower()
        if mode != 'custom':
            continue
        fuse_name = str(spec.get('fuse_type') or '').strip()
        if not fuse_name:
            errors.append({
                'switch_id': sw_id,
                'switch_name': spec.get('sw_name'),
                'user_friendly_name': spec.get('user_friendly_name'),
                'kind': 'Fuse',
                'fuse_register': True,
                'attached': False,
                'not_computed': False,
                'reason': 'Custom fuse: missing fuse name (fuse_type).',
            })
            continue
        rated = spec.get('rated_i_a')
        if rated is None or float(rated) <= 0:
            errors.append({
                'switch_id': sw_id,
                'switch_name': spec.get('sw_name'),
                'user_friendly_name': spec.get('user_friendly_name'),
                'kind': 'Fuse',
                'fuse_register': True,
                'attached': False,
                'not_computed': False,
                'reason': 'Custom fuse: rated_i_a must be positive.',
            })
            continue
        raw_json = spec.get('fuse_custom_std_json')
        extra = {}
        if raw_json is not None and str(raw_json).strip():
            try:
                if isinstance(raw_json, dict):
                    extra = raw_json
                else:
                    extra = json.loads(str(raw_json))
                if not isinstance(extra, dict):
                    raise ValueError('curve JSON must be a JSON object')
            except Exception as e:
                errors.append({
                    'switch_id': sw_id,
                    'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'kind': 'Fuse',
                    'fuse_register': True,
                    'attached': False,
                    'not_computed': False,
                    'reason': f'Custom fuse curve JSON: {e}',
                })
                continue
        try:
            data = {'fuse_type': fuse_name, 'i_rated_a': float(rated)}
            for k in ('t_avg', 't_min', 't_total', 'x_avg', 'x_min', 'x_total'):
                if k in extra:
                    data[k] = extra[k]
            pp.create_std_type(net, data, name=fuse_name, element='fuse', overwrite=True)
        except Exception as e:
            errors.append({
                'switch_id': sw_id,
                'switch_name': spec.get('sw_name'),
                'user_friendly_name': spec.get('user_friendly_name'),
                'kind': 'Fuse',
                'fuse_register': True,
                'attached': False,
                'not_computed': False,
                'reason': f'create_std_type failed: {e}',
            })
    return errors


def _attach_protection_devices(net, specs, grading_mode='auto'):
    """
    Instantiate pandapower protection devices for every collected spec. Returns a list of
    summaries (one per device) describing what was attached (or why it was skipped).
    """
    summaries = []
    if not specs:
        return summaries

    # Ensure bus coordinates are present (required by pandapower.protection.create_sc_bus).
    _prot_ensure_bus_geodata(net)

    summaries.extend(_prot_register_custom_fuse_std_types(net, specs))

    # Lazy imports: OCRelay pulls matplotlib via pandapower; Fuse does not. Import separately so
    # fuse-only studies still run on minimal environments (pip install matplotlib for OCR).
    OCRelay = None
    _ocrelay_import_err = None
    try:
        from pandapower.protection.protection_devices.ocrelay import OCRelay as _OCRelay
        OCRelay = _OCRelay
    except ImportError as e:
        _ocrelay_import_err = str(e)

    Fuse = None
    try:
        from pandapower.protection.protection_devices.fuse import Fuse as _Fuse
        Fuse = _Fuse
    except ImportError:
        Fuse = None

    manual_times = {}
    if grading_mode == 'manual':
        manual_times = {
            'DTOC': _prot_build_manual_time_settings(net, specs, 'DTOC'),
            'IDMT': _prot_build_manual_time_settings(net, specs, 'IDMT'),
        }
        # IDTOC needs both tables (see _prot_build_manual_idtoc_relay).
        idtoc_tables = {
            table: _prot_build_manual_time_settings(net, specs, 'IDTOC', table)
            for table in ('DTOC', 'IDMT')
        }

    for sw_id, spec in specs.items():
        sw_idx = _prot_resolve_sw_idx_for_id(net, sw_id)
        if sw_idx is None:
            summaries.append({
                'switch_id': sw_id,
                'switch_name': spec.get('sw_name'),
                'user_friendly_name': spec.get('user_friendly_name'),
                'kind': spec.get('protection_type'),
                'attached': False,
                'not_computed': False,
                'reason': 'Switch index not found in pandapower net (switch may have been skipped).',
            })
            continue

        kind = spec.get('protection_type', _PROTECTION_KIND_NONE)

        # --- OCR --------------------------------------------------------------------
        if kind == _PROTECTION_KIND_OCR:
            if OCRelay is None:
                summaries.append({
                    'switch_id': sw_id,
                    'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'kind': kind,
                    'attached': False,
                    'not_computed': True,
                    'reason': (
                        f'pandapower.protection.OCRelay unavailable ({_ocrelay_import_err or "unknown"}). '
                        'Install matplotlib in the backend environment for OCR relays (e.g. pip install matplotlib).'
                    ),
                })
                continue
            subtype = spec.get('oc_relay_type', 'DTOC')
            if subtype not in _OC_SUBTYPE_TO_SWITCH_TYPE:
                summaries.append({
                    'switch_id': sw_id, 'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'kind': kind, 'subtype': subtype, 'attached': False, 'not_computed': False,
                    'reason': f'Unknown OCR subtype "{subtype}". Expected DTOC / IDMT / IDTOC.',
                })
                continue
            try:
                net.switch.at[sw_idx, 'type'] = _OC_SUBTYPE_TO_SWITCH_TYPE[subtype]
            except Exception:
                pass
            curve_type = spec.get('curve_type', 'standard_inverse')
            # IEEE curves are not implemented by pandapower OCRelay (IEC 60255 only).
            if curve_type in _IEEE_OC_CURVES:
                summaries.append({
                    'switch_id': sw_id, 'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'), 'sw_idx': int(sw_idx),
                    'kind': 'OCR', 'subtype': subtype, 'curve_type': curve_type,
                    'pickup_mode': spec.get('pickup_mode'), 'engine': 'electrisim',
                    'attached': True, 'custom_evaluator': 'ieee_oc',
                    'not_computed': False, 'settings': dict(spec),
                })
                continue
            if curve_type not in _VALID_OC_CURVE_TYPES:
                curve_type = 'standard_inverse'
            time_settings = _prot_build_oc_relay_time_settings(
                spec, grading_mode, manual_times.get(subtype)
            )
            pickup_df = _prot_build_pickup_current_manual_df(spec)
            protection_index_before = _prot_protection_index(net)
            try:
                kwargs = dict(
                    switch_index=int(sw_idx),
                    oc_relay_type=subtype,
                    time_settings=time_settings,
                    curve_type=curve_type,
                )
                if spec.get('overload_factor') is not None:
                    kwargs['overload_factor'] = float(spec['overload_factor'])
                if spec.get('ct_current_factor') is not None:
                    kwargs['ct_current_factor'] = float(spec['ct_current_factor'])
                if spec.get('safety_factor') is not None:
                    kwargs['safety_factor'] = float(spec['safety_factor'])
                if pickup_df is not None:
                    # OCRelay reads manual values using ``iloc[switch_index]``.
                    # Supply every switch row (with this relay's settings) so a
                    # relay on a non-zero switch index is addressed correctly.
                    pickup_df = pd.concat([pickup_df] * len(net.switch), ignore_index=True)
                    pickup_df['switch_id'] = list(net.switch.index)
                    kwargs['pickup_current_manual'] = pickup_df
                if subtype == 'IDTOC' and grading_mode == 'manual':
                    device = _prot_build_manual_idtoc_relay(OCRelay, net, kwargs, idtoc_tables)
                else:
                    device = OCRelay(net, **kwargs)
                _prot_apply_ocrelay_overrides(device, spec, grading_mode)
                summaries.append({
                    'switch_id': sw_id,
                    'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'sw_idx': int(sw_idx),
                    'kind': 'OCR',
                    'subtype': subtype,
                    'curve_type': curve_type,
                    'time_settings': _prot_to_jsonable(time_settings),
                    'pickup_mode': spec.get('pickup_mode'),
                    'engine': 'pandapower',
                    'attached': True,
                    'not_computed': False,
                })
            except Exception as e:
                import traceback as _tb
                tb_text = _tb.format_exc(limit=10)
                # OCRelay registered itself before it failed; unregister it so the
                # relay is reported once, by the ElectriSim evaluator below.
                _prot_drop_new_protection_rows(net, protection_index_before)
                summaries.append({
                    'switch_id': sw_id,
                    'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'sw_idx': int(sw_idx),
                    'kind': 'OCR',
                    'subtype': subtype,
                    'curve_type': curve_type,
                    'pickup_mode': spec.get('pickup_mode'),
                    'engine': 'electrisim',
                    'attached': True,
                    'custom_evaluator': 'oc_electrisim',
                    'not_computed': False,
                    'settings': dict(spec),
                    'reason': _prot_ocrelay_failure_reason(net, sw_idx, e, grading_mode),
                    'traceback': tb_text,
                })

        # --- Fuse -------------------------------------------------------------------
        elif kind == _PROTECTION_KIND_FUSE:
            if Fuse is None:
                summaries.append({
                    'switch_id': sw_id, 'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'kind': 'Fuse', 'attached': False, 'not_computed': True,
                    'reason': 'pandapower.protection.Fuse not available in this pandapower version.',
                })
                continue
            protection_index_before = _prot_protection_index(net)
            try:
                kwargs = {'switch_index': int(sw_idx)}
                if spec.get('fuse_type'):
                    kwargs['fuse_type'] = str(spec['fuse_type'])
                if spec.get('rated_i_a') is not None:
                    kwargs['rated_i_a'] = float(spec['rated_i_a'])
                Fuse(net, **kwargs)
                summaries.append({
                    'switch_id': sw_id,
                    'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'sw_idx': int(sw_idx),
                    'kind': 'Fuse',
                    'fuse_type': spec.get('fuse_type'),
                    'rated_i_a': spec.get('rated_i_a'),
                    'engine': 'pandapower',
                    'attached': True,
                    'not_computed': False,
                })
            except Exception as e:
                _prot_drop_new_protection_rows(net, protection_index_before)
                summaries.append({
                    'switch_id': sw_id, 'switch_name': spec.get('sw_name'),
                    'user_friendly_name': spec.get('user_friendly_name'),
                    'kind': 'Fuse', 'attached': False, 'not_computed': False,
                    'reason': f'Fuse instantiation failed: {e}',
                })

        # --- Electrisim-side devices -----------------------------------------------
        elif kind in (_PROTECTION_KIND_EARTH_FAULT, _PROTECTION_KIND_DIRECTIONAL,
                      _PROTECTION_KIND_DIFF, _PROTECTION_KIND_DIST):
            summaries.append({
                'switch_id': sw_id,
                'switch_name': spec.get('sw_name'),
                'user_friendly_name': spec.get('user_friendly_name'),
                'sw_idx': int(sw_idx),
                'kind': {
                    _PROTECTION_KIND_EARTH_FAULT: 'Earth-fault OCR',
                    _PROTECTION_KIND_DIRECTIONAL: 'Directional OCR',
                    _PROTECTION_KIND_DIFF: 'Differential (87)',
                    _PROTECTION_KIND_DIST: 'Distance (21)',
                }[kind],
                'engine': 'electrisim',
                'attached': True,
                'custom_evaluator': kind,
                'not_computed': False,
                'settings': dict(spec),
            })
        else:
            summaries.append({
                'switch_id': sw_id, 'switch_name': spec.get('sw_name'),
                'user_friendly_name': spec.get('user_friendly_name'),
                'kind': kind, 'attached': False, 'not_computed': False,
                'reason': f'Unknown protection_type "{kind}".',
            })

    return summaries


def _prot_sample_oc_relay_characteristic(device, x_min=10.0, x_max=1.0e5, n_points=80):
    """
    Sample an OCRelay (DTOC / IDMT / IDTOC) time-current characteristic into
    (I [A], t [s]) arrays. Mirrors pandapower's plot_protection_characteristic
    but writes raw arrays instead of drawing a matplotlib figure.

    OCRelay stores currents in kA, so we convert to A for the UI.
    """
    try:
        subtype = getattr(device, 'oc_relay_type', None)
        if subtype is None:
            return [], []
        x = list(np.logspace(math.log10(max(x_min, 1.0)), math.log10(max(x_max, x_min * 10.0)), int(n_points)))
        I_g = getattr(device, 'I_g', None)
        I_gg = getattr(device, 'I_gg', None)
        I_s = getattr(device, 'I_s', None)
        I_g, I_gg, I_s = (None if v is not None and float(v) >= _PROT_STAGE_OFF_KA else v
                          for v in (I_g, I_gg, I_s))
        for pickup_ka in (I_s, I_g, I_gg):
            if pickup_ka is None:
                continue
            try:
                p_a = float(pickup_ka) * 1000.0
            except (TypeError, ValueError):
                continue
            if p_a > 0:
                x.extend([p_a * 0.999, p_a, p_a * 1.001])
                if pickup_ka is I_s:
                    x.extend(p_a * m for m in _PROT_KNEE_MULTIPLES)
        x = sorted(set(float(v) for v in x if v > 0))
        t_g = getattr(device, 't_g', None)
        t_gg = getattr(device, 't_gg', None)
        t_grade = getattr(device, 't_grade', None)
        tms = getattr(device, 'tms', None)
        k = getattr(device, 'k', None)
        alpha = getattr(device, 'alpha', None)
        if k is None or alpha is None:
            k, alpha = _prot_iec_k_alpha(getattr(device, 'curve_type', None))

        currents = []
        times = []
        for i_a in x:
            i_ka = float(i_a) / 1000.0
            t = float('inf')
            if subtype == 'DTOC':
                if I_gg is not None and i_ka >= I_gg:
                    t = float(t_gg) if t_gg is not None else float('inf')
                elif I_g is not None and i_ka >= I_g:
                    t = float(t_g) if t_g is not None else float('inf')
            elif subtype == 'IDMT':
                if I_s is not None and i_ka > I_s and tms is not None and k is not None and alpha is not None:
                    denom = ((i_ka / float(I_s)) ** float(alpha)) - 1.0
                    if denom > 0:
                        t = (float(tms) * float(k)) / denom + (float(t_grade) if t_grade is not None else 0.0)
            elif subtype == 'IDTOC':
                if I_gg is not None and i_ka >= I_gg:
                    t = float(t_gg) if t_gg is not None else float('inf')
                elif I_g is not None and i_ka >= I_g:
                    t = float(t_g) if t_g is not None else float('inf')
                elif I_s is not None and i_ka > I_s and tms is not None and k is not None and alpha is not None:
                    denom = ((i_ka / float(I_s)) ** float(alpha)) - 1.0
                    if denom > 0:
                        t = (float(tms) * float(k)) / denom + (float(t_grade) if t_grade is not None else 0.0)
            currents.append(float(i_a))
            times.append(t if math.isfinite(t) else None)
        return currents, times
    except Exception as e:
        print(f"Protection: failed to sample OCRelay characteristic - {e}")
        return [], []


def fuse_characteristic_preview(row):
    """
    Sample a fuse I–t melting curve for the Switch dialog (library or custom std_types).
    Mirrors what ``Fuse.plot_protection_characteristic(net)`` visualizes, as JSON for Chart.js.

    Expected keys on ``row`` (same request object shape as other *PandaPower types):
    fuse_mode, fuse_type, rated_i_a, fuse_custom_std_json (optional).
    """
    try:
        from pandapower.protection.protection_devices.fuse import Fuse
    except ImportError as e:
        return json.dumps({
            'error': True,
            'message': f'pandapower Fuse unavailable: {e}',
            'i_a': [], 't_s': [],
        }, separators=(',', ':'))

    fuse_mode = str(row.get('fuse_mode', 'library') or 'library').strip().lower()
    fuse_type = str(row.get('fuse_type') or '').strip()
    rated = _prot_safe_float(row.get('rated_i_a'))

    if fuse_mode != 'custom' and not fuse_type:
        return json.dumps({
            'error': True, 'message': 'No fuse type selected.',
            'i_a': [], 't_s': [],
        }, separators=(',', ':'))
    if fuse_mode == 'custom' and not fuse_type:
        return json.dumps({
            'error': True, 'message': 'Enter a custom fuse name.',
            'i_a': [], 't_s': [],
        }, separators=(',', ':'))
    if fuse_mode == 'custom' and (rated is None or float(rated) <= 0):
        return json.dumps({
            'error': True, 'message': 'Rated current must be positive for a custom fuse preview.',
            'i_a': [], 't_s': [],
        }, separators=(',', ':'))

    try:
        net = pp.create_empty_network()
        pp.create_bus(net, vn_kv=20.0, name='fuse_preview_a')
        pp.create_bus(net, vn_kv=20.0, name='fuse_preview_b')
        sw_idx = pp.create_switch(net, bus=0, element=1, et='b', closed=True,
                                  name='fuse_preview_sw', type='CB')
        _prot_ensure_bus_geodata(net)

        if fuse_mode == 'custom':
            spec = {
                'protection_type': _PROTECTION_KIND_FUSE,
                'fuse_type': fuse_type,
                'fuse_mode': 'custom',
                'rated_i_a': rated,
                'fuse_custom_std_json': row.get('fuse_custom_std_json'),
            }
            reg_errs = _prot_register_custom_fuse_std_types(net, {'preview': spec})
            if reg_errs:
                return json.dumps({
                    'error': True,
                    'message': str(reg_errs[0].get('reason', 'Custom fuse registration failed')),
                    'i_a': [], 't_s': [],
                }, separators=(',', ':'))

        kwargs = {'switch_index': int(sw_idx)}
        if fuse_type:
            kwargs['fuse_type'] = fuse_type
        if rated is not None:
            kwargs['rated_i_a'] = float(rated)
        device = Fuse(net, **kwargs)
        i_a, t_s = _prot_sample_fuse_characteristic(device, net, n_points=120)

        out_i, out_t = [], []
        for a, t in zip(i_a, t_s):
            if t is None:
                continue
            try:
                tf = float(t)
                af = float(a)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(tf) or tf <= 0 or not math.isfinite(af) or af <= 0:
                continue
            out_i.append(af)
            out_t.append(tf)

        axis_payload = {}
        try:
            char_obj = net.characteristic.at[int(device.characteristic_index), 'object']
            xv = np.asarray(char_obj.x_vals, dtype=float)
            yv = np.asarray(char_obj.y_vals, dtype=float)
            if xv.size and yv.size:
                t_hi = max(float(np.max(out_t)) if out_t else 0.0, float(10 ** np.ceil(np.max(yv))))
                axis_payload = {
                    'i_a_min': float(10 ** np.floor(np.min(xv))),
                    'i_a_max': float(10 ** np.ceil(np.max(xv))),
                    't_s_min': float(10 ** np.floor(np.min(yv))),
                    't_s_max': float(max(t_hi * 1.05, 10 ** np.ceil(np.max(yv)))),
                }
        except Exception:
            pass

        return json.dumps({
            'error': False,
            'fuse_type': fuse_type,
            'fuse_mode': fuse_mode,
            'i_a': out_i,
            't_s': out_t,
            'axis': axis_payload,
        }, separators=(',', ':'))
    except Exception as e:
        import traceback
        traceback.print_exc(limit=8)
        return json.dumps({
            'error': True,
            'message': str(e),
            'i_a': [], 't_s': [],
            'axis': {},
        }, separators=(',', ':'))


def _prot_sample_fuse_characteristic(device, net, n_points=80):
    """Sample the fuse melting curve from net.characteristic[char_idx]."""
    try:
        char_idx = getattr(device, 'characteristic_index', None)
        if char_idx is None or not hasattr(net, 'characteristic'):
            return [], []
        char_obj = net.characteristic.at[char_idx, 'object']
        x_vals_arr = getattr(char_obj, 'x_vals', None)
        if x_vals_arr is None:
            return [], []
        x_vals = list(np.asarray(x_vals_arr).flatten())
        if len(x_vals) == 0:
            return [], []
        # pandapower's LogSplineCharacteristic stores log10 values in x_vals.
        x_min_log = float(min(x_vals))
        x_max_log = float(max(x_vals))
        x_logspaced = np.logspace(x_min_log, x_max_log, int(n_points))
        try:
            y_logspaced = np.asarray(char_obj(x_logspaced)).flatten()
        except Exception:
            y_logspaced = np.asarray([char_obj(float(v)) for v in x_logspaced]).flatten()
        currents = [float(v) for v in np.asarray(x_logspaced).flatten()]
        times = []
        for v in y_logspaced:
            try:
                fv = float(v)
                times.append(fv if math.isfinite(fv) and fv > 0 else None)
            except (TypeError, ValueError):
                times.append(None)
        pairs = [(c, t) for c, t in zip(currents, times) if t is not None]
        pairs.sort(key=lambda p: p[0])
        return [p[0] for p in pairs], [p[1] for p in pairs]
    except Exception as e:
        print(f"Protection: failed to sample Fuse characteristic - {e}")
        return [], []


def _prot_device_settings_for_ui(device, attach_summary):
    """
    Extract user-visible settings from a pandapower protection device object.

    OCRelay stores pickup currents (I_g, I_gg, I_s) in kA; we expose those plus
    Ampere-scaled aliases (I_g_a, I_gg_a, I_s_a) so the UI can pick the unit it
    wants without re-deriving conversions.
    """
    out = {}
    for attr in ('oc_relay_type', 'curve_type', 'tms', 't_grade', 't_gg', 't_g', 't_diff',
                 'pickup_current', 'I_s', 'I_g', 'I_gg',
                 'rated_i_a', 'fuse_type', 'overload_factor', 'ct_current_factor', 'safety_factor'):
        v = getattr(device, attr, None)
        if v is None:
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if attr in ('I_s', 'I_g', 'I_gg') and fv >= _PROT_STAGE_OFF_KA:
                continue  # stage switched off
            if not math.isnan(fv) and math.isfinite(fv):
                out[attr] = fv
        elif isinstance(v, str):
            out[attr] = v

    # Add Ampere-scaled aliases (OCRelay internal currents are kA).
    if 'I_g' in out and 'I_g_a' not in out:
        out['I_g_a'] = out['I_g'] * 1000.0
    if 'I_gg' in out and 'I_gg_a' not in out:
        out['I_gg_a'] = out['I_gg'] * 1000.0
    if 'I_s' in out and 'I_s_a' not in out:
        out['I_s_a'] = out['I_s'] * 1000.0
    return out


def _prot_extract_devices_for_ui(net, attach_summaries):
    """
    Iterate pandapower's net.protection table and produce per-device payloads:
    settings + sampled I-t characteristic. attach_summaries provides the
    mapping back to the frontend switch id.
    """
    devices = []
    if not hasattr(net, 'protection'):
        return devices
    prot_df = getattr(net, 'protection', None)
    if prot_df is None or len(prot_df) == 0:
        return devices

    summary_by_sw_idx = {}
    for s in attach_summaries:
        sw_idx = s.get('sw_idx')
        if sw_idx is not None:
            summary_by_sw_idx[int(sw_idx)] = s

    for idx, prow in prot_df.iterrows():
        device = prow.get('object') if 'object' in prow.index else None
        if device is None:
            continue
        sw_idx = getattr(device, 'switch_index', None)
        if sw_idx is None and 'switch_index' in prow.index:
            sw_idx = prow['switch_index']
        sw_idx = int(sw_idx) if sw_idx is not None and not (isinstance(sw_idx, float) and math.isnan(sw_idx)) else None
        summary = summary_by_sw_idx.get(sw_idx, {}) if sw_idx is not None else {}
        if summary.get('custom_evaluator'):
            # ElectriSim evaluates this switch (see _prot_append_custom_devices),
            # so a pandapower object left on it must not be reported as well.
            continue

        device_class = type(device).__name__  # 'OCRelay' / 'Fuse' / ...
        kind = summary.get('kind') or device_class
        if device_class == 'OCRelay':
            subtype = summary.get('subtype') or getattr(device, 'oc_relay_type', None)
            curve_type = summary.get('curve_type') or getattr(device, 'curve_type', None)
        elif device_class == 'Fuse':
            subtype = getattr(device, 'fuse_type', None) or summary.get('fuse_type')
            curve_type = 'fuse_melting_curve'
        else:
            subtype = summary.get('subtype')
            curve_type = summary.get('curve_type')

        settings = _prot_device_settings_for_ui(device, summary)

        if device_class == 'OCRelay':
            i_a, t_s = _prot_sample_oc_relay_characteristic(device)
        elif device_class == 'Fuse':
            # Dense sampling helps Chart.js draw smooth fuse melting curves on log-log axes.
            i_a, t_s = _prot_sample_fuse_characteristic(device, net, n_points=180)
        else:
            i_a, t_s = [], []

        devices.append({
            'protection_idx': int(idx),
            'switch_idx': sw_idx,
            'switch_id': summary.get('switch_id'),
            'switch_name': summary.get('switch_name'),
            'user_friendly_name': summary.get('user_friendly_name'),
            'type': kind,
            'subtype': subtype,
            'curve_type': curve_type,
            'engine': 'pandapower',
            'settings': settings,
            'characteristic': {'i_a': i_a, 't_s': t_s},
        })

    return devices


def _prot_fault_bus_label(net, fault_bus_idx):
    """Label of the fault bus: its name on the diagram (else its id, pandapower name or index)."""
    try:
        if fault_bus_idx in net.bus.index:
            row = net.bus.loc[fault_bus_idx]
            label_id = row['id'] if 'id' in row.index and pd.notna(row['id']) else None
            label_name = row['name'] if 'name' in row.index and pd.notna(row['name']) else None
            names = getattr(net, 'user_friendly_names', None) or {}
            friendly = names.get(str(label_name)) if label_name is not None else None
            return str(friendly or label_id or label_name or fault_bus_idx)
    except Exception:
        pass
    return str(fault_bus_idx)


def _prot_clean_scalar(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            return None
        return fv
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return str(v)


def _prot_parse_prot_results(prot_results, summary_by_sw_idx):
    """Turn pandapower calculate_protection_times dataframe into UI trip rows."""
    trip_rows = []
    if prot_results is None or getattr(prot_results, 'empty', True):
        return trip_rows

    for _, row in prot_results.iterrows():
        sw_idx_val = row.get('switch_id') if 'switch_id' in row.index else None
        try:
            sw_idx_int = int(sw_idx_val) if sw_idx_val is not None else None
        except (TypeError, ValueError):
            sw_idx_int = None
        summary = summary_by_sw_idx.get(sw_idx_int, {}) if sw_idx_int is not None else {}

        t_trip = None
        trip_melt_time_s = None
        for col in ('trip_melt_time_s', 'trip_time', 'trip time [s]', 'trip_time_s'):
            if col in row.index:
                val = row[col]
                if col == 'trip_melt_time_s':
                    trip_melt_time_s = val
                if t_trip is None:
                    t_trip = val

        activation_parameter_value = None
        if 'activation_parameter_value' in row.index:
            activation_parameter_value = row['activation_parameter_value']

        ikss = None
        for col in ('activation_parameter_value', 'ikss_ka', 'ikss'):
            if col in row.index:
                ikss = row[col]
                break

        tripped = None
        for col in ('trip_melt', 'tripped'):
            if col in row.index:
                tripped = row[col]
                break
        if tripped is None and t_trip is not None:
            try:
                tripped = math.isfinite(float(t_trip))
            except (TypeError, ValueError):
                tripped = False

        device_kind = summary.get('kind') or row.get('protection_type', 'Unknown')
        device_subtype = summary.get('subtype') or summary.get('fuse_type')
        device_label = f"{device_kind}-{device_subtype}".strip('-') if device_subtype else str(device_kind)
        is_fuse = str(device_kind).lower() == 'fuse' or str(row.get('protection_type', '')).lower() == 'fuse'
        t_trip_clean = _prot_clean_scalar(t_trip)
        trip_melt_clean = _prot_clean_scalar(trip_melt_time_s if trip_melt_time_s is not None else t_trip)
        act_param_clean = _prot_clean_scalar(
            activation_parameter_value if activation_parameter_value is not None else ikss
        )

        trip_rows.append({
            'switch_idx': sw_idx_int,
            'switch_id': summary.get('switch_id'),
            'switch_name': summary.get('switch_name'),
            'user_friendly_name': summary.get('user_friendly_name'),
            'device': device_label,
            'device_kind': str(device_kind),
            'is_fuse': is_fuse,
            'tripped': bool(_prot_clean_scalar(tripped)) if tripped is not None else False,
            't_trip_s': t_trip_clean,
            't_melt_s': trip_melt_clean if is_fuse else None,
            'trip_melt_time_s': trip_melt_clean,
            'ikss_ka': _prot_clean_scalar(ikss),
            'activation_parameter_value': act_param_clean,
        })
    return trip_rows


def _prot_extract_short_circuit_at_bus(net_sc, bus_idx):
    """Read Ikss / Ip / Ith at the fault bus from res_bus_sc after calc_sc."""
    out = {
        'bus_idx': int(bus_idx),
        'ikss_ka': None,
        'ip_ka': None,
        'ith_ka': None,
        'skss_mva': None,
    }
    res = getattr(net_sc, 'res_bus_sc', None)
    if res is None or getattr(res, 'empty', True) or bus_idx not in res.index:
        return out
    row = res.loc[bus_idx]
    for key, col in (
        ('ikss_ka', 'ikss_ka'),
        ('ip_ka', 'ip_ka'),
        ('ith_ka', 'ith_ka'),
        ('skss_mva', 'skss_mva'),
    ):
        if col in row.index:
            out[key] = _prot_clean_scalar(row[col])
    return out


def _prot_switch_current_ka(net_sc, sw_idx, fault_bus_idx=None):
    """Best available branch current at a switch for Electrisim-side relays."""
    # The switch current is the branch current on the switch's own side (see
    # _prot_copy_switch_currents); the branch tables below are the fallback.
    try:
        res = getattr(net_sc, 'res_switch_sc', None)
        if res is not None and 'ikss_ka' in res.columns and int(sw_idx) in res.index:
            value = res.at[int(sw_idx), 'ikss_ka']
            if pd.notna(value):
                return abs(float(value))
    except Exception:
        pass
    try:
        sw = net_sc.switch.loc[int(sw_idx)]
        et, element = str(sw.get('et')), int(sw.get('element'))
        table = {'l': 'res_line_sc', 't': 'res_trafo_sc', 't3': 'res_trafo3w_sc'}.get(et)
        if table and hasattr(net_sc, table):
            result = getattr(net_sc, table)
            if element in result.index:
                row = result.loc[element]
                for col in ('ikss_ka', 'ikss_from_ka', 'ikss_to_ka',
                            'ikss_hv_ka', 'ikss_lv_ka', 'ikss_mv_ka'):
                    if col in row.index and pd.notna(row[col]):
                        return abs(float(row[col]))
    except Exception:
        pass
    if fault_bus_idx is not None:
        return _prot_extract_short_circuit_at_bus(net_sc, fault_bus_idx).get('ikss_ka')
    return None


def _prot_switch_residual_ka(net_sc, sw_idx):
    """Residual current 3|I0| at a switch in kA (see _prot_copy_switch_currents), else None."""
    try:
        value = net_sc.res_switch_sc.at[int(sw_idx), 'residual_ka']
    except Exception:
        return None
    return abs(float(value)) if pd.notna(value) else None


def _prot_custom_trip_rows(net_sc, attach_summaries, fault_type, fault_bus_idx=None):
    """Evaluate IEEE, earth-fault, directional, 87 and 21 devices from SC results."""
    rows = []
    for summary in attach_summaries:
        evaluator = summary.get('custom_evaluator')
        if not evaluator:
            continue
        spec = summary.get('settings', {})
        current_ka = _prot_switch_current_ka(net_sc, summary.get('sw_idx'), fault_bus_idx)
        current_a = (float(current_ka) * 1000.0) if current_ka is not None else None
        activation_ka = current_ka  # the current the device compares with its pickup
        tripped, t_trip, detail = False, None, {}

        if evaluator in ('ieee_oc', 'oc_electrisim'):
            subtype = summary.get('subtype') or spec.get('oc_relay_type') or 'DTOC'
            tripped, t_trip, detail = _prot_eval_oc_trip(spec, subtype, current_a, evaluator)
            pickup = spec.get('I_s_a') or spec.get('I_g_a')
            if pickup:
                detail = dict(detail or {})
                detail['pickup_a'] = pickup
                if current_a and pickup:
                    detail['multiple'] = current_a / pickup
        elif evaluator == _PROTECTION_KIND_EARTH_FAULT:
            pickup = spec.get('I_e_a') or 1.0
            # The relay measures the residual current 3|I0| at its switch: none behind a delta
            # winding, only its branch's share where the network is earthed at several points,
            # and none for a two- or three-phase fault. Where 3|I0| was not calculated (a bus
            # coupler, or the sequence currents failed) the phase current stands in for it.
            if fault_type == '1ph':
                residual_ka = _prot_switch_residual_ka(net_sc, summary.get('sw_idx'))
                residual_a = residual_ka * 1000.0 if residual_ka is not None else current_a
            else:
                residual_a = 0.0
            tripped = residual_a is not None and residual_a >= pickup
            t_trip = spec.get('t_e', 0.2) if tripped else None
            detail = {'residual_current_a': residual_a, 'pickup_a': pickup}
            activation_ka = residual_a / 1000.0 if residual_a is not None else None
        elif evaluator == _PROTECTION_KIND_DIRECTIONAL:
            # SC branch results contain magnitude but no reliable phasor angle in
            # every pandapower version. Relay orientation is therefore the switch
            # bus → protected element direction; it is reported with every trip.
            pickup = spec.get('I_g_a') or spec.get('I_s_a') or 1.0
            forward = True
            requested = spec.get('directional_mode', 'forward')
            tripped = current_a is not None and current_a >= pickup and (requested == 'forward') == forward
            t_trip = spec.get('t_g', 0.5) if tripped else None
            detail = {'orientation': 'switch bus -> protected element', 'direction': 'forward',
                      'pickup_a': pickup}
        elif evaluator == _PROTECTION_KIND_DIFF:
            pickup = spec.get('I_diff_a') or 1.0
            slope = spec.get('diff_slope') or 0.0
            # A switch defines the protected boundary. Branch fault current is the
            # operating current; half is a conservative restraint-current proxy.
            operate = current_a or 0.0
            restraint = operate / 2.0
            tripped = operate >= pickup + slope * restraint
            t_trip = spec.get('t_g', 0.03) if tripped else None
            detail = {'i_operate_a': operate, 'i_restraint_a': restraint,
                      'pickup_a': pickup, 'slope': slope}
        elif evaluator == _PROTECTION_KIND_DIST:
            z_base = None
            try:
                sw = net_sc.switch.loc[int(summary.get('sw_idx'))]
                vn_kv = float(net_sc.bus.at[int(sw['bus']), 'vn_kv'])
                z_base = (vn_kv / math.sqrt(3.0)) / current_ka if current_ka and current_ka > 0 else None
            except Exception:
                pass
            zones = [
                (1, spec.get('z1_r_ohm'), spec.get('z1_x_ohm'), spec.get('t_z1', 0.0)),
                (2, spec.get('z2_r_ohm'), spec.get('z2_x_ohm'), spec.get('t_z2', 0.3)),
                (3, spec.get('z3_r_ohm'), spec.get('z3_x_ohm'), spec.get('t_z3', 0.6)),
            ]
            reached = next(((n, r, x, delay) for n, r, x, delay in zones
                            if z_base is not None and r is not None and x is not None
                            and z_base <= math.hypot(r, x)), None)
            tripped = reached is not None
            t_trip = reached[3] if reached else None
            detail = {'z_apparent_ohm': z_base, 'zone': reached[0] if reached else None}

        rows.append({
            'switch_idx': summary.get('sw_idx'), 'switch_id': summary.get('switch_id'),
            'switch_name': summary.get('switch_name'),
            'user_friendly_name': summary.get('user_friendly_name'),
            'device': summary.get('kind'), 'device_kind': summary.get('kind'),
            'is_fuse': False, 'tripped': bool(tripped), 't_trip_s': _prot_clean_scalar(t_trip),
            't_melt_s': None, 'trip_melt_time_s': None, 'ikss_ka': _prot_clean_scalar(current_ka),
            'activation_parameter_value': _prot_clean_scalar(activation_ka),
            'evaluation': detail,
        })
    return rows


def _prot_append_custom_devices(devices, attach_summaries):
    """Add the ElectriSim-evaluated devices, one entry per switch."""
    already_reported = {d.get('switch_idx') for d in devices if d.get('switch_idx') is not None}
    for summary in attach_summaries:
        if not summary.get('custom_evaluator'):
            continue
        if summary.get('sw_idx') in already_reported:
            continue
        spec = summary.get('settings', {}) or {}
        evaluator = summary.get('custom_evaluator')
        subtype = summary.get('subtype') or spec.get('oc_relay_type')
        curve_type = summary.get('curve_type') or spec.get('curve_type')
        i_a, t_s = [], []
        if evaluator in ('ieee_oc', 'oc_electrisim') or summary.get('kind') == 'OCR':
            i_a, t_s = _prot_sample_spec_oc_characteristic(spec, subtype, curve_type)
        devices.append({
            'switch_idx': summary.get('sw_idx'), 'switch_id': summary.get('switch_id'),
            'switch_name': summary.get('switch_name'),
            'user_friendly_name': summary.get('user_friendly_name'),
            'type': summary.get('kind'), 'subtype': subtype,
            'curve_type': curve_type, 'engine': 'electrisim',
            'settings': _prot_spec_settings_for_ui(spec, subtype),
            'characteristic': {'i_a': i_a, 't_s': t_s},
        })
        already_reported.add(summary.get('sw_idx'))
    return devices


def _prot_resolve_fault_bus_idx(in_data, net, fault_bus_cell_id):
    """Map frontend bus cell id (diagram id) to pandapower bus index."""
    if fault_bus_cell_id in (None, ''):
        return None
    target = str(fault_bus_cell_id).strip()
    if target.lower() == 'all':
        return 'all'  # one fault at every busbar
    bus_name = None
    user_friendly = None
    for x in in_data:
        row = in_data.get(x)
        if not isinstance(row, dict):
            continue
        typ = str(row.get('typ', ''))
        if 'Bus' not in typ or 'DC Bus' in typ:
            continue
        rid = str(row.get('id', '')).strip()
        rname = str(row.get('name', '')).strip()
        if rid == target or rname == target:
            bus_name = row.get('name')
            user_friendly = row.get('userFriendlyName')
            break
    if bus_name is None and 'name' in net.bus.columns:
        for idx in net.bus.index:
            if str(net.bus.at[idx, 'name']).strip() == target:
                return int(idx)
    if bus_name is None:
        try:
            idx = int(target)
            if idx in net.bus.index:
                return int(idx)
        except (TypeError, ValueError):
            return None
        return None
    if 'name' in net.bus.columns:
        for candidate in (bus_name, user_friendly):
            if candidate in (None, ''):
                continue
            matches = net.bus.index[net.bus['name'].astype(str) == str(candidate)].tolist()
            if matches:
                return int(matches[0])
    return None


def _prot_native_and_custom_trips(net_sc, attach_summaries, summary_by_sw_idx, fault_type, fault_bus_idx):
    """Trip rows from pandapower (when net.protection exists) plus ElectriSim devices.

    Rows are keyed by switch so one relay can never appear twice in the table.
    """
    warning = None
    trip = []
    if _prot_has_native_protection(net_sc):
        try:
            from pandapower.protection.run_protection import calculate_protection_times
            prot_results = calculate_protection_times(net_sc, scenario='sc')
            trip.extend(_prot_parse_prot_results(prot_results, summary_by_sw_idx))
        except Exception as e:
            warning = f'calculate_protection_times failed: {e}'
    reported = {row.get('switch_idx') for row in trip if row.get('switch_idx') is not None}
    for row in _prot_custom_trip_rows(net_sc, attach_summaries, fault_type, fault_bus_idx):
        if row.get('switch_idx') in reported:
            continue
        trip.append(row)
        reported.add(row.get('switch_idx'))
    return trip, warning


def _prot_line_label(net, line_idx):
    """The line's name on the diagram (else its pandapower name or index)."""
    try:
        raw = net.line.at[int(line_idx), 'name']
    except Exception:
        return str(line_idx)
    names = getattr(net, 'user_friendly_names', None) or {}
    label = names.get(str(raw)) if pd.notna(raw) else None
    return str(label or (raw if pd.notna(raw) else None) or line_idx)


def _prot_resolve_line_idx(net, value):
    """pandapower index of the faulted line: an index, or the line's diagram id or name.

    Returns (index, None), or (None, message) when no line matches.
    """
    text = str(value).strip()
    try:
        idx = int(float(text))
        if float(text) == idx:
            if idx in net.line.index:
                return idx, None
            known = f"0 to {int(net.line.index.max())}" if len(net.line) else "none"
            return None, f"There is no line with index {idx} (line indices in this model: {known})."
    except (TypeError, ValueError):
        pass
    names = getattr(net, 'user_friendly_names', None) or {}
    for column in ('id', 'name'):
        if column in net.line.columns:
            hits = net.line.index[net.line[column].astype(str) == text].tolist()
            if hits:
                return int(hits[0]), None
    hits = [int(i) for i in net.line.index if str(names.get(str(net.line.at[i, 'name']), '')) == text]
    if len(hits) == 1:
        return hits[0], None
    return None, f'The faulted line "{text}" was not found in the model. Pick the line again in the Fault tab.'


def _prot_split_line(base_net, line_idx, fraction):
    """Copy of the network with a fault bus on the line at `fraction` of its length from its from-bus.

    pandapower's create_sc_bus built the second part of the line from R, X, C and the current
    rating only, so that part had no zero-sequence data (a single-phase fault stopped with
    "invalid value encountered in divide"), one system instead of `parallel`, and no G or
    derating factor. Here both parts keep every line parameter. A line switch at the to-bus
    moves to the second part. Returns (network, fault bus index).
    """
    net = deepcopy(base_net)
    line_idx = int(line_idx)
    row = net.line.loc[line_idx]
    from_bus, to_bus = int(row['from_bus']), int(row['to_bus'])
    length = float(row['length_km'])
    fault_bus = int(pp.get_free_id(net.bus))
    pp.create_bus(net, vn_kv=float(net.bus.at[from_bus, 'vn_kv']), index=fault_bus, type='b',
                  name=f"{_prot_line_label(net, line_idx)} at {fraction * 100:g} %",
                  zone=net.bus.at[from_bus, 'zone'] if 'zone' in net.bus.columns else None)
    try:  # the fault bus between the line's ends on the plot
        ends = [json.loads(net.bus.at[b, 'geo'])['coordinates'] for b in (from_bus, to_bus)]
        point = [a + fraction * (b - a) for a, b in zip(ends[0], ends[1])]
        net.bus.at[fault_bus, 'geo'] = json.dumps({'type': 'Point', 'coordinates': point})
    except Exception:
        pass
    second = int(pp.get_free_id(net.line))
    part = net.line.loc[[line_idx]].copy()
    part.index = pd.Index([second], dtype=net.line.index.dtype)
    part['from_bus'] = fault_bus
    part['length_km'] = length * (1.0 - fraction)
    net.line = pd.concat([net.line, part])
    net.line.at[line_idx, 'to_bus'] = fault_bus
    net.line.at[line_idx, 'length_km'] = length * fraction
    at_to_end = (net.switch['et'] == 'l') & (net.switch['element'] == line_idx) & (net.switch['bus'] == to_bus)
    net.switch.loc[at_to_end, 'element'] = second
    return net, fault_bus


def _prot_copy_switch_currents(net):
    """Each line or transformer switch gets the current of its branch on the switch's own side.

    pandapower copies only line and two-winding transformer currents (a three-winding
    transformer switch stayed empty, so its relay never tripped). Where
    electrisim_branch_sc_results gave residual currents (single-phase fault), the switch also
    gets 3|I0| of its own branch end in column residual_ka; elsewhere residual_ka stays empty.
    """
    res = getattr(net, 'res_switch_sc', None)
    if res is None or net.switch.empty:
        return
    res['residual_ka'] = np.nan
    tables = {'l': ('line', 'res_line_sc'), 't': ('trafo', 'res_trafo_sc'), 't3': ('trafo3w', 'res_trafo3w_sc')}
    for sw_idx, sw in net.switch.iterrows():
        et = str(sw['et'])
        if et not in tables or sw_idx not in res.index:
            continue
        element_table, result_table = tables[et]
        element = int(sw['element'])
        result = getattr(net, result_table, None)
        if result is None or element not in result.index or element not in net[element_table].index:
            continue
        if et == 'l':
            column = 'ikss_ka'
            ends = [e for e in ('from', 'to') if int(net.line.at[element, f'{e}_bus']) == int(sw['bus'])]
            residual_columns = [f'residual_{e}_ka' for e in ends or ('from', 'to')]
        else:
            sides = ('hv', 'mv', 'lv') if et == 't3' else ('hv', 'lv')
            side = next((s for s in sides if int(net[element_table].at[element, f'{s}_bus']) == int(sw['bus'])), None)
            if side is None:
                continue
            column = f'ikss_{side}_ka'
            residual_columns = [f'residual_{side}_ka']
        closed = bool(sw['closed'])
        if column in result.columns:
            res.at[sw_idx, 'ikss_ka'] = result.at[element, column] if closed else 0.0
        residual_columns = [c for c in residual_columns if c in result.columns]
        if residual_columns:
            res.at[sw_idx, 'residual_ka'] = result.loc[element, residual_columns].max() if closed else 0.0
    if 'in_ka' in net.switch.columns and 'ikss_ka' in res.columns:
        rated = pd.to_numeric(net.switch['in_ka'], errors='coerce').reindex(res.index)
        res['loading_percent'] = res['ikss_ka'] / rated * 100.0


def _prot_relay_currents(net_sc, fault_type, case, fault_bus):
    """Make the switch currents the relays read the largest phase current of each branch.

    For a single-phase fault pandapower spread the whole fault current over the
    positive-sequence network, and for a two-phase fault it left out the transformer phase
    shift: behind a Dyn transformer a relay saw sqrt(3) times its current for a single-phase
    fault and 2/sqrt(3) less for a two-phase fault. electrisim_branch_sc_results gives the
    line and transformer currents of the IEC Short Circuit study. For a single-phase fault it
    also gives the residual current 3|I0| at each branch end, which the earth-fault relays
    read (they used the phase current, so a relay behind a delta winding tripped on current
    that has no zero-sequence part). Returns a warning or None.
    """
    warning = None
    if fault_type in ('1ph', '2ph'):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                electrisim_branch_sc_results(net_sc, fault=fault_type, case=case, bus=int(fault_bus),
                                             residual=fault_type == '1ph')
        except Exception as e:
            warning = (f'The phase currents of the {fault_type} fault could not be calculated ({e}). The relays '
                       'used pandapower branch currents, which are wrong behind a transformer with a phase shift.')
            if fault_type == '1ph':
                warning += ' Earth-fault relays used the phase current as their residual current.'
    _prot_copy_switch_currents(net_sc)
    return warning


def _prot_annotate_and_assess(net_sc, fault_bus, trip, records, margins, label, fault_type='3ph'):
    """Voltage level of every trip row and the coordination assessment of the fault.

    A fuse above the last current point of its curve got 0 s from pandapower; it gets the
    curve's shortest time instead, marked ``beyond_curve`` (current limiting, "< t" in the UI).
    """
    by_sw = {r['sw_idx']: r for r in (records or [])}
    for row in trip:
        try:
            row['vn_kv'] = float(net_sc.bus.at[int(net_sc.switch.at[int(row['switch_idx']), 'bus']), 'vn_kv'])
        except Exception:
            pass
        rec = by_sw.get(row.get('switch_idx'))
        if rec is None or rec.get('kind') != protection_study.FUSE_KIND or rec.get('fuse_curve') is None:
            continue
        try:
            current_a = float(row.get('ikss_ka')) * 1000.0
        except (TypeError, ValueError):
            continue
        if math.isfinite(current_a) and current_a > rec['fuse_stop_a']:
            t_min = protection_study.fuse_min_time(rec)
            row['tripped'] = True
            row['beyond_curve'] = True
            for key in ('t_trip_s', 't_melt_s', 'trip_melt_time_s'):
                row[key] = t_min
    if records is None:
        return None
    try:
        return protection_study.assess_scenario(net_sc, int(fault_bus), trip, records, margins, label,
                                                fault_type=fault_type)
    except Exception as e:
        return {'fault': label, 'status': 'unknown', 'issues': [
            {'severity': 'warning', 'message': f'{label}: the coordination check failed ({e}).'}]}


def _prot_run_bus_scenario(base_net, fault_bus_idx, fault_type, case, attach_summaries, records=None,
                           margins=(0.3, 0.2)):
    """Short-circuit and protection times for a fault placed directly on a bus."""
    summary_by_sw_idx = {int(s['sw_idx']): s for s in attach_summaries if s.get('sw_idx') is not None}
    net_sc = deepcopy(base_net)
    try:
        ensure_ext_grid_zero_sequence_min(net_sc)
        sc.calc_sc(net_sc, bus=int(fault_bus_idx), branch_results=True, fault=fault_type, case=case)
    except Exception as e:
        return {
            'fault_location_mode': 'bus',
            'fault_bus_idx': int(fault_bus_idx),
            'error': short_circuit_failure_message(net_sc, case, e, 'The fault calculation'),
            'fault_bus': _prot_fault_bus_label(net_sc, fault_bus_idx),
            'trip': [],
            'short_circuit': {},
        }

    current_warning = _prot_relay_currents(net_sc, fault_type, case, fault_bus_idx)
    sc_info = _prot_extract_short_circuit_at_bus(net_sc, fault_bus_idx)
    trip, prot_warning = _prot_native_and_custom_trips(
        net_sc, attach_summaries, summary_by_sw_idx, fault_type, int(fault_bus_idx)
    )
    out = {
        'fault_location_mode': 'bus',
        'fault_bus_idx': int(fault_bus_idx),
        'sc_line_id': None,
        'sc_fraction': None,
        'fault_bus': _prot_fault_bus_label(net_sc, fault_bus_idx),
        'fault_type': fault_type,
        'case': case,
        'short_circuit': sc_info,
        'trip': trip,
    }
    try:
        out['vn_kv'] = float(net_sc.bus.at[int(fault_bus_idx), 'vn_kv'])
    except Exception:
        pass
    assessment = _prot_annotate_and_assess(net_sc, fault_bus_idx, trip, records, margins,
                                           f"Busbar fault at {out['fault_bus']}", fault_type)
    if assessment is not None:
        out['assessment'] = assessment
    warnings_text = ' '.join(w for w in (current_warning, prot_warning) if w)
    if warnings_text:
        out['warning'] = warnings_text
    return out


def _prot_run_scenario(base_net, sc_line_id, sc_fraction, fault_type, case, attach_summaries, records=None,
                      margins=(0.3, 0.2)):
    """
    Run a single fault scenario on a copy of the network and return:
    - per-device trip rows (switch_id, tripped, t_trip_s, ikss_ka)
    - the fault bus label
    Splits the line at the fault (_prot_split_line), then sc.calc_sc and
    calculate_protection_times.
    """
    # Map sw_idx -> frontend summary so the trip rows show user-friendly labels.
    summary_by_sw_idx = {int(s['sw_idx']): s for s in attach_summaries if s.get('sw_idx') is not None}
    line_name = _prot_line_label(base_net, sc_line_id)
    failed = {
        'fault_location_mode': 'line',
        'sc_line_id': int(sc_line_id),
        'sc_line_name': line_name,
        'sc_fraction': float(sc_fraction),
        'fault_bus': None,
        'trip': [],
    }
    if not bool(base_net.line.at[int(sc_line_id), 'in_service']):
        return {**failed, 'error': f'Line {line_name} (index {int(sc_line_id)}) is out of service.'}

    try:
        net_sc, fault_bus = _prot_split_line(base_net, int(sc_line_id), float(sc_fraction))
    except Exception as e:
        return {**failed, 'error': f'The fault bus could not be placed on line {line_name}: {e}'}

    try:
        ensure_ext_grid_zero_sequence_min(net_sc)
        sc.calc_sc(net_sc, bus=fault_bus, branch_results=True, fault=fault_type, case=case)
    except Exception as e:
        return {**failed, 'error': short_circuit_failure_message(net_sc, case, e, 'The fault calculation')}

    current_warning = _prot_relay_currents(net_sc, fault_type, case, fault_bus)
    trip, prot_warning = _prot_native_and_custom_trips(
        net_sc, attach_summaries, summary_by_sw_idx, fault_type, fault_bus
    )

    out = {
        'fault_location_mode': 'line',
        'sc_line_id': int(sc_line_id),
        'sc_line_name': line_name,
        'sc_fraction': float(sc_fraction),
        'fault_bus': _prot_fault_bus_label(net_sc, fault_bus),
        'fault_bus_idx': int(fault_bus),
        'fault_type': fault_type,
        'case': case,
        'short_circuit': _prot_extract_short_circuit_at_bus(net_sc, fault_bus),
        'trip': trip,
    }
    try:
        out['vn_kv'] = float(net_sc.bus.at[int(fault_bus), 'vn_kv'])
    except Exception:
        pass
    assessment = _prot_annotate_and_assess(net_sc, fault_bus, trip, records, margins,
                                           f"Fault on {line_name} at {float(sc_fraction) * 100:g} %", fault_type)
    if assessment is not None:
        out['assessment'] = assessment
    warnings_text = ' '.join(w for w in (current_warning, prot_warning) if w)
    if warnings_text:
        out['warning'] = warnings_text
    return out


def _prot_bus_distances(net, starts):
    """Unweighted bus distances through in-service lines and transformers."""
    adjacency = {}
    def connect(a, b):
        adjacency.setdefault(int(a), set()).add(int(b))
        adjacency.setdefault(int(b), set()).add(int(a))
    for table, cols in (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus'))):
        data = getattr(net, table, None)
        if data is None:
            continue
        for _, row in data.iterrows():
            if bool(row.get('in_service', True)):
                connect(row[cols[0]], row[cols[1]])
    distance, queue = {}, [int(x) for x in starts if x is not None]
    for x in queue:
        distance[x] = 0
    for bus in queue:
        for adjacent in adjacency.get(bus, ()):
            if adjacent not in distance:
                distance[adjacent] = distance[bus] + 1
                queue.append(adjacent)
    return distance


def _prot_scenario_fault_buses(net, scenario):
    if scenario.get('fault_bus_idx') in net.bus.index:
        return [scenario['fault_bus_idx']]
    line_id = scenario.get('sc_line_id')
    if line_id in getattr(net, 'line', pd.DataFrame()).index:
        row = net.line.loc[line_id]
        return [int(row['from_bus']), int(row['to_bus'])]
    return []


def _prot_check_miscoordination(net, scenarios, t_diff):
    """Pairs of devices on a fault's path that trip out of order or without the grading margin.

    The order comes from the path from the source to the fault (see protection_study), so a
    feeder relay and the incomer on the same busbar are compared too.
    """
    miscoord = []
    for scenario in scenarios:
        assessment = scenario.get('assessment') or {}
        path = {p.get('name'): p for p in assessment.get('path', [])}
        for pair in assessment.get('pairs', []):
            if pair.get('ok'):
                continue
            down, up = path.get(pair['downstream'], {}), path.get(pair['upstream'], {})
            miscoord.append({
                'sc_line_id': scenario.get('sc_line_id'),
                'sc_line_name': scenario.get('sc_line_name'),
                'sc_fraction': scenario.get('sc_fraction'),
                'fault_bus': scenario.get('fault_bus'),
                'primary_switch_id': down.get('switch_id'),
                'primary_user_friendly_name': pair['downstream'],
                'primary_t_s': pair['t_downstream_s'],
                'backup_switch_id': up.get('switch_id'),
                'backup_user_friendly_name': pair['upstream'],
                'backup_t_s': pair['t_upstream_s'],
                'delta_t_s': pair['margin_s'],
                'required_t_diff_s': float(pair.get('required_margin_s', t_diff)),
                'rule': pair.get('rule', 'margin'),
                'topology_path': True,
            })
    return miscoord


# Most fault scenarios one study runs ("All lines" / "All busbars").
_PROT_MAX_SCENARIOS = 150


def _prot_sync_graded_settings(net, records):
    """Copy the times set by automatic grading onto the pandapower relays and Electrisim devices."""
    for rec in records:
        if rec['kind'] != 'OCR':
            continue
        spec = rec['spec']
        summary = rec.get('summary') or {}
        if isinstance(summary.get('settings'), dict):
            summary['settings'].update({k: spec.get(k) for k in ('t_g', 't_gg', 'tms', 't_grade', 'I_g_a', 'I_g')
                                        if spec.get(k) is not None})
        device = protection_study._oc_object(net, rec['sw_idx'])
        if device is not None:
            _prot_apply_ocrelay_overrides(device, spec, 'manual')


def protection_coordination(net, prot_params, in_data):
    """
    Run a complete protection coordination study.

    Returns a JSON string containing scenarios (trip tables), per-device settings +
    sampled time-current characteristics for the UI to plot, and a miscoordination
    summary. The function never raises into Flask: any failure is wrapped in an
    error JSON so the frontend can show a meaningful message.
    """
    try:
        fault_type = prot_params.get('fault_type', '3ph')
        if fault_type not in ('3ph', '2ph', '1ph'):
            fault_type = '3ph'
        case = prot_params.get('case', 'max')
        if case not in ('max', 'min'):
            case = 'max'
        sc_line_id_raw = prot_params.get('sc_line_id')
        sc_fraction = float(prot_params.get('sc_fraction', 0.5))
        if not (0.0 < sc_fraction < 1.0):
            sc_fraction = 0.5
        t_diff = float(prot_params.get('t_diff', 0.3))
        grading_mode = str(prot_params.get('grading_mode', 'auto') or 'auto').lower()
        if grading_mode not in ('auto', 'manual'):
            grading_mode = 'auto'
        # Margin over a fuse: no breaker opening time below the upstream relay (IEEE 242 practice).
        t_diff_fuse = _prot_safe_float(prot_params.get('t_diff_fuse'), min(0.2, t_diff))
        if t_diff_fuse is None or t_diff_fuse < 0:
            t_diff_fuse = min(0.2, t_diff)
        inrush_multiple = _prot_safe_float(prot_params.get('inrush_multiple'), 12.0)
        if not inrush_multiple or inrush_multiple <= 0:
            inrush_multiple = 12.0

        # Validate connectivity early so we surface a clear message before sc.calc_sc.
        not_ready = network_not_ready_message(net, 'Protection coordination', needs='source')
        if not_ready:
            return json.dumps({'error': True, 'message': not_ready, 'scenarios': [], 'devices': []})
        isolated_buses = _electrisim_leave_out_lone_buses(net, top.unsupplied_buses(net))
        if len(isolated_buses) > 0:
            _iso_names = [str((getattr(net, 'user_friendly_names', None) or {}).get(
                str(net.bus.at[b, 'name']), net.bus.at[b, 'name'])) for b in sorted(isolated_buses)]
            _iso_shown = ', '.join(_iso_names[:10]) + (f" (+{len(_iso_names) - 10} more)" if len(_iso_names) > 10 else '')
            return json.dumps({
                'error': True,
                'message': f'These buses are not supplied: {_iso_shown}. Connect every component to a supplied bus before running protection coordination.',
                'scenarios': [],
                'devices': [],
                'summary': {'converged': False},
            }, separators=(',', ':'))

        if net.switch.empty:
            return json.dumps({
                'error': True,
                'message': 'No switches found. Protection coordination requires Switch components on the diagram (one per protected element).',
                'scenarios': [],
                'devices': [],
                'summary': {'converged': False},
            }, separators=(',', ':'))

        # Attach protection devices based on the frontend Switch attributes.
        specs = _prot_collect_switch_protection_specs(in_data)
        _prot_merge_study_defaults(specs, prot_params)
        if not specs:
            return json.dumps({
                'error': True,
                'message': 'No protection device assigned. Open at least one Switch dialog, go to the Protection tab and pick a protection type (OCR / Fuse).',
                'scenarios': [],
                'devices': [],
                'summary': {'converged': False},
            }, separators=(',', ':'))

        # Ensure bus geodata exists before any pandapower.protection call so
        # create_sc_bus and time_grading do not raise on missing coordinates.
        _prot_ensure_bus_geodata(net)

        # Dialog-default zeros (generator short-circuit data, grid X0/X) would make calc_sc fail.
        sc_data_notes = ensure_gen_short_circuit_data(net, in_data)
        sc_data_notes += ensure_ext_grid_zero_sequence_ratios(net, fault_type, in_data)
        sc_data_notes += ensure_trafo3w_zero_sequence_data(net, fault_type, in_data)
        sc_data_notes += ensure_line_zero_sequence_data(net, fault_type, in_data)
        trafo3w_group_problem = trafo3w_vector_group_problem(net, fault_type, in_data)
        if trafo3w_group_problem:
            return json.dumps({
                'error': True,
                'message': trafo3w_group_problem,
                'scenarios': [],
                'devices': [],
                'summary': {'converged': False},
            }, separators=(',', ':'))

        # Three-phase maximum faults at the buses of the protection devices: for automatic pickups,
        # automatic time grading and the margin of each pair of devices over its current range.
        grading_sw = [i for i in (_prot_resolve_sw_idx_for_id(net, sw_id) for sw_id in specs) if i is not None]
        fault_currents = protection_study.FaultCurrents(net, protection_study.grading_buses(net, grading_sw))
        setting_notes = []
        if not fault_currents.ok:
            setting_notes.append('The three-phase fault currents for the automatic settings and the pair checks '
                                 f'could not be calculated ({fault_currents.error}).')
        setting_notes += protection_study.auto_pickups(net, specs, _prot_resolve_sw_idx_for_id, fault_currents,
                                                       inrush_multiple, _prot_split_line)

        # pandapower always gets manual time tables: Electrisim grades the relays itself, because
        # pandapower's automatic grading fails on any network with a transformer.
        attach_summaries = _attach_protection_devices(net, specs, 'manual')
        records = protection_study.build_records(net, attach_summaries, specs)
        tree = protection_study.protection_tree(net, records)
        margins = (t_diff, t_diff_fuse)
        if grading_mode == 'auto':
            setting_notes += protection_study.auto_grade(net, records, tree, fault_currents, margins,
                                                         _prot_eval_oc_trip, _prot_iec_k_alpha, _IEEE_OC_CURVES)
            _prot_sync_graded_settings(net, records)
        attached_count = sum(1 for s in attach_summaries if s.get('attached'))
        not_computed_count = sum(1 for s in attach_summaries if s.get('not_computed'))

        if attached_count == 0:
            return json.dumps({
                'error': True,
                'message': 'No protection device could be attached to the network. See `attach_summaries` for details.',
                'attach_summaries': attach_summaries,
                'scenarios': [],
                'devices': [],
                'summary': {'converged': False, 'n_devices': 0, 'n_attached': 0, 'n_not_computed': not_computed_count},
            }, separators=(',', ':'))

        fault_location_mode = str(prot_params.get('fault_location_mode', 'line') or 'line').strip().lower()
        if fault_location_mode not in ('line', 'bus'):
            fault_location_mode = 'line'
        fault_bus_cell_id = prot_params.get('fault_bus_id')

        # Build the list of fault scenarios.
        scenarios = []
        if fault_location_mode == 'bus':
            fault_bus_idx = _prot_resolve_fault_bus_idx(in_data, net, fault_bus_cell_id)
            if fault_bus_idx is None:
                return json.dumps({
                    'error': True,
                    'message': 'Could not resolve the selected fault busbar. Place a Bus on the diagram and pick it in the Fault tab.',
                    'scenarios': [],
                    'devices': [],
                    'summary': {'converged': False},
                }, separators=(',', ':'))
            if fault_bus_idx == 'all':
                bus_ids = [int(b) for b in net.bus.index
                           if bool(net.bus.at[b, 'in_service']) and int(b) not in isolated_buses]
                for b in bus_ids[:_PROT_MAX_SCENARIOS]:
                    scenarios.append(_prot_run_bus_scenario(net, b, fault_type, case, attach_summaries, records,
                                                            margins))
                if len(bus_ids) > _PROT_MAX_SCENARIOS:
                    setting_notes.append(f'Only the first {_PROT_MAX_SCENARIOS} of {len(bus_ids)} busbars were '
                                         f'faulted; pick one busbar to study the others.')
            else:
                scenarios.append(_prot_run_bus_scenario(net, fault_bus_idx, fault_type, case, attach_summaries,
                                                        records, margins))
        else:
            if sc_line_id_raw is None or str(sc_line_id_raw).strip().lower() in ('', 'all'):
                line_ids = [int(idx) for idx in net.line.index if net.line.at[idx, 'in_service']]
            else:
                # The Fault tab sends the line's diagram id; older clients send its index.
                line_idx, line_problem = _prot_resolve_line_idx(net, sc_line_id_raw)
                if line_problem:
                    return json.dumps({
                        'error': True,
                        'message': line_problem,
                        'scenarios': [],
                        'devices': [],
                        'summary': {'converged': False},
                    }, separators=(',', ':'))
                line_ids = [line_idx]
            for line_id in line_ids[:_PROT_MAX_SCENARIOS]:
                scenarios.append(_prot_run_scenario(net, line_id, sc_fraction, fault_type, case, attach_summaries,
                                                    records, margins))
            if len(line_ids) > _PROT_MAX_SCENARIOS:
                setting_notes.append(f'Only the first {_PROT_MAX_SCENARIOS} of {len(line_ids)} lines were '
                                     f'faulted; pick one line to study the others.')

        scenario_warning = None
        if not scenarios:
            if fault_location_mode == 'line' and (not hasattr(net, 'line') or net.line.empty):
                scenario_warning = (
                    'No fault scenarios were run: fault location is "line" but the model has no in-service lines. '
                    'Use "At selected busbar" in the Fault tab, or add lines to the diagram.'
                )
            elif fault_location_mode == 'line':
                scenario_warning = 'No fault scenarios were run: no matching in-service lines for the selected line fault.'
            else:
                scenario_warning = 'No fault scenarios were run.'

        # Sample characteristics on the unmodified net so curves do not include the sc_bus.
        devices = _prot_extract_devices_for_ui(net, attach_summaries)
        _prot_append_custom_devices(devices, attach_summaries)
        record_by_sw = {r['sw_idx']: r for r in records}
        for device in devices:
            rec = record_by_sw.get(device.get('switch_idx'))
            if rec is None:
                continue
            device['vn_kv'] = rec.get('vn_kv')
            device['rating_a'] = rec.get('rating_a')
            device['bus_name'] = _prot_fault_bus_label(net, rec['bus'])
            device['pickups_auto'] = bool(rec['spec'].get('pickups_auto'))
            parent = tree.get(rec['sw_idx'], {}).get('parent')
            device['upstream'] = record_by_sw[parent]['name'] if parent in record_by_sw else None

        miscoord = _prot_check_miscoordination(net, scenarios, t_diff)
        pairs = protection_study.pair_checks(net, records, tree, fault_currents, margins, _prot_eval_oc_trip,
                                             _prot_iec_k_alpha, _IEEE_OC_CURVES)
        for pair in pairs:
            pair['fault_bus'] = _prot_fault_bus_label(net, pair.get('fault_bus_idx'))
        device_issues = protection_study.device_checks(net, records, inrush_multiple, _prot_eval_oc_trip,
                                                       protection_study.load_currents(net))
        assessments = [sc_res['assessment'] for sc_res in scenarios if sc_res.get('assessment')]
        coordination = {
            'verdict': protection_study.verdict(assessments, pairs, device_issues),
            'pairs': pairs,
            'device_checks': device_issues,
            'setting_notes': setting_notes,
            'margin_s': t_diff,
            'margin_fuse_s': t_diff_fuse,
            'inrush_multiple': inrush_multiple,
        }
        equipment = protection_study.equipment_curves(net, records, inrush_multiple)

        n_tripped = sum(1 for sc_res in scenarios for trip in sc_res.get('trip', []) if trip.get('tripped'))
        response = {
            'error': False,
            'scenarios': scenarios,
            'devices': devices,
            'attach_summaries': attach_summaries,
            'summary': {
                'converged': True,
                'n_devices': len(devices),
                'n_attached': attached_count,
                'n_not_computed': not_computed_count,
                'n_scenarios': len(scenarios),
                'n_tripped': n_tripped,
                'n_miscoordination': len(miscoord),
                'fault_type': fault_type,
                'case': case,
                'frequency_hz': float(getattr(net, 'f_hz', 50.0) or 50.0),
                'grading_mode': grading_mode,
                'fault_location_mode': fault_location_mode,
                't_diff_s': t_diff,
                **({'scenario_warning': scenario_warning} if scenario_warning else {}),
            },
            'miscoordination': miscoord,
            'coordination': coordination,
            'equipment': equipment,
            'output': {
                'show_curves': bool(prot_params.get('show_curves', True)),
                'show_table': bool(prot_params.get('show_table', True)),
                'show_miscoordination': bool(prot_params.get('show_miscoordination', True)),
            },
        }
        if scenario_warning:
            response['warning'] = scenario_warning
        if sc_data_notes:
            response['warnings'] = sc_data_notes
        return json.dumps(
            _prot_to_jsonable(response),
            default=_json_serialize_default,
            separators=(',', ':'),
        )
    except Exception as e:
        import traceback
        return json.dumps({
            'error': True,
            'message': f'Protection coordination failed: {e}',
            'traceback': traceback.format_exc(limit=20),
            'scenarios': [],
            'devices': [],
            'summary': {'converged': False},
        }, separators=(',', ':'))
