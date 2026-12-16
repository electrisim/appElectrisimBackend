"""Protection Coordination study: topology, automatic settings and coordination checks.

Used by ``pandapower_electrisim.protection_coordination``. Currents are in A and times in s
unless a name says otherwise (``_ka``).

* Topology: the protection devices between a source (external grid) and a fault, nearest to
  the fault first. Two devices at the same busbar are ordered by their branch (an incomer on
  the transformer comes before a feeder relay on an outgoing line), which a bus-distance
  ordering could not do.
* Automatic pickups for relays whose Switch dialog says "Auto": from the rating of the
  protected line or transformer and its far-end fault current, also on transformers.
* Automatic time grading: each relay furthest from the source keeps its own times; every
  relay upstream gets the shortest time that keeps the grading margin over the devices below
  it, over the whole range of three-phase fault currents they share.
* Checks: per fault scenario (which device clears, the margins between the devices that
  operate, faults nobody clears, devices off the fault path that trip, equipment withstand),
  per pair of devices (margin over the current range, with the setting that would restore
  it), per device (pickup below the load current, fuse larger than the cable, transformer
  inrush) and equipment curves for the time-current chart.
"""
from __future__ import annotations

import contextlib
import io
import math
from copy import deepcopy

import numpy as np
import pandas as pd

# Adiabatic short-time withstand of a cable, IEC 60949: I^2 t = (k S)^2. With S = rho / R20 this is
# (k rho / R20)^2, nearly the same for copper and aluminium (k rho: copper 143 x 17.241 = 2465 and
# aluminium 94 x 28.264 = 2657 for XLPE / EPR 90 -> 250 C; 1983 and 2148 for PVC 70 -> 160 C). The mean
# is used. Against k S of standard cables (IEC 60228 conductor resistance) it is 1 to 12 % low.
CABLE_K_RHO = {"xlpe": 2560.0, "pvc": 2065.0}
TRAFO_WITHSTAND_S = 2.0          # IEC 60076-5: thermal ability to withstand a short circuit for 2 s
INRUSH_TIME_S = 0.1              # transformer inrush point: multiple of rated current at 0.1 s
FUSE_SELECTIVITY_RATIO = 1.6     # IEC 60269 gG fuses in series are selective from 1.6 : 1
DT_MAX_S = 3.0                   # a definite-time stage graded above this is a pickup problem, not a time one
TMS_MAX = 1.5                    # automatic grading does not go above this TMS
TMS_MIN = 0.05
TMS_STEP = 0.01
TIME_STEP = 0.01
OC_KINDS = ("OCR",)
FUSE_KIND = "Fuse"


# --------------------------------------------------------------------------------------- topology

def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def build_graph(net):
    """Bus adjacency through in-service lines, transformers, impedances and closed bus switches.

    A line or transformer with an open switch at one of its ends carries no current, so it is
    left out. Returns {bus: [(other bus, branch key), ...]} with keys like ("line", 3).
    """
    adjacency = {}
    in_service_bus = set(int(b) for b in net.bus.index[net.bus.get("in_service", pd.Series(True, index=net.bus.index)).astype(bool)])

    def connect(a, b, key):
        a, b = int(a), int(b)
        if a not in in_service_bus or b not in in_service_bus or a == b:
            return
        adjacency.setdefault(a, []).append((b, key))
        adjacency.setdefault(b, []).append((a, key))

    open_ends = set()
    if len(net.switch):
        for _, sw in net.switch.iterrows():
            if not bool(sw["closed"]) and str(sw["et"]) in ("l", "t", "t3"):
                open_ends.add(({"l": "line", "t": "trafo", "t3": "trafo3w"}[str(sw["et"])], int(sw["element"])))

    def rows(table):
        data = getattr(net, table, None)
        if data is None or not len(data):
            return []
        return [(int(i), r) for i, r in data.iterrows() if bool(r.get("in_service", True))]

    for i, r in rows("line"):
        if ("line", i) not in open_ends:
            connect(r["from_bus"], r["to_bus"], ("line", i))
    for i, r in rows("trafo"):
        if ("trafo", i) not in open_ends:
            connect(r["hv_bus"], r["lv_bus"], ("trafo", i))
    for i, r in rows("trafo3w"):
        if ("trafo3w", i) not in open_ends:
            connect(r["hv_bus"], r["mv_bus"], ("trafo3w", i))
            connect(r["hv_bus"], r["lv_bus"], ("trafo3w", i))
            connect(r["mv_bus"], r["lv_bus"], ("trafo3w", i))
    for i, r in rows("impedance"):
        connect(r["from_bus"], r["to_bus"], ("impedance", i))
    if len(net.switch):
        for i, sw in net.switch.iterrows():
            if str(sw["et"]) == "b" and bool(sw["closed"]):
                connect(sw["bus"], sw["element"], ("bus_switch", int(i)))
    for key in adjacency:
        adjacency[key].sort(key=lambda item: (str(item[1][0]), item[1][1], item[0]))
    return adjacency


def source_buses(net):
    """Buses that feed faults: in-service external grids, else generators."""
    for table in ("ext_grid", "gen"):
        data = getattr(net, table, None)
        if data is not None and len(data):
            buses = [int(b) for b, s in zip(data["bus"], data.get("in_service", pd.Series(True, index=data.index)))
                     if bool(s)]
            if buses:
                return sorted(set(buses))
    return []


def source_tree(net, graph=None):
    """Breadth-first tree from the sources: {bus: None for a source, else (parent bus, branch key)}."""
    graph = graph if graph is not None else build_graph(net)
    parent = {}
    queue = []
    for b in source_buses(net):
        parent[b] = None
        queue.append(b)
    for b in queue:
        for other, key in graph.get(b, ()):
            if other not in parent:
                parent[other] = (b, key)
                queue.append(other)
    return parent


def path_to(parent, bus):
    """Steps (from bus, branch key, to bus) from a source to ``bus``; None when it is not supplied."""
    if bus is None or int(bus) not in parent:
        return None
    bus = int(bus)
    steps = []
    while parent[bus] is not None:
        prev, key = parent[bus]
        steps.append((prev, key, bus))
        bus = prev
    return steps[::-1]


def device_branch(net, sw_idx):
    """(branch key, bus) of the switch a device acts on."""
    sw = net.switch.loc[int(sw_idx)]
    et = str(sw["et"])
    table = {"l": "line", "t": "trafo", "t3": "trafo3w"}.get(et)
    key = (table, int(sw["element"])) if table else ("bus_switch", int(sw_idx))
    return key, int(sw["bus"])


def position_on_path(steps, key, bus):
    """Position of a device on a path (larger = nearer the end of the path), else None."""
    for i, (u, k, v) in enumerate(steps or ()):
        if k == key:
            if bus == u:
                return 2 * i
            if bus == v:
                return 2 * i + 1
            return None
    return None


# ----------------------------------------------------------------------------- device records

def _pos(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def side_rating_a(net, sw_idx):
    """Rated current [A] of the element a switch protects, on the switch's side; None if unknown."""
    try:
        sw = net.switch.loc[int(sw_idx)]
        et, element, bus = str(sw["et"]), int(sw["element"]), int(sw["bus"])
        if et == "l":
            row = net.line.loc[element]
            i_ka = _pos(row.get("max_i_ka"))
            if i_ka is None:
                return None
            return i_ka * 1000.0 * float(row.get("parallel", 1) or 1) * float(row.get("df", 1) or 1)
        if et == "t":
            row = net.trafo.loc[element]
            side = "hv" if int(row["hv_bus"]) == bus else "lv"
            return (float(row["sn_mva"]) * float(row.get("parallel", 1) or 1)
                    / (math.sqrt(3.0) * float(row[f"vn_{side}_kv"])) * 1000.0)
        if et == "t3":
            row = net.trafo3w.loc[element]
            side = next((s for s in ("hv", "mv", "lv") if int(row[f"{s}_bus"]) == bus), "hv")
            return float(row[f"sn_{side}_mva"]) / (math.sqrt(3.0) * float(row[f"vn_{side}_kv"])) * 1000.0
        in_ka = _pos(sw.get("in_ka"))
        return in_ka * 1000.0 if in_ka else None
    except Exception:
        return None


def bus_vn_kv(net, bus):
    try:
        return float(net.bus.at[int(bus), "vn_kv"])
    except Exception:
        return None


def _fuse_object(net, sw_idx):
    prot = getattr(net, "protection", None)
    if prot is None or not len(prot):
        return None
    for _, row in prot.iterrows():
        obj = row.get("object") if "object" in row.index else None
        if obj is not None and type(obj).__name__ == "Fuse" and int(getattr(obj, "switch_index", -1)) == int(sw_idx):
            return obj
    return None


def _oc_object(net, sw_idx):
    prot = getattr(net, "protection", None)
    if prot is None or not len(prot):
        return None
    for _, row in prot.iterrows():
        obj = row.get("object") if "object" in row.index else None
        if obj is not None and type(obj).__name__ == "OCRelay" and int(getattr(obj, "switch_index", -1)) == int(sw_idx):
            return obj
    return None


def build_records(net, attach_summaries, specs):
    """One record per attached device with what the checks need (spec, kind, fuse curve)."""
    records = []
    for s in attach_summaries:
        if not s.get("attached") or s.get("sw_idx") is None:
            continue
        sw_idx = int(s["sw_idx"])
        spec = specs.get(str(s.get("switch_id"))) or s.get("settings") or {}
        kind = s.get("kind")
        rec = {
            "sw_idx": sw_idx,
            "switch_id": s.get("switch_id"),
            "name": s.get("user_friendly_name") or s.get("switch_name") or str(s.get("switch_id")),
            "kind": kind,
            "subtype": (s.get("subtype") or spec.get("oc_relay_type") or "").upper() if kind == "OCR" else s.get("subtype"),
            "spec": spec,
            "summary": s,
            "bus": int(net.switch.at[sw_idx, "bus"]),
            "vn_kv": bus_vn_kv(net, net.switch.at[sw_idx, "bus"]),
            "rating_a": side_rating_a(net, sw_idx),
        }
        if kind == FUSE_KIND:
            obj = _fuse_object(net, sw_idx)
            if obj is not None and getattr(obj, "characteristic_index", None) is not None:
                try:
                    rec["fuse_curve"] = net.characteristic.at[obj.characteristic_index, "object"]
                    rec["fuse_start_a"] = float(obj.i_start_a)
                    rec["fuse_stop_a"] = float(obj.i_stop_a)
                except Exception:
                    pass
            rec["rated_a"] = _pos(getattr(obj, "rated_i_a", None)) or _pos(spec.get("rated_i_a"))
        records.append(rec)
    return records


def device_time(rec, current_a, oc_eval):
    """(trips, time s, stage) of a device at a current [A]; stage is "I>>", "I>", "IDMT" or "fuse"."""
    if current_a is None or not math.isfinite(current_a) or current_a <= 0:
        return False, None, None
    if rec["kind"] == FUSE_KIND:
        curve = rec.get("fuse_curve")
        if curve is None:
            return False, None, None
        if current_a < rec["fuse_start_a"]:
            return False, None, None
        if current_a > rec["fuse_stop_a"]:
            # Beyond the last point of the published curve the fuse is current limiting: it
            # clears in at most the curve's shortest time (pandapower returned 0 s here).
            return True, fuse_min_time(rec), "fuse"
        try:
            t = float(np.asarray(curve(current_a)).flatten()[0])
        except Exception:
            return False, None, None
        return (True, max(t, 0.0), "fuse") if math.isfinite(t) else (False, None, None)
    if rec["kind"] in OC_KINDS:
        tripped, t, detail = oc_eval(rec["spec"], rec["subtype"], current_a)
        if not tripped or t is None or not math.isfinite(float(t)):
            return False, None, None
        return True, float(t), (detail or {}).get("element")
    return False, None, None


def fuse_min_time(rec):
    """Shortest time on a fuse's curve (s): its time at the curve's last current point."""
    curve = rec.get("fuse_curve")
    try:
        t = float(np.asarray(curve(rec["fuse_stop_a"])).flatten()[0])
    except Exception:
        return 0.004
    return t if math.isfinite(t) and t > 0 else 0.004


def lowest_pickup_a(rec):
    """Smallest current at which a device operates (A), or None."""
    if rec["kind"] == FUSE_KIND:
        return rec.get("fuse_start_a")
    if rec["kind"] in OC_KINDS:
        spec, sub = rec["spec"], rec["subtype"]
        values = []
        if sub in ("IDMT", "IDTOC"):
            values.append(_pos(spec.get("I_s_a")) or (_pos(spec.get("I_g_a")) if sub == "IDMT" else None))
        if sub in ("DTOC", "IDTOC"):
            values += [_pos(spec.get("I_g_a")), _pos(spec.get("I_gg_a"))]
        values = [v for v in values if v]
        return min(values) if values else None
    return None


# --------------------------------------------------------------------- three-phase fault currents

def _branch_side_current_ka(net_sc, key, bus, fault_bus):
    """Current [kA] of a branch at its end at ``bus`` for the fault at ``fault_bus`` (return_all_currents)."""
    table, element = key
    try:
        if table == "line":
            res = net_sc.res_line_sc
            row = net_sc.line.loc[element]
            end = "from" if int(row["from_bus"]) == bus else "to"
            col = f"ikss_{end}_ka" if f"ikss_{end}_ka" in res.columns else "ikss_ka"
        elif table == "trafo":
            res = net_sc.res_trafo_sc
            row = net_sc.trafo.loc[element]
            col = "ikss_hv_ka" if int(row["hv_bus"]) == bus else "ikss_lv_ka"
        elif table == "trafo3w":
            res = net_sc.res_trafo3w_sc
            row = net_sc.trafo3w.loc[element]
            side = next((s for s in ("hv", "mv", "lv") if int(row[f"{s}_bus"]) == bus), "hv")
            col = f"ikss_{side}_ka"
        else:
            return None
        value = res.at[(element, int(fault_bus)), col]
        value = float(value)
        return abs(value) if math.isfinite(value) else None
    except Exception:
        return None


class FaultCurrents:
    """Maximum three-phase fault at every bus, with the current of every branch for each fault."""

    def __init__(self, net, buses=None):
        import pandapower.shortcircuit as sc
        self.net = deepcopy(net)
        for table in ("protection", "characteristic"):
            if hasattr(self.net, table):
                try:
                    self.net[table] = self.net[table].iloc[0:0]
                except Exception:
                    pass
        all_buses = sorted(int(b) for b in (buses if buses is not None else self.net.bus.index)
                           if int(b) in self.net.bus.index)
        self.ok = False
        self.error = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                sc.calc_sc(self.net, bus=all_buses, branch_results=True, return_all_currents=True,
                           fault="3ph", case="max")
            self.ok = True
        except Exception as e:  # reported by the callers as a note
            self.error = str(e)

    def bus_ka(self, bus):
        try:
            v = float(self.net.res_bus_sc.at[int(bus), "ikss_ka"])
            return v if math.isfinite(v) else None
        except Exception:
            return None

    def device_ka(self, net, rec, fault_bus, through):
        """Current [kA] through a device for the fault at ``fault_bus``.

        ``through``: the device is on the path to the fault (its branch carries the fault current);
        otherwise the device is a feeder at the faulted bus and the fault just beyond it draws the
        whole bus fault current.
        """
        if not self.ok:
            return None
        if not through:
            return self.bus_ka(fault_bus)
        key, bus = device_branch(net, rec["sw_idx"])
        if key[0] == "bus_switch":
            return self.bus_ka(fault_bus)
        return _branch_side_current_ka(self.net, key, bus, fault_bus)


def grading_buses(net, switch_indices):
    """Buses whose three-phase faults the automatic settings and pair checks need."""
    buses = set()
    for sw_idx in switch_indices:
        try:
            sw = net.switch.loc[int(sw_idx)]
        except Exception:
            continue
        buses.add(int(sw["bus"]))
        et, element = str(sw["et"]), int(sw["element"])
        try:
            if et == "t":
                row = net.trafo.loc[element]
                buses.update((int(row["hv_bus"]), int(row["lv_bus"])))
            elif et == "t3":
                row = net.trafo3w.loc[element]
                buses.update((int(row["hv_bus"]), int(row["mv_bus"]), int(row["lv_bus"])))
            elif et == "l":
                row = net.line.loc[element]
                buses.update((int(row["from_bus"]), int(row["to_bus"])))
        except Exception:
            continue
    return buses


def faces_source(net, parent, sw_idx):
    """True for a device at the far end of its branch from the source (an incomer, or the load end of a line)."""
    key, bus = device_branch(net, sw_idx)
    steps = path_to(parent, bus)
    return bool(steps) and steps[-1][1] == key


def auto_pickups(net, specs, resolve_sw_idx, currents, inrush_multiple, split_line):
    """Pickup currents of the relays whose Switch dialog says "Auto".

    Rated current In of the protected line (max_i_ka x parallel x df) or transformer side:
    I> = In x overload factor x CT factor, I_s (inverse stage) = 1.2 In. The instantaneous
    stage I>> of a feeder relay covers its line up to 95 % of the length (three-phase maximum
    fault current there x safety factor); on a transformer it stays above both the
    through-fault current for a fault on the other side (x 1.2) and the inrush current.
    A device at the far end of its branch (an incomer) gets no I>>. Returns notes.
    """
    import pandapower.shortcircuit as sc
    notes = []
    parent = source_tree(net)
    for sw_id, spec in specs.items():
        if spec.get("protection_type") != "ocr" or spec.get("pickup_mode") == "manual":
            continue
        sw_idx = resolve_sw_idx(net, sw_id)
        if sw_idx is None:
            continue
        name = spec.get("user_friendly_name") or sw_id
        rating = side_rating_a(net, sw_idx)
        if not rating:
            notes.append(f"{name}: automatic pickups need the rated current of the protected element; "
                         f"enter the pickups by hand (Switch dialog, Pickup current mode Manual).")
            continue
        sub = str(spec.get("oc_relay_type") or "DTOC").upper()
        overload = float(spec.get("overload_factor") or 1.25)
        ct = float(spec.get("ct_current_factor") or 1.2)
        safety = float(spec.get("safety_factor") or 1.0)
        values = {}
        if sub in ("IDMT", "IDTOC"):
            values["I_s_a"] = 1.2 * rating
        if sub in ("DTOC", "IDTOC"):
            values["I_g_a"] = rating * overload * ct
            key, bus = device_branch(net, sw_idx)
            i_gg = 0.0
            if not faces_source(net, parent, sw_idx):
                if key[0] == "line":
                    try:
                        net_split, fault_bus = split_line(net, key[1], 0.95)
                        if int(net.line.at[key[1], "from_bus"]) != bus:
                            net_split, fault_bus = split_line(net, key[1], 0.05)
                        for table in ("protection", "characteristic"):
                            if hasattr(net_split, table):
                                net_split[table] = net_split[table].iloc[0:0]
                        with contextlib.redirect_stdout(io.StringIO()):
                            sc.calc_sc(net_split, bus=fault_bus, branch_results=True, fault="3ph", case="max")
                        i_gg = float(net_split.res_bus_sc.at[fault_bus, "ikss_ka"]) * 1000.0 * safety
                    except Exception as e:
                        notes.append(f"{name}: the fault current at 95 % of the line could not be calculated "
                                     f"({e}); I>> is off.")
                elif key[0] in ("trafo", "trafo3w"):
                    table = net.trafo if key[0] == "trafo" else net.trafo3w
                    sides = ("hv", "lv") if key[0] == "trafo" else ("hv", "mv", "lv")
                    others = [int(table.at[key[1], f"{s}_bus"]) for s in sides
                              if int(table.at[key[1], f"{s}_bus"]) != bus]
                    through = [_branch_side_current_ka(currents.net, key, bus, b) for b in others] if currents.ok else []
                    through = [t for t in through if t]
                    if through:
                        i_gg = max(1.2 * max(through) * 1000.0 * max(safety, 1.0), 1.1 * inrush_multiple * rating)
            values["I_gg_a"] = i_gg
        spec.update(values)
        spec["pickups_auto"] = True
        shown = ", ".join(f"{k[:-2].replace('_', '')} = {v:.0f} A" if v else f"{k[:-2].replace('_', '')} off"
                          for k, v in values.items())
        notes.append(f"{name}: automatic pickups {shown} (In = {rating:.0f} A).")
    return notes


# --------------------------------------------------------------------------- protection tree

def protection_tree(net, records):
    """Upstream device (parent) of every device, from the source tree.

    A device's grading fault is at its own bus: for a feeder relay it equals a fault just
    beyond the relay, for an incomer (the far end of its branch) a fault on its busbar. Its
    ancestors are the devices on the path to that bus (an incomer is on that path itself).
    Returns {sw_idx: info} with keys parent (sw_idx or None), through (bool), depth.
    """
    parent_tree = source_tree(net)
    by_sw = {r["sw_idx"]: r for r in records}
    tree = {}
    for rec in records:
        key, bus = device_branch(net, rec["sw_idx"])
        steps = path_to(parent_tree, bus)
        if steps is None:
            tree[rec["sw_idx"]] = {"parent": None, "through": False, "depth": None, "supplied": False}
            continue
        own = position_on_path(steps, key, bus)
        ancestors = []
        for other in records:
            if other["sw_idx"] == rec["sw_idx"]:
                continue
            okey, obus = device_branch(net, other["sw_idx"])
            pos = position_on_path(steps, okey, obus)
            if pos is None:
                continue
            if own is not None and pos >= own:
                continue
            ancestors.append((pos, other["sw_idx"]))
        # Only overcurrent devices and fuses grade against each other; the nearest one is the parent.
        graded = [(p, s) for p, s in ancestors if by_sw[s]["kind"] in OC_KINDS + (FUSE_KIND,)]
        parent = max(graded)[1] if graded else None
        tree[rec["sw_idx"]] = {"parent": parent, "through": own is not None, "depth": len(steps) * 2 + (own or 0),
                               "supplied": True}
    return tree


def _scales(i_d_max, i_u_max, rec_d, rec_u, n=60):
    """Fault-current scale factors (1 = the maximum) where both devices may operate."""
    lo = 0.0
    pick_d, pick_u = lowest_pickup_a(rec_d), lowest_pickup_a(rec_u)
    if pick_d:
        lo = max(lo, pick_d / i_d_max)
    if pick_u:
        lo = max(lo, pick_u / i_u_max)
    lo = max(lo, 1e-4)
    if lo >= 1.0:
        return []
    scales = list(np.logspace(math.log10(lo * 1.0001), 0.0, n))
    for rec, i_max in ((rec_d, i_d_max), (rec_u, i_u_max)):
        spec = rec.get("spec") or {}
        for key in ("I_s_a", "I_g_a", "I_gg_a"):
            p = _pos(spec.get(key)) if rec["kind"] in OC_KINDS else None
            if p:
                for f in (0.999, 1.001):
                    s = p * f / i_max
                    if lo < s <= 1.0:
                        scales.append(s)
    return sorted(set(scales))


def _round_up(value, step):
    return math.ceil(value / step - 1e-9) * step


def margin_for(rec_d, margins):
    """Grading margin needed above a device: ``margins`` = (relay margin, fuse margin)."""
    return margins[1] if rec_d["kind"] == FUSE_KIND else margins[0]


def required_settings(rec_u, pairs, margins, oc_eval, iec_k_alpha, ieee_curves):
    """Settings of an upstream relay that keep the grading margin over every device below it.

    ``pairs``: [(rec_d, scales, i_d_max_a, i_u_max_a)]. Returns {"t_g": s, "tms": x, "conflicts": [...]}
    with only the settings that had a requirement. A conflict is an instantaneous stage (kind "I>>")
    or a definite-time pickup (kind "I>") that operates for fault currents the device below needs
    longer than DT_MAX_S to clear: raising the pickup above ``current_a`` fixes it.
    """
    spec, sub = rec_u["spec"], rec_u["subtype"]
    curve = str(spec.get("curve_type") or "standard_inverse").lower()
    req_tms, conflicts, dt_needs = None, [], []
    for rec_d, scales, i_d_max, i_u_max in pairs:
        t_margin = margin_for(rec_d, margins)
        for s in scales:
            ok_d, t_d, _ = device_time(rec_d, s * i_d_max, oc_eval)
            if not ok_d:
                continue
            need = t_d + t_margin
            i_u = s * i_u_max
            ok_u, t_u, stage = device_time(rec_u, i_u, oc_eval)
            if not ok_u:
                continue
            if stage == "I>>":
                if t_u < need - 1e-6:
                    conflicts.append({"kind": "I>>", "downstream": rec_d["name"], "current_a": i_u})
            elif stage == "I>":
                dt_needs.append((i_u, need, rec_d["name"]))
            elif stage == "IDMT":
                pickup = _pos(spec.get("I_s_a")) or _pos(spec.get("I_g_a"))
                if not pickup or i_u <= pickup:
                    continue
                m = i_u / pickup
                if curve in ieee_curves:
                    a, b, p = ieee_curves[curve]
                    unit = a / (m ** p - 1.0) + b
                    t_add = 0.0
                else:
                    k, alpha = iec_k_alpha(curve)
                    unit = k / (m ** alpha - 1.0)
                    t_add = float(spec.get("t_grade") or 0.0)
                if unit > 0:
                    req_tms = max(req_tms or 0.0, (need - t_add) / unit)
    # One I>> conflict per device below: the largest current where the stage operates too early.
    # Raising I>> to 1.2 x that current keeps the usual 20 % margin above it.
    worst_gg = {}
    for c in conflicts:
        if c["kind"] == "I>>" and c["current_a"] > worst_gg.get(c["downstream"], {"current_a": 0})["current_a"]:
            worst_gg[c["downstream"]] = c
    conflicts = [{"kind": "I>>", "downstream": d, "current_a": _round_up(c["current_a"] * 1.2, _pickup_step(c["current_a"] * 1.2))}
                 for d, c in worst_gg.items()]
    req_tg = None
    if dt_needs:
        too_slow = [(i, n, d) for i, n, d in dt_needs if n > DT_MAX_S]
        if too_slow:
            i_limit = max(i for i, _, _ in too_slow)
            conflicts.append({"kind": "I>", "downstream": too_slow[0][2], "current_a": i_limit * 1.05})
            dt_needs = [(i, n, d) for i, n, d in dt_needs if i > i_limit]
        if dt_needs:
            req_tg = max(n for _, n, _ in dt_needs)
    out = {"conflicts": conflicts}
    if req_tg is not None:
        out["t_g"] = round(_round_up(req_tg, TIME_STEP), 3)
    if req_tms is not None:
        out["tms"] = round(max(TMS_MIN, _round_up(req_tms, TMS_STEP)), 3)
    return out


def _pair_inputs(net, rec_d, rec_u, tree_d, currents):
    """(scales, i_d_max A, i_u_max A) for the pair, or None when the currents are unknown."""
    i_d = currents.device_ka(net, rec_d, rec_d["bus"], tree_d["through"])
    i_u = currents.device_ka(net, rec_u, rec_d["bus"], True)
    if not i_d or not i_u:
        return None
    i_d_a, i_u_a = i_d * 1000.0, i_u * 1000.0
    return _scales(i_d_a, i_u_a, rec_d, rec_u), i_d_a, i_u_a


def _pickup_step(value):
    return 1.0 if value < 100 else 5.0 if value < 1000 else 10.0


def _raise_dt_pickup(rec_u, pairs, margins, oc_eval):
    """Raise an automatic definite-time pickup I> instead of grading t> to many seconds.

    The time t> stays at the larger of the relay's own t> and the shortest time that keeps the
    margin at the maximum fault current. I> moves up to the current from which every device
    below clears within t> minus its margin. Not done when the new I> would reach I>> or lose
    sensitivity (more than 0.8 x the maximum fault current the relay sees for a fault at the
    device below). Returns (new I> A, t> s) or None.
    """
    spec = rec_u["spec"]
    i_g = _pos(spec.get("I_g_a"))
    if not i_g:
        return None

    def need(rec_d, current_a):
        ok, t_d, _ = device_time(rec_d, current_a, oc_eval)
        return t_d + margin_for(rec_d, margins) if ok else 0.0

    t_floor = max(need(rec_d, i_d_max) for rec_d, _, i_d_max, _ in pairs)
    t_target = max(_round_up(t_floor, TIME_STEP), _pos(spec.get("t_g")) or 0.0)
    new_pick = i_g
    for rec_d, scales, i_d_max, i_u_max in pairs:
        failing = [s for s in scales if s * i_u_max >= i_g * 0.999 and need(rec_d, s * i_d_max) > t_target + 1e-6]
        if not failing:
            continue
        lo, hi = max(failing), 1.0
        if lo >= hi:
            return None
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            if need(rec_d, mid * i_d_max) > t_target + 1e-6:
                lo = mid
            else:
                hi = mid
        new_pick = max(new_pick, hi * i_u_max * 1.02)
    if new_pick <= i_g * 1.0001:
        return None
    new_pick = _round_up(new_pick, _pickup_step(new_pick))
    i_gg = _pos(spec.get("I_gg_a"))
    if (i_gg and new_pick >= i_gg) or new_pick > 0.8 * min(i_u_max for _, _, _, i_u_max in pairs):
        return None
    spec["I_g_a"] = new_pick
    spec["I_g"] = new_pick / 1000.0
    spec["t_g"] = round(t_target, 3)
    return new_pick, t_target


def auto_grade(net, records, tree, currents, margins, oc_eval, iec_k_alpha, ieee_curves):
    """Automatic time grading: every relay with devices below it gets the shortest settings that
    keep the margin. Relays are processed from the bottom up. A definite-time stage with an
    automatic pickup gets a higher I> where grading its time alone would take seconds.
    Returns notes for the response."""
    notes = []
    children = {}
    for rec in records:
        parent = tree.get(rec["sw_idx"], {}).get("parent")
        if parent is not None:
            children.setdefault(parent, []).append(rec)
    order = sorted((r for r in records if r["kind"] in OC_KINDS and r["sw_idx"] in children),
                   key=lambda r: -(tree[r["sw_idx"]]["depth"] or 0))
    for rec_u in order:
        def collect_pairs():
            out = []
            for rec_d in children[rec_u["sw_idx"]]:
                inputs = _pair_inputs(net, rec_d, rec_u, tree[rec_d["sw_idx"]], currents)
                if inputs:
                    out.append((rec_d,) + inputs)
            return out

        pairs = collect_pairs()
        if not pairs:
            continue
        changed = []
        if rec_u["spec"].get("pickups_auto") and rec_u["subtype"] in ("DTOC", "IDTOC"):
            raised = _raise_dt_pickup(rec_u, pairs, margins, oc_eval)
            if raised:
                changed.append(f"I> raised to {raised[0]:.0f} A")
                pairs = collect_pairs()  # the shared current range starts at the new pickup
        req = required_settings(rec_u, pairs, margins, oc_eval, iec_k_alpha, ieee_curves)
        if "t_g" in req and rec_u["subtype"] in ("DTOC", "IDTOC"):
            rec_u["spec"]["t_g"] = req["t_g"]
            changed.append(f"t> = {req['t_g']:g} s")
        if "tms" in req and rec_u["subtype"] in ("IDMT", "IDTOC"):
            tms = min(req["tms"], TMS_MAX)
            rec_u["spec"]["tms"] = tms
            changed.append(f"TMS = {tms:g}")
            if req["tms"] > TMS_MAX:
                notes.append(f"{rec_u['name']}: grading needs TMS {req['tms']:g}, more than {TMS_MAX:g}; "
                             f"use a steeper curve or a higher pickup I_s.")
        if changed:
            below = ", ".join(r["name"] for r in children[rec_u["sw_idx"]])
            notes.append(f"{rec_u['name']}: {', '.join(changed)} (graded over {below}).")
        for c in req["conflicts"][:2]:
            notes.append(_conflict_text(rec_u["name"], c))
    return notes


def _conflict_text(name, c):
    if c["kind"] == "I>>":
        return (f"{name}: its instantaneous stage I>> operates for faults that {c['downstream']} must clear first. "
                f"Set I>> to at least {c['current_a']:.0f} A (1.2 x the largest such fault current).")
    return (f"{name}: its definite-time stage I> picks up at currents where {c['downstream']} needs more than "
            f"{DT_MAX_S:g} s. Raise I> above {c['current_a']:.0f} A (or use an inverse curve).")


def pair_checks(net, records, tree, currents, margins, oc_eval, iec_k_alpha, ieee_curves):
    """Margin of every device over the device below it, over their shared three-phase fault currents."""
    by_sw = {r["sw_idx"]: r for r in records}
    out = []
    for rec_d in records:
        info = tree.get(rec_d["sw_idx"], {})
        parent = info.get("parent")
        if parent is None or rec_d["kind"] not in OC_KINDS + (FUSE_KIND,):
            continue
        rec_u = by_sw[parent]
        inputs = _pair_inputs(net, rec_d, rec_u, info, currents)
        t_diff = margin_for(rec_d, margins)
        row = {"downstream": rec_d["name"], "downstream_switch_id": rec_d["switch_id"],
               "upstream": rec_u["name"], "upstream_switch_id": rec_u["switch_id"],
               "fault_bus_idx": rec_d["bus"], "required_margin_s": t_diff}
        if not inputs:
            row.update(status="unknown", note="The fault currents for this pair could not be calculated.")
            out.append(row)
            continue
        scales, i_d_max, i_u_max = inputs
        row.update(i_downstream_max_a=i_d_max, i_upstream_max_a=i_u_max)
        if rec_d["kind"] == FUSE_KIND and rec_u["kind"] == FUSE_KIND:
            ratio = None
            if rec_d.get("rated_a") and rec_u.get("rated_a") and rec_d.get("vn_kv") and rec_u.get("vn_kv"):
                ratio = rec_u["rated_a"] * rec_u["vn_kv"] / rec_d["vn_kv"] / rec_d["rated_a"]
            row.update(rule="fuse_ratio", ratio=ratio,
                       status="ok" if ratio is not None and ratio >= FUSE_SELECTIVITY_RATIO else "fail",
                       note=(f"Rated-current ratio {ratio:.2f} : 1 (IEC 60269 gG needs {FUSE_SELECTIVITY_RATIO:g} : 1)."
                             if ratio is not None else "Rated currents unknown."))
            out.append(row)
            continue
        worst = None
        for s in scales:
            ok_d, t_d, _ = device_time(rec_d, s * i_d_max, oc_eval)
            ok_u, t_u, _ = device_time(rec_u, s * i_u_max, oc_eval)
            if not ok_d or not ok_u:
                continue
            margin = t_u - t_d
            if worst is None or margin < worst[0]:
                worst = (margin, s * i_d_max, s * i_u_max, t_d, t_u)
        if worst is None:
            row.update(status="no_overlap",
                       note=f"{rec_u['name']} does not operate for faults that {rec_d['name']} clears "
                            f"(no backup for them).")
            out.append(row)
            continue
        margin, i_d, i_u, t_d, t_u = worst
        row.update(min_margin_s=margin, at_downstream_current_a=i_d, at_upstream_current_a=i_u,
                   t_downstream_s=t_d, t_upstream_s=t_u,
                   status="ok" if margin >= t_diff - 1e-6 else "fail")
        if row["status"] == "fail" and rec_u["kind"] in OC_KINDS:
            req = required_settings(rec_u, [(rec_d, scales, i_d_max, i_u_max)], margins, oc_eval, iec_k_alpha,
                                    ieee_curves)
            fixes = []
            for c in req["conflicts"]:
                text = f"{c['kind']} ≥ {c['current_a']:.0f} A" if c["kind"] == "I>>" else f"{c['kind']} above {c['current_a']:.0f} A"
                if text not in fixes:
                    fixes.append(text)
            spec_u = rec_u["spec"]
            if "tms" in req and rec_u["subtype"] in ("IDMT", "IDTOC") and req["tms"] > (_pos(spec_u.get("tms")) or 0) + 1e-6:
                fixes.append(f"TMS ≥ {req['tms']:g}")
            if "t_g" in req and rec_u["subtype"] in ("DTOC", "IDTOC") and req["t_g"] > (_pos(spec_u.get("t_g")) or 0) + 1e-6:
                fixes.append(f"t> ≥ {req['t_g']:g} s")
            if fixes:
                row["suggestion"] = f"{rec_u['name']}: " + ", ".join(fixes)
        out.append(row)
    return out


# ----------------------------------------------------------------------------- equipment

def _cable_class(row):
    try:
        endtemp = float(row.get("endtemp_degree"))
    except (TypeError, ValueError):
        endtemp = 250.0
    return "xlpe" if not math.isfinite(endtemp) or endtemp >= 200 else "pvc"


def cable_withstand(net, line_idx):
    """{i_th_1s_a, insulation} of a cable from its conductor resistance, or None (overhead line)."""
    try:
        row = net.line.loc[int(line_idx)]
    except Exception:
        return None
    if str(row.get("type", "cs")).lower() not in ("cs", "cable", "nan", "none"):
        return None
    r = _pos(row.get("r_ohm_per_km"))
    if not r:
        return None
    insulation = _cable_class(row)
    i_th = CABLE_K_RHO[insulation] / r * float(row.get("parallel", 1) or 1)
    return {"i_th_1s_a": i_th, "insulation": insulation}


def trafo_withstand(net, trafo_idx):
    """{in_hv_a, isc_hv_a} of a two-winding transformer (IEC 60076-5, system impedance neglected)."""
    try:
        row = net.trafo.loc[int(trafo_idx)]
        par = float(row.get("parallel", 1) or 1)
        in_hv = float(row["sn_mva"]) * par / (math.sqrt(3.0) * float(row["vn_hv_kv"])) * 1000.0
        vk = _pos(row.get("vk_percent"))
        if not vk:
            return None
        return {"in_hv_a": in_hv, "isc_hv_a": in_hv * 100.0 / vk, "vn_hv_kv": float(row["vn_hv_kv"]),
                "vn_lv_kv": float(row["vn_lv_kv"])}
    except Exception:
        return None


def withstand_time(kind, data, current_a):
    """Seconds the equipment withstands ``current_a`` (A, on the transformer HV side), or None."""
    if not current_a or current_a <= 0:
        return None
    if kind == "cable":
        return (data["i_th_1s_a"] / current_a) ** 2
    if kind == "trafo":
        if current_a < 2.0 * data["in_hv_a"]:
            return None  # overload range, not a short circuit
        return TRAFO_WITHSTAND_S * (data["isc_hv_a"] / current_a) ** 2
    return None


def equipment_curves(net, records, inrush_multiple):
    """Damage curves and inrush points of the lines and transformers that carry a protection device.

    ``device`` is the first device found on the element (the chart draws the curve in its colour)."""
    out = []
    seen = set()
    for rec in records:
        key, bus = device_branch(net, rec["sw_idx"])
        if key in seen:
            continue
        seen.add(key)
        table, element = key
        if table == "line":
            data = cable_withstand(net, element)
            if not data:
                continue
            name = _element_name(net, "line", element)
            i_th = data["i_th_1s_a"]
            times = list(np.logspace(math.log10(0.01), math.log10(100.0), 40))
            out.append({"kind": "cable", "name": name, "element": int(element), "vn_kv": bus_vn_kv(net, bus),
                        "device": rec["name"],
                        "i_th_1s_a": i_th, "insulation": data["insulation"],
                        "rating_a": side_rating_a(net, rec["sw_idx"]),
                        "damage": {"i_a": [i_th / math.sqrt(t) for t in times][::-1], "t_s": times[::-1]}})
        elif table == "trafo":
            data = trafo_withstand(net, element)
            if not data:
                continue
            name = _element_name(net, "trafo", element)
            isc = data["isc_hv_a"]
            currents = list(np.logspace(math.log10(2.0 * data["in_hv_a"]), math.log10(isc), 30))
            out.append({"kind": "transformer", "name": name, "element": int(element), "vn_kv": data["vn_hv_kv"],
                        "device": rec["name"],
                        "in_a": data["in_hv_a"], "isc_a": isc, "withstand_s": TRAFO_WITHSTAND_S,
                        "damage": {"i_a": currents,
                                   "t_s": [TRAFO_WITHSTAND_S * (isc / i) ** 2 for i in currents]},
                        "inrush": {"i_a": inrush_multiple * data["in_hv_a"], "t_s": INRUSH_TIME_S,
                                   "multiple": inrush_multiple}})
    return out


def _element_name(net, table, element):
    try:
        raw = net[table].at[int(element), "name"]
    except Exception:
        return f"{table} {element}"
    names = getattr(net, "user_friendly_names", None) or {}
    label = names.get(str(raw)) if raw is not None and not (isinstance(raw, float) and math.isnan(raw)) else None
    return str(label or raw or f"{table} {element}")


# ------------------------------------------------------------------------------- device checks

def load_currents(net):
    """Current [A] at every line or transformer switch in a load flow of the network as drawn.

    Returns {} when the load flow does not converge (the load check is then skipped).
    """
    import pandapower as pp
    n = deepcopy(net)
    for table in ("protection", "characteristic"):
        if hasattr(n, table):
            try:
                n[table] = n[table].iloc[0:0]
            except Exception:
                pass
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            pp.runpp(n)
    except Exception:
        return {}
    out = {}
    for sw_idx, sw in n.switch.iterrows():
        et, element, bus = str(sw["et"]), int(sw["element"]), int(sw["bus"])
        try:
            if et == "l":
                end = "from" if int(n.line.at[element, "from_bus"]) == bus else "to"
                i_ka = n.res_line.at[element, f"i_{end}_ka"]
            elif et == "t":
                side = "hv" if int(n.trafo.at[element, "hv_bus"]) == bus else "lv"
                i_ka = n.res_trafo.at[element, f"i_{side}_ka"]
            elif et == "t3":
                side = next((x for x in ("hv", "mv", "lv") if int(n.trafo3w.at[element, f"{x}_bus"]) == bus), "hv")
                i_ka = n.res_trafo3w.at[element, f"i_{side}_ka"]
            else:
                continue
            i_ka = float(i_ka)
        except Exception:
            continue
        if math.isfinite(i_ka):
            out[int(sw_idx)] = abs(i_ka) * 1000.0
    return out


def device_checks(net, records, inrush_multiple, oc_eval, load_a=None):
    """Settings problems that do not depend on a fault: pickup under the load current, a fuse larger
    than its cable, tripping on transformer inrush, transformer through-fault withstand, no pickup."""
    issues = []
    load_a = load_a or {}
    for rec in records:
        key, bus = device_branch(net, rec["sw_idx"])
        rating = rec.get("rating_a")
        load = load_a.get(rec["sw_idx"])
        if rec["kind"] in OC_KINDS:
            pickup = lowest_pickup_a(rec)
            if pickup is None:
                issues.append({"severity": "error", "device": rec["name"], "check": "pickup",
                               "message": f"{rec['name']} has no pickup current set, so it never trips."})
                continue
            if load and pickup < 1.1 * load:
                issues.append({"severity": "warning", "device": rec["name"], "check": "load",
                               "message": f"{rec['name']}: pickup {pickup:.0f} A is less than 1.1 × the load "
                                          f"current {load:.0f} A of the load flow; it may trip on load."})
        if rec["kind"] == FUSE_KIND and load and rec.get("rated_a") and rec["rated_a"] < load:
            issues.append({"severity": "warning", "device": rec["name"], "check": "load",
                           "message": f"{rec['name']}: fuse {rec['rated_a']:.0f} A carries {load:.0f} A in the "
                                      f"load flow, more than its rated current."})
        if rec["kind"] == FUSE_KIND and key[0] == "line":
            rated = rec.get("rated_a")
            if rated and rating and rated > rating * 1.0001:
                issues.append({"severity": "warning", "device": rec["name"], "check": "cable_overload",
                               "message": f"{rec['name']}: fuse {rated:.0f} A is larger than the cable rating "
                                          f"{rating:.0f} A (IEC 60364-4-43 asks In ≤ Iz)."})
        if key[0] == "trafo" and rec["kind"] in OC_KINDS + (FUSE_KIND,):
            data = trafo_withstand(net, key[1])
            if data and int(net.trafo.at[key[1], "hv_bus"]) == bus:
                i_inrush = inrush_multiple * data["in_hv_a"]
                ok, t, _ = device_time(rec, i_inrush, oc_eval)
                if ok and t is not None and t < INRUSH_TIME_S:
                    issues.append({"severity": "warning", "device": rec["name"], "check": "inrush",
                                   "message": f"{rec['name']} operates in {t:.3f} s at the inrush current of "
                                              f"{_element_name(net, 'trafo', key[1])} ({inrush_multiple:g} × In = "
                                              f"{i_inrush:.0f} A for {INRUSH_TIME_S:g} s); it may trip when the "
                                              f"transformer is energised."})
                isc = data["isc_hv_a"]
                ok, t, _ = device_time(rec, isc, oc_eval)
                if not ok or t is None or t > TRAFO_WITHSTAND_S:
                    when = f"in {t:.2f} s" if ok and t is not None else "not at all"
                    issues.append({"severity": "warning", "device": rec["name"], "check": "trafo_withstand",
                                   "message": f"{rec['name']} clears the through-fault current {isc:.0f} A of "
                                              f"{_element_name(net, 'trafo', key[1])} {when}; IEC 60076-5 rates "
                                              f"the transformer for {TRAFO_WITHSTAND_S:g} s."})
    return issues


# ---------------------------------------------------------------------------- scenario checks

EARTH_FAULT_KINDS = ("Earth-fault OCR",)


def _fault_current_a(net_sc, fault_bus):
    try:
        value = float(net_sc.res_bus_sc.at[fault_bus, "ikss_ka"]) * 1000.0
    except Exception:
        return None
    return value if math.isfinite(value) else None


def assess_scenario(net_sc, fault_bus, trips, records, margins, fault_label, fault_type="3ph"):
    """Coordination of one fault: who clears it, the margins along the path, equipment withstand.

    A fault on a source busbar (external grid or generator bus, no device above it) is outside
    the study: status "source", an info note. A single-phase fault that no phase overcurrent
    device sees, with no earth-fault relay on the path, is a warning about earthing, not an
    error: in an isolated or compensated network the earth-fault current is only the
    capacitive current (status "earth_fault_low")."""
    parent = source_tree(net_sc)
    steps = path_to(parent, fault_bus)
    trip_by_sw = {}
    for t in trips:
        if t.get("switch_idx") is not None:
            trip_by_sw[int(t["switch_idx"])] = t
    rec_by_sw = {r["sw_idx"]: r for r in records}
    out = {"fault": fault_label, "issues": [], "path": [], "pairs": []}
    if steps is None:
        out.update(status="not_supplied")
        out["issues"].append({"severity": "warning", "message": f"{fault_label}: the fault bus is not supplied."})
        return out

    chain = []
    for rec in records:
        key, bus = device_branch(net_sc, rec["sw_idx"])
        pos = position_on_path(steps, key, bus)
        if pos is None:
            continue
        t = trip_by_sw.get(rec["sw_idx"], {})
        tripped = bool(t.get("tripped")) and t.get("t_trip_s") is not None
        chain.append({"pos": pos, "name": rec["name"], "switch_id": rec["switch_id"], "sw_idx": rec["sw_idx"],
                      "kind": rec["kind"], "tripped": tripped,
                      "t_s": float(t["t_trip_s"]) if tripped else None,
                      "current_ka": t.get("ikss_ka"), "rated_a": rec.get("rated_a"), "vn_kv": rec.get("vn_kv")})
    chain.sort(key=lambda c: -c["pos"])
    out["path"] = [{k: v for k, v in c.items() if k != "pos"} for c in chain]

    # Devices that trip although the fault current does not flow from the source through them.
    fault_adjacent = set()
    for _, key, _ in steps[-1:]:
        fault_adjacent.add(key)
    for sw_idx, t in trip_by_sw.items():
        if not t.get("tripped") or t.get("t_trip_s") is None or sw_idx in {c["sw_idx"] for c in chain}:
            continue
        if not t.get("ikss_ka") or float(t.get("ikss_ka") or 0) <= 0:
            continue
        key, bus = device_branch(net_sc, sw_idx)
        if key in fault_adjacent or _touches(net_sc, key, fault_bus):
            continue
        rec = rec_by_sw.get(sw_idx)
        name = rec["name"] if rec else str(sw_idx)
        out["issues"].append({"severity": "warning", "check": "off_path",
                              "message": f"{name} trips in {float(t['t_trip_s']):.3f} s although it is not between "
                                         f"the source and the fault (current {float(t['ikss_ka']) * 1000:.0f} A fed "
                                         f"back from below it)."})

    tripped = [c for c in chain if c["tripped"]]
    if not chain and int(fault_bus) in source_buses(net_sc):
        out.update(status="source", t_clear_s=None)
        out["issues"].append({"severity": "info", "check": "source_bus",
                              "message": f"{fault_label}: a fault on the source busbar is cleared by the grid's own "
                                         f"protection, outside this study."})
        return out
    if not chain:
        out.update(status="unprotected", t_clear_s=None)
        out["issues"].append({"severity": "error", "check": "not_cleared",
                              "message": f"{fault_label}: no protection device between the source and the fault."})
        return out
    if not tripped and fault_type == "1ph" and not any(c["kind"] in EARTH_FAULT_KINDS for c in chain):
        i_f = _fault_current_a(net_sc, fault_bus)
        out.update(status="earth_fault_low", t_clear_s=None, fault_current_a=i_f)
        amount = f"only {i_f:.0f} A" if i_f is not None else "too small"
        out["issues"].append({"severity": "warning", "check": "earth_fault",
                              "message": f"{fault_label}: the earth-fault current is {amount}, below the pickup of "
                                         f"{', '.join(c['name'] for c in chain)}. The network is not solidly earthed "
                                         f"here; detect earth faults with earth-fault relays (Switch dialog, "
                                         f"Protection type Earth fault)."})
        return out
    if not tripped:
        out.update(status="not_cleared", t_clear_s=None)
        out["issues"].append({"severity": "error", "check": "not_cleared",
                              "message": f"{fault_label}: not cleared. None of {', '.join(c['name'] for c in chain)} "
                                         f"operates at this fault current."})
        return out

    primary = tripped[0]
    fastest = min(tripped, key=lambda c: c["t_s"])
    out.update(status="ok", primary=primary["name"], t_primary_s=primary["t_s"], cleared_by=fastest["name"],
               t_clear_s=fastest["t_s"],
               backup=tripped[1]["name"] if len(tripped) > 1 else None,
               t_backup_s=tripped[1]["t_s"] if len(tripped) > 1 else None)
    if chain[0] is not primary:
        out["issues"].append({"severity": "info", "check": "sensitivity",
                              "message": f"{fault_label}: {chain[0]['name']}, the device nearest the fault, does not "
                                         f"operate; {primary['name']} clears it."})
    for down, up in zip(tripped, tripped[1:]):
        t_diff = margins[1] if down["kind"] == FUSE_KIND else margins[0]
        pair = {"downstream": down["name"], "upstream": up["name"], "t_downstream_s": down["t_s"],
                "t_upstream_s": up["t_s"], "margin_s": up["t_s"] - down["t_s"], "required_margin_s": t_diff}
        if down["kind"] == FUSE_KIND and up["kind"] == FUSE_KIND and down.get("rated_a") and up.get("rated_a") \
                and down.get("vn_kv") and up.get("vn_kv"):
            ratio = up["rated_a"] * up["vn_kv"] / down["vn_kv"] / down["rated_a"]
            pair.update(rule="fuse_ratio", ratio=ratio,
                        ok=ratio >= FUSE_SELECTIVITY_RATIO and up["t_s"] >= down["t_s"])
        else:
            pair["ok"] = pair["margin_s"] >= t_diff - 1e-6
        out["pairs"].append(pair)
        if not pair["ok"]:
            if pair["margin_s"] < 0:
                text = (f"{up['name']} ({up['t_s']:.3f} s) trips before {down['name']} ({down['t_s']:.3f} s), "
                        f"so it disconnects more than the faulted part")
            elif pair.get("rule") == "fuse_ratio":
                text = (f"fuses {down['name']} and {up['name']} have a rated-current ratio of {pair['ratio']:.2f} : 1, "
                        f"below {FUSE_SELECTIVITY_RATIO:g} : 1")
            else:
                text = (f"{up['name']} trips only {pair['margin_s']:.3f} s after {down['name']} "
                        f"(margin {t_diff:g} s needed)")
            out["issues"].append({"severity": "error", "check": "margin", "message": f"{fault_label}: {text}."})
    if fastest is not primary:
        out["status"] = "miscoordinated"
    elif any(not p["ok"] for p in out["pairs"]):
        out["status"] = "margin"
    if len(tripped) == 1:
        out["issues"].append({"severity": "info", "check": "backup",
                              "message": f"{fault_label}: no backup operates if {primary['name']} fails."})

    # Equipment that carries the fault current until the fault is cleared.
    out["equipment"] = _equipment_for_fault(net_sc, steps, out["t_clear_s"], out.get("t_backup_s"), fault_label,
                                            out["issues"])
    if any(i["severity"] == "error" and i.get("check") == "withstand" for i in out["issues"]) \
            and out["status"] == "ok":
        out["status"] = "equipment"
    return out


def _touches(net, key, bus):
    table, element = key
    try:
        if table == "line":
            r = net.line.loc[element]
            return bus in (int(r["from_bus"]), int(r["to_bus"]))
        if table == "trafo":
            r = net.trafo.loc[element]
            return bus in (int(r["hv_bus"]), int(r["lv_bus"]))
        if table == "trafo3w":
            r = net.trafo3w.loc[element]
            return bus in (int(r["hv_bus"]), int(r["mv_bus"]), int(r["lv_bus"]))
        if table == "bus_switch":
            r = net.switch.loc[element]
            return bus in (int(r["bus"]), int(r["element"]))
    except Exception:
        return False
    return False


def _equipment_for_fault(net_sc, steps, t_clear, t_backup, fault_label, issues):
    rows = []
    best = {}
    for _, key, _ in steps:
        table, element = key
        if table == "line":
            data = cable_withstand(net_sc, element)
            if not data:
                continue
            try:
                i_ka = float(net_sc.res_line_sc.at[element, "ikss_ka"])
            except Exception:
                continue
            name = _element_name(net_sc, "line", element)
            row = {"kind": "cable", "name": name, "current_a": i_ka * 1000.0,
                   "withstand_s": withstand_time("cable", data, i_ka * 1000.0), "i_th_1s_a": data["i_th_1s_a"]}
        elif table == "trafo":
            data = trafo_withstand(net_sc, element)
            if not data:
                continue
            try:
                i_ka = float(net_sc.res_trafo_sc.at[element, "ikss_hv_ka"])
            except Exception:
                continue
            name = _element_name(net_sc, "trafo", element)
            row = {"kind": "transformer", "name": name, "current_a": i_ka * 1000.0,
                   "withstand_s": withstand_time("trafo", data, i_ka * 1000.0), "isc_a": data["isc_hv_a"]}
        else:
            continue
        if not math.isfinite(row["current_a"]) or row["current_a"] <= 0:
            continue
        prev = best.get(row["name"])
        if prev is None or row["current_a"] > prev["current_a"]:
            best[row["name"]] = row
    for row in best.values():
        w = row["withstand_s"]
        row["ok"] = w is None or t_clear is None or t_clear <= w
        row["backup_ok"] = w is None or t_backup is None or t_backup <= w
        rows.append(row)
        if w is None:
            continue
        what = "cable" if row["kind"] == "cable" else "transformer"
        # "cable Cable MCC-1" reads badly: name the kind only when the element's name does not
        what = "" if row["name"].lower().startswith(what) else what + " "
        if not row["ok"]:
            issues.append({"severity": "error", "check": "withstand",
                           "message": f"{fault_label}: {what}{row['name']} carries {row['current_a']:.0f} A and "
                                      f"withstands {w:.2f} s, but the fault is cleared in {t_clear:.2f} s."})
        elif not row["backup_ok"]:
            issues.append({"severity": "warning", "check": "withstand_backup",
                           "message": f"{fault_label}: if the first device fails, the backup clears in "
                                      f"{t_backup:.2f} s; {what}{row['name']} withstands {w:.2f} s at "
                                      f"{row['current_a']:.0f} A."})
    return rows


# --------------------------------------------------------------------------------- verdict

def verdict(scenario_assessments, pairs, device_issues):
    """Overall result: "pass", "warnings" or "fail" with counts."""
    errors = sum(1 for a in scenario_assessments for i in a.get("issues", []) if i.get("severity") == "error")
    errors += sum(1 for p in pairs if p.get("status") == "fail")
    errors += sum(1 for i in device_issues if i.get("severity") == "error")
    warnings = sum(1 for a in scenario_assessments for i in a.get("issues", []) if i.get("severity") == "warning")
    warnings += sum(1 for i in device_issues if i.get("severity") == "warning")
    status = "fail" if errors else ("warnings" if warnings else "pass")
    studied = [a for a in scenario_assessments if a.get("status") != "source"]
    return {"status": status, "n_errors": errors, "n_warnings": warnings,
            "n_faults": len(studied),
            "n_cleared": sum(1 for a in studied if a.get("t_clear_s") is not None),
            "n_pairs": len(pairs), "n_pairs_ok": sum(1 for p in pairs if p.get("status") == "ok")}
