"""On-load tap changer and generator reactive limits in one Load Flow.

A user's 380/18 kV step-up transformer (OLTC on the HV side, tap 6 of 1..21, holding the
18 kV bus between 0.99 and 1.01 pu) feeds a 120 MW generator that holds 1.00 pu with
Q between -118 and +150 Mvar; the 380 kV grid sits at 1.07 pu. With "Enforce Q Limits"
and the two-winding tap changer ticked, the generator absorbed -343.7 Mvar and the tap
never moved: the Load Flow request never carried the generator's Min/Max Reactive Power,
so there was no limit to enforce and the generator held 1.00 pu inside the OLTC band.

With the limits in the request the generator stops at -118 Mvar, the 18 kV voltage rises
above the band, the OLTC steps up until the generator can hold 1.00 pu again (tap 13,
-112 Mvar). A generator left on its limit is flagged in the result (q_limit), because it
no longer holds its voltage setpoint.

Run with ``python samples/test_oltc_gen_q_limits.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402

CLIENT = app.app.test_client()
Q_MIN, Q_MAX = -118.0, 150.0


def payload(grid_vm=1.07, enforce=True, tap_control=True, limits=True, control_side="lv",
            ext_grid_model=None):
    settings = {"typ": "PowerFlowPandaPower Parameters", "frequency": "50", "algorithm": "nr",
                "calculate_voltage_angles": "auto", "initialization": "auto", "exportPython": False,
                "enforce_q_lims": enforce, "max_iteration": "100", "tolerance_mva": "1e-6",
                "run_control": tap_control, "run_control_trafo2w": tap_control,
                "run_control_trafo3w": False, "run_control_shunt": False,
                "user_email": "test@example.com"}
    if ext_grid_model:
        settings["ext_grid_model"] = ext_grid_model
    generator = {"typ": "Generator", "name": "mxCell_gen", "id": "gen", "bus": "mxCell_b18",
                 "userFriendlyName": "Generator", "p_mw": "120", "vm_pu": "1", "sn_mva": "288",
                 "scaling": "1", "vn_kv": "18", "xdss_pu": "0.2", "rdss_ohm": "0", "cos_phi": "0.85",
                 "pg_percent": "0", "power_station_trafo": "0", "in_service": "true"}
    if limits:
        generator.update(min_q_mvar=str(Q_MIN), max_q_mvar=str(Q_MAX))
    elements = [
        {"typ": "Bus0", "name": "mxCell_b380", "id": "b380", "vn_kv": "380", "userFriendlyName": "Bus 380kV"},
        {"typ": "Bus1", "name": "mxCell_b18", "id": "b18", "vn_kv": "18", "userFriendlyName": "Bus 18 kV"},
        {"typ": "External Grid0", "name": "mxCell_eg", "id": "eg", "bus": "mxCell_b380",
         "vm_pu": str(grid_vm), "va_degree": "0", "s_sc_max_mva": "34000", "s_sc_min_mva": "17000",
         "rx_max": "0.04", "rx_min": "0.04", "r0x0_max": "0.1", "x0x_max": "1", "in_service": "true",
         "userFriendlyName": "External Grid"},
        {"typ": "Transformer0", "name": "mxCell_t1", "id": "t1", "userFriendlyName": "T1",
         "hv_bus": "mxCell_b380", "lv_bus": "mxCell_b18", "sn_mva": "186", "vn_hv_kv": "380",
         "vn_lv_kv": "18", "vk_percent": "7.83", "vkr_percent": "0.7", "pfe_kw": "0", "i0_percent": "0",
         "vector_group": "YNd", "shift_degree": "330", "parallel": "1", "tap_side": "hv",
         "tap_neutral": "11", "tap_min": "1", "tap_max": "21", "tap_step_percent": "1.25",
         "tap_step_degree": "0", "tap_pos": "6", "tap_changer_type": "Ratio",
         "discrete_tap_control": "true", "control_side": control_side, "vm_lower_pu": "0.99",
         "vm_upper_pu": "1.01", "in_service": "true"},
        generator,
    ]
    data = {"0": settings}
    for k, el in enumerate(elements, start=1):
        data[str(k)] = el
    return data


def post(**kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post("/", json=payload(**kw))
    assert response.status_code == 200, response.data[:300]
    out = json.loads(response.data)
    assert not out.get("error"), out.get("message") or out.get("error")
    return out


def run(**kw):
    out = post(**kw)
    gen = out["generators"][0]
    v18 = {b["name"]: float(b["vm_pu"]) for b in out["busbars"]}["mxCell_b18"]
    taps = out.get("tap_control_results") or [{}]
    return gen, v18, taps[0].get("tap_pos"), taps[0].get("tap_pos_initial")


def main() -> None:
    # The reported case: both controllers work together, the generator stays inside its limits.
    gen, v18, tap, tap0 = run()
    q = float(gen["q_mvar"])
    assert Q_MIN - 1e-3 <= q <= Q_MAX + 1e-3, q
    assert tap0 == 6 and tap == 13, (tap0, tap)
    assert abs(v18 - 1.0) < 1e-4, v18  # back on its setpoint, so not flagged
    assert "q_limit" not in gen, gen
    print(f"OLTC + Q limits OK: tap {tap0:.0f} -> {tap:.0f}, Q {q:.1f} Mvar, 18 kV {v18:.4f} pu")

    # No tap changer: the generator stops at -118 Mvar and can no longer hold 1.00 pu.
    gen, v18, _, _ = run(tap_control=False)
    assert abs(float(gen["q_mvar"]) - Q_MIN) < 1e-3, gen
    assert gen.get("q_limit") == "min" and gen.get("q_limit_mvar") == Q_MIN, gen
    assert gen.get("vm_set_pu") == 1.0 and v18 > 1.05, (gen, v18)
    print(f"Q limit without OLTC OK: Q {float(gen['q_mvar']):.1f} Mvar at its min limit, 18 kV {v18:.4f} pu")

    # Higher grid voltage: still inside the limits, the OLTC takes the rest.
    for grid_vm in (1.10, 1.15, 1.20):
        gen, v18, tap, _ = run(grid_vm=grid_vm)
        q = float(gen["q_mvar"])
        assert Q_MIN - 1e-3 <= q <= Q_MAX + 1e-3, (grid_vm, q)
        assert tap > 6, (grid_vm, tap)
    print("Higher grid voltage OK: generator Q stays inside its limits")

    # Limits not ticked, or not set (0/0 or missing): unlimited as before, never flagged.
    for kw in ({"enforce": False}, {"limits": False}):
        gen, v18, tap, _ = run(**kw)
        assert float(gen["q_mvar"]) < -300 and tap == 6 and "q_limit" not in gen, (kw, gen, tap)
    print("Unticked / unset limits OK: unlimited Q, no flag")

    # Control Side on the grid busbar: the warning says the tap may stay on the HV winding
    # and only Control Side has to move to LV (users read "tap side" and "control side" as one).
    out = post(control_side="hv")
    msgs = [w for w in out.get("warnings") or [] if "tap control does nothing" in w]
    assert len(msgs) == 1, out.get("warnings")
    assert "Control Side is HV" in msgs[0] and "Set Control Side to LV" in msgs[0], msgs[0]
    assert "Tap Side is the winding that carries the tap changer" in msgs[0], msgs[0]
    assert not [w for w in post().get("warnings") or [] if "tap control does nothing" in w]
    print("Control Side warning OK: points to Control Side LV, Tap Side can stay HV")

    # External Grid model. Ideal (default): the 380 kV busbar sits at the grid setpoint whatever
    # flows. Behind S"k max (34 000 MVA, R/X 0.04): the setpoint is the voltage behind the grid
    # impedance and the busbar moves with the exchanged power (user model ESM004).
    def bus380(out):
        return {b["name"]: float(b["vm_pu"]) for b in out["busbars"]}["mxCell_b380"]

    for grid_vm in (1.0, 1.05):
        ideal = post(grid_vm=grid_vm)
        assert abs(bus380(ideal) - grid_vm) < 1e-9, (grid_vm, bus380(ideal))
        assert "vm_source_pu" not in ideal["externalgrids"][0]
        thevenin = post(grid_vm=grid_vm, ext_grid_model="sk_max")
        names = [b["name"] for b in thevenin["busbars"]]
        assert names == [b["name"] for b in ideal["busbars"]], names  # no helper bus in the results
        assert not [i for i in thevenin.get("impedances") or [] if "grid_source" in str(i.get("name"))]
        eg = thevenin["externalgrids"][0]
        assert eg["source_model"] == "sk_max" and abs(eg["vm_source_pu"] - grid_vm) < 1e-6, eg
        v = bus380(thevenin)
        assert abs(eg["vm_bus_pu"] - v) < 1e-6, (eg, v)
        # |Z| = 380^2 / 34000 = 4.25 ohm; ~120 MW export at near-unity pf lifts the busbar a little
        p, q = float(eg["p_mw"]), float(eg["q_mvar"])
        assert p < -100, eg  # generator exports, the grid takes it
        dv_expected = (0.04 * (-p) + (-q)) / 34000.0 / (1 + 0.04 ** 2) ** 0.5  # (R*P + X*Q)/V^2, pu
        assert abs((v - grid_vm) - dv_expected) < 2e-4, (grid_vm, v, dv_expected, eg)
        gen = thevenin["generators"][0]
        assert Q_MIN - 1e-3 <= float(gen["q_mvar"]) <= Q_MAX + 1e-3, gen
        print(f"Grid model OK at {grid_vm:.2f} pu: ideal 380 kV {bus380(ideal):.4f} pu, "
              f"behind S\"k {v:.4f} pu (grid P {p:.1f} MW, Q {q:.1f} Mvar)")
    unset = post(ext_grid_model="sk_min")  # S"k min given, so it works too
    assert unset["externalgrids"][0]["source_model"] == "sk_min"

    # Python export rebuilds the grid behind its impedance and gives the diagram's voltage.
    data = payload(grid_vm=1.05, ext_grid_model="sk_max")
    data["0"]["exportPython"] = True
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        out = json.loads(CLIENT.post("/", json=data).data)
        ns = {"__name__": "exported"}
        exec(compile(out["pandapower_python"], "exported", "exec"), ns)
    net = ns["net"]
    exported = float(net.res_bus.at[net.bus.index[net.bus.name == "mxCell_b380"][0], "vm_pu"])
    assert abs(exported - bus380(out)) < 1e-6 and abs(exported - 1.05) > 1e-3, (exported, bus380(out))
    print(f"Grid model Python export OK: 380 kV {exported:.4f} pu")


if __name__ == "__main__":
    main()
