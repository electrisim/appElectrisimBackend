"""Grid-forming STATCOM EMT test: the time-domain results must match the closed-form values.

- steady state: with no event nothing moves (the initialisation is exact);
- synthetic inertia: in a RoCoF ramp a grid-forming unit with inertia H on S gives 2*H*S*RoCoF/f0;
- voltage source: right after a grid phase jump it gives the power of its internal voltage behind
  the coupling and grid reactance, within the first cycle; a grid-following unit gives almost none;
- current limit: in a dip both controls keep the converter current at the limit and stay in step;
- damping: the oscillation damping adds power in phase opposition to the grid frequency.

The network part runs on the offshore wind fixture (450 MW, 200 Mvar STATCOM at 275 kV).

Run with ``python samples/test_grid_forming_emt.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FIXTURES = os.path.join(ROOT, "samples", "fixtures")

import app  # noqa: E402
import grid_forming_emt_electrisim as emt  # noqa: E402

CLIENT = app.app.test_client()
BANK = {"c_f": 786.0, "r_ohm": 0.00177, "v0": 1300.0, "v_min": 750.0, "v_max": 1500.0, "strings": 182,
        "i_cell_max": 1900.0, "eta": 0.97}


def _case(**over):
    c = {"f0": 50.0, "s_mva": 200.0, "s_model_mva": 200.0, "vn_kv": 275.0, "rc": 0.04, "xc": 0.6,
         "rg": 0.002, "xg": 0.05, "v0": 1.0, "q0": 0.3, "i_max": 1.0, "h": 4.0, "h_sizing": 4.0, "zeta": 0.7,
         "pod_gain": 0.0, "pod_pmax": 0.05, "pod_tw": 3.0, "pod_tl": 0.05, "slope": 0.03, "tv_gfm": 0.3,
         "tv_gfl": 0.1, "pll_hz": 15.0, "cc_hz": 200.0, "frt_k": 2.0, "frt_db": 0.1, "soc_tau": 20.0,
         "soc_pmax": 0.02, "soc_db_hz": 0.02, "bank": dict(BANK)}
    c.update(over)
    return c


def test_steady_state_holds():
    c = _case()
    for run in (emt.run_gfm, emt.run_gfl):
        r = run(c, {"kind": "none", "after_s": 0.6}, emt.DT_FAST)
        assert r["unstable_at"] is None
        assert float(r["p"].max() - r["p"].min()) < 1e-9
        assert float(r["q"].max() - r["q"].min()) < 1e-9
        assert abs(float(r["q"][-1]) - c["q0"]) < 1e-9
        assert float(abs(r["v"] - c["v0"]).max()) < 1e-9


def test_inertia_matches_closed_form():
    c = _case(h=4.0)
    ev = {"kind": "rocof", "rocof": 1.0, "f_end": 48.0, "hold_s": 1.0, "recovery_s": 3.0}
    m = emt.metrics("rocof", emt.run_gfm(c, ev, emt.DT_SLOW), c, ev)
    expected = 2 * 4.0 * 200.0 * 1.0 / 50.0          # 32 MW
    assert abs(m["p_expected_mw"] - expected) < 1e-6
    assert abs(m["p_inertia_ramp_mw"] - expected) < 0.03 * expected, m
    assert m["stable"] and m["bank_window_ok"]
    # rising frequency: the unit absorbs
    ev_up = dict(ev, f_end=51.5)
    m_up = emt.metrics("rocof", emt.run_gfm(c, ev_up, emt.DT_SLOW), c, ev_up)
    assert abs(m_up["p_inertia_ramp_mw"] + expected) < 0.03 * expected, m_up


def test_phase_jump_is_a_voltage_source():
    c = _case()
    ev = {"kind": "phase_jump", "deg": -10.0, "after_s": 1.5}
    gfm = emt.metrics("phase_jump", emt.run_gfm(c, ev, emt.DT_FAST), c, ev)
    gfl = emt.metrics("phase_jump", emt.run_gfl(c, ev, emt.DT_FAST), c, ev)
    qs = gfm["p_quasi_static_mw"]
    # internal voltage behind coupling + grid reactance: E*V*sin(10 deg)/X on 200 MVA
    op = emt.operating_point(c)
    rough = abs(op["ec0"]) * abs(op["eth"]) * math.sin(math.radians(10)) / (c["xc"] + c["xg"]) * 200.0
    assert abs(qs - rough) < 0.08 * rough, (qs, rough)
    assert abs(gfm["p_first_cycle_mw"] - qs) < 0.1 * qs, gfm
    assert abs(gfl["p_first_cycle_mw"]) < 0.05 * qs, gfl
    assert gfm["stable"] and gfl["stable"]


def test_grid_following_gives_no_inertia_and_tracks():
    c = _case()
    ev = {"kind": "rocof", "rocof": 2.0, "f_end": 47.5, "hold_s": 1.0, "recovery_s": 3.0}
    m = emt.metrics("rocof", emt.run_gfl(c, ev, emt.DT_SLOW), c, ev)
    assert abs(m["p_ramp_mw"]) < 0.5, m
    assert m["f_track_hz"] < 0.01 and m["stable"]


def test_current_limit_in_a_dip():
    c = _case(q0=0.4)
    ev = {"kind": "dip", "retained": 0.0, "duration_s": 0.15, "after_s": 1.2}
    for run in (emt.run_gfm, emt.run_gfl):
        m = emt.metrics("dip", run(c, ev, emt.DT_FAST), c, ev)
        assert m["i_dip_pu"] <= 1.02 * c["i_max"], m
        assert m["iq_dip_pu"] > 0.9 * c["i_max"], m          # the current in the dip is reactive
        assert m["stable"], m


def test_oscillation_damping_adds_damping():
    ev = {"kind": "oscillation", "f_osc": 0.5, "df": 0.05, "cycles": 6}
    plain = emt.metrics("oscillation", emt.run_gfm(_case(pod_gain=0.0), ev, emt.DT_SLOW), _case(), ev)
    pod = emt.metrics("oscillation", emt.run_gfm(_case(pod_gain=50.0), ev, emt.DT_SLOW), _case(), ev)
    assert pod["d_equivalent_mw_per_hz"] > plain["d_equivalent_mw_per_hz"] + 50, (plain, pod)
    assert pod["d_equivalent_mw_per_hz"] > 0
    gfl = emt.metrics("oscillation", emt.run_gfl(_case(), ev, emt.DT_SLOW), _case(), ev)
    assert abs(gfl["d_equivalent_mw_per_hz"]) < 5, gfl


SIZING_SETS = {
    "pse_grid_forming": dict(duty_inertia=True, inertia_h_s="3", inertia_base="plant", rocof_hz_s="2",
                             f_min_hz="47.5", f_max_hz="51.5", duty_phase_jump=True, phase_jump_deg="10",
                             phase_jump_tau_s="0.2", duty_damping=True, damping_percent="5",
                             damping_freq_hz="0.5", duty_frequency_support=False, duty_frt=False),
    "pse_island": dict(duty_inertia=False, duty_phase_jump=False, duty_damping=False,
                       duty_frequency_support=False, activation_threshold_hz="0.5", activation_delay_s="1",
                       duty_frt=False),
}


def _post_fixture(requirement_set, **params):
    with open(os.path.join(FIXTURES, "study_offshore_wind_statcom.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    key = next(k for k, v in data.items() if isinstance(v, dict) and "Parameters" in str(v.get("typ", "")))
    sizing = dict(SIZING_SETS[requirement_set], requirement_set=requirement_set)
    study = {"typ": "GridFormingStatcomEmt Parameters", "frequency": "50", "run_control": True,
             "run_control_trafo3w": True, "run_control_shunt": True, "user_email": "t@e.com",
             "requirement_set": requirement_set, "sizing_json": json.dumps(sizing)}
    study.update(params)
    data[key] = study
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post("/", json=data)
    assert response.status_code == 200, response.get_data(as_text=True)[:300]
    return json.loads(response.get_data(as_text=True))


def test_offshore_wind_model():
    out = _post_fixture("pse_grid_forming", ev_oscillation="false", ev_dip="false")
    assert out.get("study") == "grid_forming_statcom_emt", out
    assert out["modes"] == ["gfm", "gfl"]
    assert out["statcom"]["rating_mva"] == 200.0 and out["bank"] is not None
    assert out["statcom"]["rating_diagram_mva"] == 200.0
    assert abs(out["control"]["gfm"]["h_s"] - 3.0 * 450.0 / 200.0) < 1e-6
    items = [row["item"] for row in out["checks"]]
    assert "Voltage source" in items and "Inertia" in items and "Bank" in items
    # topics, not the item numbers of the connection conditions
    assert not any(ch.isdigit() for row in out["checks"] for ch in row["item"]), items
    # every requirement row passes; the row about values to agree with the Operator is a note
    assert all(row["status"] == ("info" if row["item"] == "Agreement" else "ok") for row in out["checks"]), out["checks"]
    pj = next(e for e in out["events"] if e["key"] == "phase_jump")
    gfm, gfl = pj["modes"]["gfm"]["metrics"], pj["modes"]["gfl"]["metrics"]
    # the sizing's phase-jump power and the EMT first cycle agree
    assert abs(gfm["p_first_cycle_mw"] - out["sizing"]["phase_jump_mw"]) < 0.1 * out["sizing"]["phase_jump_mw"]
    assert abs(gfl["p_first_cycle_mw"]) < 1.0
    assert pj["modes"]["gfm"]["abc"]["ia_ka"], "phase currents are rebuilt for the chart"
    # small-signal check of the STATCOM (TB 928): stable, and the default step is enough on this grid
    lin = out["small_signal"]
    assert lin["gfm"]["stable"] and lin["gfl"]["stable"] and lin["gfm"]["modes"], lin
    assert lin["gfm"]["dt_fast_s"] == emt.DT_FAST and pj["modes"]["gfm"]["dt_s"] == emt.DT_FAST

    # the older conditions: a plain STATCOM, no bank, no grid forming
    island = _post_fixture("pse_island", ev_oscillation="false")
    assert island["modes"] == ["gfl"] and island["bank"] is None
    assert not any(e["key"].startswith("design") for e in island["events"])
    assert any(row["item"] == "Energy storage" for row in island["checks"])
    assert all(row["status"] in ("ok", "plant", "info") for row in island["checks"]), island["checks"]

    # grid forming needs the bank
    refused = _post_fixture("pse_island", control="gfm")
    assert "bank" in refused.get("error", ""), refused



def test_sizing_rating_above_the_diagram_statcom():
    """A sizing run on a typed 280 MVA converter: the EMT uses it and still names the 200 MVA STATCOM of the diagram."""
    sizing = dict(SIZING_SETS["pse_grid_forming"], requirement_set="pse_grid_forming",
                  statcom_rating_mva="280", q_reserve_mode="full")
    out = _post_fixture("pse_grid_forming", sizing_json=json.dumps(sizing), ev_rocof="false",
                        ev_oscillation="false", ev_dip="false", ev_design="false")
    st = out["statcom"]
    assert st["rating_mva"] == 280.0 and st["rating_model_mva"] == 280.0, st
    assert st["rating_diagram_mva"] == 200.0, st


def test_time_step_from_the_eigenvalues():
    """Weak grid (SCR 1.5, X/R 10) and a 0.15 p.u. coupling: the grid-forming current control has a lightly
    damped fast mode. Forward Euler at 0.1 ms turns it unstable although the linearised model is stable; the
    step from the eigenvalues keeps the EMT on the linear model (TB 928 small-signal analysis)."""
    import cmath

    import numpy as np

    import small_signal_tb928_electrisim as ss
    zg = (1.0 / 1.5) * complex(1.0, 10.0) / abs(complex(1.0, 10.0))
    ideal = {"c_f": 1e6, "r_ohm": 0.0, "v0": 1000.0, "v_min": 0.0, "v_max": 2000.0, "strings": 1,
             "i_cell_max": 1e9, "eta": 1.0}
    c = _case(s_mva=100.0, s_model_mva=100.0, rc=0.003, xc=0.15, rg=zg.real, xg=zg.imag, q0=0.2, i_max=1.2,
              bank=ideal)
    sm = ss.statcom_case_modes(c, "gfm")
    assert sm["stable"]
    dt, met = ss.euler_step(sm["modes"], emt.DT_FAST)
    assert met and dt < emt.DT_FAST, dt
    fast = ss.step_limiting_mode(sm["modes"], emt.DT_FAST)
    assert fast is not None and fast["f_hz"] > 300.0 and fast["zeta"] < 0.3, fast

    deg = 2.0
    model, x0 = ss.statcom_case_model(c, "gfm")
    e_after = model.e * cmath.rect(1.0, math.radians(deg))
    ts, xs = ss.simulate(model, x0, 0.6, dt=5e-5, e_of_t=lambda _t: e_after, record_every=2)
    p_lin = []
    for x in xs:
        v, i = model.voltages(x, e_after)
        p_lin.append((v[0] * np.conj(i[0] * model.a[0])).real)
    p_lin = np.array(p_lin)

    def error(step):
        r = emt.run_gfm(c, {"kind": "phase_jump", "deg": deg, "after_s": 0.6}, step)
        after = r["t"] >= r["te"] - 1e-12
        t, p = r["t"][after] - r["te"], r["p"][after]
        win = t > 0.002
        dev = float(np.max(np.abs(p[win] - p[-1])))
        return float(np.max(np.abs(p[win] - np.interp(t[win], ts, p_lin)))) / dev

    assert error(dt) < 0.05
    assert error(emt.DT_FAST) > 0.3

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("All grid-forming STATCOM EMT tests passed.")
