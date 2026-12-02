"""Grid-forming STATCOM sizing: the energy and the bank must match the closed-form results.

Synthetic inertia of H seconds on S MVA releases H*S*(1 - (f1/f0)^2) when the frequency falls
from f0 to f1 and needs 2*H*S*RoCoF/f0 at the start of the fall. An ideal bank (no resistance,
no ageing, no converter loss, no margin, no current limit) needs exactly
C = 2*(E_discharge + E_charge)/(Vmax^2 - Vmin^2).

The network part is checked on the offshore wind fixture (450 MW, 200 Mvar STATCOM).

Run with ``python samples/test_grid_forming_statcom.py``.
"""
from __future__ import annotations

import contextlib
import copy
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
import grid_forming_statcom_electrisim as gfm  # noqa: E402

CLIENT = app.app.test_client()
IDEAL = {"cell_esr_mohm": "0", "eol_esr_percent": "100", "eol_capacitance_percent": "100",
         "efficiency_percent": "100", "design_margin_percent": "0", "cell_max_current_a": "1000000"}


def test_inertia_energy_matches_closed_form():
    params = dict(IDEAL, duty_phase_jump="false", duty_damping="false", inertia_h_s="3",
                  rocof_hz_s="2", f_min_hz="47.5", f_max_hz="51.5")
    out = gfm.sizing_core(params, 450.0, 200.0, 0.0)
    e_dis = 3 * 450 * (1 - 0.95 ** 2)
    e_chg = 3 * 450 * (1.03 ** 2 - 1)
    assert abs(out["requirement"]["energy_discharge_mj"] - e_dis) < 0.01 * e_dis
    assert abs(out["requirement"]["energy_charge_mj"] - e_chg) < 0.01 * e_chg
    # peak: 2 H S RoCoF / f0, times f/f0 at the top of the over-frequency event
    assert abs(out["requirement"]["peak_mw"] - 108.0 * 1.03) < 1.0
    bank = out["bank"]
    c_needed = 2 * (e_dis + e_chg) * 1e6 / (1500.0 ** 2 - 750.0 ** 2)
    c_string = 3000.0 / bank["cells_series"]
    assert bank["cells_series"] == math.ceil(1500 / 2.7)
    assert math.ceil(c_needed / c_string) <= bank["strings"] <= math.ceil(c_needed / c_string * 1.03) + 1
    for ev in out["events"].values():
        assert ev["v_low"] >= 750.0 - 0.5 and ev["v_high"] <= 1500.0 + 0.5


def test_resistance_and_ageing_make_the_bank_larger():
    base = dict(duty_phase_jump="false", duty_damping="false")
    ideal = gfm.sizing_core(dict(base, **IDEAL), 450.0, 200.0, 0.0)["bank"]["strings"]
    real = gfm.sizing_core(base, 450.0, 200.0, 0.0)["bank"]
    assert real["strings"] > ideal
    assert real["peak_cell_current_a"] <= real["cell_max_current_a"] + 1e-6


def test_frequency_support_adds_energy():
    base = dict(IDEAL, duty_inertia="false", duty_phase_jump="false", duty_damping="false",
                duty_frequency_support="true", droop_percent="5", deadband_mhz="20",
                support_range_percent="5", support_time_s="10", activation_threshold_hz="0.5",
                activation_delay_s="1")
    out = gfm.sizing_core(base, 450.0, 200.0, 0.0)
    # 5 % of 450 MW for 10 s, plus the short ramps in and out
    assert 22.5 * 10 <= out["requirement"]["energy_discharge_mj"] <= 22.5 * 11.5
    assert abs(out["requirement"]["peak_mw"] - 22.5) < 0.1


def test_no_duty_means_no_bank():
    out = gfm.sizing_core({"duty_inertia": "false", "duty_phase_jump": "false", "duty_damping": "false"},
                          450.0, 200.0, 0.0)
    assert out["storage_needed"] is False and out["bank"] is None
    assert out["requirement"]["peak_mw"] == 0.0


def test_phase_jump_counts_the_internal_voltage():
    """P = E·Vg·sin(Δθ)/(Xc + Xg) with E and Vg from the reactive power of the load flow."""
    rating, xc, xg, deg = 200.0, 0.6003, 0.0527, 10.0
    unit = rating * math.sin(math.radians(deg)) / (xc + xg)
    # no reactive power: the old value with E = Vg = 1 p.u.
    p, e = gfm.phase_jump_power(rating, xc, xg, deg)
    assert abs(p - unit) < 1e-9 and e == 1.0
    # 86 Mvar of 200 at 1.009 p.u. (the 900 MW template): E about 1.27 p.u., about 66 MW
    p, e = gfm.phase_jump_power(rating, xc, xg, deg, 1.009, 86.14 / 200.0)
    e_ref = 1.009 + xc * 0.4307 / 1.009
    vg_ref = 1.009 - xg * 0.4307 / 1.009
    assert abs(e - e_ref) < 1e-3 and abs(p - unit * e_ref * vg_ref) < 0.05, (p, e)
    assert 65.0 < p < 67.5 and 1.25 < e < 1.28, (p, e)
    # absorbing reactive power lowers E, but the result never counts less than at 1 p.u.
    p, e = gfm.phase_jump_power(rating, xc, xg, deg, 1.0, -0.5)
    assert abs(p - unit) < 1e-9 and e == 1.0
    # a voltage outside the plausible range falls back to 1 p.u.
    p, _ = gfm.phase_jump_power(rating, xc, xg, deg, 0.0, 0.0)
    assert abs(p - unit) < 1e-9


def _fixture():
    with open(os.path.join(FIXTURES, "study_offshore_wind_statcom.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _fixture_with_second_statcom():
    """The offshore fixture with a twin of its STATCOM on the same bus (two 200 MVA STATCOMs)."""
    data = _fixture()
    ssc = next(v for v in data.values() if isinstance(v, dict) and str(v.get("typ", "")).startswith("SSC"))
    twin = copy.deepcopy(ssc)
    twin.update(id=f"{ssc.get('id')}-twin", name=f"{ssc.get('name')}_twin", userFriendlyName="SSC twin")
    data[str(max(int(k) for k in data if str(k).isdigit()) + 1)] = twin
    return data


def _post_fixture(data=None, **params):
    data = data if data is not None else _fixture()
    key = next(k for k, v in data.items() if isinstance(v, dict) and "Parameters" in str(v.get("typ", "")))
    study = {"typ": "GridFormingStatcomSizing Parameters", "frequency": "50", "run_control": True,
             "run_control_trafo3w": True, "run_control_shunt": True, "user_email": "t@e.com"}
    study.update(params)
    data[key] = study
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post("/", json=data)
    assert response.status_code == 200, response.get_data(as_text=True)[:300]
    return json.loads(response.get_data(as_text=True))


def test_offshore_wind_model():
    out = _post_fixture(requirement_set="pse_grid_forming")
    assert out.get("study") == "grid_forming_statcom_sizing", out
    assert out["statcom"]["rating_mva"] == 200.0
    assert abs(out["plant"]["p_mw"] - 450.0) < 1e-6 and out["plant"]["units"] == 30
    assert out["statcom"]["q_operating_mvar"] is not None
    assert out["grid"]["statcom_bus"]["sk_max_mva"] > 1000
    assert out["statcom"]["rating_ok"] is True
    assert [row["item"] for row in out["checklist"]][:5] == ["Plant inertia", "Plant damping", "Voltage source",
                                                               "STATCOM inertia", "STATCOM damping"]
    # topics, not the item numbers of the connection conditions
    assert not any(ch.isdigit() for row in out["checklist"] for ch in row["item"])
    # the older conditions ask for no grid forming: with its duties off there is nothing to store
    island = _post_fixture(requirement_set="pse_island", duty_inertia="false", duty_phase_jump="false",
                           duty_damping="false", duty_frequency_support="false",
                           activation_threshold_hz="0.5", activation_delay_s="1")
    assert island["storage_needed"] is False and island["bank"] is None
    assert island["statcom"]["rating_ok"] is True
    assert any(row["item"] == "Island detection" and row["status"] == "plant" for row in island["checklist"])
    assert any(row["item"] == "Energy storage" for row in island["checklist"])
    assert not any(ch.isdigit() for row in island["checklist"] for ch in row["item"])
    # keeping the full reactive rating free leaves no room for active power
    full = _post_fixture(requirement_set="pse_grid_forming", q_reserve_mode="full")
    assert full["statcom"]["rating_ok"] is False
    assert full["statcom"]["required_rating_mva"] > 200.0
    assert out["plant"]["share"] is None


def test_larger_converter_keeps_the_reactive_range_free():
    """A converter typed above the Q range of its STATCOM keeps that range for voltage control; the rest of its
    current is free for active power, and the phase jump is sized at the reactive power kept free."""
    lf = _post_fixture(requirement_set="pse_grid_forming")
    out = _post_fixture(requirement_set="pse_grid_forming", q_reserve_mode="full", statcom_rating_mva="280")
    st = out["statcom"]
    assert st["rating_mva"] == 280.0 and st["rating_from_model_mva"] == 200.0, st
    assert st["q_reserve_mode"] == "full" and abs(st["q_reserved_mvar"] - 200.0) < 1e-6, st
    # the same coupling reactance in ohms, on the larger rating
    assert abs(st["x_coupling_ohm"] - lf["statcom"]["x_coupling_ohm"]) < 0.5, (st, lf["statcom"])
    # the phase jump at 200 Mvar: a higher internal voltage than at the reactive power of the load flow
    assert abs(st["phase_jump_q_mvar"] - 200.0) < 1e-6 and st["phase_jump_e_pu"] > lf["statcom"]["phase_jump_e_pu"]
    assert st["phase_jump_mw"] > lf["statcom"]["phase_jump_mw"]
    jump = next(d for d in out["duties"] if d["key"] == "phase_jump")
    assert "kept free for reactive power" in jump["basis"], jump["basis"]
    # converter check: the peak active power on top of the 200 Mvar kept free
    peak = out["requirement"]["peak_mw"]
    assert abs(st["required_rating_mva"] - (peak ** 2 + 200.0 ** 2) ** 0.5) < 0.2, (st, peak)
    assert st["rating_ok"] is True
    assert abs(st["p_headroom_mw"] - (280.0 ** 2 - 200.0 ** 2) ** 0.5) < 0.5, st
    # in the load-flow mode the reactive power of the load flow is used, as before
    assert lf["statcom"]["q_reserve_mode"] == "load_flow"
    assert abs(lf["statcom"]["phase_jump_q_mvar"] - lf["statcom"]["q_operating_mvar"]) < 0.01


def test_two_statcoms_share_the_plant():
    data = _fixture_with_second_statcom()
    out = _post_fixture(data, requirement_set="pse_grid_forming")
    assert out.get("study") == "grid_forming_statcom_sizing", out
    share = out["plant"]["share"]
    assert share and share["statcoms"] == 2 and share["basis"] == "rating", share
    assert abs(share["percent"] - 50.0) < 1e-9 and abs(share["p_total_mw"] - 450.0) < 1e-6
    # each STATCOM carries its half of the plant duties ...
    assert abs(out["plant"]["p_mw"] - 225.0) < 1e-6
    assert abs(out["inertia"]["base_mva"] - 225.0) < 1e-6
    # ... but the plant's short-circuit ratio at the connection point is the whole plant's
    cp = out["grid"]["connection_point"]
    assert abs(cp["scr_max"] - cp["sk_max_mva"] / 450.0) < 0.01, cp
    assert "sized for its part" in out["notes"][0]
    # a rated power typed in the dialog is used as it is
    typed = _post_fixture(_fixture_with_second_statcom(), requirement_set="pse_grid_forming", plant_mw="450")
    assert typed["plant"]["share"] is None and abs(typed["plant"]["p_mw"] - 450.0) < 1e-6


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("All grid-forming STATCOM sizing tests passed.")
