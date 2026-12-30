"""Harmonic performance, resonance and harmonic stability assessment (TB 766 / TB 928).

- IEC 61000-3-6 helpers: HV-EHV planning levels, summation exponents and the emission allocation
  E_Uh = G_h (S_i / S_t)^(1/alpha) with G_h = (L_h^alpha - B_h^alpha)^(1/alpha);
- the frequency-domain model finds the parallel resonance of a capacitor bank against the grid
  at h = sqrt(S_sc / Q_c) = 10 for 1000 MVA and 10 Mvar;
- a study stops at once when it is cancelled, and a network without converter-based generation
  gets a readable error instead of a crash;
- the 900 MW offshore wind farm (60 x 15 MW turbines, two 200 Mvar STATCOMs, 400 kV PoC) runs
  end to end through the API as an NDJSON stream: 15 scenarios with feasible operating points,
  compliance on the grid impedance locus with the short-circuit equivalents as informative cases,
  the verification checks, a filter recommendation and the registers of the scope of work;
- a filter size that passes the coarse search but not the full impedance area makes way for the next size;
- the example data sets: the Polish § 45 requirement sets (the planning table, 50 % per order and
  THD 1.5 % for a generating module, the IRiESP wind-farm limits), the EirGrid and Energinet
  allocation methods, impedance loci per order band (sectors, circles, polygons), the illustrative
  background, and an OEM Norton table: a table of the generic turbine admittance gives the generic
  admittance back, and a study with the Polish set, the band loci and the table runs end to end.

Run with ``python samples/test_harmonic_assessment.py``.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandapower as pp  # noqa: E402

import app  # noqa: E402
import harmonic_assessment_electrisim as hae  # noqa: E402
import harmonic_assessment_presets as presets  # noqa: E402
import harmonic_assessment_requirements as req  # noqa: E402
import harmonic_fd_model as fd  # noqa: E402

CLIENT = app.app.test_client()
FIXTURE = os.path.join(ROOT, 'samples', 'fixtures', 'study_offshore_wind_900mw.json')
TYP = 'HarmonicAssessmentPandaPower Parameters'


def payload(**params):
    with open(FIXTURE, encoding='utf-8') as fh:
        data = json.load(fh)
    settings = {'typ': TYP, 'frequency': '50', 'user_email': 'test@example.com'}
    settings.update(params)
    data['0'] = settings
    return data


def test_requirement_helpers():
    # IEC 61000-3-6 HV-EHV planning levels (Table 2) and THD
    expected = {2: 1.4, 3: 2.0, 4: 0.8, 5: 2.0, 7: 2.0, 9: 1.0, 11: 1.5, 13: 1.5, 17: 1.2}
    for h, level in expected.items():
        assert abs(req.harmonic_level(h, 400) - level) < 1e-9, (h, req.harmonic_level(h, 400))
    assert abs(req.harmonic_level(25, 400) - 1.2 * 17 / 25) < 1e-9
    assert abs(req.harmonic_level(50, 400) - (0.19 * 10 / 50 + 0.16)) < 1e-9
    assert req.thd_level(400) == 3.0
    assert [req.summation_exponent(h) for h in (2, 4, 5, 10, 11, 50)] == [1.0, 1.0, 1.4, 1.4, 2.0, 2.0]
    a = 1.4
    g = (2.0 ** a - 1.0 ** a) ** (1 / a)
    assert abs(req.allocation(5, 2.0, 1.0, 900, 3600) - g * 0.25 ** (1 / a)) < 1e-12
    assert req.allocation(5, 2.0, 2.5, 900, 3600) == 0.0, 'no allocation when the background exceeds the planning level'
    assert req.parse_order_values('5:1.2, 7:0.8') == {5: 1.2, 7: 0.8}
    assert len(req.REQUIREMENTS) >= 20 and len(req.HOLD_POINTS) == 7
    assert len(req.ACCEPTANCE_CRITERIA) == 16 and len(req.DELIVERABLES) == 15
    print('IEC 61000-3-6 levels, summation exponents and the allocation are right')


def test_presets():
    # Poland, regulation § 45 ust. 1 pkt 4 lit. b (groups I and II): the planning table
    table = {2: 1.5, 3: 2.0, 4: 1.0, 5: 2.0, 6: 0.5, 7: 2.0, 9: 1.0, 11: 1.5, 13: 1.5, 15: 0.5, 17: 1.0, 19: 1.0,
             21: 0.5, 23: 0.7, 25: 0.7, 50: 0.5}
    for h, v in table.items():
        assert abs(presets.poland_s45_level(h) - v) < 1e-12, (h, presets.poland_s45_level(h))
    assert abs(presets.poland_s45_level(29) - (0.2 + 0.5 * 25 / 29)) < 1e-12
    # § 45 ust. 4: a generating module causes at most 50 % of the table; THD 1.5 %
    _, rs = presets.requirement_set('pl_reg_gen')
    lim = {h: presets.emission_limit(rs, h, presets.planning_level(rs, h, 400), 1.0, 900, 3600) for h in (2, 5, 29)}
    assert lim[2] == 0.75 and lim[5] == 1.0 and abs(lim[29] - 0.5 * (0.2 + 0.5 * 25 / 29)) < 1e-12, lim
    assert presets.emission_thd(rs, [0.1], 3.0, 1.0, 900, 3600)[0] == 1.5
    assert presets.planning_thd(rs, 400) == 3.0 and rs['max_order'] == 50
    # TSO IRiESP 2.2.3.3.3.8.3 / .4: 1.0 % (220 kV and above) and 1.5 % (110 kV) per order
    _, r220 = presets.requirement_set('pl_iriesp_220')
    _, r110 = presets.requirement_set('pl_iriesp_110')
    assert presets.emission_limit(r220, 7, 2.0, 1.0, 900, 3600) == 1.0 and r220['emission_thd'] == 1.5
    assert presets.emission_limit(r110, 7, 2.0, 1.0, 900, 3600) == 1.5 and r110['emission_thd'] == 2.5
    assert presets.voltage_check(r220, 400) is None and presets.voltage_check(r220, 110)
    assert presets.voltage_check(r110, 400) and presets.voltage_check(r110, 110) is None
    # EirGrid: 30 % of (L - 1.2 B), zero allocations raised to 0.05 %; orders 2 to 40
    _, ie = presets.requirement_set('ie_eirgrid')
    assert abs(presets.emission_limit(ie, 5, 2.0, 1.0, 900, 3600) - 0.24) < 1e-12
    assert presets.emission_limit(ie, 5, 2.0, 2.0, 900, 3600) == 0.05 and ie['max_order'] == 40
    assert abs(presets.emission_thd(ie, [0.1], 3.0, 1.0, 900, 3600)[0] - 0.3 * 1.8) < 1e-12
    # Energinet TR 3.2.7 rev. 2: L - B - margin, shared by apparent power when S_t is given
    _, dk = presets.requirement_set('dk_tr327')
    assert abs(presets.emission_limit(dk, 5, 2.0, 1.0, 900, 3600, None, 0.1) - 0.8) < 1e-12
    assert abs(presets.emission_limit(dk, 5, 2.0, 1.0, 900, 3600, 1800, 0.1) - 0.4) < 1e-12
    assert presets.requirement_set('nonsense')[0] == 'iec'

    # loci per order band: the example, circles with a minimum R, polygons, bands in Hz, errors
    shapes, errors = presets.parse_loci(presets.EXAMPLE_LOCUS_BANDS)
    assert not errors and [(sh['h_min'], sh['h_max'], sh['a_max']) for sh in shapes] == [
        (2, 7, 85), (8, 19, 80), (20, 50, 75)]
    shapes, errors = presets.parse_loci('2-5: circle 20, 150, 120, 0\n100-250 Hz: polygon 0,10; 60,200; 150,0\n'
                                        '6: sector -80, 80, 30, 400\nwrong\n7-9: circle 1, 2')
    assert len(shapes) == 3 and len(errors) == 2, (shapes, errors)
    assert shapes[1]['h_min'] == 2.0 and shapes[1]['h_max'] == 5.0
    ring = presets.shape_perimeter(shapes[0], 3, 4.0, 16.0)
    assert ring.real.min() >= -1e-9 and abs(ring.real.max() - 140.0) < 1e-6
    sec = presets.shape_perimeter(shapes[2], 6, 4.0, 16.0)
    assert abs(np.abs(sec).min() - 30.0) < 1e-6 and abs(np.abs(sec).max() - 400.0) < 1e-6
    assert req.parse_order_values('h;%\n5;1,1\n7\t0.8\n11 0.45') == {5: 1.1, 7: 0.8, 11: 0.45}

    # OEM Norton table: decimal commas, ohm at the terminals, generic model outside the range
    tab, errors = presets.parse_admittance_table('f;R;X\n100;0,5;20\n200;1,0;40', 'z_rect', 'si')
    assert not errors and tab['rows'] == 2 and tab['neg'] is None
    y, inside = fd.table_admittance(tab, [150.0, 300.0], 1, 4.0)
    assert inside.tolist() == [True, False] and abs(y[0] - 4.0 / complex(0.75, 30.0)) < 1e-12
    # a table of the generic TB 928 turbine admittance gives the generic admittance back
    f = np.arange(10.0, 3000.0, 10.0)
    p = fd.TB928_GFL_WTG
    yp, yn = fd.gfl_lcl_admittance(f, p, 50.0), np.conj(fd.gfl_lcl_admittance(-f, p, 50.0))
    text = '\n'.join(f'{a:g} {b.real:.12g} {b.imag:.12g} {c.real:.12g} {c.imag:.12g}' for a, b, c in zip(f, yp, yn))
    tab, errors = presets.parse_admittance_table(text, 'y_rect', 'pu')
    assert not errors and tab['neg'] is not None
    net = pp.create_empty_network(f_hz=50)
    b0 = pp.create_bus(net, 0.69)
    pp.create_ext_grid(net, b0)
    pp.create_sgen(net, b0, p_mw=10.0, sn_mva=15.0)
    pp.runpp(net)
    generic = fd.FDNetwork(net, f1=50.0)
    tabled = fd.FDNetwork(net, options={'wtg_model': 'table', 'wtg_table': tab}, f1=50.0)
    c = generic.converters[0]
    for seq in (1, -1):
        a = generic.converter_admittance_own_base(c, f, seq)
        b = tabled.converter_admittance_own_base(c, f, seq)
        assert np.max(np.abs(a - b) / np.abs(a)) < 1e-9, seq
    print('Polish § 45 and IRiESP sets, EirGrid and Energinet methods, loci, background and OEM tables are right')


def test_capacitor_resonance():
    net = pp.create_empty_network(f_hz=50)
    b0 = pp.create_bus(net, 20.0, name='mv')
    pp.create_ext_grid(net, b0, vm_pu=1.0, s_sc_max_mva=1000, rx_max=0.1)
    pp.create_shunt(net, b0, q_mvar=-10.0, p_mw=0.0, name='cap')
    pp.runpp(net)
    model = fd.FDNetwork(net, f1=50.0)
    f = np.arange(300.0, 700.0, 0.5)
    h = f / 50.0
    z_base = 100.0 / 1000.0                                   # pu on 100 MVA
    grid_z = z_base * (0.1 + 1j * h) / np.hypot(0.1, 1.0)     # R constant, X proportional to h
    z = np.abs(fd.driving_point(model.build_Y(f, grid_z=grid_z), [model.poc])[:, 0])
    f_peak = f[int(np.argmax(z))]
    assert abs(f_peak - 500.0) < 10.0, f_peak
    print(f'capacitor bank against 1000 MVA: parallel resonance at {f_peak:.1f} Hz (h = 10 expected)')


def test_cancel_and_errors():
    data = payload()
    stop = threading.Event()
    stop.set()
    try:
        hae.harmonic_assessment_study(data, '0', cancel=stop)
    except hae.HarmonicAssessmentCancelled:
        pass
    else:
        raise AssertionError('a cancelled study must stop')
    bare = {k: v for k, v in payload().items()
            if not str(v.get('typ', '')).startswith(('Static Generator', 'ParkController', 'PlantSupervisory'))}
    out = json.loads(hae.harmonic_assessment_study(bare, '0'))
    assert 'error' in out and 'traceback' not in out, out
    print('cancel stops the study; a plant without turbines gets a readable error:', out['error'][:80])


def stream(data):
    response = CLIENT.post('/', json=data)
    assert response.status_code == 200, response.status_code
    assert response.mimetype == 'application/x-ndjson', response.mimetype
    events = [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]
    return events


def test_offshore_wind_900mw():
    t0 = time.time()
    events = stream(payload(rpc_stream=True))
    kinds = [e['type'] for e in events]
    assert kinds[-1] == 'result', [e for e in events if e['type'] in ('error', 'cancelled')]
    progress = [e['message'] for e in events if e['type'] == 'progress']
    assert len(progress) >= 15 and any('Scenario S15' in m for m in progress), progress[:5]
    r = events[-1]['data']
    s = r['summary']

    # plant and study basis
    assert s['plant']['n_wtg'] == 60 and abs(s['plant']['p_rated'] - 900.0) < 1e-6
    assert s['plant']['n_statcom'] == 2 and s['poc']['vn_kv'] == 400.0
    assert s['scenarios'] == 15 and s['orders'] == [2, 50]
    assert s['compliance_cases'] == ['G3'], 'compliance on the impedance locus; G1 and G2 are informative'
    assert s['k_max'] <= s['k_max_sc_equivalents'], 'the undamped short-circuit equivalents bound the amplification'

    # every scenario has a converged, feasible operating point
    for sc in r['scenarios']:
        lf = sc['lf']
        assert lf['converged'], sc['id']
        assert 0.90 <= lf['vm_min'] and lf['vm_max'] <= 1.10, (sc['id'], lf['vm_min'], lf['vm_max'])
    names = {sc['id']: sc['name'] for sc in r['scenarios']}
    assert 'turbine Q limited' in names['S07'] and 'turbine Q limited' in names['S08']

    # compliance table: every order, plant emission inside the allocation in THD terms
    rows = r['compliance']['orders']
    assert [row['order'] for row in rows] == list(range(2, 51))
    assert s['thd_owf_pct'] < s['thd_allocation_pct']

    # verification (section 8): 50 Hz nodal matrix, cable quarter-wave frequency, resolution
    v = r['verification']
    assert v['ybus_50hz']['status'] == 'pass', v['ybus_50hz']
    assert v['cable_check']['status'] == 'pass', v['cable_check']
    assert v['resolution']['max_dz_pct'] < 5.0, v['resolution']

    # equipment duty: a fundamental above the rating is reported apart from the harmonic duty
    allowed = {'pass', 'check', 'fail', 'fundamental overload'}
    for row in r['equipment_stress']:
        assert row['status'] in allowed, row['status']
        if row['status'] == 'fundamental overload':
            assert row['i1_pct_max'] > 100.0, row

    # mitigation: a damped filter is recommended and verified
    filt = r['filter']
    assert filt and 'high-pass' in s['filter'], s['filter']
    assert filt['worst_combined_margin_pct'] > s['worst_combined_margin_pct']

    # registers of the scope of work
    assert len(r['acceptance_criteria']) == 16 and len(r['hold_points']) == 7 and len(r['deliverables']) == 15
    assert r['requirements_register'] and r['data_register'] and r['compliance_matrix']
    assert r['conclusions'] and r['traceability']
    print(f"900 MW offshore wind farm: {len(progress)} progress messages, {len(r['scenarios'])} scenarios, "
          f"combined THD {s['thd_combined_pct']} % on the locus, filter: {s['filter']} ({time.time() - t0:.0f} s)")


def test_filter_next_size():
    """The coarse search over the impedance area gives a filter of 60 Mvar for this 1036 MW wind farm. In the full area it leaves
    order 5 at 2.07 % (planning level 2 %), so the next size is taken, which clears every order."""
    t0 = time.time()
    with open(os.path.join(ROOT, 'samples', 'fixtures', 'study_offshore_wind_1036mw.json'), encoding='utf-8') as fh:
        r = hae.harmonic_assessment_study(json.load(fh), '0')
    r = json.loads(r) if isinstance(r, str) else r
    rows = {row['order']: row for row in r['compliance']['orders']}
    assert rows[5]['combined_margin_pct'] < 0 and rows[7]['combined_margin_pct'] < 0, 'without a filter'
    assert r['filter']['total_mvar'] == 80.0, r['filter']['summary']
    low = [h for h, row in rows.items() if min(row['filter_emission_margin_pct'], row['filter_combined_margin_pct']) < 0]
    assert not low, f'orders {low} above a limit with the filter'
    print(f"1036 MW offshore wind farm: {r['filter']['summary']}, order 5 at {rows[5]['filter_combined_pct']:.2f} % ({time.time() - t0:.0f} s)")


def test_offshore_wind_presets():
    """The Polish § 45 ust. 4 set, the illustrative background, sectors per order band and an OEM
    Norton table (the generic admittance tabulated) on the 900 MW plant."""
    f = np.arange(5.0, 3005.0, 5.0)
    yp = fd.gfl_lcl_admittance(f, fd.TB928_GFL_WTG, 50.0)
    table = '\n'.join(f'{a:g}; {abs(1 / b):.10g}; {np.degrees(np.angle(1 / b)):.10g}' for a, b in zip(f, yp))
    out = json.loads(hae.harmonic_assessment_study(payload(
        study_depth='standard', requirement_set='pl_reg_gen', background_type='illustrative_ehv',
        locus_type='sector_bands', wtg_model='table', wtg_admittance_table=table, wtg_table_form='z_polar',
        wtg_table_unit='pu', statcom_model='mmc_gfm'), '0'))
    assert 'error' not in out, out.get('error')
    s, rows = out['summary'], {r['order']: r for r in out['compliance']['orders']}
    assert s['requirement_set'].startswith('Poland, regulation § 45 ust. 4')
    assert rows[5]['planning_pct'] == 2.0 and rows[5]['limit_pct'] == 1.0 and rows[2]['limit_pct'] == 0.75
    assert rows[5]['background_pct'] == 1.0 and rows[40]['planning_pct'] == 0.5
    assert s['thd_allocation_pct'] == 1.5 and s['thd_planning_pct'] == 3.0
    g3 = next(c for c in out['grid_cases'] if c['id'] == 'G3')
    assert 'sectors per order band' in g3['name'] and g3['compliance']
    models = out['converter_models']
    assert models['wtg']['model'] == 'table' and models['wtg']['class'] == 'provisional OEM'
    assert models['statcom']['model'] == 'mmc_gfm'
    assert any(w['quantity'] == 'planning levels' for w in out['data_register'])
    assert out['requirement_set']['source'].startswith('Regulation of the Polish Minister')
    assert not any(' covers ' in w for w in out['warnings']), out['warnings']
    assert any('no negative-sequence columns' in w for w in out['warnings']), out['warnings']
    print(f"Polish § 45 ust. 4 set with band loci and an OEM table: worst emission margin "
          f"{s['worst_emission_margin_pct']} %, combined {s['worst_combined_margin_pct']} %, fails {s['fails']}")


def main() -> None:
    test_requirement_helpers()
    test_presets()
    test_capacitor_resonance()
    test_cancel_and_errors()
    test_offshore_wind_900mw()
    test_filter_next_size()
    test_offshore_wind_presets()
    print('All harmonic assessment checks passed.')


if __name__ == '__main__':
    main()
