"""Cable current rating (IEC 60287-1-1 / 60287-2-1) verified against every CIGRE TB 880 worked example.

Checks:
  1. every TB 880 case (0-1 ... 10, 27 variants) gives the brochure rating within 1e-5 (relative) and the
     printed intermediate values (R, Wd, T1..T4, lambda1, lambda2) within 1e-4,
  2. physical sanity: higher soil resistivity / ambient -> lower rating, single-point bonding > both ends,
  3. the single-core cable builder of the dialog rebuilds TB 880 case 0 from its dimensions,
  4. parallel circuits: far apart they rate as one circuit, closer they rate lower, the middle one is hottest,
  5. landfall: filled ducts (equal to direct burial when the filling has the resistivity of the soil), HDD bores,
     parallel HDD circuits; parallel circuits in air with the group factor entered,
  6. the Flask route (typ 'CableAmpacityIEC60287') answers for 'rate', 'tb880_case' and 'tb880_verification',
  7. invalid input gives a readable error instead of an exception.

Run with ``python samples/test_cable_ampacity_iec60287.py``.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cable_ampacity_iec60287 as ca  # noqa: E402
import cable_ampacity_tb880_cases as tb  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    if not cond:
        FAILS.append(msg)


def test_tb880():
    out = tb.run_verification(tolerance=1e-5)
    for r in out['cases']:
        worst = max([abs(c['rel_deviation']) for c in r['checks']] or [0.0])
        check(r['pass'], f"TB 880 {r['id']:5} brochure {r['current_brochure_A']:.4f} A  Electrisim "
                         f"{r['current_electrisim_A']:.4f} A  (dev {r['deviation_A']:+.2e} A, "
                         f"worst intermediate {worst:.1e})")
    check(out['n_pass'] == out['n_cases'] == 27, f"all TB 880 cases pass ({out['n_pass']}/{out['n_cases']})")


def test_sanity():
    base = tb.get_case_study('0-1d')
    I0 = ca.rate_cable(base)['current_A']
    hot = copy.deepcopy(base)
    hot['installation']['rho_soil'] = 1.5
    check(ca.rate_cable(hot)['current_A'] < I0, 'higher soil thermal resistivity lowers the rating')
    warm = copy.deepcopy(base)
    warm['installation']['theta_ambient'] = 30
    check(ca.rate_cable(warm)['current_A'] < I0, 'higher ambient temperature lowers the rating')
    sp = copy.deepcopy(base)
    sp['installation']['bonding'] = 'single_point'
    check(ca.rate_cable(sp)['current_A'] > I0, 'single-point bonding rates higher than both-ends bonding')
    r = ca.rate_cable(base)
    check(abs(max(c['theta_conductor'] for c in r['cables']) - 90.0) < 1e-6, 'hottest conductor at 90 degC')
    check(ca.round_rating(803.16) == 800 and ca.round_rating(437.2) == 435 and ca.round_rating(165.7) == 165,
          'GP2 rounding (10 A / 5 A / 1 A steps)')
    spaced = copy.deepcopy(tb.get_case_study('0-1d'))
    spaced['installation'] = {'type': 'buried', 'formation': 'trefoil', 'spacing_mm': 150, 'depth_mm': 1000,
                              'rho_soil': 1.0, 'theta_ambient': 20}
    rs = ca.rate_cable(spaced)
    check(rs['current_A'] > 0 and len(rs['cables']) == 3, 'spaced trefoil by superposition gives a rating')


CASE0_DIMENSIONS = dict(voltage_kv=132, area_mm2=630, d_conductor_mm=30.3, t_conductor_screen_mm=1.5,
                        t_insulation_mm=15.5, t_insulation_screen_mm=1.3, t_bedding_mm=0,
                        screen_type='aluminium_sheath', t_sheath_mm=0.8, t_oversheath_mm=3.5,
                        installation_type='buried', formation='trefoil', touching=True, depth_mm=1000, rho_soil=1.0,
                        theta_ambient=20, bonding='both_ends')


def test_builder():
    def build(**kw):
        return json.loads(ca.cable_ampacity_study({'mode': 'builder', 'cable_inputs': dict(CASE0_DIMENSIONS, **kw)}))

    r = build()
    check(abs(r['current_A'] - 803.1595966445) < 1e-6, f"builder: TB 880 case 0-1d from dimensions ({r['current_A']:.4f} A)")
    r = build(installation_type='ducts', duct_material='pe', duct_inner_mm=119.4, duct_outer_mm=140)
    check(abs(r['current_A'] - 679.8409804502) < 1e-6, f"builder: TB 880 case 0-2b from dimensions ({r['current_A']:.4f} A)")
    r = build(bonding='single_point')
    check(abs(r['current_A'] - 886.1752854720) < 1e-6, f"builder: TB 880 case 0-1c from dimensions ({r['current_A']:.4f} A)")
    r = build(installation_type='air', solar=True, theta_ambient=25)
    check(abs(r['current_A'] - 974.2802128208) < 1e-6, f"builder: TB 880 case 0-4d from dimensions ({r['current_A']:.4f} A)")
    r = build(screen_type='copper_wires_al_foil', n_wires=57, d_wire_mm=1.77, wire_lay_length_mm=500)
    check(r.get('current_A', 0) > 0 and r['wire_screen_cover'] is None, 'builder: wire screen with foil (no cover factor)')
    r = build(screen_type='copper_wires', n_wires=40, d_wire_mm=1.0, wire_lay_length_mm=500)
    check(r.get('current_A', 0) > 0 and r['wire_screen_cover'] < 0.5 and any('1.07' in a for a in r['auto_factors']),
          'builder: open wire screen gets T1 x 1.07')
    r = build(area_mm2=1000, d_conductor_mm='', conductor_construction='milliken')
    check(r.get('current_A', 0) > 803 and any('estimated' in n for n in r['notes']),
          'builder: estimated conductor diameter is reported')
    r = build(installation_type='ducts', duct_inner_mm=50, duct_outer_mm=60)
    check('error' in r, f"builder: duct smaller than the cable gives an error ({r.get('error')})")
    r = build(formation='flat', touching=False, spacing_mm='')
    check('error' in r, f"builder: flat spaced without spacing gives an error ({r.get('error')})")


def test_small_cables():
    """The search began at 500 A, where a small conductor heats up without end: NaN instead of a rating."""
    def rate(**kw):
        return json.loads(ca.cable_ampacity_study({'mode': 'builder', 'cable_inputs': dict(CASE0_DIMENSIONS, voltage_kv=0.6, **kw)}))
    ratings = [rate(area_mm2=a, d_conductor_mm=d).get('current_A') for a, d in ((1.5, 1.4), (4, 2.3), (16, 4.8), (50, 8.1), (240, 18.1))]
    check(all(ratings) and ratings == sorted(ratings) and 20 < ratings[0] < 60 and 90 < ratings[2] < 160,
          f"small cables: {[round(x or 0) for x in ratings]} A for 1.5, 4, 16, 50, 240 mm2")
    ratio = rate(area_mm2=16, d_conductor_mm=4.8, r20_ohm_per_km=4.6).get('current_A') / rate(area_mm2=16, d_conductor_mm=4.8, r20_ohm_per_km=1.15).get('current_A')
    check(abs(ratio - 0.5) < 0.01, f'four times the resistance: half the current ({ratio:.3f})')


def test_parallel_circuits():
    def rate(cid, **ins):
        st = tb.get_case_study(cid)
        st['installation'].update(ins)
        return ca.rate_cable(st)

    one = rate('0-1d')['current_A']
    far = rate('0-1d', circuits=2, circuit_spacing_mm=200000)
    check(abs(far['current_A'] - one) / one < 1e-4, f"parallel: circuits 200 m apart rate as one ({far['current_A']:.2f} A)")
    prev = one
    ok = True
    for cs in (3000, 1000, 500, 300):
        I = rate('0-1d', circuits=2, circuit_spacing_mm=cs)['current_A']
        ok = ok and I < prev
        prev = I
    check(ok, 'parallel: the rating falls as the circuits come closer')
    r3 = rate('0-1d', circuits=3, circuit_spacing_mm=500)
    hot = [c for c in r3['cables'] if c['label'] == r3['hottest_cable']][0]
    th = {c['label']: c['theta_conductor'] for c in r3['cables']}
    check(hot['circuit'] == 2 and len(r3['cables']) == 9, f"parallel: the middle of three circuits is the hottest ({r3['hottest_cable']})")
    check(abs(th['circuit 1 top'] - th['circuit 3 top']) < 1e-9 and
          abs(th['circuit 1 bottom right'] - th['circuit 3 bottom left']) < 1e-9, 'parallel: outer circuits are mirror images')
    check(abs(r3['current_per_phase_total_A'] - 3 * r3['current_A']) < 1e-9 and
          abs(r3['capacity_MVA'] - 3 ** 0.5 * 132 * 3 * r3['current_A'] / 1000) < 1e-6, 'parallel: current per phase and MVA')
    # spaced flat circuits: the whole group by superposition (the method of TB 880 cases 1b and 5b)
    r = rate('1b', circuits=2, circuit_spacing_mm=2000)
    check(r['current_A'] < 1460.4545 and r['hottest_cable'].startswith('circuit'), f"parallel: flat cross-bonded, 2 circuits ({r['current_A']:.1f} A)")
    for kw, msg in ((dict(circuits=2, circuit_spacing_mm=100), 'circuits closer than their width'),
                    (dict(circuits=2), 'missing circuit spacing')):
        try:
            rate('0-1d', **kw)
            check(False, f'parallel: {msg} gives an error')
        except ca.AmpacityError as e:
            check(True, f'parallel: {msg} gives an error ({e})')
    one_air = rate('0-4a')['current_A']
    r = rate('0-4a', circuits=2, group_factor=0.85)
    check(abs(r['current_A'] - 0.85 * one_air) < 1e-9 and abs(r['current_single_circuit_A'] - one_air) < 1e-9 and
          abs(r['current_per_phase_total_A'] - 2 * 0.85 * one_air) < 1e-9,
          f"parallel in air: group factor entered x one circuit ({r['current_A']:.1f} A)")
    for kw, msg in ((dict(circuits=2), 'without a group factor'), (dict(circuits=2, group_factor=1.2), 'with a factor above 1')):
        try:
            rate('0-4a', **kw)
            check(False, f'parallel in air {msg} gives an error')
        except ca.AmpacityError as e:
            check(True, f'parallel in air {msg} gives an error ({e})')
    r = json.loads(ca.cable_ampacity_study({'mode': 'builder', 'cable_inputs': dict(CASE0_DIMENSIONS, circuits=2,
                                                                                    circuit_spacing_mm=1000)}))
    check(abs(r['current_A'] - rate('0-1d', circuits=2, circuit_spacing_mm=1000)['current_A']) < 1e-6,
          f"parallel: builder with 2 circuits ({r['current_A']:.2f} A)")


HDD = dict(installation_type='hdd', formation='flat', touching=False, spacing_mm=5000, depth_mm=10000, duct_material='pe',
           duct_inner_mm=160, duct_outer_mm=200, duct_filling='filled', rho_fill=1.6, bonding='single_point',
           rho_soil=1.0, theta_ambient=15)


def test_landfall():
    def rate(**ins):
        st = tb.get_case_study('0-1d')
        st['installation'] = dict({'formation': 'single', 'depth_mm': 1000, 'rho_soil': 1.0, 'theta_ambient': 20,
                                   't4_self': '2u'}, **ins)
        return ca.rate_cable(st)

    # a filled duct whose filling and wall have the resistivity of the soil is the same as direct burial
    for L in (1000, 10000):
        b = rate(type='buried', depth_mm=L)['current_A']
        d = rate(type='ducts', depth_mm=L, duct_filling='filled', rho_fill=1.0, rho_duct=1.0, duct_inner_mm=150,
                 duct_outer_mm=180)
        check(abs(d['current_A'] - b) / b < 1e-12, f'filled duct with soil resistivity = direct burial at {L} mm ({b:.2f} A)')
        T4p = d['cables'][0]['external']['T4_prime']
        check(abs(T4p - 1.0 / (2 * 3.141592653589793) * __import__('math').log(150 / 75.5)) < 1e-12,
              "filled duct: T4' = rho_fill / 2 pi ln(Dd / De)")
    try:
        rate(type='ducts', duct_filling='filled', duct_inner_mm=150, duct_outer_mm=180)
        check(False, 'filled duct without its resistivity gives an error')
    except ca.AmpacityError as e:
        check(True, f'filled duct without its resistivity gives an error ({e})')

    def build(**kw):
        return json.loads(ca.cable_ampacity_study({'mode': 'builder', 'cable_inputs': dict(CASE0_DIMENSIONS, **dict(HDD, **kw))}))

    one = build()
    check(one.get('current_A', 0) > 0 and one['hottest_cable'] == 'middle', f"landfall HDD, one circuit ({one.get('current_A', 0):.1f} A)")
    deep = build(depth_mm=15000)['current_A']
    shallow = build(depth_mm=5000)['current_A']
    check(shallow > one['current_A'] > deep, 'landfall: deeper bores rate lower')
    I20 = build(circuits=2, circuit_spacing_mm=20000)
    I50 = build(circuits=2, circuit_spacing_mm=50000)['current_A']
    check(I20['current_A'] < I50 < one['current_A'] and len(I20['cables']) == 6,
          f"landfall: two parallel HDD circuits rate lower, closer lower ({I20['current_A']:.1f} / {I50:.1f} A)")
    check(build(duct_filling='air')['current_A'] < one['current_A'], 'landfall: bentonite-filled bores rate higher than air-filled')
    check('error' in build(formation='trefoil'), 'landfall: trefoil in separate bores is refused')
    check('error' in build(spacing_mm=150), 'landfall: bores closer than their diameter are refused')


def test_route():
    import app  # noqa: WPS433
    client = app.app.test_client()

    def post(params):
        resp = client.post('/', data=json.dumps({'cable_ampacity_params': dict(params, typ='CableAmpacityIEC60287')}),
                           content_type='application/json')
        return json.loads(resp.data)

    r = post({'mode': 'rate', 'study': tb.get_case_study('8')})
    check('current_A' in r and abs(r['current_A'] - 1134.8196615454) < 1e-6, 'route: rate case 8')
    r = post({'mode': 'tb880_case', 'case_id': '7'})
    check(r.get('verification', {}).get('current_electrisim_A', 0) > 2000, 'route: tb880_case 7')
    r = post({'mode': 'builder', 'cable_inputs': CASE0_DIMENSIONS})
    check(abs(r.get('current_A', 0) - 803.1595966445) < 1e-6 and 'study' in r, 'route: builder')
    r = post({'mode': 'rate', 'study': json.dumps(tb.get_case_study('10'))})
    check(abs(r.get('current_A', 0) - 165.7415608133) < 1e-6, 'route: study sent as JSON text')
    # construction editor: the model of a TB 880 example or of the datasheet form, unrated, rates as before
    r = post({'mode': 'model', 'case_id': '8'})
    check(r.get('study') == tb.get_case_study('8') and 'current_A' not in r, 'route: model of TB 880 case 8, not rated')
    r = post({'mode': 'model', 'cable_inputs': CASE0_DIMENSIONS})
    check(abs(ca.rate_cable(r['study'])['current_A'] - 803.1595966445) < 1e-6, 'route: model of the datasheet form rates 803.16 A')
    edited = r['study']
    edited['cable']['layers'][-1]['d_out'] += 2.0
    check(ca.rate_cable(edited)['current_A'] < 803.1595966445, 'route: a thicker oversheath in the edited model rates lower')
    check('error' in post({'mode': 'model', 'case_id': 'nope'}), 'route: model of an unknown case gives an error')
    r = post({'mode': 'tb880_verification'})
    check(r.get('n_pass') == 27, 'route: tb880_verification')
    r = post({'mode': 'rate', 'study': {'cable': {'conductor': {}}}})
    check('error' in r, f"route: invalid input gives an error ({r.get('error')})")


if __name__ == '__main__':
    test_tb880()
    test_sanity()
    test_builder()
    test_small_cables()
    test_parallel_circuits()
    test_landfall()
    test_route()
    print()
    if FAILS:
        print(f'{len(FAILS)} check(s) failed')
        sys.exit(1)
    print('All cable ampacity checks passed')
