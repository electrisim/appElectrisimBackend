"""Battery, inrush, current transformer, transformer ageing, generator set, lightning risk, DC railway.

Run with ``python samples/test_network_studies_equipment.py``.
"""
from __future__ import annotations

import math

from network_study_helpers import ok, run_all, study

import numpy as np

from network_studies import battery_sizing, ct_saturation, transformer_inrush, transformer_thermal


def test_section_method():
    """Two periods by hand: 40 A for 60 min, then 100 A for 10 min, Kt = 2 at 70 min, 1.9 at 60, 1.0 at 10."""
    kt = {1.0: 1.9, 7 / 6: 2.0, 1 / 6: 1.0}

    def factor(hours):
        return next(v for k, v in kt.items() if abs(k - hours) < 1e-9)
    assert np.allclose(battery_sizing.sections([(40, 1.0), (100, 1 / 6)], factor), [40 * 1.9, 40 * 2.0 + 60 * 1.0])
    out = ok(study('battery_sizing', duty='40; 60; control\n100; 10; motors\nrandom; 20; 1', factors='1; 0.9\n10; 1.0\n60; 1.9\n70; 2.0\n480; 8', temperature=25, margin_percent=0, aging=1.0, size_step=1))
    assert abs(out['needed'] - (140 + 20 * 0.9)) < 1e-6 and out['size'] == 158 and out['cells'] == 55, out['needed']
    cold = ok(study('battery_sizing', duty='40; 60\n100; 10', temperature=5, aging=1.25))
    assert cold['verdict']['tone'] == 'good' and cold['lowest'] >= 0.875 * 110 - 0.5, cold['verdict']
    # a battery of exactly the needed size is used up at the end of a constant discharge
    one = ok(study('battery_sizing', duty='50; 180', temperature=25, margin_percent=0, aging=1.0, size_step=0.01))
    assert abs(one['used'] - 1) < 0.01 and abs(one['lowest'] - 0.875 * 110) < 0.6, (one['used'], one['lowest'])
    small = ok(study('battery_sizing', duty='50; 180', capacity_ah=60))
    assert small['verdict']['tone'] == 'bad'


def test_inrush():
    # no losses: the first peak is (2 + remanence - knee) / (air + grid)
    _t, line, _bus = transformer_inrush.simulate(1.2, 0.15, 0.05, 0.0, [0.7], 0.0, 50, 0.04, 1, 'star')
    assert abs(np.abs(line).max() - (2.7 - 1.2) / 0.2) < 0.02, np.abs(line).max()
    out = ok(study('transformer_inrush'))
    assert 3 < out['peak'] < 15 and 10 < out['second'] < 80 and out['dip'] > 0, (out['peak'], out['second'], out['dip'])
    assert ok(study('transformer_inrush', moment='best', phases='one'))['peak'] < 0.1
    strong, weak = (ok(study('transformer_inrush', sk_mva=s))['peak'] for s in (5000, 20))
    assert strong > weak
    assert ok(study('transformer_inrush', pickup=1))['verdict']['tone'] == 'bad'


def test_current_transformer():
    # without a DC part a 5P20 with its rated burden follows 20 times the rated current, not 40 times
    base = dict(primary_a=600, secondary_a=1, rct_ohm=3, rated_va=10, alf=20, burden_ohm=10, x_r=0, offset_percent=0)
    assert abs(ok(study('ct_saturation', **base, fault_ka=6))['actual'] - 20) < 1e-9
    assert ok(study('ct_saturation', **base, fault_ka=5))['saturation_s'] is None and ok(study('ct_saturation', **base, fault_ka=24))['saturation_s'] is not None
    dc = ok(study('ct_saturation', **{**base, 'x_r': 20, 'offset_percent': 100}, fault_ka=10))
    assert dc['saturation_s'] is not None and dc['saturation_s'] < 0.03 and abs(dc['k_td'] - (1 + 20 * (1 - math.exp(-0.02 / (20 / (100 * math.pi)))))) < 1e-6
    good = ok(study('ct_saturation', **{**base, 'x_r': 20, 'offset_percent': 100, 'burden_ohm': 0.5}, fault_ka=1.5))
    assert good['verdict']['tone'] == 'good', good['verdict']
    # a core that never saturates passes the current on unchanged
    t = np.arange(400) / 20000
    i = 5 * np.sin(100 * math.pi * t)
    assert np.abs(ct_saturation.waveform(i, 2.0, 1e4, 50, 0.02) - i).max() < 1e-3


def test_transformer_ageing():
    flat = ok(study('transformer_thermal', profile='1', ambient='20', oil_rise=55, hot_rise=23))
    assert abs(flat['hot'] - 98) < 0.2 and abs(flat['rate'] - 1) < 0.03 and abs(flat['normal'] - 1) < 0.01, (flat['hot'], flat['rate'], flat['normal'])
    data = transformer_thermal.COOLING['onaf']
    oil, _hot = transformer_thermal.temperatures(np.full(1440, 1.3), np.full(1440, 10.0), 1.0, data, 6.0)
    assert abs(oil[-1] - (10 + 52 * ((1 + 6 * 1.69) / 7) ** 0.8)) < 0.1
    day = ok(study('transformer_thermal'))
    assert day['thermal'] >= day['normal'] > 1.0 and ok(study('transformer_thermal', peak_percent=170))['verdict']['tone'] == 'bad'


def test_generator_set():
    out = ok(study('generator_set', steps='0; 200; 0.9; ; ; lights\n8; 150; 0.86; 6; 3; pump', s_kva=1000))
    first, pump = out['steps']
    q = 200 / 0.9 * math.sqrt(1 - 0.81) / 1000
    assert abs(first['dv'] - 100 * q * 0.18) < 1.2 and pump['dv'] > first['dv'] and 0 < first['df'] < 8, out['steps']
    late = ok(study('generator_set', steps='0; 900; 0.9', s_kva=1000))
    assert late['verdict']['tone'] == 'bad'


if __name__ == '__main__':
    run_all(dict(globals()))
