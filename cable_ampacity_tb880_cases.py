"""CIGRE TB 880 (2022) worked examples encoded as verification benchmarks for the IEC 60287 engine.

Every case study of the brochure (introductory case 0 with its sub-cases, cases 1 to 10) is described as an
Electrisim study (cable construction, installation, options). The reference values are the final results
printed in the brochure; only numbers are reproduced here. ``run_verification()`` rates every case with
``cable_ampacity_iec60287.rate_cable`` and reports the deviation from the brochure.

Notes on the inputs (where the brochure itself is not fully consistent the choice is documented):
  * case 3: the depth of 47 in is 1193.8 mm (the brochure table rounds it to 1194 mm, but all its T4 values
    are computed with 47 in); U0 = 132 790.6 V as printed.
  * case 9: the brochure prints T4''' = 0.52046 (2u form) but adds T4''' = 0.52023 (exact form, GP8) in T4;
    the final rating uses the exact form, which is what is used here.
  * case 6: losses of the copper wire screen and lead sheath are lumped at the wire screen and the F factor
    uses the lead sheath only, as in the brochure.
"""
from __future__ import annotations

import copy

import cable_ampacity_iec60287 as ca

# ---------------------------------------------------------------------------------------------------- cables

CABLE_0 = {
    'name': '132 kV 630 mm2 Cu XLPE, Al sheath',
    'cores': 1,
    'conductor': {'material': 'copper', 'R0': 28.3e-6, 'd_mm': 30.3, 'ks': 1, 'kp': 1},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.001, 'Di_mm': 64.3, 'dc_screen_mm': 33.3},
    'layers': [
        {'name': 'conductor screen', 'd_out': 33.3, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 64.3, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 66.9, 'rho': 2.5},
        {'type': 'sheath', 'name': 'Al sheath', 'material': 'aluminium', 't': 0.8, 'd_out': 68.5},
        {'name': 'PE oversheath', 'd_out': 75.5, 'rho': 3.5},
    ],
}

CABLE_1 = {
    'name': '132 kV 1200 mm2 Cu Milliken XLPE, Cu wire screen + Al foil',
    'cores': 1,
    'conductor': {'material': 'copper', 'R0': 0.0151e-3, 'd_mm': 43.1, 'ks': 0.8, 'kp': 0.37},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.001, 'Di_mm': 80.5, 'dc_screen_mm': 46.7},
    'layers': [
        {'name': 'conductor screen', 'd_out': 46.7, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 80.5, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 82.9, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': 84.3, 'rho': 12},
        {'type': 'wire_screen', 'name': 'Cu wire screen', 'material': 'copper', 'n': 57, 'd_wire': 1.77,
         'lay_length': 500, 'd_out': 87.84},
        {'name': 'water blocking tape', 'd_out': 88.4, 'rho': 12},
        {'type': 'foil', 'name': 'Al laminated foil', 'material': 'aluminium', 't': 0.2, 'd_out': 88.8},
        {'name': 'PE oversheath', 'd_out': 97.0, 'rho': 3.5},
        {'name': 'semiconductive layer', 'd_out': 98.0, 'rho': 2.5},
    ],
}

CABLE_2 = {
    'name': '30 kV 3x630 mm2 Cu XLPE submarine, lead sheaths, steel wire armour',
    'cores': 3,
    'conductor': {'material': 'copper', 'R0': 0.0283e-3, 'd_mm': 30, 'ks': 1, 'kp': 1, 's_mm': 62.1},
    'layup': {'lay_length_mm': 2152, 'core_diameter_mm': 62.1},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.004, 'Di_mm': 48.5, 'dc_screen_mm': 32.5},
    'layers': [
        {'name': 'semiconductive tape', 'd_out': 30.5, 'rho': 6},
        {'name': 'conductor screen', 'd_out': 32.5, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 48.5, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 50.3, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': 52.5, 'rho': 12},
        {'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': 2.3, 'd_out': 57.1},
        {'name': 'semiconductive PE sheath', 'd_out': 62.1, 'rho': 2.5},
        {'type': 'core_assembly'},
        {'type': 'sl_filler', 'name': 'fillers', 'rho': 6, 'D_under_armour': 137.3, 'D_assembly': 134.9,
         'D_core': 62.1},
        {'type': 'armour_wires', 'name': 'steel wire armour', 'material': 'steel', 'n': 71, 'd_wire': 6,
         'lay_length': 1785, 'd_out': 149.3, 'c_mm': 36.4},
        {'name': 'serving', 'd_out': 155.3, 'rho': 6},
    ],
}

CABLE_3 = {
    'name': '230 kV HPFF pipe-type 1266.8 mm2 Cu, stainless skid wires',
    'cores': 3,
    'conductor': {'material': 'copper', 'R0': 1.43653661e-5, 'd_mm': 46.3296, 'ks': 0.435, 'kp': 0.37,
                  's_mm': 79.959},
    'dielectric': {'eps': 2.8, 'tan_delta': 0.0014, 'Di_mm': 73.558, 'dc_screen_mm': 48.158},
    'layers': [
        {'name': 'paper-PP insulation incl. screens', 'd_out': 74.879, 'rho': 5.5, 'insulation': True},
        {'type': 'helical', 'name': 'stainless screen tapes', 'material': 'stainless_steel', 'n': 2,
         'thickness': 0.127, 'width': 22.225, 'lay_length': 19.05, 'D_lay': 74.879, 'd_mean_mm': 74.2185,
         'd_out': 74.879},
        {'type': 'helical', 'name': 'D-shaped skid wires', 'material': 'stainless_steel', 'n': 2, 'shape': 'D',
         'height': 2.54, 'width': 5.08, 'lay_length': 76.2, 'D_lay': 79.959, 'd_mean_mm': 77.419,
         'd_out': 79.959},
        {'type': 'core_assembly'},
        {'type': 'pipe_space', 'name': 'pressurised oil', 'U': 0.26, 'V': 0, 'Y': 0.0026, 'De_mm': 160.98985,
         'd_out': 206.375},
        {'type': 'pipe', 'name': 'steel pipe', 'D_inner': 206.375, 'd_out': 219.075, 'D_core': 79.959},
        {'name': 'PE pipe coating', 'd_out': 223.139, 'rho': 3.5},
    ],
}

CABLE_4 = {
    'name': '33 kV 240 mm2 Cu XLPE, Cu wire screen',
    'cores': 1,
    'conductor': {'material': 'copper', 'R0': 75.4e-6, 'd_mm': 18.4, 'ks': 1, 'kp': 1},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.004, 'Di_mm': 34.8, 'dc_screen_mm': 19.4},
    'layers': [
        {'name': 'conductor screen', 'd_out': 19.4, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 34.8, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 35.8, 'rho': 2.5},
        {'name': 'semiconductive tape', 'd_out': 36.8, 'rho': 6},
        {'type': 'wire_screen', 'name': 'Cu wire screen', 'material': 'copper', 'n': 56, 'd_wire': 0.9,
         'lay_length': 240, 'd_out': 38.6},
        {'name': 'tape', 'd_out': 39.2, 'rho': 6},
        {'name': 'PE oversheath', 'd_out': 43.6, 'rho': 3.5},
        {'name': 'semiconductive layer', 'd_out': 44.0, 'rho': 2.5},
    ],
}

CABLE_5 = {
    'name': '400 kV LPOF 2000 mm2 Cu, corrugated Al sheath',
    'cores': 1,
    'conductor': {'material': 'copper', 'R0': 0.9e-5, 'd_mm': 58.8, 'ks': 0.435, 'kp': 0.37},
    'dielectric': {'eps': 2.8, 'tan_delta': 0.0014, 'Di_mm': 111.2, 'dc_screen_mm': 60.2},
    'layers': [
        {'name': 'conductor binder', 'd_out': 59.3, 'rho': 6.0},
        {'name': 'conductor screen', 'd_out': 60.2, 'rho': 5.0},
        {'name': 'Kraft paper', 'd_out': 61.2, 'rho': 5.0, 'insulation': True},
        {'name': 'PPLP', 'd_out': 102.2, 'rho': 5.5, 'insulation': True},
        {'name': 'Kraft paper', 'd_out': 111.2, 'rho': 5.0, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 112.4, 'rho': 5.0},
        {'name': 'binder (woven Cu fabric tape)', 'd_out': 113.3, 'rho': 6.0},
        {'type': 'corrugated_sheath', 'name': 'corrugated Al sheath', 'material': 'aluminium', 't': 2.9,
         'Dit': 113.3, 'Doc': 131.4, 'wave_height': 5.9, 'pitch': 28},
        {'name': 'bitumen', 'd_out': 131.8, 'rho': 6.0},
        {'name': 'FR-MDPE serving', 'd_out': 142.8, 'rho': 3.5},
        {'name': 'semiconductive FR-MDPE', 'd_out': 148.0, 'rho': 2.5},
    ],
}

CABLE_6 = {
    'name': '400 kV 800 mm2 Cu XLPE single-core submarine, Cu wires + lead, flat steel wire armour',
    'cores': 1,
    'conductor': {'material': 'copper', 'R0': 0.0221e-3, 'd_mm': 34.7, 'ks': 1, 'kp': 1},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.001, 'Di_mm': 100.6, 'dc_screen_mm': 39.8},
    'layers': [
        {'name': 'semiconductive tape', 'd_out': 35.8, 'rho': 6},
        {'name': 'conductor screen', 'd_out': 39.8, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 100.6, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 103.7, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': 104.7, 'rho': 12},
        {'type': 'wire_screen', 'name': 'Cu wire screen', 'material': 'copper', 'n': 48, 'd_wire': 1.6,
         'lay_factor': 1.23, 'd_out': 107.9},
        {'name': 'water blocking tape', 'd_out': 109.7, 'rho': 12},
        {'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': 3.6, 'd_out': 116.9},
        {'name': 'semiconductive PE sheath', 'd_out': 122.9, 'rho': 2.5},
        {'type': 'armour_wires', 'name': 'flat steel wire armour', 'material': 'steel', 'n': 32,
         'wire_shape': 'flat', 'thickness': 2.7, 'width': 12, 'lay_factor': 1.035, 'd_out': 128.3,
         'mu_e': 400, 'gamma_deg': 45},
        {'name': 'PP yarn serving', 'd_out': 134.3, 'rho': 6},
    ],
}

CABLE_7 = {
    'name': '320 kV HVDC 2000 mm2 Cu XLPE, lead sheath, double steel wire armour',
    'cores': 1,
    'conductor': {'material': 'copper', 'R0': 9.0e-6, 'd_mm': 51.6},
    'layers': [
        {'name': 'water blocking tape', 'd_out': 52.9, 'rho': 12},
        {'name': 'conductor screen', 'd_out': 56.9, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 88.9, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 91.9, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': 93.5, 'rho': 12},
        {'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': 2.3, 'd_out': 98.1},
        {'name': 'semiconductive PE sheath', 'd_out': 104.3, 'rho': 2.5},
        {'name': 'semiconductive bedding', 'd_out': 104.6, 'rho': 6},
        {'type': 'armour_wires', 'name': 'steel wires (layer 1)', 'material': 'steel', 'n': 120, 'd_wire': 2.5,
         'd_out': 109.6},
        {'name': 'nylon tape', 'd_out': 110.4, 'rho': 6},
        {'type': 'armour_wires', 'name': 'steel wires (layer 2)', 'material': 'steel', 'n': 130, 'd_wire': 2.5,
         'd_out': 115.4},
        {'name': 'PP yarn serving', 'd_out': 123.4, 'rho': 6},
    ],
}

CABLE_8 = {
    'name': '220 kV 3x1000 mm2 Cu XLPE submarine export cable, stainless steel wire armour',
    'cores': 3,
    'conductor': {'material': 'copper', 'R0': 0.0176e-3, 'd_mm': 38.6, 'ks': 1, 'kp': 1, 's_mm': 104.6},
    'layup': {'lay_length_mm': 2750, 'core_diameter_mm': 104.6, 'apply_to_resistance': True},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.001, 'Di_mm': 88.0, 'dc_screen_mm': 42.0},
    'layers': [
        {'name': 'conductor tape', 'd_out': 39.0, 'rho': 6},
        {'name': 'conductor screen', 'd_out': 42.0, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 88.0, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 90.8, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': 92.2, 'rho': 12},
        {'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': 3.6, 'd_out': 99.4},
        {'name': 'semiconductive PE sheath', 'd_out': 104.6, 'rho': 2.5},
        {'type': 'core_assembly'},
        {'type': 'sl_filler', 'name': 'fillers and binder tapes', 'rho': 6, 'D_under_armour': 227,
         'D_assembly': 226, 'D_core': 104.6},
        {'type': 'armour_wires', 'name': 'stainless steel wire armour', 'material': 'stainless_steel',
         'magnetic': False, 'n': 140, 'd_wire': 5, 'd_out': 237},
        {'name': 'PP yarn serving', 'd_out': 245, 'rho': 6},
    ],
}

CABLE_9 = {
    'name': '110 kV 3-core Cu XLPE, Al-PE laminate, flat steel wire armour (retrofit in steel pipe)',
    'cores': 3,
    'conductor': {'material': 'copper', 'R0': 4.70e-5, 'd_mm': 23.8, 'ks': 1, 'kp': 1, 's_mm': 52.1},
    'layup': {'lay_length_mm': 2237, 'core_diameter_mm': 52.1},
    'dielectric': {'eps': 2.5, 'tan_delta': 0.001, 'Di_mm': 45.4, 'dc_screen_mm': 25.4},
    'layers': [
        {'name': 'conductor screen', 'd_out': 25.4, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': 45.4, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': 47.0, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': 47.8, 'rho': 12},
        {'type': 'foil', 'name': 'Al laminated sheath', 'material': 'aluminium', 't': 0.15, 'd_out': 48.1},
        {'name': 'PE sheath', 'd_out': 52.1, 'rho': 3.5},
        {'type': 'core_assembly'},
        {'type': 'sl_filler', 'name': 'bedding and voids', 'rho': 6, 'D_under_armour': 114.7, 'D_assembly': 113,
         'D_core': 52.1},
        {'type': 'armour_wires', 'name': 'flat steel wire armour', 'material': 'steel', 'n': 42,
         'wire_shape': 'flat', 'thickness': 1.2, 'width': 7, 'lay_length': 1053, 'dA_mm': 104.7518352105,
         'c_mm': 30.45, 'd_out': 117},
    ],
}

CABLE_10 = {
    'name': '8/10 kV 3x95 mm2 Al PILC belted, lead sheath, steel tape armour',
    'cores': 3,
    'conductor': {'material': 'aluminium', 'R0': 0.32e-3, 'd_mm': 11.0, 'shape': 'sector', 'dx_mm': 11.0,
                  't_between_mm': 4.7, 'ks': 1, 'kp': 0.8, 'alpha20': 4.03e-3},
    'dielectric': {'formula': 'belted_sector', 'eps': 4.0, 'tan_delta': 0.01, 'dx': 11.0, 'da': 36.0, 'r1': 14.1,
                   't_between': 4.7},
    'layers': [
        {'type': 'belted_insulation', 'name': 'impregnated paper (belted)', 'rho': 6.0, 'dx': 11.0,
         't_between': 4.7, 'da': 36.0, 'r1': 14.1},
        {'type': 'core_assembly'},
        {'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': 2.0, 'd_out': 40.0},
        {'name': 'bedding', 'd_out': 46.0, 'rho': 6.0},
        {'type': 'armour_tape', 'name': 'steel tape armour', 'n_tapes': 2, 'thickness': 0.8, 'width': 50, 'gap': 25,
         'D_under': 46.0, 'd_out': 49.2, 'mu': 300},
        {'name': 'PVC sheath', 'd_out': 55.0, 'rho': 5.0},
    ],
}

# ---------------------------------------------------------------------------------------------------- cases

_BURIED_TREFOIL_0 = {'type': 'buried', 'formation': 'trefoil', 'touching': True, 'depth_mm': 1000, 'rho_soil': 1.0,
                     'theta_ambient': 20}
_DUCTS_0_2 = {'type': 'ducts', 'formation': 'trefoil', 'spacing_mm': 140, 't4_method': 'iec_trefoil_touching_ducts',
              'depth_mm': 1000, 'rho_soil': 1.0, 'theta_ambient': 20, 'U': 1.87, 'V': 0.312, 'Y': 0.0037,
              'duct_inner_mm': 119.4, 'duct_outer_mm': 140, 'rho_duct': 3.5}
_DUCTS_0_3 = {'type': 'ducts', 'formation': 'flat', 'spacing_mm': 165, 'depth_mm': 1000, 'rho_soil': 1.0,
              'rho_medium': 0.8, 'theta_ambient': 20, 'U': 1.87, 'V': 0.312, 'Y': 0.0037, 'duct_inner_mm': 118.6,
              'duct_outer_mm': 125, 'rho_duct': 6.0,
              'duct_bank': {'x_mm': 325, 'y_mm': 655, 'depth_mm': 1000, 'rho_native': 1.0, 'N': 3}}
_AIR_0_4 = {'type': 'air', 'formation': 'trefoil', 'touching': True, 'theta_ambient': 25, 'Z': 0.96, 'E': 1.25,
            'g': 0.2, 'solar': True, 'sigma': 0.4, 'H': 1000}
_TROUGH_0_5 = {'type': 'trough', 'formation': 'flat', 'touching': True, 'theta_ambient': 25, 'Z': 0.62, 'E': 1.95,
               'g': 0.25, 'trough_perimeter_m': 1.27}


def _study(cable, inst, voltage_kv=None, theta_max=90, freq=50, options=None, **extra):
    st = {'frequency_hz': freq, 'theta_max': theta_max, 'cable': cable, 'installation': inst,
          'options': options or {}}
    if voltage_kv is not None:
        st['voltage_kv'] = voltage_kv
    st.update(extra)
    return st


NO_EDDY = {'include_eddy': False}

# id, title, brochure section, study, reference current (A), reference intermediate values
CASES = [
    ('0-1a', 'Case 0-1: buried trefoil touching, both-ends bonding, IEC (circulating losses only)', 'TB 880 4.6',
     _study(CABLE_0, _BURIED_TREFOIL_0, 132, options=NO_EDDY), 821.7763334392,
     {'T1': 0.4198714890, 'T3': 0.08671937479, 'T4_effective': 1.594692892, 'R_ac': 3.952152638e-5,
      'Wd': 0.3851382172}),
    ('0-1b', 'Case 0-1: as 0-1a with the exact T4 expression ln(u+sqrt(u^2-1)) (GP8)', 'TB 880 4.6',
     _study(CABLE_0, dict(_BURIED_TREFOIL_0, t4_self='exact'), 132, options=NO_EDDY), 821.8113708239, {}),
    ('0-1c', 'Case 0-1: single-point bonding (eddy current losses only)', 'TB 880 4.6',
     _study(CABLE_0, dict(_BURIED_TREFOIL_0, bonding='single_point'), 132), 886.1752854720, {}),
    ('0-1d', 'Case 0-1: both-ends bonding, circulating + eddy losses with F (GP6, GP31)', 'TB 880 4.6',
     _study(CABLE_0, _BURIED_TREFOIL_0, 132), 803.1595966445, {}),
    ('0-2a', 'Case 0-2: touching HDPE ducts in trefoil, circulating losses only', 'TB 880 4.7',
     _study(CABLE_0, _DUCTS_0_2, 132, options=NO_EDDY), 682.8144648700, {}),
    ('0-2b', 'Case 0-2: touching HDPE ducts in trefoil, circulating + eddy losses with F', 'TB 880 4.7',
     _study(CABLE_0, _DUCTS_0_2, 132), 679.8409804502, {}),
    ('0-3a', 'Case 0-3: PVC ducts in flat formation in a concrete duct bank, circulating losses only',
     'TB 880 4.8', _study(CABLE_0, _DUCTS_0_3, 132, options=NO_EDDY), 634.0734189920, {}),
    ('0-3b', 'Case 0-3: duct bank, single-point bonding', 'TB 880 4.8',
     _study(CABLE_0, dict(_DUCTS_0_3, bonding='single_point'), 132), 904.5519955345, {}),
    ('0-3c', 'Case 0-3: duct bank, circulating + eddy losses with F', 'TB 880 4.8',
     _study(CABLE_0, _DUCTS_0_3, 132), 633.0356512622, {}),
    ('0-4a', 'Case 0-4: free air, trefoil touching, solar radiation, circulating losses only', 'TB 880 4.9',
     _study(CABLE_0, _AIR_0_4, 132, options=NO_EDDY), 990.9416387529, {}),
    ('0-4b', 'Case 0-4: free air, protected from solar radiation', 'TB 880 4.9',
     _study(CABLE_0, dict(_AIR_0_4, solar=False), 132, options=NO_EDDY), 1141.3666669276, {}),
    ('0-4c', 'Case 0-4: free air with solar radiation, single-point bonding', 'TB 880 4.9',
     _study(CABLE_0, dict(_AIR_0_4, bonding='single_point'), 132), 1046.4864768318, {}),
    ('0-4d', 'Case 0-4: free air with solar radiation, circulating + eddy losses with F', 'TB 880 4.9',
     _study(CABLE_0, _AIR_0_4, 132), 974.2802128208, {}),
    ('0-5a', 'Case 0-5: unfilled trough, flat touching, circulating losses only', 'TB 880 4.10',
     _study(CABLE_0, _TROUGH_0_5, 132, options=NO_EDDY), 764.5620467857, {}),
    ('0-5b', 'Case 0-5: unfilled trough, circulating + eddy losses with F', 'TB 880 4.10',
     _study(CABLE_0, _TROUGH_0_5, 132), 754.86062387371, {}),
    ('1a', 'Case 1: 132 kV buried trefoil touching, wire screen + foil, both-ends bonding', 'TB 880 5.1',
     _study(CABLE_1, _BURIED_TREFOIL_0, 132), 990.5401450554,
     {'T1': 0.3789088974, 'T2': 0.0121371405, 'T3': 0.0852501103, 'R_ac': 2.2150525415e-5,
      'Wd': 0.4654100053}),
    ('1b', 'Case 1: 132 kV flat 500 mm, unbalanced cross bonding (p=1, q=1.2), no transposition', 'TB 880 5.2',
     _study(CABLE_1, {'type': 'buried', 'formation': 'flat', 'spacing_mm': 500, 'depth_mm': 1000, 'rho_soil': 1.0,
                      'theta_ambient': 20, 'bonding': 'cross_bonded_unbalanced', 'xb_p': 1, 'xb_q': 1.2}, 132),
     1460.4545417538, {'T4_effective': None}),
    ('2', 'Case 2: 30 kV 3-core submarine array cable buried in the seabed', 'TB 880 6',
     _study(CABLE_2, {'type': 'buried', 'formation': 'single', 'depth_mm': 1000, 'rho_soil': 0.7,
                      'theta_ambient': 15}, 30), 838.3399739336,
     {'R_ac': 4.2109811659e-5, 'Wd': 0.1316852157, 'T1': 0.3578707848, 'T2': 0.0779300464, 'T3': 0.0376252079,
      'T4_effective': 0.3617633359, 'lambda1': 0.1628367815, 'lambda2': 0.4206526837}),
    ('3', 'Case 3: 230 kV HPFF pipe-type cable, special backfill, load factor 0.8', 'TB 880 7',
     _study(CABLE_3, {'type': 'buried', 'formation': 'single', 'depth_mm': 1193.8, 'rho_soil': 1.0,
                      'rho_backfill': 0.55, 'theta_ambient': 25, 'load_factor': 0.8,
                      'backfill': {'x_mm': 500, 'y_mm': 1000, 'depth_mm': 1100, 'N': 1}},
            None, theta_max=85, freq=60, u0_kv=132.7906), 1187.3557487000,
     {'T2': 0.0674888479, 'T3': 0.0102388601, 'lambda1': 0.0028234724, 'lambda2': 0.3804818223}),
    ('4', 'Case 4: 33 kV land cable, trefoil touching, wire screen with 47.5 % cover', 'TB 880 8',
     _study(CABLE_4, _BURIED_TREFOIL_0, 33), 537.4631099368,
     {'R_ac': 9.762868345e-5, 'Wd': 0.10842143853, 'T1': 0.4110322351, 'T3': 0.12419418991,
      'T4_effective': 1.8524966955, 'lambda1': 0.0435122656}),
    ('5a', 'Case 5: 400 kV LPOF, corrugated Al sheath, trefoil touching, both-ends bonding', 'TB 880 9.1',
     _study(CABLE_5, _BURIED_TREFOIL_0, 400, theta_max=85), 903.6213914485,
     {'Wd': 5.9461483662, 'T1': 0.6158458706, 'T3': 0.1720959842, 'T4_effective': 1.2733210478,
      'lambda1': 2.1163740105}),
    ('5b', 'Case 5: 400 kV LPOF, flat 500 mm, balanced cross bonding', 'TB 880 9.2',
     _study(CABLE_5, {'type': 'buried', 'formation': 'flat', 'spacing_mm': 500, 'depth_mm': 1000, 'rho_soil': 1.0,
                      'theta_ambient': 20, 'bonding': 'cross_bonded'}, 400, theta_max=85), 1590.2251479060,
     {'lambda1': 0.1170631205, 'T3': 0.1075599901}),
    ('6', 'Case 6: 400 kV single-core submarine, flat 10 m, magnetic armour bonded to sheath', 'TB 880 10',
     _study(CABLE_6, {'type': 'buried', 'formation': 'flat', 'spacing_mm': 10000, 'depth_mm': 1067.15,
                      'rho_soil': 0.7, 'theta_ambient': 15}, 400,
            options={'lump_sheath_losses': True, 'F_basis': 'eddy_layer'}), 1039.4347828913,
     {'R_ac': 3.2222847660e-5, 'Wd': 2.5095896112, 'T1': 0.61888739234, 'T2': 0.05151277491,
      'T3': 0.04364489953, 'lambda1': 1.0800121517, 'lambda2': 1.0799516782}),
    ('7', 'Case 7: 320 kV HVDC bipole, limited by the temperature drop across the insulation (10.7 K)',
     'TB 880 11', _study(CABLE_7, {'type': 'buried', 'formation': 'bipole', 'spacing_mm': 2000, 'depth_mm': 1000,
                                  'rho_soil': 0.8, 'theta_ambient': 15}, None, theta_max=70, dc=True,
                         delta_theta_ins_max=10.7), 2046.4286136895,
     {'theta_conductor': 56.1643472556, 'T1': 0.3712553097, 'T2': 0.0340718397, 'T3': 0.0640058386,
      'T4_effective': 0.4869172368}),
    ('8', 'Case 8: 220 kV 3-core submarine export cable', 'TB 880 12',
     _study(CABLE_8, {'type': 'buried', 'formation': 'single', 'depth_mm': 1000, 'rho_soil': 0.7,
                      'theta_ambient': 15}, 220), 1134.8196615454,
     {'R_ac': 2.7277156257e-5, 'Wd': 0.9629518229, 'T1': 0.48728714947, 'T2': 0.02641373992,
      'T3': 0.03170182109, 'T4_effective': 0.3107202651, 'lambda1': 0.4557096608}),
    ('9', 'Case 9: 110 kV 3-core armoured cable retrofitted in a PE-covered steel pipe', 'TB 880 13',
     _study(CABLE_9, {'type': 'ducts', 'formation': 'single', 'depth_mm': 1000, 'rho_soil': 1.0, 'theta_ambient': 20,
                      'U': 5.2, 'V': 1.4, 'Y': 0.011, 'De_mm': 105.9518352105, 'duct_inner_mm': 146,
                      'duct_outer_mm': 152, 'rho_duct': 3.5}, 110), 572.4336357055,
     {'R_ac': 6.3680618159e-5, 'Wd': 0.3043747162, 'T1': 0.3936635440, 'T2': 0.07330740743,
      'T4_effective': 0.7607649566, 'lambda1': 0.04261394196, 'lambda2': 0.1370192514}),
    ('10', 'Case 10: 10 kV 3-core PILC belted cable, sector conductors, steel tape armour', 'TB 880 14',
     _study(CABLE_10, {'type': 'buried', 'formation': 'single', 'depth_mm': 1000, 'rho_soil': 1.0,
                       'theta_ambient': 15}, 10, theta_max=50), 165.7415608133,
     {'R_ac': 3.5935706012e-4, 'Wd': 0.0376219659, 'T1': 0.8045689810, 'T2': 0.1334628239, 'T3': 0.0886807855,
      'T4_effective': 0.6822220147, 'lambda1': 4.7915004419e-3, 'lambda2': 1.2858077452e-3}),
]


def case_ids():
    return [c[0] for c in CASES]


def get_case_study(case_id):
    for c in CASES:
        if c[0] == case_id:
            return copy.deepcopy(c[3])
    raise KeyError(case_id)


def run_case(case_id):
    for cid, title, ref_sec, study, I_ref, refs in CASES:
        if cid != case_id:
            continue
        res = ca.rate_cable(copy.deepcopy(study))
        hot = next(c for c in res['cables'] if c['label'] == res['hottest_cable'])
        checks = []
        for k, v in refs.items():
            if v is None:
                continue
            got = hot.get(k)
            dev = (got - v) / v if v else got
            checks.append({'quantity': k, 'brochure': v, 'electrisim': got, 'rel_deviation': dev})
        dev = (res['current_A'] - I_ref) / I_ref
        return {'id': cid, 'title': title, 'reference': ref_sec, 'cable': study['cable'].get('name', ''),
                'current_brochure_A': I_ref, 'current_electrisim_A': res['current_A'],
                'deviation_A': res['current_A'] - I_ref, 'rel_deviation': dev,
                'limited_by': res['limited_by'], 'hottest_cable': res['hottest_cable'],
                'checks': checks}
    raise KeyError(case_id)


def run_verification(tolerance=1e-5):
    rows = [run_case(cid) for cid in case_ids()]
    for r in rows:
        r['pass'] = abs(r['rel_deviation']) <= tolerance and all(abs(c['rel_deviation']) <= 1e-4 for c in r['checks'])
    return {
        'standard': 'IEC 60287-1-1 / IEC 60287-2-1, CIGRE TB 880 worked examples',
        'tolerance_rel': tolerance,
        'n_cases': len(rows),
        'n_pass': sum(1 for r in rows if r['pass']),
        'max_abs_deviation_A': max(abs(r['deviation_A']) for r in rows),
        'cases': rows,
    }


if __name__ == '__main__':
    out = run_verification()
    print(f"{'case':6} {'brochure (A)':>16} {'Electrisim (A)':>16} {'dev (A)':>12} {'rel':>10}  ok")
    for r in out['cases']:
        print(f"{r['id']:6} {r['current_brochure_A']:16.6f} {r['current_electrisim_A']:16.6f} "
              f"{r['deviation_A']:12.6f} {r['rel_deviation']:10.2e}  {'PASS' if r['pass'] else 'FAIL'}")
        for c in r['checks']:
            if abs(c['rel_deviation']) > 1e-6:
                print(f"       {c['quantity']:14} brochure {c['brochure']:.10g}  electrisim {c['electrisim']:.10g}  "
                      f"rel {c['rel_deviation']:.2e}")
    print(f"{out['n_pass']}/{out['n_cases']} cases within {out['tolerance_rel']:.0e}")
