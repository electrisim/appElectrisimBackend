"""Limits, provisional source data and report registers of the harmonic assessment study.

Static content used by ``harmonic_assessment_electrisim``:

- IEC 61000-3-6 planning levels (MV, HV-EHV), IEC 61000-2-2 / 61000-2-4 class 2 compatibility levels
  (LV), the IEC 61000-3-6 summation exponents and the emission allocation of a single installation;
- generic (provisional) harmonic current spectra of a full-converter wind turbine and of an MMC
  STATCOM. They stand in for the manufacturer data only until it is received and are labelled as
  generic data wherever they are used;
- the skeletons of the study registers: applicable requirements, hold points, minimum acceptance
  criteria, deliverables, and the commissioning measurement plan.

The TSO-specific documents (conditions of connection, emission allocation, impedance loci,
background distortion) are not part of the network model. They are listed as open items and the
generic values used in their place are labelled as assumptions.
"""
from __future__ import annotations

import math

# ----------------------------------------------------------------------------------------------
# limits
# ----------------------------------------------------------------------------------------------

LEVEL_TABLES = {
    'lv': {
        'thd': 8.0,
        'odd': {5: 6.0, 7: 5.0, 11: 3.5, 13: 3.0},
        'odd_rest': lambda h: 2.27 * 17.0 / h - 0.27,
        'triplen': {3: 5.0, 9: 1.5, 15: 0.4, 21: 0.3},
        'triplen_rest': 0.2,
        'even': {2: 2.0, 4: 1.0, 6: 0.5, 8: 0.5},
        'even_rest': lambda h: 0.25 * 10.0 / h + 0.25,
        'source': 'IEC 61000-2-2 / IEC 61000-2-4 class 2 compatibility levels (LV)',
        'kind': 'compatibility level',
    },
    'mv': {
        'thd': 6.5,
        'odd': {5: 5.0, 7: 4.0, 11: 3.0, 13: 2.5},
        'odd_rest': lambda h: 1.9 * 17.0 / h - 0.2,
        'triplen': {3: 4.0, 9: 1.2, 15: 0.3, 21: 0.2},
        'triplen_rest': 0.2,
        'even': {2: 1.8, 4: 1.0, 6: 0.5, 8: 0.5},
        'even_rest': lambda h: 0.25 * 10.0 / h + 0.22,
        'source': 'IEC 61000-3-6 planning levels (MV)',
        'kind': 'planning level',
    },
    'hv': {
        'thd': 3.0,
        'odd': {5: 2.0, 7: 2.0, 11: 1.5, 13: 1.5},
        'odd_rest': lambda h: 1.2 * 17.0 / h,
        'triplen': {3: 2.0, 9: 1.0, 15: 0.3, 21: 0.2},
        'triplen_rest': 0.2,
        'even': {2: 1.4, 4: 0.8, 6: 0.4, 8: 0.4},
        'even_rest': lambda h: 0.19 * 10.0 / h + 0.16,
        'source': 'IEC 61000-3-6 planning levels (HV-EHV)',
        'kind': 'planning level',
    },
}


def level_key(vn_kv):
    """'lv' (up to 1 kV), 'mv' (up to 35 kV) or 'hv' (above 35 kV), as IEC 61000-3-6."""
    if vn_kv <= 1.0:
        return 'lv'
    if vn_kv <= 35.0:
        return 'mv'
    return 'hv'


def harmonic_level(h, vn_kv):
    """Planning (MV, HV) or compatibility (LV) level of order h in % of the fundamental voltage."""
    t = LEVEL_TABLES[level_key(vn_kv)]
    h = int(h)
    if h % 2 == 0:
        return float(t['even'].get(h, t['even_rest'](h)))
    if h % 3 == 0:
        return float(t['triplen'].get(h, t['triplen_rest']))
    return float(t['odd'].get(h, max(t['odd_rest'](h), 0.1)))


def thd_level(vn_kv):
    return LEVEL_TABLES[level_key(vn_kv)]['thd']


def level_source(vn_kv):
    return LEVEL_TABLES[level_key(vn_kv)]['source']


def summation_exponent(h):
    """IEC 61000-3-6 summation exponent: 1 below the 5th, 1.4 from the 5th to the 10th, 2 above."""
    if h < 5:
        return 1.0
    if h <= 10:
        return 1.4
    return 2.0


def allocation(h, planning, background, s_i, s_t):
    """Emission limit of one installation, IEC 61000-3-6 (HV-EHV, simplified stage 2), in %.

    The global contribution available to the installations at the node is what the planning level
    leaves after the background, G_h = (L_h^a - B_h^a)^(1/a); the installation's share is
    E_Uh = G_h (S_i / S_t)^(1/a)."""
    a = summation_exponent(h)
    g = max(planning ** a - background ** a, 0.0) ** (1.0 / a)
    return g * (max(s_i, 1e-9) / max(s_t, s_i, 1e-9)) ** (1.0 / a)


# ----------------------------------------------------------------------------------------------
# generic source data (provisional, replaced by the manufacturer data)
# ----------------------------------------------------------------------------------------------

_WTG_TABLE = {2: 0.20, 3: 0.20, 4: 0.12, 5: 1.10, 6: 0.08, 7: 0.80, 8: 0.08, 9: 0.10, 10: 0.07,
              11: 0.45, 12: 0.05, 13: 0.35, 14: 0.05, 15: 0.06, 16: 0.05, 17: 0.25, 18: 0.04,
              19: 0.20, 20: 0.04, 21: 0.05, 22: 0.04, 23: 0.15, 24: 0.04, 25: 0.15}
_STATCOM_TABLE = {2: 0.03, 3: 0.03, 4: 0.02, 5: 0.10, 7: 0.10, 11: 0.05, 13: 0.05}


def generic_wtg_emission(h):
    """Generic full-converter wind turbine: harmonic current in % of rated current.

    Illustrative 95th-percentile values of the kind an IEC 61400-21-1 test report gives (largest of
    the power bins). Not manufacturer data."""
    h = int(h)
    if h in _WTG_TABLE:
        return _WTG_TABLE[h]
    if h % 2 == 0:
        return 0.03
    if h % 3 == 0:
        return 0.04
    return 0.10 if h <= 37 else 0.08


def generic_statcom_emission(h):
    """Generic modular multilevel STATCOM: harmonic current in % of rated current (illustrative)."""
    h = int(h)
    if h in _STATCOM_TABLE:
        return _STATCOM_TABLE[h]
    return 0.02 if h % 2 == 0 else 0.03


def parse_order_values(text):
    """'5:1.1, 7:0.8; 11:0.45', a table with one order per row ('5 1.1', '5;1,1', '5<tab>1.1') or a
    dict -> {order: value}."""
    out = {}
    if isinstance(text, dict):
        items = text.items()
    else:
        items = []
        for line in str(text or '').splitlines():
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            if ':' in line:
                for token in line.replace(';', ',').split(','):
                    if ':' in token:
                        k, v = token.split(':', 1)
                        items.append((k, v))
                continue
            if ';' in line or '\t' in line:
                parts = [t.strip().replace(',', '.') for t in line.replace('\t', ';').split(';') if t.strip()]
            else:
                parts = [t for t in line.replace(',', ' ').split() if t]
            if len(parts) >= 2:
                items.append((parts[0], parts[1]))
    for k, v in items:
        try:
            h = int(float(str(k).strip()))
            val = float(str(v).strip())
        except (TypeError, ValueError):
            continue
        if 1 < h <= 100 and math.isfinite(val) and val >= 0:
            out[h] = val
    return out


# ----------------------------------------------------------------------------------------------
# registers
# ----------------------------------------------------------------------------------------------

DATA_CLASSES = ('verified OEM', 'provisional OEM', 'assumed', 'generic', 'estimated', 'requires confirmation')

REQUIREMENTS = [
    # id, title, issuer, reference, classification, location, what the study uses
    ('R01', 'Conditions of connection: harmonic emission limits and allocation at the PoC', 'TSO',
     'project-specific', 'emission allocation', 'PoC', 'tso'),
    ('R02', 'Connection agreement: power quality obligations and the compliance process', 'TSO / owner',
     'project-specific', 'mandatory requirement', 'PoC', 'tso'),
    ('R03', 'Transmission grid code: power quality requirements and the study methodology', 'TSO',
     'grid code clause on power quality', 'mandatory requirement', 'PoC', 'tso'),
    ('R04', 'Frequency-dependent network impedance at the PoC (impedance loci per order, positive, negative and zero sequence; normal, contingency and future cases)',
     'TSO', 'project-specific data', 'data source', 'PoC', 'tso'),
    ('R05', 'Background harmonic distortion at the PoC (magnitudes, phase angles, correlation with the impedance cases)',
     'TSO', 'project-specific data', 'data source', 'PoC', 'tso'),
    ('R06', "Employer's requirements: internal power quality, equipment duty, filter philosophy", 'Employer',
     'project specification', 'mandatory requirement', 'OWF', 'tso'),
    ('R07', 'IEC 61000-3-6: planning levels for HV-EHV systems', 'IEC', 'IEC TR 61000-3-6:2008, Table 2',
     'planning level', 'PoC', 'used'),
    ('R08', 'IEC 61000-3-6: summation law and emission allocation to a single installation', 'IEC',
     'IEC TR 61000-3-6:2008, clauses 8 and 9', 'emission allocation (method)', 'PoC', 'used'),
    ('R09', 'IEC 61000-4-7: harmonic measurement (grouping, 200 ms windows)', 'IEC', 'IEC 61000-4-7',
     'measurement method', 'commissioning', 'used'),
    ('R10', 'IEC 61000-4-30 Class A: power quality measurement and aggregation', 'IEC', 'IEC 61000-4-30',
     'measurement method', 'commissioning', 'used'),
    ('R11', 'IEC 61000-2-4 class 2 / IEC 61000-2-2: compatibility levels in plant networks (LV)', 'IEC',
     'IEC 61000-2-4, IEC 61000-2-2', 'compatibility level', 'WTG terminals', 'used'),
    ('R12', 'IEC 61000-3-6: planning levels for MV and HV used as internal design criteria', 'IEC',
     'IEC TR 61000-3-6:2008, Table 2', 'planning level (internal design criterion)', 'OWF busbars', 'used'),
    ('R13', 'EN 50160: voltage characteristics of public networks', 'CENELEC', 'EN 50160', 'guidance',
     'PoC', 'reference'),
    ('R14', 'IEC 61400-21-1: harmonic current emission of wind turbines (test report data)', 'IEC',
     'IEC 61400-21-1', 'measurement method / data source', 'WTG', 'oem'),
    ('R15', 'IEC TR 61400-21-3: harmonic models of wind turbines and wind farms', 'IEC', 'IEC TR 61400-21-3',
     'guidance', 'WTG', 'reference'),
    ('R16', 'Regulation (EU) 2016/631 (RfG): power quality requirements specified by the TSO', 'EU',
     'Article 14 ff. (via national implementation)', 'mandatory requirement (framework)', 'PoC', 'reference'),
    ('R17', 'IEEE C57.110: transformer capability with non-sinusoidal load currents', 'IEEE', 'IEEE C57.110',
     'guidance (equipment duty)', 'transformers', 'used'),
    ('R18', 'IEC 60871-1: shunt capacitors, permissible overvoltage and overcurrent', 'IEC', 'IEC 60871-1',
     'equipment standard', 'filters', 'used'),
    ('R19', 'IEC 60076-6: reactors', 'IEC', 'IEC 60076-6', 'equipment standard', 'shunt reactors, filter reactors',
     'reference'),
    ('R20', 'CIGRE TB 766: network modelling for harmonic studies', 'CIGRE', 'TB 766 (2019)', 'guidance',
     'all', 'used'),
    ('R21', 'CIGRE TB 928: multi-frequency stability of converter-based modern power systems', 'CIGRE',
     'TB 928 (2024)', 'guidance', 'all', 'used'),
    ('R22', 'Kocewiak (2012): harmonics in large offshore wind farms (aggregation, phase-angle diversity, resonance movement)',
     'academic', 'PhD thesis, Aalborg University', 'guidance', 'all', 'used'),
]

HOLD_POINTS = [
    ('HP1', 'Study basis approval', 'before detailed modelling'),
    ('HP2', 'Input-data and model review', 'before the compliance calculations'),
    ('HP3', 'OEM model availability', 'before the final harmonic-stability conclusions'),
    ('HP4', 'Mitigation concept selection', 'before the filter design is progressed'),
    ('HP5', 'Final filter parameters', 'before procurement'),
    ('HP6', 'As-built data update', 'before energisation'),
    ('HP7', 'Measurement validation', 'before the final closure of the harmonic compliance obligations'),
]

ACCEPTANCE_CRITERIA = [
    'Compliance with the project-specific harmonic limits at the Point of Connection',
    'Acceptable harmonic voltage and current levels within the OWF',
    'Acceptable harmonic stress on cables, transformers, reactors, filters and converters',
    'Assessment of all material TSO impedance and background cases',
    'Assessment of the relevant normal and contingency configurations',
    'Assessment of varying WTG numbers and operating points',
    'Justified harmonic aggregation',
    'Adequate frequency-scan resolution',
    'Identification and explanation of the critical resonances',
    'Assessment of component tolerances and model uncertainty',
    'Use of final OEM models, or a clearly defined mandatory reassessment',
    'Harmonic stability screening, and detailed assessment where required',
    'Robust performance of any filter solution',
    'Verification that mitigation does not create new resonance or stability risks',
    'Documented model verification and quality assurance',
    'A commissioning measurement and model-validation plan',
]

DELIVERABLES = [
    ('D1', 'Applicable Requirements Register', 'requirements_register'),
    ('D2', 'Data Register and Gap Report', 'data_register'),
    ('D3', 'Study Basis', 'study_basis'),
    ('D4', 'Native simulation model and model data', 'model_data'),
    ('D5', 'Model Verification Report', 'verification'),
    ('D6', 'Frequency Scan and Resonance Report', 'resonances'),
    ('D7', 'Harmonic Compliance Report', 'compliance'),
    ('D8', 'Harmonic Stability Report', 'stability'),
    ('D9', 'Sensitivity and Uncertainty Report', 'sensitivity'),
    ('D10', 'Mitigation Options Report', 'mitigation'),
    ('D11', 'Filter Specification', 'filter'),
    ('D12', 'EMT Verification Report', 'emt_cases'),
    ('D13', 'Commissioning Measurement and Validation Plan', 'commissioning_plan'),
    ('D14', 'As-Built Harmonic Model Report', 'as_built'),
    ('D15', 'Executive Compliance Matrix', 'compliance_matrix'),
]

SUITABILITY_STAGES = ('concept selection', 'connection application', 'detailed design', 'filter procurement',
                      'construction', 'energisation', 'final grid-code compliance')


def requirements_register(tso_name='TSO'):
    """D1 skeleton. TSO-specific items are open until the documents are received."""
    rows = []
    for rid, title, issuer, ref, cls, location, use in REQUIREMENTS:
        if use == 'tso':
            status = 'open: document not provided; generic placeholder used and labelled as an assumption'
        elif use == 'oem':
            status = 'open: manufacturer test report not provided; generic spectrum used'
        elif use == 'used':
            status = 'applied in this study'
        else:
            status = 'reference'
        rows.append({'id': rid, 'title': title.replace('TSO', tso_name) if tso_name != 'TSO' else title,
                     'issuer': issuer.replace('TSO', tso_name) if tso_name != 'TSO' else issuer,
                     'reference': ref, 'classification': cls, 'location': location, 'status': status})
    return rows


def commissioning_plan(points, f1=50.0, max_order=50):
    """D13: measurement and model-validation plan for the observation points of the study."""
    locs = []
    for p in points:
        kv = p.get('vn_kv') or 0.0
        if kv >= 100:
            transducer = ('voltage: RC divider or a VT with a measured frequency response up to '
                          f'{max_order * f1 / 1000:.1f} kHz (no CVT); current: protection-class CTs checked for '
                          'frequency response')
        elif kv > 1:
            transducer = 'inductive VTs and CTs with a verified frequency response; Rogowski coils for filter currents'
        else:
            transducer = 'direct voltage connection; Rogowski or wideband current sensors'
        locs.append({'location': p.get('label'), 'vn_kv': kv, 'quantities': 'three-phase voltages and currents',
                     'transducers': transducer})
    return {
        'standard': 'IEC 61000-4-30 Class A instruments; IEC 61000-4-7 harmonic and interharmonic subgroups '
                    '(200 ms windows, 5 Hz resolution) up to the %dth order; supraharmonics as a separate package' % max_order,
        'locations': locs,
        'synchronisation': 'GPS time synchronisation of all instruments, so that phase angles between locations and '
                           'between harmonic voltages and currents can be evaluated',
        'aggregation': '150-cycle (3 s), 10-minute and 2-hour values; 95th percentile of the 10-minute values per week '
                       'and 99th percentile of the 3-second values per day',
        'campaigns': [
            {'phase': 'pre-connection', 'duration': 'at least 2 weeks before first energisation',
             'purpose': 'background distortion at the PoC with the plant disconnected, for the background cases of '
                        'the study'},
            {'phase': 'energisation', 'duration': 'during each switching step',
             'purpose': 'export cable, transformer, reactor and filter energisation: transient recordings for model '
                        'validation (natural frequencies of the cable system)'},
            {'phase': 'post-connection', 'duration': 'at least 4 weeks, covering the power bins 0 to 100 % in 10 % steps',
             'purpose': 'plant emission and combined distortion per power bin, with the number of turbines, the '
                        'reactor steps, the STATCOM mode and the filter state logged'},
        ],
        'states_to_log': ['active and reactive power per bin', 'number of turbines in operation', 'shunt reactor steps',
                          'STATCOM mode and reactive power', 'filter state', 'tap positions', 'TSO switching state'],
        'data_quality': 'flag and exclude intervals with interruptions, dips or swells (IEC 61000-4-30 flagging); '
                        'report data availability per location (target above 95 %)',
        'comparison': 'compare measured and calculated harmonic voltages per order and power bin; compare the network '
                      'impedance estimated from switching events or harmonic injection with the frequency scans',
        'acceptance': '95th-percentile 10-minute values within the allocated emission limits at the PoC; measured '
                      'resonance frequencies within 5 % of the model; deviations above that trigger model '
                      'reconciliation (HP7)',
        'reconciliation': 'update the model with the as-built data (HP6), re-run the frequency scans and compliance '
                          'cases, and document every parameter change and its justification',
    }
