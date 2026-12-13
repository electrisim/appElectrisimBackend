"""Example data sets of the harmonic assessment study: requirement sets (TSO limits), impedance
loci, background distortion and converter models.

Requirement sets
    The planning levels the total distortion at the PoC is checked against, the plant's emission
    limits per order and for the THD, the order range, and the method that gives the limits. The
    grid-code sets were read from the documents named in ``source`` (clause and edition). They are
    examples: the connection agreement or the TSO's allocation for the connection replaces them
    where it differs, and values entered in the dialog replace them order by order.

Impedance loci
    The generic sector (annulus sector between the maximum and minimum short-circuit impedance with
    angle limits), sectors with angle limits per order band, and the TSO's own loci: polygons,
    circles and sectors per order or frequency band, in a plain text format (``parse_loci``).

Background distortion
    A fraction of the planning levels, an illustrative HV/EHV spectrum, none, or the TSO's values.

Converter models
    The CIGRE TB 928 benchmark converter and generic variants (illustrative: no manufacturer data)
    and the manufacturer's Norton admittance entered as a table (``parse_admittance_table``).
"""
from __future__ import annotations

import math
import re

import numpy as np

import harmonic_assessment_requirements as req

# ----------------------------------------------------------------------------------------------
# requirement sets (TSO limits)
# ----------------------------------------------------------------------------------------------

LIMIT_FLOOR = 0.01          # % : smallest emission limit used (a zero limit has no margin to compute)

_PL_REG = ('Regulation of the Polish Minister of Climate and Environment of 22 March 2023 on the detailed '
           'conditions of operation of the power system (Dz.U. 2023 poz. 819, amended by Dz.U. 2023 poz. 2280; '
           'consolidated text Dz.U. 2025 poz. 919)')
_PL_IRIESP = ('TSO grid code (IRiESP) - Warunki korzystania, prowadzenia ruchu, eksploatacji i planowania rozwoju sieci, '
              'consolidated text in force from 13 May 2022 (update cards up to CK/16/2022)')


def poland_s45_level(h):
    """Poland, regulation § 45 ust. 1 pkt 4 lit. b (connection groups I and II, 110 kV and above):
    limit of the weekly 95 % value of each harmonic voltage, % of the fundamental."""
    h = int(h)
    if h % 2 == 0:
        return {2: 1.5, 4: 1.0}.get(h, 0.5)
    if h % 3 == 0:
        return {3: 2.0, 9: 1.0, 15: 0.5}.get(h, 0.5)
    return {5: 2.0, 7: 2.0, 11: 1.5, 13: 1.5, 17: 1.0, 19: 1.0, 23: 0.7, 25: 0.7}.get(h, 0.2 + 0.5 * 25.0 / h)


PLANNING_TABLES = {
    'iec': {'level': lambda h, kv: req.harmonic_level(h, kv), 'thd': lambda kv: req.thd_level(kv),
            'source': lambda kv: req.level_source(kv) + ' (IEC/TR 61000-3-6:2008)'},
    'pl_s45': {'level': lambda h, kv: poland_s45_level(h), 'thd': lambda kv: 3.0,
               'source': lambda kv: ('Polish regulation § 45 ust. 1 pkt 4 lit. b and pkt 5 (connection groups I and II): '
                                     'orders 2 to 50, THD 3 %')},
}

REQUIREMENT_SETS = {
    'iec': {
        'label': 'IEC/TR 61000-3-6 (generic): planning levels and allocation by the share of the supply capacity',
        'short': 'IEC 61000-3-6 allocation (generic)',
        'planning': 'iec', 'max_order': 50,
        'emission': {'method': 'iec_allocation'}, 'emission_thd': None,
        'percentile': 'weekly 95 % value (IEC 61000-3-6)',
        'source': ('IEC/TR 61000-3-6:2008: indicative planning levels and the stage 2 allocation '
                   'E_Uh = G_h (S_i/S_t)^(1/alpha), G_h = (L_h^alpha - B_h^alpha)^(1/alpha)'),
        'class': 'generic',
        'notes': ['Generic method: the TSO allocation for the connection replaces it.'],
    },
    'pl_reg_gen': {
        'label': ('Poland: regulation § 45 ust. 4, generating module at 110 kV or above '
                  '(50 % of the § 45 ust. 1 table, THD 1.5 %, 99 % of each week)'),
        'short': 'Poland, regulation § 45 ust. 4 (generating module, 110 kV and above)',
        'planning': 'pl_s45', 'max_order': 50, 'min_kv': 110.0,
        'emission': {'method': 'fraction_of_planning', 'fraction': 0.5}, 'emission_thd': 1.5,
        'percentile': ('plant: 99 % of the time in each week (§ 45 ust. 4 pkt 4); total level: 95 % of the 10-minute '
                       'values of each week (§ 45 ust. 1 pkt 4)'),
        'source': _PL_REG + ': § 45 ust. 1 pkt 4 lit. b and pkt 5, § 45 ust. 4 pkt 3 to 5',
        'class': 'grid code',
        'notes': [
            'The module may not cause harmonic voltages of orders 2 to 50 above 50 % of the § 45 ust. 1 table at the '
            'connection point, and the THD up to the 50th order there is at most 1.5 % (§ 45 ust. 4 pkt 3 and 5).',
            "The THD clause does not say whether it limits the module's contribution or the total: it is applied to the "
            'plant contribution here, and the total THD is checked against 3 % (§ 45 ust. 1 pkt 5).',
            'The 99 % weekly criterion needs the 99th percentile of the turbine source currents; a 95th percentile '
            'spectrum (IEC 61400-21-1) understates it.',
            'Contract values may replace these parameters (§ 45 ust. 2), and the operator may set admissible '
            'disturbance levels in its grid code (§ 45 ust. 6).',
        ],
    },
    'pl_iriesp_220': {
        'label': ('Poland: TSO grid code (IRiESP) 2.2.3.3.3.8.3, wind farm at 220 kV or above '
                  '(1.0 % per order, THD below 1.5 %, 99 % of each week)'),
        'short': 'Poland, IRiESP 2.2.3.3.3.8.3 (wind farm, 220 kV and above)',
        'planning': 'pl_s45', 'max_order': 50, 'min_kv': 220.0,
        'emission': {'method': 'fixed', 'value': 1.0}, 'emission_thd': 1.5,
        'percentile': 'met with 99 % probability over a week (IRiESP 2.2.3.3.3.8.5)',
        'source': (_PL_IRIESP + ': points 2.2.3.3.3.8.3 and 2.2.3.3.3.8.5; total level: Polish regulation '
                   '§ 45 ust. 1 (Dz.U. 2025 poz. 919)'),
        'class': 'grid code',
        'notes': [
            'The wind farm may not cause harmonic voltages of orders 2 to 50 above 1.0 % of the fundamental at the '
            'connection point; the THD there should be below 1.5 %.',
            "The THD sentence does not say whether it limits the farm's contribution or the total: it is applied to the "
            'plant contribution here, and the total THD is checked against 3 % (regulation § 45 ust. 1 pkt 5).',
            'The 99 % weekly criterion needs the 99th percentile of the turbine source currents.',
            'The regulation § 45 ust. 4 (2023) sets stricter low orders for generating modules: compare both sets.',
        ],
    },
    'pl_iriesp_110': {
        'label': ('Poland: TSO grid code (IRiESP) 2.2.3.3.3.8.4, wind farm on the coordinated 110 kV network '
                  '(1.5 % per order, THD below 2.5 %, 99 % of each week)'),
        'short': 'Poland, IRiESP 2.2.3.3.3.8.4 (wind farm, coordinated 110 kV network)',
        'planning': 'pl_s45', 'max_order': 50, 'min_kv': 110.0, 'max_kv': 110.0,
        'emission': {'method': 'fixed', 'value': 1.5}, 'emission_thd': 2.5,
        'percentile': 'met with 99 % probability over a week (IRiESP 2.2.3.3.3.8.5)',
        'source': (_PL_IRIESP + ': points 2.2.3.3.3.8.4 and 2.2.3.3.3.8.5; total level: Polish regulation '
                   '§ 45 ust. 1 (Dz.U. 2025 poz. 919)'),
        'class': 'grid code',
        'notes': [
            'The wind farm may not cause harmonic voltages of orders 2 to 50 above 1.5 % of the fundamental at the '
            'connection point; the THD there should be below 2.5 %.',
            "The THD sentence does not say whether it limits the farm's contribution or the total: it is applied to the "
            'plant contribution here, and the total THD is checked against 3 % (regulation § 45 ust. 1 pkt 5).',
            'The 99 % weekly criterion needs the 99th percentile of the turbine source currents.',
        ],
    },
    'ie_eirgrid': {
        'label': ('Ireland: EirGrid policy on harmonics (issue 3, 2021): IEC planning levels, 30 % of the headroom '
                  'after a 20 % background uplift, orders 2 to 40'),
        'short': 'EirGrid policy on harmonics, issue 3 (2021)',
        'planning': 'iec', 'max_order': 40,
        'emission': {'method': 'headroom_share', 'share': 0.30, 'background_uplift': 1.20, 'zero_floor': 0.05},
        'emission_thd': 'method',
        'percentile': 'as stated in the allocation issued for the connection (not given in the policy)',
        'source': ('EirGrid, Policy on Harmonics, issue 3, August 2021 (planning levels and allocation principles (i) '
                   'to (v)); EirGrid, Power Quality Requirements for Connection to the Transmission System, v1.0'),
        'class': 'grid code',
        'notes': [
            'Planning levels: the IEC/TR 61000-3-6:2008 HV-EHV indicative levels for the THD and each order from the '
            '2nd to the 40th, in intact (N) and single-contingency (N-1) conditions.',
            'Allocation: the measured background increased by 20 %, 30 % of the remaining headroom to the user, zero '
            'allocations raised by 0.05 to 0.1 % (0.05 % used here).',
            'The TSO issues the allocation and the impedance loci for the connection (about 18 months before '
            'energisation); they replace these values.',
            'The policy states that it is being updated following a review of harmonics data and methodology.',
        ],
    },
    'dk_tr327': {
        'label': ('Denmark: Energinet TR 3.2.7 rev. 2 method (2019, published copy marked expired): planning level '
                  'minus background and planning margin'),
        'short': 'Energinet TR 3.2.7 rev. 2 headroom method',
        'planning': 'iec', 'max_order': 50,
        'emission': {'method': 'headroom_margin', 'margin': 0.10},
        'emission_thd': 'method',
        'percentile': 'weekly 95 % value of the 10-minute values (DS/EN 61000-4-30)',
        'source': ('Energinet, Technical regulation 3.2.7, Requirements for voltage quality for generation facility '
                   'connections to the transmission grid, revision 2, valid from 29 March 2019, section 4 (the '
                   'published copy is marked expired)'),
        'class': 'method example',
        'notes': [
            'Limit = planning level - background - planning margin - limits of other planned facilities; facilities '
            'connecting at the same time share the headroom in proportion to their apparent power.',
            'The planning margin is set by the TSO for each connection point: the margin used here is an example, '
            'not a value from the regulation.',
            'The TSO provides the background (95 % weekly values, highest week of 6 to 12 months of measurements) and '
            'six-point impedance polygons per frequency interval from 50 to 2500 Hz.',
            'The revision read is marked expired: check the regulation in force.',
        ],
    },
    'custom': {
        'label': 'Custom: the TSO values entered in the dialog (IEC 61000-3-6 where no value is entered)',
        'short': 'TSO values entered in the dialog',
        'planning': 'iec', 'max_order': 50,
        'emission': {'method': 'iec_allocation'}, 'emission_thd': None,
        'percentile': 'as stated by the TSO',
        'source': 'values entered in the study dialog; IEC/TR 61000-3-6:2008 where no value is entered',
        'class': 'TSO data',
        'notes': ['Orders without an entered value use the IEC 61000-3-6 planning level and allocation.'],
    },
}


def requirement_set(key):
    key = str(key or 'iec').strip().lower()
    return key if key in REQUIREMENT_SETS else 'iec', REQUIREMENT_SETS.get(key, REQUIREMENT_SETS['iec'])


def planning_level(rs, h, vn_kv):
    return float(PLANNING_TABLES[rs['planning']]['level'](h, vn_kv))


def planning_thd(rs, vn_kv):
    return float(PLANNING_TABLES[rs['planning']]['thd'](vn_kv))


def planning_source(rs, vn_kv):
    return PLANNING_TABLES[rs['planning']]['source'](vn_kv)


def _method_limit(method, h, planning, background, s_i, s_t, s_t_given, margin, thd=False):
    """Emission limit (%) of the plant by the set's method, for order h or (thd=True) the THD."""
    name = method['method']
    if name == 'fraction_of_planning':
        return method['fraction'] * planning
    if name == 'fixed':
        return method['value']
    if name == 'headroom_share':
        v = method['share'] * max(planning - method['background_uplift'] * background, 0.0)
        return v if v > 0 else method['zero_floor']
    if name == 'headroom_margin':
        share = min(max(s_i, 1e-9) / max(s_t_given, s_i, 1e-9), 1.0) if s_t_given else 1.0
        return max(planning * (1.0 - margin) - background, 0.0) * share
    # IEC 61000-3-6 allocation; the THD allocation is the root-sum-square of the orders (handled by the caller)
    return req.allocation(2 if thd else h, planning, background, s_i, s_t)


def emission_limit(rs, h, planning, background, s_i, s_t, s_t_given=None, margin=None):
    m = rs['emission']
    return float(_method_limit(m, h, planning, background, s_i, s_t, s_t_given,
                               m.get('margin', 0.0) if margin is None else margin))


def emission_thd(rs, limits, planning_thd_pct, background_thd, s_i, s_t, s_t_given=None, margin=None):
    """THD limit of the plant contribution and how it was obtained."""
    v = rs.get('emission_thd')
    if isinstance(v, (int, float)):
        return float(v), 'fixed by the requirement set'
    if v == 'method':
        m = rs['emission']
        val = _method_limit(m, 0, planning_thd_pct, background_thd, s_i, s_t, s_t_given,
                            m.get('margin', 0.0) if margin is None else margin, thd=True)
        return float(val), 'the set\'s method applied to the THD planning level and the background THD'
    return float(np.sqrt(np.sum(np.asarray(limits, dtype=float) ** 2))), 'root-sum-square of the per-order limits'


def method_text(rs, s_i=None, s_t=None, s_t_given=None, margin=None):
    m = rs['emission']
    name = m['method']
    if name == 'fraction_of_planning':
        return f"{m['fraction'] * 100:.0f} % of the planning level of each order"
    if name == 'fixed':
        return f"{m['value']:g} % at every order"
    if name == 'headroom_share':
        return (f"{m['share'] * 100:.0f} % of (L_h - {m['background_uplift']:g} B_h); zero allocations raised to "
                f"{m['zero_floor']:g} %")
    if name == 'headroom_margin':
        mg = m.get('margin', 0.0) if margin is None else margin
        share = (f" x S_i/S_t ({s_i:.0f} / {s_t_given:.0f} MVA)" if s_t_given and s_i else '')
        return f"L_h - B_h - planning margin {mg * 100:.0f} % of L_h{share}"
    if s_i is not None and s_t is not None:
        return (f"E_Uh = G_h (S_i/S_t)^(1/alpha), G_h = (L_h^alpha - B_h^alpha)^(1/alpha), S_i {s_i:.0f} MW, "
                f"S_t {s_t:.0f} MVA")
    return 'E_Uh = G_h (S_i/S_t)^(1/alpha), G_h = (L_h^alpha - B_h^alpha)^(1/alpha)'


def voltage_check(rs, vn_kv):
    """Warning text when the PoC voltage is outside the set's scope, else None."""
    lo, hi = rs.get('min_kv'), rs.get('max_kv')
    if lo is not None and vn_kv < lo - 1e-6:
        return f"The requirement set '{rs['short']}' applies at {lo:g} kV and above; the PoC is at {vn_kv:g} kV."
    if hi is not None and vn_kv > hi + 1e-6:
        return f"The requirement set '{rs['short']}' applies at {hi:g} kV; the PoC is at {vn_kv:g} kV."
    return None


# ----------------------------------------------------------------------------------------------
# background distortion
# ----------------------------------------------------------------------------------------------

BACKGROUND_TYPES = {
    'fraction': 'a fraction of the planning levels',
    'illustrative_ehv': 'illustrative HV/EHV spectrum (dominant 5th and 7th; not measured data)',
    'none': 'no background (plant emission only)',
    'values': 'TSO values entered in the dialog',
}

_EHV_BACKGROUND = {2: 0.10, 3: 0.40, 4: 0.08, 5: 1.00, 6: 0.05, 7: 0.60, 8: 0.05, 9: 0.15, 10: 0.04,
                   11: 0.35, 12: 0.03, 13: 0.30, 14: 0.03, 15: 0.06, 16: 0.03, 17: 0.15, 18: 0.02,
                   19: 0.12, 20: 0.02, 21: 0.04, 22: 0.02, 23: 0.10, 24: 0.02, 25: 0.08}


def illustrative_background(h):
    """Illustrative HV/EHV background in % (typical shape; not measured data)."""
    h = int(h)
    if h in _EHV_BACKGROUND:
        return _EHV_BACKGROUND[h]
    if h % 2 == 0:
        return 0.02
    if h % 3 == 0:
        return 0.03
    return 0.05


# ----------------------------------------------------------------------------------------------
# impedance loci
# ----------------------------------------------------------------------------------------------

LOCUS_TYPES = {
    'sector': 'generic sector from the short-circuit range',
    'sector_bands': 'sectors with angle limits per order band (illustrative)',
    'tso': 'TSO loci (polygons, circles, sectors per order or frequency band)',
    'none': 'no locus: short-circuit equivalents only',
}

EXAMPLE_LOCUS_BANDS = '2-7: sector -85, 85\n8-19: sector -80, 80\n20-50: sector -75, 75'

_BAND_RE = re.compile(r'^\s*([0-9]+(?:\.[0-9]*)?)\s*(?:-\s*([0-9]+(?:\.[0-9]*)?))?\s*(hz)?\s*:\s*([a-z]+)\s*(.*)$',
                      re.IGNORECASE)
_NUM_RE = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def parse_loci(text, f1=50.0):
    """Impedance loci per order band, one per line (ohm at the PoC, angles in degrees):

        2-7: sector -85, 85              |Z| from the short-circuit levels (h x Z_sc), angle limits
        8-13: sector -80, 80, 30, 400    explicit |Z| range in ohm
        14-20: circle 20, 150, 120, 0    centre R, X, radius, optional minimum R
        21-50: polygon 0,10; 60,200; 150,0; 60,-200; 0,-10   corners R, X
        100-250 Hz: polygon ...          band in Hz instead of orders

    Returns (shapes, errors)."""
    shapes, errors = [], []
    for n, raw in enumerate(str(text or '').splitlines(), 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        m = _BAND_RE.match(line)
        if not m:
            errors.append(f'locus line {n}: expected "<from>-<to>: sector|circle|polygon <values>"')
            continue
        lo, hi = float(m.group(1)), float(m.group(2) or m.group(1))
        if m.group(3):
            lo, hi = lo / f1, hi / f1
        if hi < lo:
            lo, hi = hi, lo
        kind = m.group(4).lower()
        nums = [float(x) for x in _NUM_RE.findall(m.group(5))]
        shape = {'h_min': lo, 'h_max': hi, 'kind': kind, 'line': n}
        if kind == 'sector':
            if len(nums) not in (2, 4) or not (-90.0 <= nums[0] < nums[1] <= 90.0):
                errors.append(f'locus line {n}: sector needs angle_min, angle_max (-90 to 90 deg) and optionally '
                              'z_min, z_max (ohm)')
                continue
            shape.update({'a_min': nums[0], 'a_max': nums[1]})
            if len(nums) == 4:
                if not (0.0 < nums[2] < nums[3]):
                    errors.append(f'locus line {n}: z_min must be positive and below z_max')
                    continue
                shape.update({'z_min': nums[2], 'z_max': nums[3]})
        elif kind == 'circle':
            if len(nums) not in (3, 4) or nums[2] <= 0:
                errors.append(f'locus line {n}: circle needs centre R, centre X, radius (ohm) and optionally minimum R')
                continue
            shape.update({'rc': nums[0], 'xc': nums[1], 'radius': nums[2]})
            if len(nums) == 4:
                if nums[3] >= nums[0] + nums[2]:
                    errors.append(f'locus line {n}: the minimum R leaves nothing of the circle')
                    continue
                shape['r_min'] = nums[3]
        elif kind in ('polygon', 'poly'):
            if len(nums) < 6 or len(nums) % 2:
                errors.append(f'locus line {n}: polygon needs at least three corners R, X')
                continue
            shape['kind'] = 'polygon'
            shape['points'] = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
        else:
            errors.append(f'locus line {n}: unknown shape "{kind}" (sector, circle or polygon)')
            continue
        shapes.append(shape)
    return shapes, errors


def shapes_from_polygon_list(items):
    """Legacy JSON form: [{'h_min', 'h_max', 'points': [[R, X], ...]}] -> shapes."""
    out = []
    for poly in items or []:
        try:
            lo, hi = float(poly.get('h_min')), float(poly.get('h_max'))
            pts = [(float(a), float(b)) for a, b in poly.get('points')]
        except Exception:  # noqa: BLE001 - skip malformed polygons
            continue
        if len(pts) >= 3:
            out.append({'h_min': min(lo, hi), 'h_max': max(lo, hi), 'kind': 'polygon', 'points': pts})
    return out


def covers(shape, h):
    return shape['h_min'] - 1e-9 <= h <= shape['h_max'] + 1e-9


def sector_perimeter(zlo, zhi, a_lo, a_hi, n_arc=36, n_rad=16):
    """Closed, ordered perimeter of an annulus sector (same unit as zlo, zhi)."""
    ang = np.radians(np.linspace(a_lo, a_hi, n_arc))
    t = np.linspace(0.0, 1.0, n_rad)[1:-1]
    mags = zlo * (zhi / zlo) ** t
    arc_lo = zlo * np.exp(1j * ang)
    arc_hi = zhi * np.exp(1j * ang)
    return np.concatenate([arc_lo, mags * np.exp(1j * math.radians(a_hi)), arc_hi[::-1],
                           mags[::-1] * np.exp(1j * math.radians(a_lo))])


def shape_perimeter(shape, h, z_sc_max_ohm, z_sc_min_ohm, n=36):
    """Closed, ordered perimeter (ohm) of one locus shape at order h. z_sc_max_ohm and z_sc_min_ohm
    are the fundamental short-circuit impedances at the maximum and minimum short-circuit power."""
    kind = shape['kind']
    if kind == 'sector':
        zlo, zhi = (shape['z_min'], shape['z_max']) if 'z_min' in shape else (h * z_sc_max_ohm, h * z_sc_min_ohm)
        return sector_perimeter(zlo, max(zhi, zlo * 1.0001), shape['a_min'], shape['a_max'], n, max(n // 2, 4))
    if kind == 'circle':
        c, r = complex(shape['rc'], shape['xc']), shape['radius']
        th = np.linspace(0.0, 2.0 * math.pi, 2 * n, endpoint=False)
        pts = c + r * np.exp(1j * th)
        rmin = shape.get('r_min')
        if rmin is None or rmin <= shape['rc'] - r:
            return pts
        d = math.sqrt(max(r ** 2 - (rmin - shape['rc']) ** 2, 0.0))
        keep = pts.real >= rmin
        # the removed points are one contiguous arc around the left of the circle: start the perimeter
        # after it (bottom left), go round through the right side to the top left, close with the chord
        idx = np.where(keep)[0]
        gap = int(np.argmax(np.diff(idx))) + 1 if len(idx) > 1 and np.any(np.diff(idx) > 1) else 0
        arc = np.concatenate([pts[idx[gap:]], pts[idx[:gap]]])
        chord = rmin + 1j * np.linspace(shape['xc'] + d, shape['xc'] - d, n // 2)
        return np.concatenate([arc, chord])
    corners = [complex(a, b) for a, b in shape['points']]
    per_edge = max(n // 4, 3)
    out = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        out.extend(a + (b - a) * t for t in np.linspace(0.0, 1.0, per_edge, endpoint=False))
    return np.array(out)


def describe_shapes(shapes):
    if not shapes:
        return 'none'
    kinds = {}
    for sh in shapes:
        kinds[sh['kind']] = kinds.get(sh['kind'], 0) + 1
    lo = min(sh['h_min'] for sh in shapes)
    hi = max(sh['h_max'] for sh in shapes)
    parts = ', '.join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in kinds.items())
    return f"{parts} covering orders {lo:g} to {hi:g}"


def describe_bands(shapes):
    out = []
    for sh in shapes:
        if sh['kind'] != 'sector':
            continue
        z = f", |Z| {sh['z_min']:g} to {sh['z_max']:g} ohm" if 'z_min' in sh else ''
        out.append(f"orders {sh['h_min']:g}-{sh['h_max']:g}: {sh['a_min']:g} to {sh['a_max']:+g} deg{z}")
    return '; '.join(out)


# ----------------------------------------------------------------------------------------------
# converter models
# ----------------------------------------------------------------------------------------------

WTG_MODELS = {
    'tb928_gfl': {'label': 'CIGRE TB 928 benchmark: grid-following two-level VSC with LCL filter',
                  'fd': 'tb928_gfl', 'class': 'generic'},
    'gfm': {'label': ('grid-forming turbine converter: voltage source behind the filter inductance and a virtual '
                      'impedance, with the filter capacitor (illustrative passive approximation)'),
            'fd': 'gfm', 'class': 'generic'},
    'filter_only': {'label': ('current source behind the LCL filter capacitor: converter control not modelled '
                              '(illustrative)'), 'fd': 'filter_only', 'class': 'generic'},
    'ideal': {'label': 'ideal current source: no Norton admittance (sensitivity)', 'fd': 'ideal', 'class': 'generic'},
    'table': {'label': 'OEM Norton admittance table (entered in the dialog)', 'fd': 'table', 'class': 'provisional OEM'},
}

STATCOM_MODELS = {
    'mmc_gfl': {'label': 'generic MMC, grid-following current control (300 Hz bandwidth, 150 us delay)',
                'fd': 'gfl', 'params': {}, 'class': 'generic'},
    'mmc_gfm': {'label': 'generic MMC, grid-forming: voltage source behind a virtual impedance',
                'fd': 'gfm', 'params': {}, 'class': 'generic'},
    'mmc_gfl_slow': {'label': ('generic MMC, grid-following with slower control (150 Hz bandwidth, 250 us delay; '
                               'illustrative)'),
                     'fd': 'gfl', 'params': {'bandwidth_hz': 150.0, 'delay_s': 250e-6}, 'class': 'generic'},
    'ideal': {'label': 'ideal current source: no Norton admittance (sensitivity)', 'fd': 'ideal', 'params': {},
              'class': 'generic'},
    'table': {'label': 'OEM Norton admittance table (entered in the dialog)', 'fd': 'table', 'params': {},
              'class': 'provisional OEM'},
}

TABLE_FORMS = {
    'z_polar': ('|Z|', 'angle (deg)'),
    'z_rect': ('R', 'X'),
    'y_rect': ('G', 'B'),
}


def _row_numbers(line):
    if ';' in line or '\t' in line:
        toks = [t.strip().replace(',', '.') for t in re.split(r'[;\t]+', line) if t.strip()]
    else:
        toks = [t for t in re.split(r'[,\s]+', line) if t]
    return [float(t) for t in toks]


def parse_admittance_table(text, form='z_polar', unit='pu'):
    """Norton admittance of a converter as a table, one frequency per row:

        f_hz, a, b                 positive sequence (the negative sequence is taken equal)
        f_hz, a, b, a_neg, b_neg   positive and negative sequence

    form 'z_polar': a = |Z|, b = angle in degrees; 'z_rect': R, X; 'y_rect': G, B. unit 'pu' (on the
    converter rating and terminal voltage) or 'si' (ohm or siemens at the converter terminals).
    Separators: comma, space, tab or semicolon (with semicolons or tabs a decimal comma is accepted).
    Returns (table, errors); table is None when fewer than two valid rows are found."""
    form = form if form in TABLE_FORMS else 'z_polar'
    unit = 'si' if str(unit).lower() in ('si', 'ohm', 's') else 'pu'
    rows, errors = [], []
    for n, raw in enumerate(str(text or '').splitlines(), 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        try:
            vals = _row_numbers(line)
        except ValueError:
            if rows:
                errors.append(f'table line {n}: not numeric')
            continue                                    # a header row
        if len(vals) not in (3, 5):
            errors.append(f'table line {n}: expected 3 or 5 numbers (f, a, b[, a_neg, b_neg])')
            continue
        if not all(math.isfinite(v) for v in vals) or vals[0] <= 0:
            errors.append(f'table line {n}: invalid frequency or value')
            continue
        if form == 'z_polar' and (vals[1] <= 0 or (len(vals) == 5 and vals[3] <= 0)):
            errors.append(f'table line {n}: |Z| must be positive')
            continue
        rows.append(vals)
    if len(rows) < 2:
        return None, errors + ['the admittance table needs at least two valid rows']
    rows.sort(key=lambda r: r[0])
    uniq = [rows[0]]
    for r in rows[1:]:
        if r[0] > uniq[-1][0] + 1e-9:
            uniq.append(r)
    neg = all(len(r) == 5 for r in uniq)
    if not neg and any(len(r) == 5 for r in uniq):
        errors.append('negative-sequence columns are given on some rows only: the positive sequence is used for both')
    arr = np.array([r[:5] if neg else r[:3] for r in uniq], dtype=float)
    tab = {'form': form, 'unit': unit, 'f': arr[:, 0], 'pos': (arr[:, 1], arr[:, 2]),
           'neg': (arr[:, 3], arr[:, 4]) if neg else None, 'rows': len(uniq),
           'f_min': float(arr[0, 0]), 'f_max': float(arr[-1, 0])}
    return tab, errors


def describe_table(tab):
    if not tab:
        return 'no table'
    a, b = TABLE_FORMS[tab['form']]
    unit = 'pu on the converter rating' if tab['unit'] == 'pu' else ('ohm' if tab['form'] != 'y_rect' else 'S')
    seq = 'positive and negative sequence' if tab['neg'] is not None else 'positive sequence (used for both)'
    return f"{tab['rows']} rows, {tab['f_min']:g} to {tab['f_max']:g} Hz, {a} and {b} in {unit}, {seq}"
