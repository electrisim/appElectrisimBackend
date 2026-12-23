"""Minimal reader of ATP-EMTP data cases: only the fixed-column cards that ``atp_export`` writes.

Used by the tests. It is written from the column layout of the cards and shares no code with the writer,
so a value in a wrong column, a lost digit or a wrong unit shows up as a different simulation.
"""
import numpy as np

import emt_solver as emt


def _f(text):
    text = text.strip()
    return float(text) if text else 0.0


def read_atp(text):
    """Returns (circuit, dt, t_end, output nodes)."""
    lines = [l for l in text.split('\n') if not l.startswith('C ')]
    assert all(len(l) <= 80 for l in text.split('\n')), 'a card is longer than 80 columns'
    it = iter(lines)
    assert next(it) == 'BEGIN NEW DATA CASE'
    line = next(it)
    assert line.startswith('POWER FREQUENCY,')
    c = emt.Circuit(f_hz=float(line.split(',')[1]))
    misc = next(it)
    dt, t_end = _f(misc[0:8]), _f(misc[8:16])
    assert _f(misc[16:24]) == 0 and _f(misc[24:32]) == 0, 'L in mH and C in uF'
    integers = [int(next_card[i:i + 8]) for next_card in [next(it)] for i in range(0, 72, 8)]
    assert integers[1] % 2 == 1 and integers[7] == 1, 'odd plot interval, plot file kept'
    wide, ar = False, False
    line = next(it)
    while not line.startswith('BLANK'):
        kind = line[0:2]
        k, m = line[2:8].strip(), line[8:14].strip()
        if line.startswith('$VINTAGE'):
            wide = line.split(',')[1].strip() == '1'
        elif line[2:8] == 'USE AR':
            ar = True
        elif line[2:8] == 'USE RL':
            ar = False
        elif kind == '51':
            assert not wide
            l2, l3 = next(it), next(it)
            assert l2[:2] == '52' and l3[:2] == '53' and not l3[26:].strip()
            c.add(emt.SequenceRL((k, l2[2:8].strip(), l3[2:8].strip()), (m, l2[8:14].strip(), l3[8:14].strip()),
                                 _f(line[26:32]), _f(line[32:44]) / 1e3, _f(l2[26:32]), _f(l2[32:44]) / 1e3))
        elif kind == '-1':
            assert wide
            l2, l3 = next(it), next(it)
            assert l2[:2] == '-2' and l3[:2] == '-3' and int(line[74:76]) == 0
            z = [(_f(l[26:38]), _f(l[38:50]) / 1e3, _f(l[50:62]) / 1e6) for l in (line, l2)]
            assert _f(line[62:74]) == _f(l2[62:74])
            c.add(emt.WaveLine((k, l2[2:8].strip(), l3[2:8].strip()), (m, l2[8:14].strip(), l3[8:14].strip()),
                               *z[0], *z[1], _f(line[62:74])))
        elif kind == '92':
            assert line[38:43] == '4444.'
            head = next(it)
            assert _f(head[0:25]) == 0 and _f(head[25:50]) == -1
            points = []
            while True:
                p = next(it)
                if _f(p[0:25]) == 9999:
                    break
                points.append((_f(p[0:25]), _f(p[25:50])))
            c.add(emt.Arrester(k, m, points))
        elif kind == '98':
            points = []
            while True:
                p = next(it)
                if _f(p[0:16]) == 9999:
                    break
                points.append((_f(p[0:16]), _f(p[16:32])))
            assert abs(_f(line[26:32]) / points[0][0] - 1) < 0.01 and abs(_f(line[32:38]) / points[0][1] - 1) < 0.01
            c.add(emt.SaturableInductor(k, m, points))
        elif kind == '  ':
            assert wide and not line[14:26].strip()
            r, l, cc = _f(line[26:42]), _f(line[42:58]) / 1e3, _f(line[58:74]) / 1e6
            assert (cc == 0) or (r == 0 and l == 0)
            c.add(emt.Capacitor(k, m, cc) if cc else emt.SeriesRL(k, m, r, l))
        else:  # coupled branches 1, 2, 3 ... : lower triangle
            assert wide and int(kind) == 1
            ks, ms, rows = [], [], []
            fields = 2 if ar else 3
            while True:
                if line[:2].strip():
                    if line[:2] != f'{len(ks) + 1:2d}':
                        break
                    ks.append(line[2:8].strip())
                    ms.append(line[8:14].strip())
                    rows.append([])
                elif len(rows[-1]) == len(rows) or line.startswith('C'):
                    break
                rows[-1].append([_f(line[26 + 16 * i:42 + 16 * i]) for i in range(fields)])
                line = next(it)
            n = len(ks)
            mats = [np.zeros((n, n)) for _ in range(fields)]
            for i, row in enumerate(rows):
                assert len(row) == i + 1
                for j, values in enumerate(row):
                    for q in range(fields):
                        mats[q][i, j] = mats[q][j, i] = values[q]
            if ar:
                c.add(emt.Windings(tuple(ks), tuple(ms), mats[0], mats[1]))
            else:
                r, l, cc = mats[0], mats[1] / 1e3, mats[2] / 1e6
                seq = [(q[0, 0] + 2 * q[0, 1], q[0, 0] - q[0, 1]) for q in (r, l, cc)]
                c.add(emt.PiLine(tuple(ks), tuple(ms), *[s[0] for s in seq], *[s[1] for s in seq]))
            continue
        line = next(it)
    line = next(it)
    while not line.startswith('BLANK'):
        k, m = line[2:8].strip(), line[8:14].strip()
        assert line[:2] == '  ' and line[79] == '1'
        if line[54:64].strip().startswith('MEASURING'):
            c.add(emt.Switch(k, m, measuring=True))
        else:
            c.add(emt.Switch(k, m, _f(line[14:24]), _f(line[24:34]), _f(line[34:44])))
        line = next(it)
    line = next(it)
    while not line.startswith('BLANK'):
        k, current = line[2:8].strip(), line[8:10] == '-1'
        values = [_f(line[i:i + 10]) for i in range(10, 80, 10)]
        if line[:2] == '14':
            assert values[1] == c.f_hz and values[5] == -1
            phasor = values[0] * np.exp(1j * np.radians(values[2]))
            c.add(emt.CurrentSource(k, phasor) if current else emt.VoltageSource(k, phasor))
        else:
            assert line[:2] == '15' and current
            s = emt.SurgeCurrent(k, 1.0, values[1], values[2], values[3], values[5])
            s.peak = values[0] * s.correction()
            c.add(s)
        line = next(it)
    out = []
    line = next(it)
    while not line.startswith('BLANK'):
        out += [line[i:i + 6].strip() for i in range(2, len(line), 6)]
        line = next(it)
    assert next(it).startswith('BLANK') and next(it) == 'BEGIN NEW DATA CASE' and next(it) == 'BLANK'
    return c, dt, t_end, out
