"""Write an EMT circuit as an input file (data case) of ATP-EMTP.

ATP itself is not part of Electrisim: it is free of charge, but every user needs an approved licence from
the ATP user groups. The file is for engineers who have one; it holds the same circuit, time step and events
as the study, so ATP can be used as a second, independent solver.

Fixed-column cards used here (columns counted from 1):

- R-L-C branch with ``$VINTAGE, 1``: nodes 3-8, 9-14; R 27-42, L 43-58, C 59-74 (ohm, mH, uF);
- coupled R-L in sequence form, types 51-53: R 27-32, L 33-44; zero sequence first, then positive;
- pi section, types 1-3 with ``$VINTAGE, 1``: lower triangle of R, L and C, one element per card;
- distributed line, types -1 to -3 with ``$VINTAGE, 1``: R 27-38, L 39-50, C 51-62 per km, length 63-74,
  ILINE 75-76;
- transformer as coupled windings, ``USE AR`` in columns 3-8: inverse inductance (1/H) 27-42 and R 43-58;
- arrester, type 92 with 4444 (piecewise linear); saturable inductance, type 98;
- switch: nodes 3-8, 9-14; closing 15-24, opening 25-34, current margin 35-44;
- source: type 1-2, node 3-8, -1 in 9-10 for a current; amplitude, frequency, phase in tens from 11.
"""
from __future__ import annotations

import math

import numpy as np

import emt_solver as emt
from emt_solver import GROUND

RULER = ('C        1         2         3         4         5         6         7         8\n'
         'C 345678901234567890123456789012345678901234567890123456789012345678901234567890')


def number(value, width):
    """A number with a decimal point in so many columns, right-aligned.

    The shortest text that keeps eleven digits, else the most exact one that fits. Wide fields keep a blank
    in front, so that two of them never run together; the six-column ones need every place.
    """
    value = float(value)
    if value == 0:
        return '0.0'.rjust(width)
    room = width - 1 if width > 6 else width
    found = []
    for form in ('f', 'E'):
        best, best_err = None, math.inf
        for digits in range(0, room + 1):
            text = f'{value:.{digits}{form}}'
            mantissa, _e, exponent = text.partition('E')
            if '.' not in mantissa:
                mantissa += '.'
            text = mantissa + (f'E{int(exponent)}' if exponent else '')
            if text.startswith('0.') and len(text) > 2:
                text = text[1:]
            elif text.startswith('-0.') and len(text) > 3:
                text = '-' + text[2:]
            if len(text) > room or not any(ch in '123456789' for ch in mantissa):
                continue
            err = abs(float(text) / value - 1)
            if err < best_err * (1 - 1e-6):
                best, best_err = text, err
            if best_err < 1e-11:
                break
        if best:
            found.append((best, max(best_err, 1e-11)))
    # plain decimals unless the exponent form is more exact or much shorter
    best = min(found, key=lambda f: (f[1], len(f[0]) + (3 if 'E' in f[0] else 0)))[0] if found else None
    if best is None:
        raise ValueError(f'{value} does not fit in {width} columns')
    return best.rjust(width)


def _comment(text):
    clean = ''.join(ch if 32 <= ord(ch) < 127 else '?' for ch in str(text))
    return 'C ' + clean[:76]


def _card(kind, k, m, body='', out=0):
    line = f'{kind:<2}{k:<6}{m:<6}' + ' ' * 12 + body
    return line.ljust(79) + str(out) if out else line.rstrip()


class AtpWriter:
    def __init__(self, circuit, dt, t_end, title='', notes=(), names=(), plot_every=None):
        self.c = circuit
        self.dt = dt
        self.t_end = t_end
        self.title = title
        self.notes = notes
        self.names = names
        steps = max(int(round(t_end / dt)), 1)
        # every step is kept up to 20,000 points; ATP wants an odd plotting interval
        self.plot_every = plot_every or max(1, steps // 20000) | 1
        self.warnings = []

    def text(self, output_nodes):
        lines = ['BEGIN NEW DATA CASE']
        lines += self._header()
        lines += [f'POWER FREQUENCY, {self.c.f_hz:g}.' if float(self.c.f_hz).is_integer()
                  else f'POWER FREQUENCY, {self.c.f_hz:g}']
        lines += ['C  dT  >< Tmax >< Xopt >< Copt ><Epsiln>',
                  number(self.dt, 8) + number(self.t_end, 8) + '     0.0     0.0',
                  '     500' + f'{self.plot_every:8d}' + '       1       1       1       0       0       1       0',
                  RULER]
        lines += self._branches()
        lines.append('BLANK card ends the branches')
        lines += self._switches()
        lines.append('BLANK card ends the switches')
        lines += self._sources()
        lines.append('BLANK card ends the sources')
        nodes = list(dict.fromkeys(output_nodes))
        for i in range(0, len(nodes), 13):
            lines.append('  ' + ''.join(f'{n:<6}' for n in nodes[i:i + 13]).rstrip())
        lines += ['BLANK card ends the node voltage output', 'BLANK card ends the plot requests',
                  'BEGIN NEW DATA CASE', 'BLANK']
        return '\n'.join(lines) + '\n'

    def _header(self):
        out = [_comment('-' * 70), _comment('ATP-EMTP data case written by Electrisim')]
        if self.title:
            out += self._wrapped(self.title)
        out += [_comment('Running it needs ATP and an approved ATP licence (www.atp-emtp.org).'), _comment('-' * 70)]
        if self.names:
            out.append(_comment('Node names: five characters for the busbar, then the phase A, B or C'))
            out += [_comment(f'  {short:<6} {label}') for short, label in self.names]
        for note in self.notes:
            out += self._wrapped(note)
        return out

    @staticmethod
    def _wrapped(text):
        out, line = [], ''
        for word in str(text).split():
            if len(line) + len(word) > 72:
                out.append(_comment(line))
                line = ''
            line += (' ' if line else '') + word
        return out + [_comment(line)]

    # -------------------------------------------------------------- branches

    def _branches(self):
        wide, coupled, pi, waves, windings, special = [], [], [], [], [], []
        last = {}

        def head(group, note):
            if note and last.get(id(group)) != note:
                group.append(_comment(note))
                last[id(group)] = note

        for e in self.c.elements:
            note = getattr(e, 'note', '')
            if isinstance(e, emt.SeriesRL):
                head(wide, note)
                wide.append(self._rlc(e.k, e.m, max(e.r, 0.0 if e.l > 0 else emt._R_SWITCH), e.l, 0.0))
            elif isinstance(e, emt.Capacitor):
                head(wide, note)
                wide.append(self._rlc(e.k, e.m, 0.0, 0.0, e.c))
            elif isinstance(e, emt.SequenceRL):
                head(coupled, note)
                coupled += self._sequence(e)
            elif isinstance(e, emt.PiLine):
                head(pi, note)
                pi += self._pi(e)
            elif isinstance(e, emt.WaveLine):
                head(waves, note)
                waves += self._wave(e)
            elif isinstance(e, emt.Windings):
                head(windings, note)
                windings += self._windings(e)
            elif isinstance(e, emt.Arrester):
                head(special, note)
                special += self._arrester(e)
            elif isinstance(e, emt.SaturableInductor):
                head(special, note)
                special += self._saturable(e)
        out = []
        if wide or pi or waves:
            out += ['$VINTAGE, 1'] + wide + pi + waves + ['$VINTAGE, 0']
        out += coupled
        if windings:
            out += ['  USE AR', '$VINTAGE, 1'] + windings + ['$VINTAGE, 0', '  USE RL']
        return out + special

    @staticmethod
    def _rlc(k, m, r, l, c):
        return _card('', k, m, number(r, 16) + number(l * 1e3, 16) + number(c * 1e6, 16))

    @staticmethod
    def _sequence(e):
        return [_card('51', e.k[0], e.m[0], number(e.r0, 6) + number(e.l0 * 1e3, 12)),
                _card('52', e.k[1], e.m[1], number(e.r1, 6) + number(e.l1 * 1e3, 12)),
                _card('53', e.k[2], e.m[2])]

    @staticmethod
    def _pi(e):
        r = emt.sequence_matrix(e.r0, e.r1)
        l = emt.sequence_matrix(e.l0, e.l1) * 1e3
        c = emt.sequence_matrix(e.c0, e.c1) * 1e6
        out = []
        for i in range(3):
            for j in range(i + 1):
                body = number(r[i, j], 16) + number(l[i, j], 16) + number(c[i, j], 16)
                out.append(_card(f' {i + 1}', e.k[i], e.m[i], body) if j == 0 else ' ' * 26 + body)
        return out

    @staticmethod
    def _wave(e):
        tail = number(e.length, 12) + ' 0'
        return [_card('-1', e.k[0], e.m[0], number(e.r0, 12) + number(e.l0 * 1e3, 12) + number(e.c0 * 1e6, 12) + tail),
                _card('-2', e.k[1], e.m[1], number(e.r1, 12) + number(e.l1 * 1e3, 12) + number(e.c1 * 1e6, 12) + tail),
                _card('-3', e.k[2], e.m[2])]

    @staticmethod
    def _windings(e):
        out = []
        for i in range(len(e.k)):
            for j in range(i + 1):
                body = number(e.gamma[i, j], 16) + number(e.r[i, j], 16)
                out.append(_card(f'{i + 1:2d}', e.k[i], e.m[i], body) if j == 0 else ' ' * 26 + body)
        return out

    @staticmethod
    def _arrester(e):
        out = [_card('92', e.k, e.m, ' ' * 12 + '4444.', out=1),
               ''.join(number(v, 25) for v in (0.0, -1.0, 0.0))]
        out += [number(i, 25) + number(v, 25) for i, v in e.points]
        return out + ['9999.'.rjust(25)]

    def _saturable(self, e):
        i_ss, flux_ss = e.points[0]
        out = []
        if e.residual:
            text = f'Residual flux {e.residual:.6g} Vs is in the study but not in this type 98 element'
            out.append(_comment(text))
            self.warnings.append('residual')
        out.append(_card('98', e.k, e.m, number(i_ss, 6) + number(flux_ss, 6)))
        out += [number(i, 16) + number(f, 16) for i, f in e.points]
        return out + ['9999.'.rjust(16)]

    # -------------------------------------------------------------- switches and sources

    def _switches(self):
        out = ['C < n 1>< n 2>< Tclose ><Top/Tde ><   Ie   ><Vf/CLOP ><  type  >']
        last = None
        for e in self.c.of(emt.Switch):
            if e.label != last:
                out.append(_comment(e.label))
                last = e.label
            nodes = f'  {e.k:<6}{e.m:<6}'
            if e.measuring:
                out.append((nodes + ' ' * 40 + 'MEASURING').ljust(79) + '1')
                continue
            t_open = e.t_open if e.t_open < 1e3 else 1e3
            out.append((nodes + number(e.t_close if e.t_close >= 0 else -1.0, 10) + number(t_open, 10)
                        + number(e.chop, 10)).ljust(79) + '1')
        return out

    def _sources(self):
        out = ['C < n 1><>< Ampl.  >< Freq.  ><Phase/T0><   A1   ><   T1   >< TSTART >< TSTOP  >']
        last = None
        # the current sources of one node are one card
        currents = {}
        for e in self.c.of(emt.CurrentSource):
            currents[e.k] = currents.get(e.k, 0j) + e.phasor
        rows = [(e.k, '  ', e.phasor, e.note) for e in self.c.of(emt.VoltageSource)]
        rows += [(k, '-1', phasor, 'Generators and converters') for k, phasor in currents.items()]
        for node, kind, phasor, note in rows:
            if note != last:
                out.append(_comment(note))
                last = note
            out.append('14' + f'{node:<6}' + kind + number(abs(phasor), 10) + number(self.c.f_hz, 10)
                       + number(math.degrees(np.angle(phasor)), 10) + ' ' * 20 + number(-1.0, 10) + number(1e3, 10))
        for e in self.c.of(emt.SurgeCurrent):
            out.append(_comment(f'{e.note}: Heidler impulse, peak {e.peak / 1000:g} kA'))
            out.append('15' + f'{e.k:<6}' + '-1' + number(e.peak / e.correction(), 10) + number(e.tau1, 10)
                       + number(e.tau2, 10) + number(e.n, 10) + ' ' * 10 + number(e.start, 10) + number(1e3, 10))
        return out


def write_atp(circuit, dt, t_end, output_nodes, title='', notes=(), names=(), plot_every=None):
    """The data case as text; returns (text, warnings)."""
    writer = AtpWriter(circuit, dt, t_end, title, notes, names, plot_every)
    nodes = [n for n in output_nodes if n != GROUND]
    text = writer.text(nodes)
    return text, writer.warnings
