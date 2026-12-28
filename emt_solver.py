"""Electromagnetic transients solver: instantaneous values of a three-phase circuit, step by step.

The method is the one of the EMTP programs (H. W. Dommel, "Digital computer solution of
electromagnetic transients in single- and multiphase networks", IEEE Trans. PAS-88, 1969):

- every inductance and capacitance becomes a conductance with a history current (trapezoidal rule),
  so each time step is one solution of a resistive circuit;
- a line or cable is a travelling-wave model with constant parameters (positive and zero sequence),
  its resistance lumped as R/4 at the ends and R/2 in the middle;
- switches are ideal. A pole opens at its first current zero after the opening time;
- surge arresters and saturable inductances are piecewise linear and solved together with the network
  through its Thevenin equivalent (compensation method);
- after a switch operates or a nonlinear element changes segment, one step is done as two half steps of
  the backward Euler rule (critical damping adjustment, J. Lin and J. R. Marti, 1990). It uses the same
  conductances and removes the numerical oscillation of the trapezoidal rule;
- the simulation starts from the phasor solution of the same discrete circuit, so it is in steady state
  until the first event.

The circuit holds plain elements with node names of up to six characters, the ones an ATP-EMTP data
case is made of; ``atp_export`` writes the same object as an ATP input file.

Units: V, A, ohm, H, F, s. Sinusoidal sources are peak phasors, value = Re(E exp(j w t)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

try:  # the C routine behind csr @ vector, without the few microseconds of Python around it
    from scipy.sparse import _sparsetools
    _CSR_MATVEC = _sparsetools.csr_matvec
except (ImportError, AttributeError):  # pragma: no cover - other scipy layouts
    _CSR_MATVEC = None

GROUND = ''
MAX_NODES = 2400
_G_MIN = 1e-12      # S, every node to ground: only keeps the matrix regular
_R_SWITCH = 1e-6    # ohm, closed switch: lets closed switches form a loop
_BLOCK = 512        # steps kept before the peaks are taken


class EmtError(ValueError):
    """The circuit cannot be solved; the message is meant for the user."""


# ---------------------------------------------------------------------------- elements


@dataclass
class SeriesRL:
    """Resistance and inductance in series between two nodes (either may be zero)."""
    k: str
    m: str
    r: float
    l: float
    note: str = ''


@dataclass
class Capacitor:
    k: str
    m: str
    c: float
    note: str = ''


@dataclass
class SequenceRL:
    """Three coupled phases given by zero- and positive-sequence R and L."""
    k: tuple
    m: tuple
    r0: float
    l0: float
    r1: float
    l1: float
    note: str = ''


@dataclass
class PiLine:
    """Lumped line section: series R-L, half of the capacitance at each end (totals, not per km)."""
    k: tuple
    m: tuple
    r0: float
    l0: float
    c0: float
    r1: float
    l1: float
    c1: float
    note: str = ''


@dataclass
class WaveLine:
    """Transposed line with constant distributed parameters (per km) and its length in km."""
    k: tuple
    m: tuple
    r0: float
    l0: float
    c0: float
    r1: float
    l1: float
    c1: float
    length: float
    note: str = ''

    def modes(self):
        """[(surge impedance, travel time, total resistance)] of the zero and positive sequence."""
        return [(math.sqrt(l / c), self.length * math.sqrt(l * c), r * self.length)
                for r, l, c in ((self.r0, self.l0, self.c0), (self.r1, self.l1, self.c1))]


@dataclass
class Windings:
    """Coupled windings: di/dt = gamma (v - r i). gamma is an inverse inductance and may be singular."""
    k: tuple
    m: tuple
    gamma: np.ndarray
    r: np.ndarray
    note: str = ''


@dataclass
class Arrester:
    """Metal-oxide arrester, points [(A, V)] of the first quadrant in rising order (origin left out)."""
    k: str
    m: str
    points: list
    label: str = ''
    note: str = ''


@dataclass
class SaturableInductor:
    """Points [(A, Vs)] of the first quadrant in rising order (origin left out).

    ``residual`` is the flux the core keeps while it is without voltage at the start: the curve is moved
    so that the current is zero there. It is ignored when the element is energised at the start.
    """
    k: str
    m: str
    points: list
    residual: float = 0.0
    note: str = ''


@dataclass
class VoltageSource:
    """Ideal sinusoidal voltage source from ground to a node."""
    k: str
    phasor: complex
    note: str = ''


@dataclass
class CurrentSource:
    """Sinusoidal current injected into a node.

    ``driver`` names the machine or converter behind it: ``Simulation.drive`` can then move its phasor
    slowly during the run, for example after a stability study.
    """
    k: str
    phasor: complex
    note: str = ''
    driver: str = ''


@dataclass
class SurgeCurrent:
    """Heidler current impulse injected into a node, starting at ``start``."""
    k: str
    peak: float
    tau1: float
    tau2: float
    n: float
    start: float
    note: str = ''

    def correction(self):
        return math.exp(-(self.tau1 / self.tau2) * (self.n * self.tau2 / self.tau1) ** (1.0 / self.n))

    def value(self, t):
        t -= self.start
        if t <= 0.0:
            return 0.0
        x = (t / self.tau1) ** self.n
        return self.peak / self.correction() * x / (1.0 + x) * math.exp(-t / self.tau2)


@dataclass
class Switch:
    """Ideal switch. Closed at the start when ``t_close`` < 0; opens at a current zero after ``t_open``."""
    k: str
    m: str
    t_close: float = -1.0
    t_open: float = 1e3
    chop: float = 0.0
    measuring: bool = False
    label: str = ''
    note: str = ''


@dataclass
class Circuit:
    f_hz: float = 50.0
    elements: list = field(default_factory=list)

    def add(self, element):
        self.elements.append(element)
        return element

    def of(self, kind):
        return [e for e in self.elements if isinstance(e, kind)]


# ---------------------------------------------------------------------------- helpers


def sequence_matrix(z0, z1):
    """3x3 phase matrix of a transposed element with zero- and positive-sequence values."""
    return np.eye(3) * z1 + np.full((3, 3), (z0 - z1) / 3.0)


def heidler_constants(front, tail, n=10.0):
    """tau1 and tau2 of a Heidler impulse with the given front (T1) and tail (T2) times in seconds.

    T1 is 1.25 times the time from 10 % to 90 % of the peak, T2 the time from the virtual start (where
    the line through 10 % and 90 % meets zero) to half of the peak on the tail (IEC 62305-1, annex B).
    """
    def times(tau1, tau2):
        surge = SurgeCurrent('', 1.0, tau1, tau2, n, 0.0)
        t = np.concatenate([np.linspace(0, 6 * tau1, 4000)[1:], np.geomspace(6.001 * tau1, 12 * tau2, 6000)])
        x = (t / tau1) ** n
        y = x / (1 + x) * np.exp(-t / tau2) / surge.correction()
        y = y / y.max()
        top = int(np.argmax(y))
        t10, t90 = np.interp([0.1, 0.9], y[:top + 1], t[:top + 1])
        t50 = np.interp(-0.5, -y[top:], t[top:])
        t1 = 1.25 * (t90 - t10)
        return t1, t50 - (t10 - 0.1 * t1)

    tau1, tau2 = front, tail * 1.44
    for _ in range(60):
        t1, t2 = times(tau1, tau2)
        if abs(t1 / front - 1) < 1e-6 and abs(t2 / tail - 1) < 1e-6:
            break
        tau1 *= front / t1
        tau2 *= tail / t2
    return tau1, tau2


class _Matvec:
    """y = M x for a fixed sparse M, writing into its own buffer."""

    def __init__(self, matrix):
        m = csr_matrix(matrix)
        m.sort_indices()
        self.shape = m.shape
        self.args = (m.indptr, m.indices, m.data.astype(float))
        self.matrix = m
        self.y = np.zeros(m.shape[0])

    def __call__(self, x):
        y = self.y
        y.fill(0.0)
        if _CSR_MATVEC is None:  # pragma: no cover
            y += self.matrix @ x
        else:
            _CSR_MATVEC(self.shape[0], self.shape[1], *self.args, x, y)
        return y


class _Pwl:
    """Odd piecewise-linear curve y = f(x) through the origin and the given first-quadrant points."""

    def __init__(self, xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        self.x = np.concatenate([-xs[-2::-1], xs[:-1]]) if len(xs) > 1 else np.empty(0)
        full_x = np.concatenate([-xs[::-1], [0.0], xs])
        full_y = np.concatenate([-ys[::-1], [0.0], ys])
        slope = np.diff(full_y) / np.diff(full_x)
        cut = full_y[:-1] - slope * full_x[:-1]
        middle = len(xs)  # the two segments around the origin are one straight line
        self.slope = np.delete(slope, middle)
        self.cut = np.delete(cut, middle)
        self.linear = len(xs) - 1

    def segment(self, x):
        return int(np.searchsorted(self.x, x))


# ---------------------------------------------------------------------------- simulation


class Simulation:
    """One run of a circuit with a fixed time step."""

    def __init__(self, circuit, dt, t_end):
        self.circuit = circuit
        self.dt = float(dt)
        self.steps = max(int(round(t_end / dt)), 1)
        self.w = 2 * math.pi * circuit.f_hz
        # derivative operator of the trapezoidal rule at the source frequency: starting from it, the
        # discrete circuit is in steady state to the last digit
        self.s = 2j / self.dt * math.tan(self.w * self.dt / 2)
        self._number_nodes()
        self._build_branches()
        self._build_lines()
        self._build_nonlinear()
        self._build_sources()
        self._factors = {}
        self._drives = []

    # -------------------------------------------------------------- set-up

    def _number_nodes(self):
        self.node = {}

        def visit(name):
            for one in (name if isinstance(name, tuple) else (name,)):
                if one != GROUND and one not in self.node:
                    self.node[one] = len(self.node)

        for e in self.circuit.elements:
            visit(e.k)
            if hasattr(e, 'm'):
                visit(e.m)
        self.n = len(self.node)
        if not self.n:
            raise EmtError('The circuit is empty.')
        if self.n > MAX_NODES:
            raise EmtError(f'The network has {self.n} nodes (three per busbar, more for breakers and '
                           f'transformers); the transient study handles up to {MAX_NODES}.')
        self.switches = self.circuit.of(Switch)
        self.vsources = self.circuit.of(VoltageSource)
        self.size = self.n + len(self.switches) + len(self.vsources)

    def _index(self, name):
        """Row of a node; ground is the last entry of the solution vector, always zero."""
        return self.size if name == GROUND else self.node[name]

    def _incidence(self, k_nodes, m_nodes):
        rows, cols, vals = [], [], []
        for b, (k, m) in enumerate(zip(k_nodes, m_nodes)):
            for name, sign in ((k, 1.0), (m, -1.0)):
                if name != GROUND:
                    rows.append(b)
                    cols.append(self.node[name])
                    vals.append(sign)
        return csr_matrix((vals, (rows, cols)), shape=(len(k_nodes), self.size))

    def _build_branches(self):
        """R, L and C elements as Norton branches i = Y v + hist, all in one block-diagonal form."""
        half = self.dt / 2
        k_nodes, m_nodes, blocks = [], [], []  # blocks: (Y, T1, T2, B1, B2, phasor admittance)

        def inductive(k, m, gamma, r):
            one = np.eye(len(k))
            inv = np.linalg.inv(one + half * gamma @ r)
            y = inv @ (half * gamma)
            h1 = inv @ (one - half * gamma @ r)
            y_ss = np.linalg.solve(one + gamma @ r / self.s, gamma / self.s)
            k_nodes.extend(k)
            m_nodes.extend(m)
            blocks.append((y, h1, y, inv, np.zeros_like(y), y_ss))

        def capacitive(k, m, c):
            g = np.atleast_2d(np.asarray(c, float)) / half
            k_nodes.extend(k)
            m_nodes.extend(m)
            blocks.append((g, -np.eye(len(k)), -g, np.zeros_like(g), -g, self.s * half * g))

        conductances = []
        for e in self.circuit.elements:
            if isinstance(e, SeriesRL):
                if e.l > 0:
                    inductive((e.k,), (e.m,), np.array([[1 / e.l]]), np.array([[e.r]]))
                else:
                    conductances.append((e.k, e.m, 1.0 / max(e.r, _R_SWITCH)))
            elif isinstance(e, Capacitor):
                capacitive((e.k,), (e.m,), e.c)
            elif isinstance(e, (SequenceRL, PiLine)):
                l_abc = sequence_matrix(e.l0, e.l1)
                inductive(e.k, e.m, np.linalg.inv(l_abc), sequence_matrix(e.r0, e.r1))
                if isinstance(e, PiLine) and e.c1 > 0:
                    for end in (e.k, e.m):
                        capacitive(end, (GROUND,) * 3, sequence_matrix(e.c0, e.c1) / 2)
            elif isinstance(e, Windings):
                inductive(e.k, e.m, e.gamma, e.r)

        self.nb = len(k_nodes)
        a = self._incidence(k_nodes, m_nodes) if self.nb else csr_matrix((0, self.size))

        def stack(which):
            rows, cols, vals, at = [], [], [], 0
            for block in blocks:
                q = block[which]
                i, j = np.nonzero(q)
                rows.append(i + at)
                cols.append(j + at)
                vals.append(q[i, j])
                at += q.shape[0]
            if not blocks:
                return csr_matrix((0, 0))
            return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(self.nb, self.nb))

        y, t1, t2, b1, b2, y_ss = (stack(i) for i in range(6))
        self.g = np.zeros((self.size, self.size))
        self.g[np.arange(self.n), np.arange(self.n)] = _G_MIN
        for k, m, g in conductances:
            self._stamp(self.g, k, m, g)
        self.y_phasor = self.g.astype(complex)
        if self.nb:
            self.g += (a.T @ y @ a).toarray()
            self.y_phasor += (a.T @ y_ss @ a).toarray()
        self._inject = _Matvec(-a.T)
        self._vb = _Matvec(a)
        self._y, self._yss = _Matvec(y), y_ss
        self._d = _Matvec(t1)
        self._p = _Matvec((t1 @ y + t2) @ a)
        self._t1, self._t2, self._b1, self._b2 = _Matvec(t1), _Matvec(t2), _Matvec(b1), _Matvec(b2)
        self._a = a

    def _stamp(self, matrix, k, m, g):
        for name, other in ((k, m), (m, k)):
            if name != GROUND:
                matrix[self.node[name], self.node[name]] += g
                if other != GROUND:
                    matrix[self.node[name], self.node[other]] -= g

    def _build_lines(self):
        lines = self.circuit.of(WaveLine)
        self.nl = len(lines)
        if not lines:
            return
        h = self.dt
        self.line_nodes = np.array([[[self._index(x) for x in end] for end in (e.k, e.m)] for e in lines])
        z, tau, r = (np.array([[mode[i] for mode in e.modes()] for e in lines]).T for i in range(3))
        if (tau < h * (1 - 1e-9)).any():
            raise EmtError('A line is shorter than one time step of wave travel.')
        damp = r / 4
        self.line_y = 1 / (z + damp)                 # [mode, line]
        self.line_h = (z - damp) / (z + damp)
        self.line_tau = tau
        self.line_d = np.maximum(np.floor(tau / h + 1e-9).astype(int), 1)
        self.line_a = np.clip(tau / h - self.line_d, 0.0, 1.0)
        half = np.maximum(tau - h / 2, 0.0) / h
        self.line_d2 = np.floor(half + 1e-9).astype(int)
        self.line_a2 = np.clip(half - self.line_d2, 0.0, 1.0)
        # conductances at the line ends and the phasor two-port
        for i in range(self.nl):
            g = sequence_matrix(*self.line_y[:, i])
            block = np.zeros((6, 6), dtype=complex)
            y_modes = [self._line_phasor(mode, i) for mode in (0, 1)]
            for p in range(2):
                for q in range(2):
                    block[3 * p:3 * p + 3, 3 * q:3 * q + 3] = (
                        np.eye(3) * y_modes[1][p, q]
                        + np.full((3, 3), (y_modes[0][p, q] - y_modes[1][p, q]) / 3))
            idx = self.line_nodes[i].ravel()
            for end in self.line_nodes[i]:
                self.g[np.ix_(end, end)] += g
            self.y_phasor[np.ix_(idx, idx)] += block
        self._line_matrices()

    def _line_matrices(self):
        """The travelling quantities u = y v + H i of all line ends as one vector per time step.

        Eight values per line: at each end the zero mode and three aerial values. What arrives at the
        ends after the travel time is a fixed combination of two gathered vectors (linear interpolation),
        so the history currents and the new u are products with constant sparse matrices.
        """
        nl, w = self.nl, 8 * self.nl
        self.ring = int(self.line_d.max()) + 3
        self.buffer = np.zeros(self.ring * w)
        mode = np.tile([0, 1, 1, 1], 2 * nl)
        line = np.repeat(np.arange(nl), 8)
        slot = np.arange(w)
        end = (slot // 4) % 2
        other = slot + np.where(end == 0, 4, -4)
        h = self.line_h[mode, line]

        def gather(d, a):
            """Ring positions at step 0 of both interpolation points, and hist = matrix @ gathered."""
            delay, part = d[mode, line], a[mode, line]
            at = np.concatenate([slot - delay * w, slot - (delay + 1) * w]) % self.buffer.size
            rows = np.tile(slot, 4)
            cols = np.concatenate([other, slot, other + w, slot + w])
            mix = np.concatenate([-(1 + h) / 2 * (1 - part), -(1 - h) / 2 * (1 - part),
                                  -(1 + h) / 2 * part, -(1 - h) / 2 * part])
            return at, csr_matrix((mix, (rows, cols)), shape=(w, 2 * w))

        # modal values of the end voltages, and phase currents from modal ones
        nodes = self.line_nodes.ravel()             # [line, end, phase]
        base = (np.arange(2 * nl) * 4)[:, None]
        rows, cols, vals = [], [], []
        for q in range(3):
            node = nodes[q::3]
            rows.append(base[:, 0]); cols.append(node); vals.append(np.full(2 * nl, 1 / 3))
            for r in range(3):
                rows.append(base[:, 0] + 1 + r); cols.append(node); vals.append(np.full(2 * nl, (q == r) - 1 / 3))
        modal = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(w, self.size))
        rows, cols = [], []
        for q in range(3):
            rows += [nodes[q::3]] * 2
            cols += [base[:, 0], base[:, 0] + 1 + q]
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        inject = csr_matrix((-np.ones(len(rows)), (rows, cols)), shape=(self.size, w))
        y = csr_matrix((self.line_y[mode, line], (slot, slot)), shape=(w, w))
        hh = csr_matrix((h, (slot, slot)), shape=(w, w))
        one = csr_matrix((np.ones(w), (slot, slot)), shape=(w, w))
        at, hist = gather(self.line_d - 1, self.line_a)
        at_half, hist_half = gather(self.line_d2, self.line_a2)
        self._line_at = (at, at_half)
        self._line_inject = (_Matvec(inject @ hist), _Matvec(inject @ hist_half))
        self._line_from_v = _Matvec((one + hh) @ y @ modal)
        self._line_from_u = _Matvec(hh @ hist)
        self.line_width = w

    def _line_phasor(self, mode, i):
        """2x2 admittance of the discrete line model in steady state."""
        y, hh = self.line_y[mode, i], self.line_h[mode, i]
        d, a = self.line_d[mode, i], self.line_a[mode, i]
        q = np.exp(-1j * self.w * self.dt)
        delay = (1 - a) * q ** d + a * q ** (d + 1)
        mix = -0.5 * delay * np.array([[1 - hh, 1 + hh], [1 + hh, 1 - hh]])
        # i = y v + mix (y v + hh i)
        return np.linalg.solve(np.eye(2) - mix * hh, y * (np.eye(2) + mix))

    def _line_history(self, step, half):
        """What was on the lines one travel time before the next step (or before its first half)."""
        at = self._line_at[1 if half else 0]
        return self.buffer.take((at + step * self.line_width) % self.buffer.size)

    def _line_store(self, step, x, gathered):
        at = (step % self.ring) * self.line_width
        self.buffer[at:at + self.line_width] = self._line_from_v(x[:-1]) + self._line_from_u(gathered)

    def _build_nonlinear(self):
        self.arresters = self.circuit.of(Arrester)
        self.saturable = self.circuit.of(SaturableInductor)
        both = self.arresters + self.saturable
        self.nm = len(both)
        self.na = len(self.arresters)
        if not self.nm:
            return
        self.nk = np.array([self._index(e.k) for e in both])
        self.nmm = np.array([self._index(e.m) for e in both])
        self.curves = [_Pwl([v for _i, v in e.points], [i for i, _v in e.points]) for e in self.arresters]
        self.curves += [_Pwl([f for _i, f in e.points], [i for i, _f in e.points]) for e in self.saturable]
        # argument of the curve = alpha + beta v: the voltage itself, or the flux after this step
        self.beta = np.concatenate([np.ones(self.na), np.full(self.nm - self.na, self.dt / 2)])
        self.seg = np.array([c.linear for c in self.curves])
        width = max(len(c.x) for c in self.curves)
        self.edges = np.full((self.nm, width), np.inf)
        self.slopes = np.zeros((self.nm, width + 1))
        for j, c in enumerate(self.curves):
            self.edges[j, :len(c.x)] = c.x
            self.slopes[j, :len(c.slope)] = c.slope
        self.edge_size = np.array([1e-9 * (abs(c.x[-1]) if len(c.x) else 1.0) for c in self.curves])
        self.rows = np.arange(self.nm)
        # inverses kept per combination of segments: at most about 60 MB
        self.keep_segments = max(int(6e7 / (8 * self.nm ** 2)), 8)
        for j, e in enumerate(both):
            slope = self.curves[j].slope[self.seg[j]]
            self._stamp_complex(e.k, e.m, slope if j < self.na else slope / self.s)

    def _stamp_complex(self, k, m, y):
        for name, other in ((k, m), (m, k)):
            if name != GROUND:
                self.y_phasor[self.node[name], self.node[name]] += y
                if other != GROUND:
                    self.y_phasor[self.node[name], self.node[other]] -= y

    def _build_sources(self):
        phasor = np.zeros(self.size, dtype=complex)
        for e in self.circuit.of(CurrentSource):
            if e.k != GROUND:
                phasor[self.node[e.k]] += e.phasor
        self.first_source = self.n + len(self.switches)
        for i, e in enumerate(self.vsources):
            phasor[self.first_source + i] = e.phasor
        self.src = phasor
        self.src_re, self.src_im = phasor.real.copy(), phasor.imag.copy()
        self.surges = [(self._index(e.k), e) for e in self.circuit.of(SurgeCurrent)]

    def drive(self, driver, times, change, relative):
        """Let the sources of a driver follow a slow change of their phasor.

        ``times`` in seconds, rising; ``change`` complex. Relative: the phasors are multiplied by
        (1 + change). Not relative: ``change`` is a positive-sequence current phasor (peak A) added to
        phase A, and turned by 120 degrees to B and C, in the order in which the sources were added.
        Returns False when the circuit has no such source.
        """
        found = [e for e in self.circuit.of(CurrentSource) if e.driver == driver and e.k != GROUND]
        if not found:
            return False
        pattern = np.zeros(self.size, dtype=complex)
        for i, e in enumerate(found):
            pattern[self.node[e.k]] += e.phasor if relative else np.exp(-2j * math.pi / 3 * (i % 3))
        self._drives.append((pattern, np.asarray(times, float), np.asarray(change, complex)))
        return True

    def driving_point(self, nodes):
        """(zero, negative) sequence impedance in ohm of the network seen from three nodes before the events."""
        self.closed = [e.t_close < 0 for e in self.switches]
        rhs = np.zeros((self.size, 2), dtype=complex)
        turn = np.exp(2j * math.pi / 3)
        for i, name in enumerate(nodes):
            rhs[self.node[name], 0] = 1.0
            rhs[self.node[name], 1] = turn ** i
        x = np.linalg.solve(self._bordered(self.y_phasor, self.closed), rhs)
        at = self.node[nodes[0]]
        return complex(x[at, 0]), complex(x[at, 1])

    def _drive_table(self):
        """All slow changes on one even time grid, for a quick interpolation in every step."""
        grid = 5e-4
        count = int(self.steps * self.dt / grid) + 3
        t = np.arange(count) * grid
        table = np.stack([np.interp(t, times, change.real) + 1j * np.interp(t, times, change.imag)
                          for _p, times, change in self._drives], axis=1)
        return grid, table, np.stack([p for p, _t, _c in self._drives])

    # -------------------------------------------------------------- solutions

    def _bordered(self, matrix, closed):
        """Add the switch and voltage-source equations to a nodal matrix."""
        full = matrix.copy()
        for i, e in enumerate(self.switches):
            row = self.n + i
            if not closed[i]:
                full[row, row] = 1.0
                continue
            for name, sign in ((e.k, 1.0), (e.m, -1.0)):
                if name != GROUND:
                    full[self.node[name], row] += sign
                    full[row, self.node[name]] += sign
            full[row, row] = -_R_SWITCH
        for i, e in enumerate(self.vsources):
            row = self.first_source + i
            full[self.node[e.k], row] += 1.0
            full[row, self.node[e.k]] += 1.0
        return full

    def _factor(self):
        key = tuple(self.closed)
        found = self._factors.get(key)
        if found is None:
            try:
                k = np.linalg.inv(self._bordered(self.g, self.closed))
            except np.linalg.LinAlgError:
                raise EmtError('The circuit matrix is singular: a part of the network has no connection.')
            found = {'k': np.ascontiguousarray(k), 'seg': {}}
            if self.nm:
                padded = np.zeros((self.size + 1, self.size + 1))
                padded[:-1, :-1] = k
                kb = padded[:, self.nk] - padded[:, self.nmm]
                found['kb'] = np.ascontiguousarray(kb[:-1])
                found['z'] = kb[self.nk] - kb[self.nmm]
            if len(self._factors) > 60:
                self._factors.clear()
            self._factors[key] = found
        return found

    def steady_state(self):
        """Phasors of all node voltages and switch currents with the switches in their first position."""
        self.closed = [e.t_close < 0 for e in self.switches]
        try:
            x = np.linalg.solve(self._bordered(self.y_phasor, self.closed), self.src)
        except np.linalg.LinAlgError:
            raise EmtError('The circuit matrix is singular: a part of the network has no connection.')
        if not np.isfinite(x).all():
            raise EmtError('The steady state before the event has no solution.')
        return x

    def _segments(self, arg):
        return (arg[:, None] > self.edges).sum(axis=1)

    def _segment_inverse(self, f, seg):
        """(I + slope beta Z)^-1 for one combination of segments."""
        key = seg.tobytes()
        held = f['seg'].get(key)
        if held is None:
            slope = self.slopes[self.rows, seg] * self.beta
            base = f.get('linear')
            if base is None:
                first = np.array([c.linear for c in self.curves])
                b_slope = self.slopes[self.rows, first] * self.beta
                base = f['linear'] = (np.linalg.inv(np.eye(self.nm) + b_slope[:, None] * f['z']), b_slope)
            changed = np.flatnonzero(slope != base[1])
            if not len(changed):
                held = base[0]
            else:  # only a few elements leave the linear part: a low-rank correction is much faster
                u = base[0][:, changed] * (slope - base[1])[changed]
                v = f['z'][changed]
                held = base[0] - u @ np.linalg.solve(np.eye(len(changed)) + v @ u, v @ base[0])
            if len(f['seg']) >= self.keep_segments:
                f['seg'].clear()
            f['seg'][key] = held
        return held

    def _nonlinear(self, f, x, alpha):
        """Currents of the nonlinear branches; corrects ``x``. Returns (branch voltages, currents)."""
        z = f['z']
        v_open = x[self.nk] - x[self.nmm]
        seg = self.seg
        for attempt in range(400):
            inv = self._segment_inverse(f, seg)
            i = inv @ (self.cuts[self.rows, seg] + self.slopes[self.rows, seg] * (alpha + self.beta * v_open))
            v = v_open - z @ i
            arg = alpha + self.beta * v
            new = self._segments(arg)
            if (new == seg).all():
                break
            wrong = [j for j in np.flatnonzero(new != seg) if not self._on_edge(j, seg[j], arg[j])]
            if not wrong:
                break
            seg = seg.copy()
            if attempt < 12:
                seg[wrong] = new[wrong]
            else:  # all at once goes round in circles: one element and one segment at a time
                j = wrong[(attempt - 12) % len(wrong)]
                seg[j] += 1 if new[j] > seg[j] else -1
        self.seg = seg
        x[:-1] -= f['kb'] @ i
        return v, i

    def _on_edge(self, j, seg, arg):
        """The argument sits on the end of its segment within rounding."""
        edges, size = self.curves[j].x, self.edge_size[j]
        return ((seg == 0 or arg >= edges[seg - 1] - size)
                and (seg == len(edges) or arg <= edges[seg] + size))

    def _solve(self, t, sigma, line_hist, alpha, x, half=False):
        f = self._factor()
        rhs = self._inject(sigma) if self.nb else np.zeros(self.size)
        re, im = self.src_re, self.src_im
        if self._moving:
            grid, table, patterns = self._moving
            at = t / grid
            k = min(int(at), len(table) - 2)
            source = self.src + (table[k] + (at - k) * (table[k + 1] - table[k])) @ patterns
            re, im = source.real, source.imag
        rhs += re * math.cos(self.w * t)
        rhs -= im * math.sin(self.w * t)
        if self.nl:
            rhs += self._line_inject[1 if half else 0](line_hist)
        for node, surge in self.surges:
            rhs[node] += surge.value(t)
        np.dot(f['k'], rhs, out=x[:-1])
        x[-1] = 0.0
        return self._nonlinear(f, x, alpha) if self.nm else (None, None)

    # -------------------------------------------------------------- time loop

    def run(self, record, progress=None):
        """Simulate and return a dictionary of results.

        ``record``: list of (first index, second index) into the solution vector; the difference of the
        two is stored at every step. Use ``voltage_of`` and ``current_of`` to make the pairs.
        """
        h, n_steps = self.dt, self.steps
        self._moving = self._drive_table() if self._drives else None
        x_ss = self.steady_state()
        x_ss_full = np.append(x_ss, 0.0)
        x = x_ss_full.real.copy()
        self.x_phasor = x_ss
        zero = np.zeros(self.nb)
        vb_ss = self._a @ x_ss if self.nb else np.zeros(0, complex)
        ib = (self._yss @ vb_ss).real if self.nb else zero
        vb = vb_ss.real if self.nb else zero
        sigma = self._t1(ib).copy() + self._t2(vb) if self.nb else zero
        sigma_used = ib - self._y(vb) if self.nb else zero
        if self.nl:
            self._start_lines(x_ss_full)
        if self.nm:
            v_nl_ss = x_ss_full[self.nk] - x_ss_full[self.nmm]
            v_nl = v_nl_ss.real.copy()
            flux = (v_nl_ss / self.s).real
            flux[:self.na] = 0.0
            for j, e in enumerate(self.saturable, start=self.na):
                if e.residual and abs(v_nl_ss[j] / self.s) < 0.01 * e.points[0][1]:
                    curve = self.curves[j]
                    at = curve.segment(e.residual)
                    curve.cut = curve.cut - (curve.cut[at] + curve.slope[at] * e.residual)
                    flux[j] += e.residual
            i_nl = np.array([c.cut[c.segment(a)] + c.slope[c.segment(a)] * a for c, a in
                             zip(self.curves, np.where(np.arange(self.nm) < self.na, v_nl, flux))])
            self.seg = self._segments(np.where(np.arange(self.nm) < self.na, v_nl, flux))
            self.cuts = np.zeros_like(self.slopes)
            for j, c in enumerate(self.curves):
                self.cuts[j, :len(c.cut)] = c.cut
        is_flux = np.arange(self.nm) >= self.na
        first = np.array([p[0] for p in record], dtype=int)
        second = np.array([p[1] for p in record], dtype=int)
        waves = np.empty((n_steps + 1, len(record)), dtype=np.float32)
        nl_waves = np.empty((n_steps + 1, self.na), dtype=np.float32)
        energy = np.zeros(self.na)
        block = np.empty((_BLOCK, self.size))
        peaks = np.zeros(self.size)
        peak_steps = np.zeros(self.size, dtype=int)
        waves[0] = x[first] - x[second]
        block[0] = x[:-1]
        filled, block_start = 1, 0
        if self.na:
            nl_waves[0] = i_nl[:self.na]
        operations = []
        self.pending = [i for i, e in enumerate(self.switches) if e.t_open < n_steps * h or e.t_close >= 0]
        i_before = x[self.n:self.first_source].copy()
        segments = self.seg.copy() if self.nm else None
        half = h / 2

        def flush(upto):
            nonlocal block_start
            part = np.abs(block[:upto])
            top = part.argmax(axis=0)
            value = part[top, np.arange(self.size)]
            better = value > peaks
            peaks[better] = value[better]
            peak_steps[better] = top[better] + block_start
            block_start += upto

        def advance_nl(alpha, v):
            return np.where(is_flux, alpha + half * v, 0.0)

        for step in range(n_steps):
            t = step * h
            damped = self._operate(t, x, i_before, operations) if self.pending else False
            if self.nm:
                if not np.array_equal(self.seg, segments):
                    damped = True
                    segments = self.seg.copy()
            i_before = x[self.n:self.first_source].copy() if self.pending else i_before
            if damped:
                if self.nb:
                    vb = self._vb(x[:-1]).copy()
                    ib = self._y(vb) + sigma_used
                for part in (0, 1):
                    if self.nb:
                        sigma_used = self._b1(ib) + self._b2(vb)
                    hist = self._line_history(step, part == 0) if self.nl else None
                    alpha = np.where(is_flux, flux, 0.0) if self.nm else None
                    v_nl, i_nl = self._solve(t + half * (part + 1), sigma_used, hist, alpha, x, part == 0)
                    if self.nm:
                        flux = advance_nl(alpha, v_nl)
                    if self.nb:
                        vb = self._vb(x[:-1]).copy()
                        ib = self._y(vb) + sigma_used
                if self.nb:
                    sigma = self._t1(ib) + self._t2(vb)
            else:
                hist = self._line_history(step, False) if self.nl else None
                alpha = np.where(is_flux, flux + half * v_nl, 0.0) if self.nm else None
                v_nl, i_nl = self._solve(t + h, sigma, hist, alpha, x)
                if self.nm:
                    flux = advance_nl(alpha, v_nl)
                if self.nb:
                    sigma_used = sigma
                    sigma = self._d(sigma) + self._p(x[:-1])
            if self.nl:
                self._line_store(step + 1, x, hist)
            waves[step + 1] = x[first] - x[second]
            if self.na:
                nl_waves[step + 1] = i_nl[:self.na]
                energy += h * v_nl[:self.na] * i_nl[:self.na]
            block[filled] = x[:-1]
            filled += 1
            if filled == _BLOCK:
                flush(filled)
                filled = 0
                if not math.isfinite(float(x[:self.n].sum())) or np.abs(x[:self.n]).max() > 1e12:
                    raise EmtError(f'The simulation became unstable at {1000 * (t + h):.4g} ms. Use a shorter time '
                                   'step, or check the element data near the event.')
                if progress:
                    progress((step + 1) / n_steps)
        if filled:
            flush(filled)
        return {'t': np.arange(n_steps + 1) * h, 'waves': waves, 'arrester_current': nl_waves,
                'arrester_energy': energy, 'peaks': peaks, 'peak_time': peak_steps * h,
                'operations': operations}

    def _start_lines(self, x_ss):
        """Fill the travelling-wave history with the steady state before t = 0."""
        v = x_ss[self.line_nodes]
        v0 = v.sum(axis=2) / 3
        v1 = v - v0[:, :, None]
        u0, u1 = np.empty_like(v0), np.empty_like(v1)
        for i in range(self.nl):
            i0 = self._line_phasor(0, i) @ v0[i]
            i1 = self._line_phasor(1, i) @ v1[i]
            u0[i] = v0[i] * self.line_y[0, i] + self.line_h[0, i] * i0
            u1[i] = v1[i] * self.line_y[1, i] + self.line_h[1, i] * i1
        u = np.concatenate([u0[:, :, None], u1], axis=2).ravel()
        for back in range(self.ring - 1):
            at = ((-back) % self.ring) * self.line_width
            self.buffer[at:at + self.line_width] = (u * np.exp(-1j * self.w * back * self.dt)).real

    def _operate(self, t, x, i_before, operations):
        """Move the switches that are due at time t; true when one of them changed."""
        changed = False
        eps = self.dt * 1e-6
        for i in list(self.pending):
            e = self.switches[i]
            if not self.closed[i]:
                if e.t_close >= 0 and t >= e.t_close - eps and t < e.t_open - eps:
                    self.closed[i] = True
                    changed = True
                    operations.append((i, 'close', t))
                    if e.t_open >= self.steps * self.dt:
                        self.pending.remove(i)
                continue
            if t < e.t_open - eps:
                continue
            now, before = x[self.n + i], i_before[i]
            if abs(now) <= max(e.chop, 1e-9) or now * before < 0:
                self.closed[i] = False
                changed = True
                operations.append((i, 'open', t))
                self.pending.remove(i)
        return changed

    # -------------------------------------------------------------- what can be recorded

    def voltage_of(self, k, m=GROUND):
        return self._index(k), self._index(m)

    def current_of(self, switch):
        """Current from k to m through a switch."""
        return self.n + next(i for i, e in enumerate(self.switches) if e is switch), self.size
