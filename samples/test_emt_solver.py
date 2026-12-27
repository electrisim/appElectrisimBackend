"""EMT solver against closed-form solutions and against an independent differential-equation solver.

    python samples/test_emt_solver.py
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import emt_solver as emt  # noqa: E402
from emt_solver import GROUND  # noqa: E402

W = 2 * math.pi * 50
A = np.exp(2j * math.pi / 3)
ABC = 'ABC'


def three(name):
    return tuple(name + p for p in ABC)


def balanced(peak, angle=0.0):
    return [peak * np.exp(1j * math.radians(angle)) * A ** -i for i in range(3)]


def close(what, got, want, tol):
    err = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
    assert err <= tol, f'{what}: error {err:.3g} is more than {tol:g}'
    print(f'  ok  {what}: error {err:.2g} (limit {tol:g})')


def test_rl_fault_with_dc_offset():
    """A source closed onto R-L: i = I cos(wt + a) - I cos(w t0 + a) exp(-(t - t0) R / L)."""
    r, l, peak, t0 = 0.5, 0.02, 1000.0, 0.003
    c = emt.Circuit()
    c.add(emt.VoltageSource('SRC', peak))
    s = c.add(emt.Switch('SRC', 'BUS', t_close=t0))
    c.add(emt.SeriesRL('BUS', GROUND, r, l))
    sim = emt.Simulation(c, 2e-5, 0.1)
    out = sim.run([sim.current_of(s)])
    z = r + 1j * W * l
    t = out['t']
    want = (peak / z * np.exp(1j * W * t)).real - (peak / z * np.exp(1j * W * t0)).real * np.exp(-(t - t0) * r / l)
    want[t < t0] = 0
    close('R-L fault current in A of 158 A', out['waves'][:, 0], want, 0.05)


def test_capacitor_energisation():
    """A practically constant voltage closed onto series R-L-C: damped oscillation to twice the voltage."""
    r, l, cap, v = 1.0, 5e-3, 20e-6, 100.0
    c = emt.Circuit(f_hz=1e-4)
    c.add(emt.VoltageSource('SRC', v))
    c.add(emt.Switch('SRC', 'N1', t_close=0.0))
    c.add(emt.SeriesRL('N1', 'N2', r, l))
    c.add(emt.Capacitor('N2', GROUND, cap))
    sim = emt.Simulation(c, 1e-6, 0.01)
    out = sim.run([sim.voltage_of('N2')])
    a, w0 = r / (2 * l), 1 / math.sqrt(l * cap)
    wd = math.sqrt(w0 ** 2 - a ** 2)
    t = out['t']
    want = v * (1 - np.exp(-a * t) * (np.cos(wd * t) + a / wd * np.sin(wd * t)))
    close('capacitor voltage in V of 200 V', out['waves'][:, 0], want, 0.12)


def test_travelling_wave():
    """Voltage step on an open lossless line: 0, then 2 V after one travel time, back to 0 after three."""
    l, cap, length = 1e-3, 11.1111e-9, 100.0
    tau = length * math.sqrt(l * cap)
    dt = tau / 200
    c = emt.Circuit(f_hz=1e-4)
    for p in ABC:
        c.add(emt.VoltageSource('S' + p, 1.0))
        c.add(emt.Switch('S' + p, 'B' + p, t_close=0.0))
    c.add(emt.WaveLine(three('B'), three('R'), 0, 3 * l, 0.6 * cap, 0, l, cap, length))
    sim = emt.Simulation(c, dt, 4.9 * length * math.sqrt(3 * l * 0.6 * cap))
    out = sim.run([sim.voltage_of('RA')])
    t, v = out['t'], out['waves'][:, 0]
    tau0 = length * math.sqrt(3 * l * 0.6 * cap)  # all three phases alike: only the zero mode travels
    want = np.where((t / tau0 > 1) & (t / tau0 < 3), 2.0, 0.0)
    away = np.abs(t / tau0 - np.round(t / tau0)) > 0.02
    close('open end of a line, zero sequence, in p.u.', v[away], want[away], 1e-3)


def test_line_modes():
    """A single-phase source couples into the other phases through both modes: compare the phasor
    model with the exact hyperbolic line equations."""
    r0, l0, c0, r1, l1, c1, length = 0.2, 3.2e-3, 7e-9, 0.02, 0.9e-3, 12.8e-9, 150.0
    c = emt.Circuit()
    c.add(emt.VoltageSource('SA', 1.0))
    c.add(emt.SeriesRL('SB', GROUND, 1e-3, 0))
    c.add(emt.SeriesRL('SC', GROUND, 1e-3, 0))
    c.add(emt.WaveLine(three('S'), three('R'), r0, l0, c0, r1, l1, c1, length))
    for p in ABC:
        c.add(emt.SeriesRL('R' + p, GROUND, 300.0, 0))
    sim = emt.Simulation(c, 1e-5, 0.02)
    x = sim.steady_state()
    got = [x[sim.node['R' + p]] for p in ABC]

    def mode(r, l, cc):
        z, y = complex(r, W * l), 1j * W * cc
        g, zc = np.sqrt(z * y), np.sqrt(z / y)
        return 1 / (np.cosh(g * length) + zc / 300.0 * np.sinh(g * length))

    m0, m1 = mode(r0, l0, c0), mode(r1, l1, c1)
    want = [(m0 + 2 * m1) / 3, (m0 - m1) / 3, (m0 - m1) / 3]
    close('receiving-end phasors of a coupled lossy line in p.u.', got, want, 2e-3)


def coupled_case(events=True):
    """Grid, line and Dyn11 transformer with load; phase A of the low voltage goes to ground."""
    c = emt.Circuit()
    vn = 20e3 * math.sqrt(2 / 3)
    for p, e in zip(ABC, balanced(vn)):
        c.add(emt.VoltageSource('G' + p, e))
    c.add(emt.SequenceRL(three('G'), three('B'), 1.0, 8e-3, 0.3, 4e-3))
    c.add(emt.PiLine(three('B'), three('H'), 3.0, 18e-3, 0.3e-6, 1.0, 5e-3, 0.8e-6))
    sn, vh, vl, x_pu, r_pu = 2e6, 20e3, 400 / math.sqrt(3), 0.06, 0.01
    z_l = vl ** 2 / (sn / 3)
    ratio = vl / vh
    w = np.hstack([ratio * np.eye(3), -np.eye(3)])
    gamma = w.T @ w / (x_pu * z_l / W)
    r = np.diag([r_pu * z_l / 2 / ratio ** 2] * 3 + [r_pu * z_l / 2] * 3)
    # Dyn11: low-voltage phase a is in phase with A-B
    c.add(emt.Windings(('HA', 'HB', 'HC', 'LA', 'LB', 'LC'), ('HB', 'HC', 'HA', GROUND, GROUND, GROUND), gamma, r))
    for p in ABC:
        c.add(emt.SeriesRL('L' + p, GROUND, 0.2, 0.2e-3))
    fault = c.add(emt.Switch('LA', GROUND, t_close=0.02 if events else 1e3))
    return c, fault, (gamma, r)


def test_steady_until_the_event():
    c, _f, _g = coupled_case(events=False)
    sim = emt.Simulation(c, 2e-5, 0.2)
    out = sim.run([sim.voltage_of('LA'), sim.voltage_of('HB')])
    want = [(sim.x_phasor[sim.node[n]] * np.exp(1j * W * out['t'])).real for n in ('LA', 'HB')]
    close('no event: drift from the phasor solution in V (LV)', out['waves'][:, 0], want[0], 1e-3)
    close('no event: drift from the phasor solution in V (20 kV)', out['waves'][:, 1], want[1], 2e-2)
    shift = math.degrees(np.angle(sim.x_phasor[sim.node['LA']] / sim.x_phasor[sim.node['HA']]))
    assert 20 < shift < 31, f'Dyn11: LV should lead by about 30 degrees, found {shift:.1f}'


def test_coupled_network_against_ode():
    """The same circuit written as differential equations by hand and solved by scipy (Radau)."""
    c, fault, (gamma, r_w) = coupled_case()
    sim = emt.Simulation(c, 2.5e-6, 0.08)
    out = sim.run([sim.current_of(fault), sim.voltage_of('HA'), sim.voltage_of('HC')])
    lg = np.linalg.inv(emt.sequence_matrix(8e-3, 4e-3))
    rg = emt.sequence_matrix(1.0, 0.3)
    ll = np.linalg.inv(emt.sequence_matrix(18e-3, 5e-3))
    rl = emt.sequence_matrix(3.0, 1.0)
    ci = np.linalg.inv(emt.sequence_matrix(0.3e-6, 0.8e-6) / 2)
    e = np.array(balanced(20e3 * math.sqrt(2 / 3)))
    d = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1]], float)  # leg voltages of the delta from the phases
    rf = emt._R_SWITCH

    def rhs(t, y, closed):
        i_g, v_b, i_l, v_h, i_w, i_load = y[:3], y[3:6], y[6:9], y[9:12], y[12:18], y[18:21]
        # low-voltage node: the winding current plus the load current plus the fault current is zero
        total = -(i_w[3:] + i_load)
        if closed:
            v_lv = v_lv_closed(y, total)
        else:
            v_lv = v_lv_open(y)
        u = np.concatenate([d @ v_h, v_lv])
        return np.concatenate([
            lg @ ((e * np.exp(1j * W * t)).real - v_b - rg @ i_g),
            ci @ (i_g - i_l),
            ll @ (v_b - v_h - rl @ i_l),
            ci @ (i_l - d.T @ i_w[:3]),
            gamma @ (u - r_w @ i_w),
            (v_lv - 0.2 * i_load) / 0.2e-3])

    g_ll = gamma[3:, 3:]

    def v_lv_open(y):
        # d/dt (i_w + i_load) = 0 in every phase
        v_h, i_w, i_load = y[9:12], y[12:18], y[18:21]
        known = gamma[3:] @ (np.concatenate([d @ v_h, np.zeros(3)]) - r_w @ i_w) - 0.2 * i_load / 0.2e-3
        return np.linalg.solve(g_ll + np.eye(3) / 0.2e-3, -known)

    def v_lv_closed(y, total):
        v = v_lv_open(y)
        v[0] = rf * total[0]
        return v

    c0, f0, _ = coupled_case(events=False)
    s0 = emt.Simulation(c0, 2.5e-6, 1e-3)
    x = s0.steady_state()

    def ph(name):
        return np.array([x[s0.node[name + p]] for p in ABC])

    lv, hv, bus = ph('L'), ph('H'), ph('B')
    jw = 1j * W
    i_g = np.linalg.solve(rg + jw * np.linalg.inv(lg), e - bus)
    i_l = np.linalg.solve(rl + jw * np.linalg.inv(ll), bus - hv)
    i_w = np.linalg.solve(np.eye(6) + gamma @ r_w / jw, gamma / jw @ np.concatenate([d @ hv, lv]))
    start = np.concatenate([i_g, bus, i_l, hv, i_w, lv / (0.2 + jw * 0.2e-3)])
    y0 = (start * np.exp(1j * W * 0.02)).real
    t_eval = np.arange(0.02, 0.08, 1e-4)
    sol = solve_ivp(rhs, (0.02, 0.08), y0, method='Radau', t_eval=t_eval, rtol=1e-8, atol=1e-4, args=(True,))
    assert sol.success, sol.message
    i_fault = -(sol.y[15] + sol.y[18])
    at = np.round(t_eval / 2.5e-6).astype(int)
    peak = np.abs(i_fault).max()
    close(f'LV earth-fault current, relative to its peak of {peak / 1000:.1f} kA',
          out['waves'][at, 0][1:] / peak, i_fault[1:] / peak, 2e-3)
    close('20 kV phase A during the fault, relative to 16.3 kV', out['waves'][at, 1] / 16330, sol.y[9] / 16330, 3e-3)
    close('20 kV phase C during the fault, relative to 16.3 kV', out['waves'][at, 2] / 16330, sol.y[11] / 16330, 3e-3)


def test_inrush_against_ode():
    """Switching on a saturable inductance at voltage zero with residual flux, against scipy."""
    peak, r, l = 1000.0, 0.8, 5e-3
    rated = peak / W
    points = [(0.5, 1.2 * rated), (100.5, 1.2 * rated + 100 * 0.04)]
    c = emt.Circuit()
    c.add(emt.VoltageSource('SRC', -1j * peak))  # a sine: closed at zero
    s = c.add(emt.Switch('SRC', 'N1', t_close=0.0))
    c.add(emt.SeriesRL('N1', 'N2', r, l))
    c.add(emt.SeriesRL('N2', GROUND, 1e5, 0))
    c.add(emt.SaturableInductor('N2', GROUND, points, residual=0.6 * rated))
    sim = emt.Simulation(c, 1e-5, 0.2)
    out = sim.run([sim.current_of(s)])

    def curve(f):
        s1, s2 = points[0][0] / points[0][1], 100 / (100 * 0.04)
        return math.copysign(min(abs(f), points[0][1]) * s1 + max(abs(f) - points[0][1], 0) * s2, f)

    def i_of(f):  # no current at the residual flux
        return curve(f) - curve(0.6 * rated)

    def rhs(t, y):
        # y = [source current, flux]; the 100 kohm carries the difference
        v = 1e5 * (y[0] - i_of(y[1]))
        return [(peak * math.sin(W * t) - r * y[0] - v) / l, v]

    t_eval = np.arange(0, 0.2, 1e-4)
    sol = solve_ivp(rhs, (0, 0.2), [i_of(0.6 * rated), 0.6 * rated], method='Radau', t_eval=t_eval, rtol=1e-8,
                    atol=1e-7, max_step=2e-4)
    at = np.round(t_eval / 1e-5).astype(int)
    top = np.abs(sol.y[0]).max()
    assert top > 50, 'the case is meant to saturate'
    close(f'inrush current relative to its peak of {top:.0f} A', out['waves'][at, 0][5:] / top, sol.y[0][5:] / top, 6e-3)


def test_arrester_load_line():
    """A current impulse into a surge impedance with an arrester: v = z (i - i_arrester(v)) at each instant."""
    z = 350.0
    points = [(1.0, 160e3), (1e3, 200e3), (1e4, 240e3), (4e4, 300e3)]
    tau1, tau2 = emt.heidler_constants(1.2e-6, 50e-6)
    c = emt.Circuit()
    c.add(emt.SeriesRL('N1', GROUND, z, 0))
    c.add(emt.Arrester('N1', GROUND, points))
    c.add(emt.SurgeCurrent('N1', 20e3, tau1, tau2, 10.0, 1e-6))
    sim = emt.Simulation(c, 2e-8, 60e-6)
    out = sim.run([sim.voltage_of('N1')])
    surge = c.of(emt.SurgeCurrent)[0]
    ip = np.array([0] + [p[0] for p in points])
    vp = np.array([0] + [p[1] for p in points])
    v_axis = np.linspace(0, 300e3, 300001)
    total = v_axis / z + np.interp(v_axis, vp, ip)
    want = np.interp([surge.value(t) for t in out['t']], total, v_axis)
    close('voltage limited by an arrester, relative to 300 kV', out['waves'][:, 0] / 300e3, want / 300e3, 1e-3)
    assert abs(max(surge.value(t) for t in np.linspace(0, 20e-6, 20001)) / 20e3 - 1) < 0.01


def test_heidler_times():
    for front, tail in ((1.2e-6, 50e-6), (8e-6, 20e-6), (10e-6, 350e-6), (0.25e-6, 100e-6)):
        tau1, tau2 = emt.heidler_constants(front, tail)
        s = emt.SurgeCurrent('', 1.0, tau1, tau2, 10.0, 0.0)
        t = np.linspace(0, 2.5 * tail, 400001)
        y = np.array([s.value(x) for x in t[::20]])
        y = np.interp(t, t[::20], y) / y.max()
        top = int(np.argmax(y))
        t10, t90 = np.interp([0.1, 0.9], y[:top], t[:top])
        t1 = 1.25 * (t90 - t10)
        t2 = np.interp(-0.5, -y[top:], t[top:]) - (t10 - 0.1 * t1)
        assert abs(t1 / front - 1) < 0.01 and abs(t2 / tail - 1) < 0.01, (front, tail, t1, t2)
    print('  ok  Heidler impulses have the asked front and tail times')


def test_breaker_opens_at_current_zero():
    """Three-phase short circuit behind R-L cleared by a breaker: each pole waits for its own zero."""
    c = emt.Circuit()
    for p, e in zip(ABC, balanced(1000.0)):
        c.add(emt.VoltageSource('S' + p, e))
        c.add(emt.SeriesRL('S' + p, 'B' + p, 0.1, 5e-3))
        c.add(emt.Capacitor('B' + p, GROUND, 1e-7))
        c.add(emt.Switch('B' + p, 'F' + p, t_close=-1, t_open=0.0213, label=p))
        c.add(emt.SeriesRL('F' + p, GROUND, 1e-3, 0))
    sim = emt.Simulation(c, 1e-6, 0.05)
    out = sim.run([sim.current_of(s) for s in sim.switches] + [sim.voltage_of('B' + p, 'F' + p) for p in ABC])
    assert [o[1] for o in out['operations']] == ['open'] * 3
    for i, _kind, t in out['operations']:
        zero = abs(np.interp(t, out['t'], out['waves'][:, i]))
        assert t >= 0.0213 and zero < 0.5, (i, t, zero)
    # recovery voltage of an undamped L-C from a current zero: nearly twice the source peak
    trv = [np.abs(out['waves'][:, 3 + p]).max() for p in range(3)]
    assert all(1850 < v < 2010 for v in trv), trv
    print(f'  ok  poles open at current zeros, recovery voltage {max(trv):.0f} V for a 1000 V source')


def test_two_parallel_closed_switches_and_errors():
    c = emt.Circuit()
    c.add(emt.VoltageSource('S', 100.0))
    c.add(emt.Switch('S', 'B'))
    c.add(emt.Switch('S', 'B'))
    c.add(emt.SeriesRL('B', GROUND, 10.0, 0))
    sim = emt.Simulation(c, 1e-5, 1e-3)
    out = sim.run([sim.voltage_of('B'), sim.current_of(sim.switches[0]), sim.current_of(sim.switches[1])])
    close('two switches in parallel share the current', out['waves'][:, 1] + out['waves'][:, 2],
          out['waves'][:, 0] / 10, 1e-3)
    try:
        emt.Simulation(emt.Circuit(), 1e-5, 1e-3)
        raise AssertionError('an empty circuit must be refused')
    except emt.EmtError:
        pass


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        print(name)
        fn()
    print(f'{len(tests)} EMT solver tests passed')
