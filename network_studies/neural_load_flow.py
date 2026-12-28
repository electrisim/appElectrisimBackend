"""A neural network that learns the load flow of this network and then answers thousands of cases at once."""
from __future__ import annotations

import time

import numpy as np

from .common import Result, StudyError, fmt, plural


class _Net:
    """Two hidden layers next to a linear part; trained with Adam on standardised data."""

    def __init__(self, inputs, outputs, hidden, rng):
        self.w = [rng.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in ((inputs, hidden), (hidden, hidden), (hidden, outputs))]
        self.b = [np.zeros(hidden), np.zeros(hidden), np.zeros(outputs)]
        self.w[2] *= 0.1

    def forward(self, x):
        h1 = np.tanh(x @ self.w[0] + self.b[0])
        h2 = np.tanh(h1 @ self.w[1] + self.b[1])
        return h1, h2, h2 @ self.w[2] + self.b[2]

    def train(self, x, y, xv, yv, epochs, rng, seconds):
        params = self.w + self.b
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        step, history, best, start = 0, [], (np.inf, None), time.monotonic()
        batch = min(64, max(8, len(x) // 8))
        for epoch in range(epochs):
            rate = 3e-3 * 0.5 * (1 + np.cos(np.pi * epoch / epochs)) + 1e-5
            order = rng.permutation(len(x))
            for k in range(0, len(x), batch):
                part = order[k:k + batch]
                h1, h2, out = self.forward(x[part])
                e = 2 * (out - y[part]) / out.size
                d2 = (e @ self.w[2].T) * (1 - h2 ** 2)
                d1 = (d2 @ self.w[1].T) * (1 - h1 ** 2)
                grads = [x[part].T @ d1, h1.T @ d2, h2.T @ e, d1.sum(0), d2.sum(0), e.sum(0)]
                step += 1
                for p, g, a, b in zip(params, grads, m, v):
                    a += 0.1 * (g - a)
                    b += 0.001 * (g * g - b)
                    p -= rate * a / (1 - 0.9 ** step) / (np.sqrt(b / (1 - 0.999 ** step)) + 1e-8)
            if epoch % 5 == 0 or epoch == epochs - 1:
                error = float(((self.forward(xv)[2] - yv) ** 2).mean())
                history.append((epoch + 1, float(((self.forward(x)[2] - y) ** 2).mean()), error))
                if error < best[0]:
                    best = (error, [p.copy() for p in params])
                if time.monotonic() - start > seconds:
                    break
        for p, q in zip(params, best[1]):
            p[...] = q
        return history


def run(ctx):
    ctx.require_network('Neural network for load flows')
    note = ctx.fix_converters()
    net = ctx.net
    ctx.solve()
    rng = np.random.default_rng(int(ctx.num('seed', 1)))
    spread_load, low, high = ctx.num('load_low_percent', 30, 0, 300) / 100, ctx.num('vm_min', 0.95, 0.5, 1.0), ctx.num('vm_max', 1.05, 1.0, 1.5)
    load_high = ctx.num('load_high_percent', 120, 1, 400) / 100
    gen_low, gen_high = ctx.num('gen_low_percent', 0, 0, 300) / 100, ctx.num('gen_high_percent', 100, 1, 400) / 100
    limit = ctx.num('loading_limit', 100, 1, 1000)
    training, many = int(ctx.num('training', 600, 100, 3000)), int(ctx.num('cases', 20000, 100, 200000))
    if spread_load >= load_high or gen_low >= gen_high:
        raise StudyError('The lower end of a range must be below its upper end.')
    # inputs: a common factor and an own factor for every load, the same for the generators
    loads = [i for i in net.load.index if bool(net.load.in_service.at[i])]
    gens = [('sgen', i) for i in net.sgen.index if bool(net.sgen.in_service.at[i])] + [('gen', i) for i in net.gen.index if bool(net.gen.in_service.at[i])]
    if not loads and not gens:
        raise StudyError('The network has no load and no generator that could vary.')
    share = ctx.num('own_share_percent', 30, 0, 100) / 100
    base = {'pl': net.load.p_mw.loc[loads].to_numpy(float), 'ql': net.load.q_mvar.loc[loads].to_numpy(float), 'pg': np.array([float(net[t].p_mw.at[i]) for t, i in gens])}
    qg = [float(net.sgen.q_mvar.at[i]) if t == 'sgen' else 0.0 for t, i in gens]

    def draw(n):
        def group(count, a, b):
            return a + (b - a) * ((1 - share) * rng.random((n, 1)) + share * rng.random((n, count)))
        return np.hstack([group(len(loads), spread_load, load_high), group(len(gens), gen_low, gen_high)])
    buses = ctx.supplied()
    fixed = {int(b) for b in net.gen.bus[net.gen.in_service.astype(bool)]} | ctx.slack_buses()
    buses = [b for b in buses if b not in fixed]
    branches = [(t, i) for t, i, _ in ctx.branch_loadings()]
    if not buses and not branches:
        raise StudyError('There is nothing to learn: the network has no free bus voltage and no branch.')

    def solve(f):
        net.load.loc[loads, 'p_mw'], net.load.loc[loads, 'q_mvar'] = base['pl'] * f[:len(loads)], base['ql'] * f[:len(loads)]
        for k, (t, i) in enumerate(gens):
            net[t].at[i, 'p_mw'] = base['pg'][k] * f[len(loads) + k]
            if t == 'sgen':
                net.sgen.at[i, 'q_mvar'] = qg[k] * f[len(loads) + k]
        if not ctx.try_solve(max_plans=1):
            return None
        return np.r_[net.res_bus.vm_pu.loc[buses].to_numpy(float), [float(net[f'res_{t}'].loading_percent.at[i]) for t, i in branches]]
    start = time.monotonic()
    x, y, failed = [], [], 0
    for f in draw(training):
        out = solve(f)
        if out is None or not np.isfinite(out).all():
            failed += 1
        else:
            x.append(f)
            y.append(out)
        if time.monotonic() - start > 60 and len(x) >= 100:
            break
    if len(x) < 60:
        raise StudyError(f'Only {len(x)} of the trial load flows converged. Narrow the ranges.')
    per_flow = (time.monotonic() - start) / (len(x) + failed)
    x, y = np.array(x), np.array(y)
    # the network learns what a linear fit leaves over
    cut = int(0.7 * len(x)), int(0.85 * len(x))
    mean_x, dev_x = x[:cut[0]].mean(0), np.where(x[:cut[0]].std(0) > 1e-9, x[:cut[0]].std(0), 1)
    z = (x - mean_x) / dev_x
    linear, *_ = np.linalg.lstsq(np.c_[np.ones(cut[0]), z[:cut[0]]], y[:cut[0]], rcond=None)

    def straight(a):
        return np.c_[np.ones(len(a)), a] @ linear
    rest = y - straight(z)
    scale = np.maximum(rest[:cut[0]].std(0), 1e-7)
    model = _Net(z.shape[1], y.shape[1], int(ctx.num('hidden', 48, 4, 256)), rng)
    history = model.train(z[:cut[0]], rest[:cut[0]] / scale, z[cut[0]:cut[1]], rest[cut[0]:cut[1]] / scale, int(ctx.num('epochs', 300, 10, 2000)), rng, 30)

    def predict(a):
        a = (a - mean_x) / dev_x
        return straight(a) + model.forward(a)[2] * scale
    test_x, test_y = x[cut[1]:], y[cut[1]:]
    error, plain = np.abs(predict(test_x) - test_y), np.abs(straight((test_x - mean_x) / dev_x) - test_y)
    nb = len(buses)
    begin = time.monotonic()
    cases = draw(many)
    answers = predict(cases)
    fast = max(time.monotonic() - begin, 1e-6) / many
    result = Result('Neural Network for Load Flows')
    v, load = answers[:, :nb], answers[:, nb:]
    bad = ((v < low) | (v > high)).any(1) | (load > limit).any(1)
    # the worst cases are calculated with the real load flow
    checked = []
    picks = {}
    if nb:
        picks[int(np.argmin(v.min(1)))] = 'Lowest voltage'
        picks[int(np.argmax(v.max(1)))] = 'Highest voltage'
    if branches:
        picks[int(np.argmax(load.max(1)))] = 'Highest loading'
    for k, what in picks.items():
        real = solve(cases[k])
        for column, name, reach in (((int(np.argmin(v[k])), 'voltage (p.u.)', 0),) if what == 'Lowest voltage' else ((int(np.argmax(v[k])), 'voltage (p.u.)', 0),) if what == 'Highest voltage' else ((int(np.argmax(load[k])), 'loading (%)', nb),)):
            element = ('bus', buses[column]) if not reach else branches[column]
            checked.append({'what': what, 'element': ctx.name(*element), 'net': float(answers[k, reach + column]), 'real': None if real is None else float(real[reach + column]), 'unit': name, **ctx.row_ref(*element)})
    worst_v, worst_l = (float(error[:, :nb].max()) if nb else 0.0), (float(error[:, nb:].max()) if branches else 0.0)
    good = worst_v < 0.005 and worst_l < 3
    result.verdict('good' if good else 'warn', f'The neural network answers {many} load cases in {fmt(1000 * fast * many, 0)} ms; the load flow would need about {fmt(per_flow * many / 60, 1)} minutes.',
                   f'Largest error in {plural(len(test_x), "case")} it had never seen: {fmt(worst_v, 4)} p.u. and {fmt(worst_l, 2)} % loading.' + ('' if good else ' Use more training load flows or a narrower range.'))
    result.tile(f'{fmt(100 * float(bad.mean()), 1)} %', 'cases with a limit violation')
    result.tile(fmt(float(error[:, :nb].mean()) if nb else 0, 5), 'mean voltage error (p.u.)')
    result.tile(fmt(float(error[:, nb:].mean()) if branches else 0, 3), 'mean loading error (%)')
    result.table('Worst cases, calculated again with the load flow', [('what', 'Case'), ('element', 'Element'), ('unit', 'Quantity'), ('net', 'Neural network', 4), ('real', 'Load flow', 4)], checked)
    rows = [{'element': ctx.name('bus', b), 'kind': 'Voltage (p.u.)', 'p5': float(np.percentile(v[:, k], 5)), 'p50': float(np.median(v[:, k])), 'p95': float(np.percentile(v[:, k], 95)), 'risk': 100 * float(((v[:, k] < low) | (v[:, k] > high)).mean()), 'err': float(error[:, k].max()), **ctx.row_ref('bus', b)} for k, b in enumerate(buses)]
    rows += [{'element': ctx.name(t, i), 'kind': 'Loading (%)', 'p5': float(np.percentile(load[:, k], 5)), 'p50': float(np.median(load[:, k])), 'p95': float(np.percentile(load[:, k], 95)), 'risk': 100 * float((load[:, k] > limit).mean()), 'err': float(error[:, nb + k].max()), **ctx.row_ref(t, i)} for k, (t, i) in enumerate(branches)]
    result.table('Results of all cases', [('element', 'Element'), ('kind', 'Quantity'), ('p5', '5 %', 4), ('p50', 'Median', 4), ('p95', '95 %', 4), ('risk', 'Outside the limit (%)', 2), ('err', 'Largest test error', 4)], sorted(rows, key=lambda r: -r['risk']))
    result.chart('Training', [{'name': 'training cases', 'x': [h[0] for h in history], 'y': [float(np.log10(h[1])) for h in history]}, {'name': 'control cases', 'x': [h[0] for h in history], 'y': [float(np.log10(h[2])) for h in history]}], 'Pass through the training cases', 'log10 of the mean squared error')
    result.note(f'{len(x)} load flows: 70 % to train, 15 % to choose the best state, 15 % for the test. Mean voltage error of a straight-line fit alone: {fmt(float(plain[:, :nb].mean()) if nb else 0, 5)} p.u.',
                'The neural network knows only this network with this switching state and load factors inside the given ranges. Train again after a change.', f'{plural(failed, "trial load flow")} did not converge and were left out.' if failed else '', note)
    return result.done(max_error=[worst_v, worst_l], mean_error=[float(error[:, :nb].mean()) if nb else 0.0, float(plain[:, :nb].mean()) if nb else 0.0], checked=checked, violation=float(bad.mean()))
