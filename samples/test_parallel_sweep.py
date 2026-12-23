# -*- coding: utf-8 -*-
"""parallel_sweep: order, progress, errors, stopping, a process that dies; and a P-Q study that gives the same
result with its voltage levels in processes as one after the other."""
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import parallel_sweep

HERE = os.getpid()


def test_helper():
    messages = []

    def part(item, progress):
        progress(f'part {item}')
        time.sleep(0.3 - 0.1 * item)          # the last one is ready first
        return item * 10, os.getpid()

    out = parallel_sweep.run(part, [0, 1, 2], progress=messages.append, workers=3)
    assert [r[0] for r in out] == [0, 10, 20], out
    assert len({r[1] for r in out}) == 3 and HERE not in {r[1] for r in out}, out
    assert sorted(messages) == ['part 0', 'part 1', 'part 2'], messages

    def broken(item, progress):
        if item == 1:
            raise ValueError('no solution')
        time.sleep(30)

    start = time.time()
    try:
        parallel_sweep.run(broken, [0, 1], workers=2)
        raise AssertionError('the error of a part was lost')
    except RuntimeError as e:
        assert 'no solution' in str(e), e
    assert time.time() - start < 5, 'the other part was not stopped'

    def dies(item, progress):
        if os.getpid() != HERE and item == 1:
            os._exit(9)                       # as when the system kills it
        return item, os.getpid() == HERE

    out = parallel_sweep.run(dies, [0, 1, 2], workers=2)
    assert [r[0] for r in out] == [0, 1, 2] and out[1][1], out

    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    start = time.time()
    assert parallel_sweep.run(lambda item, progress: time.sleep(30), [0, 1], cancelled=stop.is_set, workers=2) is None
    assert time.time() - start < 5, 'stopping took too long'
    print('helper: order, progress, errors, lost process and stopping OK')


def test_pq_study():
    """The 33 MW onshore wind farm at three active powers and two voltages, as the editor sends it."""
    import app
    with open(os.path.join(ROOT, 'samples', 'fixtures', 'grid_code_pq_onshore_33mw.json'), encoding='utf-8') as f:
        payload = json.load(f)
    client = app.app.test_client()

    def study():
        response = client.post('/', json=payload)
        data = json.loads(response.get_data())
        assert not data.get('error'), data.get('error')
        results = data['grid_code_pq_results']
        results.pop('elapsed_s', None)
        assert len(results['curves']) == 2, list(results['curves'])
        return results

    cpu_count = parallel_sweep.cpu_count
    try:
        parallel_sweep.cpu_count = lambda: 1
        one = study()
        parallel_sweep.cpu_count = lambda: 2
        two = study()
    finally:
        parallel_sweep.cpu_count = cpu_count
    differ = [k for k in one if json.dumps(one[k], sort_keys=True) != json.dumps(two.get(k), sort_keys=True)]
    assert not differ, differ
    assert all(q is not None for q in one['curves']['0.9500']['q_max_mvar']), one['curves']['0.9500']
    sent = payload['0']['requirements']['0.9500']['p_mw']
    assert one['requirements']['0.9500']['p_mw'] != sent, 'the requirement is scaled to the point of connection'
    print('P-Q study: same result from processes as one after the other')


if __name__ == '__main__':
    if not parallel_sweep.available():
        print('no fork on this system: nothing to test')
        sys.exit(0)
    test_helper()
    test_pq_study()
    print('test_parallel_sweep OK')
