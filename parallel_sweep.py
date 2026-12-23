# -*- coding: utf-8 -*-
"""Runs the independent parts of a long study at the same time, each in a process of its own.

Threads do not help such a study: Python runs one of them at a time, so three voltage levels of a P-Q sweep
took as long as one after the other. Here each part runs in a forked copy of the worker. The copy starts at
once with the network and the compiled solvers in place (memory is shared until it is changed), reports its
progress through a pipe and sends its result back at the end.

A part whose process cannot start, or dies (for example out of memory), is run again in this process.
Without ``fork`` (Windows) ``available()`` is False and the study keeps its own way.

OpenBLAS, the matrix library inside numpy and scipy, must not have threads of its own in a process that forks:
its handler ends them before the fork, and the next large matrix operation of the *parent* then waits for a
lock for ever (seen with scipy 1.16.3 in blas_thread_init). The server worked until the first study with
processes, and the next short circuit on that worker never came back. app.py and gunicorn.conf.py therefore set
OPENBLAS_NUM_THREADS=1 before numpy is loaded; ``available()`` makes sure of it for every other way in.
"""
import ctypes
import multiprocessing
import multiprocessing.connection
import os
import signal
import sys
import time
import traceback

_START_TIMEOUT_S = 20.0   # a forked process reports within milliseconds
_POLL_S = 0.25


def cpu_count():
    """Processors this process may use: the affinity mask and the container's CPU quota."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    try:
        with open('/sys/fs/cgroup/cpu.max', encoding='ascii') as f:
            quota, period = f.read().split()
        if quota != 'max':
            count = min(count, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def _loaded_openblas():
    """Paths of the OpenBLAS libraries in this process; numpy, scipy and kvxopt each bring their own."""
    try:
        with open('/proc/self/maps', encoding='utf-8', errors='replace') as f:
            return sorted({line.split(None, 5)[5].strip() for line in f if 'openblas' in line.lower()})
    except (OSError, IndexError):
        return []


def _one_blas_thread():
    """Limit every loaded OpenBLAS to one thread. False when one of them cannot be limited."""
    for path in _loaded_openblas():
        try:
            library = ctypes.CDLL(path)
        except OSError:
            return False
        for prefix in ('', 'scipy_'):
            for suffix in ('', '64_', '_64', '64'):
                get = getattr(library, f'{prefix}openblas_get_num_threads{suffix}', None)
                put = getattr(library, f'{prefix}openblas_set_num_threads{suffix}', None)
                if get is None or put is None:
                    continue
                get.argtypes, get.restype = [], ctypes.c_int
                put.argtypes, put.restype = [ctypes.c_int], None
                if get() != 1:
                    put(1)
                if get() != 1:
                    return False
                break
            else:
                continue
            break
        else:
            return False                      # an OpenBLAS without the functions we know
    return True


def available():
    return ('fork' in multiprocessing.get_all_start_methods() and sys.platform != 'darwin'
            and _one_blas_thread())


def _child(connection, function, item):
    """Body of a forked process."""
    try:
        # The copy inherits the handlers of the web server and the streams of the other threads, whose
        # locks may have been taken at the moment of the fork
        signal.set_wakeup_fd(-1)
        for name in ('SIGTERM', 'SIGINT', 'SIGQUIT', 'SIGUSR1', 'SIGUSR2', 'SIGABRT', 'SIGWINCH', 'SIGCHLD'):
            signal.signal(getattr(signal, name), signal.SIG_DFL)
        sys.stdout = open(os.dup(1), 'w', encoding='utf-8', errors='replace', buffering=1)
        sys.stderr = open(os.dup(2), 'w', encoding='utf-8', errors='replace', buffering=1)
        connection.send(('started', None))
        result = function(item, lambda message: connection.send(('progress', message)))
        connection.send(('result', result))
    except BrokenPipeError:
        pass                                  # the study was stopped
    except BaseException as e:
        try:
            connection.send(('error', (f'{type(e).__name__}: {e}', traceback.format_exc())))
        except OSError:
            pass
    finally:
        connection.close()


def run(function, items, progress=None, cancelled=None, workers=None):
    """``[function(item, progress) for item in items]``, with up to ``workers`` parts at a time.

    ``progress(message)`` is called here with the messages of every part. ``cancelled()`` is asked a few
    times a second: once it returns True (or ``progress`` raises) all parts are stopped; the exception of
    ``progress`` is passed on, otherwise None is returned.
    An exception in a part is raised here as RuntimeError.
    """
    items = list(items)
    workers = max(1, min(workers or cpu_count(), len(items)))
    progress = progress or (lambda message: None)
    if not available():
        results = []
        for item in items:
            if cancelled is not None and cancelled():
                return None
            results.append(function(item, progress))
        return results
    context = multiprocessing.get_context('fork')
    results = {}
    waiting = list(range(len(items)))
    again = []                                # parts to run in this process
    active = {}                               # connection -> [position, process, time of the start, started]

    def start(position):
        ours, theirs = context.Pipe(duplex=False)
        process = context.Process(target=_child, args=(theirs, function, items[position]), daemon=True)
        try:
            process.start()
        except OSError as e:                  # no memory or processes left
            print(f'parallel sweep: part {position + 1} runs in the main process ({e})')
            ours.close()
            theirs.close()
            again.append(position)
            return
        theirs.close()
        active[ours] = [position, process, time.monotonic(), False]

    def finish(connection, lost=False):
        position, process, _, _ = active.pop(connection)
        connection.close()
        if lost:
            process.kill()
            print(f'parallel sweep: the process of part {position + 1} ended early; running it again')
            again.append(position)
        process.join(timeout=5)

    try:
        while waiting or active:
            while waiting and len(active) < workers:
                start(waiting.pop(0))
            if cancelled is not None and cancelled():
                return None
            for connection in multiprocessing.connection.wait(list(active), timeout=_POLL_S):
                try:
                    kind, value = connection.recv()
                except (EOFError, OSError):
                    finish(connection, lost=True)
                    continue
                if kind == 'started':
                    active[connection][3] = True
                elif kind == 'progress':
                    progress(value)
                elif kind == 'result':
                    results[active[connection][0]] = value
                    finish(connection)
                else:
                    print(value[1])
                    raise RuntimeError(value[0])
            now = time.monotonic()
            for connection, (_, _, begun, started) in list(active.items()):
                if not started and now - begun > _START_TIMEOUT_S:
                    finish(connection, lost=True)
        for position in again:
            if cancelled is not None and cancelled():
                return None
            results[position] = function(items[position], progress)
        return [results[i] for i in range(len(items))]
    finally:
        for connection, (_, process, _, _) in active.items():
            process.kill()
            connection.close()
            process.join(timeout=5)
