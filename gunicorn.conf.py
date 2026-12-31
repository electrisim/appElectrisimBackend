# Gunicorn settings for the Railway deployment (startCommand in railway.toml, and the Procfile).
#
# The P-Q, V-Q and harmonic assessment studies of larger plants run for minutes and stream their
# progress as NDJSON. Gunicorn's default sync worker only reports to the arbiter between requests,
# so with the default 30 s timeout the arbiter killed the worker in the middle of such a study and
# the browser saw a dropped connection ("Load failed" in Safari, "Failed to fetch" in Chrome).
#
# The gthread worker runs each request in a thread and keeps reporting from its main loop while it
# runs, so a long study is no longer killed; the timeout (250 s, set with --timeout in the start
# commands of railway.toml and the Procfile) only catches a worker that hangs.
# One thread per worker keeps one study at a time per process: OpenDSS keeps its circuit in global
# state, so two studies must not run in the same process at once.
#
# Two worker processes let a second user's study run while a long one (the P-Q study of the 900 MW
# example takes about 12 minutes) is still going. Each worker holds its own model and OpenDSS
# engine; the service peaked at 1.1 GB of its 8 GB with one worker (Railway metrics, December 2026).
#
# OpenDSS writes files under fixed names (e.g. OpenDSS_Circuit_SavedVoltages.dbl in harmonics mode)
# into the working folder, so post_fork gives each worker its own folder: two harmonic runs in
# different workers then never read each other's file. Imports are unaffected, as gunicorn puts the
# app folder on sys.path as an absolute path, and the app opens no files by relative path.

import logging
import os
import sys
import tempfile

from gunicorn.glogging import Logger

# Read when numpy is loaded; app.py explains it and sets it too
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

worker_class = "gthread"
workers = 2
threads = 1
graceful_timeout = 30


class logger_class(Logger):
    """Gunicorn's own messages: INFO and WARNING to stdout, ERROR and CRITICAL to stderr.

    Gunicorn sends all of them to stderr, and Railway shows every stderr line as an error, so a
    normal start looked like a failure."""

    def setup(self, cfg):
        super().setup(cfg)
        log = self.error_log
        for handler in [h for h in log.handlers if getattr(h, '_electrisim_stdout', False)]:
            log.removeHandler(handler)        # setup() runs again on a reload
        to_stderr = self._get_gunicorn_handler(log)
        if cfg.errorlog != '-' or to_stderr is None:
            return
        to_stderr.setLevel(logging.ERROR)
        to_stdout = logging.StreamHandler(sys.stdout)
        to_stdout.addFilter(lambda record: record.levelno < logging.ERROR)
        to_stdout.setFormatter(to_stderr.formatter)
        to_stdout._electrisim_stdout = True
        log.addHandler(to_stdout)


def post_fork(server, worker):
    folder = tempfile.mkdtemp(prefix=f'electrisim-worker-{os.getpid()}-')
    os.chdir(folder)
    server.log.info('Worker %s works in %s', os.getpid(), folder)


def post_worker_init(worker):
    # Runs after the app is loaded and before the worker accepts connections
    import warm_up
    seconds = warm_up.run()
    if seconds is not None:
        worker.log.info('Worker %s compiled the solvers in %.1f s', os.getpid(), seconds)
