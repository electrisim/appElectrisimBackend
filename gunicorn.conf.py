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
# state, so two studies must not run in the same process at once. Raise `workers` (memory allowing)
# to run studies of several users side by side.

worker_class = "gthread"
workers = 1
threads = 1
graceful_timeout = 30
