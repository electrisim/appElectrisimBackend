# -*- coding: utf-8 -*-
"""Steps of the offshore wind farm design, told to the user while it runs.

The list of steps goes out first ('steps'), then every change of one step ('step': running, done, waiting) with what
was found, and the plain messages ('progress') as before."""
from __future__ import annotations

STEPS = (
    ('routes', 'Cable routes and offshore substation sites'),
    ('count', 'Number of export cables: load flows with the reactive power of the grid code'),
    ('array', 'Array cables: strings and sections (OptiWindNet)'),
    ('options', 'Export system: voltages, cables, conductors and transformers by lifetime cost'),
    ('reactive', 'Reactive power: shunt reactors and STATCOMs'),
    ('harmonics', 'Harmonics at the connection point and filter'),
    ('pq', 'P-Q capability at the connection point'),
    ('uq', 'U-Q capability at the connection point'),
    ('load_flow', 'Load flow of the full network'),
    ('ampacity', 'Cable ratings against the highest currents'),
    ('short_circuit', 'Short circuit (IEC 60909)'),
    ('energisation', 'Energisation of an export circuit'),
    ('rvc', 'Rapid voltage changes by switching and outages'),
    ('grid_strength', 'Strength of the grid'),
    ('stability', 'Fault ride-through'),
    ('dc_link', 'HVDC link and largest loss of power'),
    ('availability', 'Reliability of the export system'),
    ('cost', 'Losses, energy and lifetime cost'),
)
ALWAYS = ('routes', 'count', 'array', 'options', 'reactive', 'load_flow', 'ampacity', 'energisation', 'rvc', 'grid_strength', 'cost')
REACTIVE = {'hvdc': 'Rating of the HVDC converter on land', 'compare': 'Reactive power: shunt reactors, STATCOMs and HVDC converter'}
CHECKS = ('harmonics', 'pq', 'uq', 'load_flow', 'ampacity', 'short_circuit', 'energisation', 'rvc', 'grid_strength', 'stability')


class Report:
    """say(text, step): a message, and the step that starts with it. Ends the step before."""

    def __init__(self, progress, wanted, given=False, technology='ac'):
        self.progress = progress
        self.now = None
        leave = {'ac': ('dc_link',), 'hvdc': ('energisation',), 'compare': ('energisation', 'dc_link')}[technology]       # which of them comes is not known yet
        steps = [(k, REACTIVE.get(technology, name) if k == 'reactive' else name) for k, name in STEPS if (k in ALWAYS or wanted.get(k) or k == 'dc_link') and k not in leave]
        if given:                                   # the equipment is given: nothing is searched for
            steps = [(k, 'Cable ratings and lengths of the changed design' if k == 'routes' else name) for k, name in steps
                     if k not in ('count', 'array', 'options') and (k != 'reactive' or given == 'size')]
        self.known = [k for k, _ in steps]
        progress('steps', [{'id': k, 'name': name} for k, name in steps])

    def __call__(self, text, step=None):
        if step:
            self.start(step, text)
        self.progress('progress', text)

    def _tell(self, step, state, text='', status=None):
        if step in self.known:
            self.progress('step', {'id': step, 'state': state, 'text': text, **({'status': status} if status else {})})

    def start(self, step, text=''):
        if self.now and self.now != step:
            self._tell(self.now, 'done')
        self.now = step
        self._tell(step, 'running', text)

    def finish(self, step, text='', status=None):
        if self.now == step:
            self.now = None
        self._tell(step, 'done', text, status)

    def again(self, reason):
        """The next option is tried: its checks start from the beginning."""
        self.now = None
        for step in CHECKS:
            self._tell(step, 'waiting', reason)
