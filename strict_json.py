# -*- coding: utf-8 -*-
"""JSON as browsers read it. Python writes NaN and Infinity for values without a number (a busbar without a source, for
example), and a browser then refuses the whole answer: "Unexpected token 'N'"."""
import re

_TOKENS = re.compile(rb'"(?:[^"\\]|\\.)*"|-?\bInfinity\b|\bNaN\b')


def strict(data):
    """The same JSON with null for NaN and Infinity; text inside quotes stays. Takes and returns bytes or str."""
    if isinstance(data, str):
        return strict(data.encode('utf-8')).decode('utf-8') if 'NaN' in data or 'Infinity' in data else data
    if b'NaN' not in data and b'Infinity' not in data:
        return data
    return _TOKENS.sub(lambda m: m.group(0) if m.group(0)[:1] == b'"' else b'null', data)


def strict_lines(lines):
    """strict() for a stream; closing it (the browser has gone) closes the study behind it."""
    try:
        for line in lines:
            yield strict(line)
    finally:
        close = getattr(lines, 'close', None)
        if close:
            close()
