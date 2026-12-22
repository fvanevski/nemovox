"""Active runaway detection for MOSS generation (standard library only).

The MOSS worker imports this file directly (it runs outside the application
environment) and checks the decoded generation while it is produced; the
application uses the same function to validate the worker's receipt.

Declared before qualification (#137 G2). In the retained corpus (318
supplementary crops), no generation that ended by itself held more than 24
consecutive empty spans or more than 2 consecutive spans with an identical
interval, and no lexical text ever followed 8 consecutive empty spans; the
runaways that reached the token limit held 246-273 empty spans or one span
repeated with the same interval. The thresholds sit above every natural
case.
"""
from __future__ import annotations

import re

POLICY = "moss-generation-control/v1"
EMPTY_SPAN_RUN = 32
SAME_INTERVAL_RUN = 8
CHECK_EVERY_TOKENS = 16

_SPAN = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.S)


def runaway(text: str) -> dict | None:
    """The first degenerate repetition in a (possibly partial) generation, if any."""
    empty = same = 0
    previous = None
    for m in _SPAN.finditer(text):
        empty = empty + 1 if not m.group(3).strip() else 0
        interval = (m.group(1), m.group(4))
        same = same + 1 if interval == previous else 1
        previous = interval
        if empty >= EMPTY_SPAN_RUN:
            return {"reason": "repeated_empty_spans", "run": empty, "raw_character_end": m.end()}
        if same >= SAME_INTERVAL_RUN:
            return {"reason": "repeated_identical_interval", "run": same, "raw_character_end": m.end()}
    return None
