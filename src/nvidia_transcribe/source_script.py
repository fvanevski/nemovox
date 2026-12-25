"""Shared source-script detection for English outputs (#156 P1).

Covers machine translation, review proposals, bounded repair allocations,
within-episode term edits, and on-screen signs with one deterministic check.
Never strips characters silently.
"""
from __future__ import annotations

import re

# Han (CJK Unified Ideographs, Ext A, Compatibility), Japanese Kana, Korean Hangul.
SOURCE_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]")


def has_source_script(text: str | None) -> bool:
    """Return True if *text* contains any untranslated source-script character."""
    return bool(text and SOURCE_SCRIPT_RE.search(text))


def source_script_count(text: str | None) -> int:
    """Count untranslated source-script characters in *text*."""
    if not text:
        return 0
    return len(SOURCE_SCRIPT_RE.findall(text))


def least_harmful(original: str, proposal: str) -> tuple[str, str]:
    """Choose the less-harmful candidate when both contain source script.

    Prefers fewer source-script characters, then more Latin characters, and
    preserves ``original`` on ties. Never strips characters silently.
    """
    orig_clean = original.strip()
    prop_clean = proposal.strip()
    if not prop_clean:
        return ("original", orig_clean)
    if not orig_clean:
        return ("proposal", prop_clean)
    orig_key = (source_script_count(orig_clean), -len(_LATIN_WORD_RE.findall(orig_clean)))
    prop_key = (source_script_count(prop_clean), -len(_LATIN_WORD_RE.findall(prop_clean)))
    if prop_key < orig_key:
        return ("proposal", prop_clean)
    return ("original", orig_clean)
