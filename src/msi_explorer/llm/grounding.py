"""Check that numbers in an answer come from tool results or the user.

This guards against *invented* numbers. It cannot judge whether a correct
number is interpreted correctly, and derived numbers (differences, ratios)
may be flagged although they are right.
"""
import re

import numpy as np

_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w])")
_LIST_MARK = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def _walk(node, out):
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        out.append(float(node))
    elif isinstance(node, str):
        for m in _NUM.finditer(_THOUSANDS.sub("", node)):
            out.append(float(m.group()))
    elif isinstance(node, dict):
        out.append(float(len(node)))
        for k, v in node.items():
            _walk(k, out)
            _walk(v, out)
    elif isinstance(node, (list, tuple)):
        out.append(float(len(node)))
        for v in node:
            _walk(v, out)


def evidence_numbers(results, user_texts=()):
    """All numbers in tool results (+ list/dict sizes) and user messages."""
    out = []
    for r in results:
        _walk(r, out)
    for t in user_texts:
        _walk(str(t), out)
    return np.unique(np.abs(np.array(out, dtype=float)))


def _decimals(token):
    mantissa = token.lower().split("e")[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def _matches(x, d, evidence, percent):
    """x (written with d decimals) equals an evidence value up to rounding;
    a percentage may also stand for a fraction (52 % <-> 0.52)."""
    targets = [(x, 0.5 * 10.0 ** (-d))]
    if percent:
        targets.append((x / 100.0, 0.5 * 10.0 ** (-d) / 100.0))
    for target, half in targets:
        half = half * (1 + 1e-9) + 1e-12
        i = np.searchsorted(evidence, target - half)
        if i < len(evidence) and evidence[i] <= target + half:
            return True
    return False


def check_numbers(text, results, user_texts=()):
    """Numbers in ``text`` found in no tool result and no user message.

    Small integers (<= 10) written without decimals, list numbering and
    digits inside names/formulas (letters adjacent) are ignored.
    Returns the offending numbers as written, without duplicates.
    """
    evidence = evidence_numbers(results, user_texts)
    cleaned = _THOUSANDS.sub("", _LIST_MARK.sub("", text))
    bad = []
    for m in _NUM.finditer(cleaned):
        tok = m.group()
        x = float(tok)
        d = _decimals(tok)
        if d == 0 and "e" not in tok.lower() and x <= 10:
            continue
        percent = bool(re.match(r"\s?%", cleaned[m.end():m.end() + 2]))
        if len(evidence) and _matches(x, d, evidence, percent):
            continue
        if tok not in bad:
            bad.append(tok)
    return bad
