"""Filter applied to every tool result before it can reach the model.

Tool summarizers build their results from explicit whitelists of summary
statistics; ``sanitize`` is the second line of defence: it guarantees a
JSON-only structure, replaces arrays and long numeric lists by their shape
and a few statistics, truncates long strings and caps the total size.
"""
import json
import math

import numpy as np

MAX_ARRAY = 200            # numbers per list/array before it is summarised
MAX_STRING = 2000
MAX_BYTES = 20_000


def _stats(values):
    a = np.asarray(values, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()),
            "median": float(np.median(a)), "max": float(a.max())}


def _numeric_list(seq):
    return len(seq) > 0 and all(
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, bool) for v in seq)


def _clean(obj, allow_array):
    if obj is None or isinstance(obj, (bool, str)):
        return obj[:MAX_STRING] if isinstance(obj, str) else obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_ARRAY and not allow_array:
            return {"_array_omitted": list(obj.shape), **_stats(obj)}
        return _clean(obj.tolist(), allow_array)
    if isinstance(obj, dict):
        return {str(k): _clean(v, allow_array) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        seq = list(obj)
        if len(seq) > MAX_ARRAY and _numeric_list(seq) and not allow_array:
            return {"_list_omitted": len(seq), **_stats(seq)}
        return [_clean(v, allow_array) for v in seq]
    return str(obj)[:200]


def _longest_list(node, path=()):
    best = (0, None)
    if isinstance(node, list):
        best = (len(node), (path, node))
        for i, v in enumerate(node):
            sub = _longest_list(v, path + (i,))
            if sub[0] > best[0]:
                best = sub
    elif isinstance(node, dict):
        for k, v in node.items():
            sub = _longest_list(v, path + (k,))
            if sub[0] > best[0]:
                best = sub
    return best


def sanitize(obj, allow_array=False, max_bytes=MAX_BYTES):
    """JSON-safe, array-free, size-capped copy of ``obj``.

    ``allow_array`` is only for the explicit, user-approved image excerpt.
    """
    out = _clean(obj, allow_array)
    removed = {}
    while len(json.dumps(out, default=str)) > max_bytes:
        n, found = _longest_list(out)
        if found is None or n <= 1:
            out = {"_truncated": True, "keys": list(out)[:20]
                   if isinstance(out, dict) else None}
            break
        path, lst = found
        del lst[max(n // 2, 1):]
        removed["/".join(map(str, path)) or "root"] = n - len(lst)
    if removed and isinstance(out, dict):
        out["_truncated_lists"] = removed
    return out


def contains_array_like(obj):
    """True if a structure still holds an ndarray (used by tests)."""
    if isinstance(obj, np.ndarray):
        return True
    if isinstance(obj, dict):
        return any(contains_array_like(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(contains_array_like(v) for v in obj)
    return False
