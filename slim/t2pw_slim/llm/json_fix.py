"""Local JSON repair for LLM replies.

Ported from src/t2pw/pipeline/pipeline.py:1438 (fence strip) and 1510-1640 (_scan_json_prefix,
_find_last_safe_cut, _salvage_truncated_json, _auto_close_json, _strip_trailing_commas) at 7d6d9dce.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?|\n?\s*```\s*$")


def strip_fences(text: str) -> str:
    return _FENCE.sub("", text.strip()).strip()


def strip_trailing_commas(text: str) -> str:
    prev, cur = None, text
    while cur != prev:
        prev, cur = cur, re.sub(r",\s*([}\]])", r"\1", cur)
    return cur


def _scan(text: str) -> tuple[bool, list[str], int]:
    """(in_string, open_stack, last_safe_index_outside_string)."""
    stack: list[str] = []
    in_str = esc = False
    last = -1
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last = i
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
            last = i
        elif ch in "}]":
            if stack:
                stack.pop()
            last = i
        elif ch not in " \t\r\n":
            last = i
    return in_str, stack, last


def _last_cut(text: str) -> Optional[int]:
    in_str = esc = False
    last_comma = last_open = -1
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == ",":
            last_comma = i
        elif ch in "{[":
            last_open = i
    if last_comma >= 0:
        return last_comma
    return last_open + 1 if last_open >= 0 else None


def _auto_close(text: str) -> Optional[str]:
    in_str, stack, last = _scan(text)
    if in_str:
        if last < 0:
            return None
        text = strip_trailing_commas(text[: last + 1])
        in_str, stack, _ = _scan(text)
        if in_str:
            return None
    closers = {"{": "}", "[": "]"}
    return text + "".join(closers[c] for c in reversed(stack))


def _outer_braces(text: str) -> str:
    a = text.find("{")
    b = text.rfind("}")
    if a >= 0 and b > a:
        return text[a: b + 1]
    return text[a:] if a >= 0 else text


def parse(text: str) -> Optional[Any]:
    """Try plain JSON, then fences stripped, then outer braces, then trailing commas, then auto-close."""
    if text is None:
        return None
    cands = []
    t = strip_fences(text)
    cands += [text, t, _outer_braces(t)]
    for c in list(cands):
        cands.append(strip_trailing_commas(c))
    for c in cands:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    working = strip_trailing_commas(_outer_braces(t))
    for _ in range(25):  # salvage a cut-off reply
        fixed = _auto_close(working)
        if fixed is not None:
            try:
                v = json.loads(strip_trailing_commas(fixed))
                if isinstance(v, dict):
                    return v
            except json.JSONDecodeError:
                pass
        cut = _last_cut(working)
        if cut is None or cut <= 1:
            break
        working = working[:cut]
    return None
