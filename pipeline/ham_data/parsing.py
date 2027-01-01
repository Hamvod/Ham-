"""Shared parsing helpers: JSON scanning, tool-call extraction, kwarg parsing."""

from __future__ import annotations

import json
import re
from json import JSONDecoder
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Captures everything between the tags; arguments may contain nested braces.
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def extract_json_objects(text: str) -> Iterator[Any]:
    """Yield every top-level JSON value found anywhere in `text`.

    Handles concatenated objects (Glaive system prompts) and objects embedded
    in prose (ToolACE system prompts).
    """
    decoder = JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        bracket = text.find("[", idx)
        if brace == -1 and bracket == -1:
            break
        if brace == -1 or (bracket != -1 and bracket < brace):
            start = bracket
        else:
            start = brace
        try:
            value, end = decoder.raw_decode(text, start)
            yield value
            idx = end
        except ValueError:
            idx = start + 1


def extract_tool_defs(text: str) -> List[Dict[str, Any]]:
    """Extract plausible tool-definition dicts from free text (system prompts)."""
    candidates: List[Dict[str, Any]] = []
    for value in extract_json_objects(text):
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, dict) and "name" in item and ("parameters" in item or "function" in item):
                candidates.append(item)
    return candidates


# Glaive-v2 quirk: arguments values are often single-quoted strings, e.g.
# {"name": "f", "arguments": '{"a": 1}'}  -> not valid JSON, needs repair.
_GLAIVE_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_GLAIVE_ARGS_RE = re.compile(r'"arguments"\s*:\s*')


def parse_glaive_call(text: str) -> Optional[Dict[str, Any]]:
    """Parse one Glaive ``<functioncall> {...}`` payload, tolerating quote quirks."""
    m = _GLAIVE_NAME_RE.search(text)
    if not m:
        return None
    name = m.group(1)
    am = _GLAIVE_ARGS_RE.search(text)
    if not am:
        return {"name": name, "arguments": {}}
    rest = text[am.end():].lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end, i = 1, 1
        while i < len(rest):
            if rest[i] == "\\":
                i += 2
                continue
            if rest[i] == quote:
                end = i
                break
            i += 1
        inner = rest[1:end]
        args = try_json(inner)
        if not isinstance(args, dict):
            args = parse_kwargs(inner) if inner.strip() else {}
        return {"name": name, "arguments": args if isinstance(args, dict) else {}}
    if rest[:1] == "{":
        depth = 0
        end = len(rest) - 1
        for i, ch in enumerate(rest):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        args = try_json(rest[: end + 1])
        return {"name": name, "arguments": args if isinstance(args, dict) else {}}
    return {"name": name, "arguments": {}}


def parse_tool_calls_from_content(content: str) -> Tuple[List[Dict[str, Any]], str]:
    """Parse ``<tool_call>{json}</tool_call>`` blocks out of assistant content.

    Returns (list_of_calls, remaining_plain_text). Unparseable blocks are kept
    in the remaining text so validation can flag the row.
    """
    calls: List[Dict[str, Any]] = []

    def _repl(match: re.Match) -> str:
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            return match.group(0)  # keep for validation to flag
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            calls.append(obj)
            return ""
        return match.group(0)

    text = TOOL_CALL_TAG_RE.sub(_repl, content)
    return calls, text.strip()


def try_json(value: str) -> Optional[Any]:
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def _coerce_value(v: str) -> Any:
    v = v.strip()
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v in ("null", "None"):
        return None
    if len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0]:
        if v[0] == '"':
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return v[1:-1]
        return v[1:-1]
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    if v.startswith("[") or v.startswith("{"):
        parsed = try_json(v)
        if parsed is not None:
            return parsed
    return v


def parse_kwargs(argstr: str) -> Dict[str, Any]:
    """Parse ``a=1, b="x, y", c=[1, 2]`` style kwargs into a dict.

    Splits on commas that are not inside quotes or brackets.
    """
    args: Dict[str, Any] = {}
    parts: List[str] = []
    depth = 0
    quote: Optional[str] = None
    cur: List[str] = []
    for ch in argstr:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            cur.append(ch)
            continue
        if ch in "([{":
            depth += 1
        if ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    for part in parts:
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        key = key.strip()
        if key:
            args[key] = _coerce_value(val)
    return args


# ToolACE-style calls embedded in assistant text:  [ToolName(k=v, k2="s")]
ACE_CALL_RE = re.compile(r"\[([^\[\]]+?)\((.*?)\)\]", re.DOTALL)


def parse_ace_calls(text: str) -> List[Dict[str, Any]]:
    """Parse ``[Name(k=v)]`` function-call markers used by ToolACE."""
    calls: List[Dict[str, Any]] = []
    for match in ACE_CALL_RE.finditer(text):
        name = match.group(1).strip()
        if not name:
            continue
        calls.append({"name": name, "arguments": parse_kwargs(match.group(2))})
    return calls
