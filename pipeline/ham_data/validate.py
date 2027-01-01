"""Row-level validation: catches conversion bugs before they become trained habits."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from . import parsing
from .schema import CANONICAL_TYPES

_ROLES = {"system", "user", "assistant"}
_MAX_TOOL_RESPONSES_PER_ROW = 12

_TOOL_RESPONSE_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)


def _type_ok(value: Any, declared: str) -> bool:
    if declared not in CANONICAL_TYPES:
        return True
    if declared == "string":
        return isinstance(value, str)
    if declared == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if declared == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if declared == "boolean":
        return isinstance(value, bool)
    if declared == "array":
        return isinstance(value, list)
    if declared == "object":
        return isinstance(value, dict)
    return True


def validate_row(row: Dict[str, Any]) -> List[str]:
    """Return a list of error strings; empty list = valid row."""
    errors: List[str] = []
    msgs = row.get("messages") or []
    if not msgs:
        return ["empty messages"]
    if msgs[0].get("role") != "system":
        errors.append("first message is not system")
    tools = row.get("tools") or []
    known = {t["name"]: t for t in tools if isinstance(t, dict) and t.get("name")}
    for t in tools:
        if not isinstance(t, dict) or not t.get("name") or not isinstance(t.get("parameters"), dict):
            errors.append("malformed tool schema")
            break
    saw_user = False
    saw_assistant = False
    last_assistant_had_calls = False
    tool_response_count = 0
    for i, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        if role not in _ROLES:
            errors.append(f"bad role '{role}' at {i}")
            continue
        if not isinstance(content, str) or not content.strip():
            errors.append(f"empty content at {i}")
            continue
        if role == "system" and i != 0:
            errors.append(f"system message at {i} (only index 0 allowed)")
        if role == "user":
            saw_user = True
            if "<tool_response>" in content:
                tool_response_count += 1
                blocks = _TOOL_RESPONSE_RE.findall(content)
                if len(blocks) != content.count("<tool_response>"):
                    errors.append(f"unbalanced tool_response at {i}")
                last_assistant_had_calls = False
        if role == "assistant":
            saw_assistant = True
            calls, _ = parsing.parse_tool_calls_from_content(content)
            last_assistant_had_calls = bool(calls)
            if "<tool_call>" in content and not calls:
                errors.append(f"unparseable tool_call block at {i}")
            for c in calls:
                name = c.get("name")
                args = c.get("arguments")
                if not isinstance(name, str):
                    errors.append(f"tool_call without name at {i}")
                elif tools and name not in known:
                    errors.append(f"unknown tool '{name}' at {i}")
                if not isinstance(args, dict):
                    errors.append(f"arguments not an object at {i}")
                    continue
                if name in known:
                    schema = known[name]["parameters"]
                    for req in schema.get("required") or []:
                        if req not in args:
                            errors.append(f"missing required arg '{req}' for '{name}' at {i}")
                    props = schema.get("properties") or {}
                    for arg_name, val in args.items():
                        declared = (props.get(arg_name) or {}).get("type")
                        if declared and not _type_ok(val, declared):
                            errors.append(
                                f"arg '{arg_name}' for '{name}' declared {declared} at {i}")
    if not saw_user:
        errors.append("no user turn")
    if not saw_assistant:
        errors.append("no assistant turn")
    if tool_response_count > _MAX_TOOL_RESPONSES_PER_ROW:
        errors.append("too many tool responses")
    return errors
