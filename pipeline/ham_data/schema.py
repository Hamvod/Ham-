"""Canonical Ham tool schema + normalization of the different external formats.

Canonical (flat) Ham tool schema used across the whole pipeline:

    {
      "name": str,
      "description": str,
      "parameters": {
        "type": "object",
        "properties": {"<param>": {"type": str, "description": str}},
        "required": ["<param>", ...]
      }
    }

Accepted input shapes:
- xLAM flat:       {"name":..., "description":..., "parameters": {"<param>": {"type","description","required"}}}
- OpenAI nested:   {"type":"function", "function": {"name":..., "description":..., "parameters": {"type":"object","properties":...,"required":[...]}}}
- already canonical
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

CANONICAL_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}

_TYPE_ALIASES = {
    "int": "integer",
    "long": "integer",
    "float": "number",
    "double": "number",
    "str": "string",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
    "enum": "string",
    "tuple": "array",
    "set": "array",
    "any": "string",
}


def coerce_type(t: Any) -> Optional[str]:
    if not isinstance(t, str):
        return None
    t = t.strip().lower()
    if t in CANONICAL_TYPES:
        return t
    return _TYPE_ALIASES.get(t)


def _norm_param(pdef: Any) -> Dict[str, Any]:
    pdef = pdef if isinstance(pdef, dict) else {}
    return {
        "type": coerce_type(pdef.get("type")) or "string",
        "description": str(pdef.get("description") or ""),
    }


def _object_schema_from_properties(params: Dict[str, Any]) -> Dict[str, Any]:
    properties = {str(k): _norm_param(v) for k, v in (params.get("properties") or {}).items()}
    required = [str(r) for r in (params.get("required") or []) if r in properties]
    return {"type": "object", "properties": properties, "required": sorted(required)}


def _object_schema_from_flat(params: Dict[str, Any]) -> Dict[str, Any]:
    """xLAM style: {"<param>": {"type","description","required": bool}}"""
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for pname, pdef in params.items():
        if not isinstance(pname, str):
            continue
        pdef = pdef if isinstance(pdef, dict) else {}
        properties[pname] = _norm_param(pdef)
        if pdef.get("required"):
            required.append(pname)
    return {"type": "object", "properties": properties, "required": sorted(required)}


def normalize_tool(raw: Any) -> Optional[Dict[str, Any]]:
    """Return the canonical Ham tool dict, or None if unusable."""
    if not isinstance(raw, dict):
        return None
    fn = raw.get("function") if raw.get("type") == "function" and isinstance(raw.get("function"), dict) else raw
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    description = str(fn.get("description") or "").strip()
    params = fn.get("parameters")
    if isinstance(params, dict) and "properties" in params:
        canon = _object_schema_from_properties(params)
    elif isinstance(params, dict):
        canon = _object_schema_from_flat(params)
    else:
        canon = {"type": "object", "properties": {}, "required": []}
    return {"name": name.strip(), "description": description, "parameters": canon}


def normalize_tools(raw_list: Any) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    seen: set = set()
    for raw in raw_list or []:
        t = normalize_tool(raw)
        if t and t["name"] not in seen:
            seen.add(t["name"])
            tools.append(t)
    return tools


def parse_tools_field(value: Any) -> List[Dict[str, Any]]:
    """`tools` may arrive as a JSON string, a list, or None."""
    if value is None:
        return []
    if isinstance(value, list):
        return normalize_tools(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or text == "[]":
            return []
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(data, dict):
            data = [data]
        if isinstance(data, list):
            return normalize_tools(data)
    return []


def tool_names(tools: List[Dict[str, Any]]) -> List[str]:
    return [t["name"] for t in tools]
