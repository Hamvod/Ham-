"""Per-source converters: raw dataset rows -> unified Ham training rows.

Unified Ham row:
    {
      "id": str (filled by build),
      "source": str,
      "messages": [{role, content}, ...]   # system first, tool responses as user turns
      "tools": [canonical tool schema, ...],
      "behavior": "call" | "refuse" | "ask" | "direct" | "chat",
      "meta": {...}
    }

Each converter returns None for rows it cannot faithfully convert (build logs counts).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional

from . import parsing
from .prompt import render_system, tool_call_block, tool_response_block
from .schema import parse_tools_field, tool_names

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

REFUSAL_TEMPLATES = [
    "None of the tools available to me can do that, so I won't call any tool. Let me know if there's something else I can help with using the tools I have.",
    "I checked my available tools and none of them can handle this request, so I can't help with it here.",
    "That request doesn't match any tool I have access to, so I'm unable to do it. Try rephrasing or asking something my tools support.",
]


def _stable_pick(text: str, options: List[str]) -> str:
    idx = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % len(options)
    return options[idx]


def make_row(source: str, system: str, tools: List[Dict[str, Any]], turns: List[Dict[str, str]],
             behavior: str, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "id": "",
        "source": source,
        "messages": [{"role": "system", "content": system}] + turns,
        "tools": tools,
        "behavior": behavior,
        "meta": extra_meta or {},
    }


def _assistant_tool_calls(calls: List[Dict[str, Any]]) -> str:
    return "\n".join(tool_call_block(c["name"], c["arguments"]) for c in calls)


def _user_tool_response(value: str) -> Dict[str, str]:
    parsed = parsing.try_json(value)
    content = json.dumps(parsed, ensure_ascii=False) if parsed is not None else value
    return {"role": "user", "content": tool_response_block(content)}


# ---------------------------------------------------------------------------
# Salesforce/xlam-function-calling-60k   (query / tools / answers as JSON strings)
# ---------------------------------------------------------------------------

def convert_xlam(row: Dict[str, Any], source: str = "xlam_function_calling_60k") -> Optional[Dict[str, Any]]:
    tools = parse_tools_field(row.get("tools"))
    query = (row.get("query") or "").strip()
    if not query or not tools:
        return None
    answers_raw = row.get("answers")
    try:
        answers = json.loads(answers_raw) if isinstance(answers_raw, str) else answers_raw
    except json.JSONDecodeError:
        answers = None
    if not isinstance(answers, list) or not answers:
        return None
    calls = []
    for ans in answers:
        if not isinstance(ans, dict) or not isinstance(ans.get("name"), str):
            return None
        args = ans.get("arguments")
        if isinstance(args, str):
            parsed = parsing.try_json(args)
            args = parsed if isinstance(parsed, dict) else {}
        if not isinstance(args, dict):
            args = {}
        calls.append({"name": ans["name"], "arguments": args})
    system = render_system(tools)
    turns = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": _assistant_tool_calls(calls)},
    ]
    meta = {"n_tool_calls": len(calls), "parallel": len(calls) > 1, "has_tool_response": False}
    return make_row(source, system, tools, turns, "call", meta)


# ---------------------------------------------------------------------------
# argilla/Synth-APIGen-v0.1   (answers is text: either func(...) or a refusal)
# ---------------------------------------------------------------------------

_ANSWER_CALL_RE = re.compile(r"^([A-Za-z_][\w.]*)\s*\((.*)\)\s*$", re.DOTALL)


def convert_synapigen(row: Dict[str, Any], source: str = "synth_apigen_v01") -> Optional[Dict[str, Any]]:
    tools = parse_tools_field(row.get("tools"))
    query = (row.get("query") or "").strip()
    answer = (row.get("answers") or "").strip()
    if not query or not answer:
        return None
    system = render_system(tools)
    names = set(tool_names(tools))
    match = _ANSWER_CALL_RE.match(answer)
    if match and (not tools or match.group(1).split(".")[-1] in names):
        name = match.group(1).split(".")[-1]
        args = parsing.parse_kwargs(match.group(2))
        turns = [
            {"role": "user", "content": query},
            {"role": "assistant", "content": _assistant_tool_calls([{"name": name, "arguments": args}])},
        ]
        meta = {"n_tool_calls": 1, "parallel": False, "has_tool_response": False}
        return make_row(source, system, tools, turns, "call", meta)
    # plain-text behavior row (refusal / ask / direct)
    turns = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer},
    ]
    low = answer.lower()
    if "cannot be answered" in low or "no tools were provided" in low or "cannot be answered with the provided tools" in low:
        behavior = "refuse"
    elif "lacks the parameters" in low or "missing" in low:
        behavior = "ask"
    else:
        behavior = "direct"
    return make_row(source, system, tools, turns, behavior, {"n_tool_calls": 0})


# ---------------------------------------------------------------------------
# Team-ACE/ToolACE   (system prompt embeds tool JSON; calls as [Name(k=v)])
# ---------------------------------------------------------------------------

def convert_toolace(row: Dict[str, Any], source: str = "toolace") -> Optional[Dict[str, Any]]:
    raw_defs = parsing.extract_tool_defs(row.get("system") or "")
    from .schema import normalize_tools
    tools = normalize_tools(raw_defs)
    if not tools:
        return None
    names = set(tool_names(tools))
    turns: List[Dict[str, str]] = []
    n_calls = 0
    has_response = False
    for msg in row.get("conversations") or []:
        sender = msg.get("from")
        value = (msg.get("value") or "").strip()
        if not value or sender == "system":
            continue
        if sender == "user":
            turns.append({"role": "user", "content": value})
        elif sender == "assistant":
            calls = [c for c in parsing.parse_ace_calls(value) if c["name"] in names]
            if calls:
                n_calls += len(calls)
                turns.append({"role": "assistant", "content": _assistant_tool_calls(calls)})
            else:
                turns.append({"role": "assistant", "content": value})
        elif sender in ("tool", "function", "observation"):
            turns.append(_user_tool_response(value))
            has_response = True
    if not any(t["role"] == "user" and not t["content"].startswith("<tool_response>") for t in turns):
        return None
    if not any(t["role"] == "assistant" for t in turns):
        return None
    system = render_system(tools)
    behavior = "call" if n_calls else "chat"
    meta = {"n_tool_calls": n_calls, "has_tool_response": has_response}
    return make_row(source, system, tools, turns, behavior, meta)


# ---------------------------------------------------------------------------
# NousResearch/hermes-function-calling-v1   (already <tool_call> format)
# ---------------------------------------------------------------------------

def convert_hermes(row: Dict[str, Any], source: str = "hermes_function_calling_v1") -> Optional[Dict[str, Any]]:
    tools = parse_tools_field(row.get("tools"))
    names = set(tool_names(tools))
    turns: List[Dict[str, str]] = []
    n_calls = 0
    has_response = False
    for msg in row.get("conversations") or []:
        sender = msg.get("from")
        value = msg.get("value") or ""
        if sender == "system" or not value.strip():
            continue
        if sender == "human":
            turns.append({"role": "user", "content": value})
        elif sender == "gpt":
            calls, text = parsing.parse_tool_calls_from_content(value)
            calls = [c for c in calls if not names or c.get("name") in names]
            if calls:
                n_calls += len(calls)
                content = _assistant_tool_calls(calls)
                if text:
                    content += "\n" + text
                turns.append({"role": "assistant", "content": content})
            elif text.strip():
                turns.append({"role": "assistant", "content": text})
        elif sender == "tool":
            turns.append(_user_tool_response(value))
            has_response = True
    if not any(t["role"] == "user" for t in turns) or not any(t["role"] == "assistant" for t in turns):
        return None
    system = render_system(tools)
    behavior = "call" if n_calls else "chat"
    meta = {"n_tool_calls": n_calls, "has_tool_response": has_response}
    return make_row(source, system, tools, turns, behavior, meta)


# ---------------------------------------------------------------------------
# glaiveai/glaive-function-calling-v2   (raw SYSTEM:/USER:/ASSISTANT: strings)
# ---------------------------------------------------------------------------

_CHAT_SPLIT_RE = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")
_REFUSE_HINTS = ("don't have the capability", "can't assist", "cannot assist", "i'm sorry",
                 "i don't have", "no function", "not able to")


def convert_glaive(row: Dict[str, Any], source: str = "glaive_v2") -> Optional[Dict[str, Any]]:
    from .schema import normalize_tools
    tools = normalize_tools(list(parsing.extract_tool_defs(row.get("system") or "")))
    chat = (row.get("chat") or "").replace("<|endoftext|>", "\n")
    chunks = _CHAT_SPLIT_RE.split(chat)
    # chunks: [pre, marker, text, marker, text, ...]
    turns: List[Dict[str, str]] = []
    n_calls = 0
    has_response = False
    for i in range(1, len(chunks) - 1, 2):
        marker, text = chunks[i], chunks[i + 1].strip()
        if not text:
            continue
        if marker == "USER:":
            turns.append({"role": "user", "content": text})
        elif marker == "FUNCTION RESPONSE:":
            turns.append(_user_tool_response(text))
            has_response = True
        else:  # ASSISTANT:
            if "<functioncall>" in text:
                after = text.split("<functioncall>", 1)[1]
                obj = parsing.parse_glaive_call(after)
                if not obj or not obj.get("name"):
                    return None
                args = obj["arguments"]
                if not isinstance(args, dict):
                    args = {}
                n_calls += 1
                call_content = _assistant_tool_calls([{"name": obj["name"], "arguments": args}])
                if turns and turns[-1]["role"] == "assistant":
                    turns[-1]["content"] += "\n" + call_content
                else:
                    turns.append({"role": "assistant", "content": call_content})
            else:
                if turns and turns[-1]["role"] == "assistant":
                    turns[-1]["content"] += "\n" + text
                else:
                    turns.append({"role": "assistant", "content": text})
    if not any(t["role"] == "user" for t in turns) or not any(t["role"] == "assistant" for t in turns):
        return None
    if n_calls and not tools:
        return None
    system = render_system(tools)
    if n_calls:
        behavior = "call"
    else:
        last = turns[-1]["content"].lower()
        behavior = "refuse" if any(h in last for h in _REFUSE_HINTS) else "direct"
    meta = {"n_tool_calls": n_calls, "has_tool_response": has_response}
    return make_row(source, system, tools, turns, behavior, meta)


# ---------------------------------------------------------------------------
# nvidia/When2Call train_sft   (rewrites <TOOLCALL> tags)
# ---------------------------------------------------------------------------

def convert_when2call(row: Dict[str, Any], source: str = "when2call_sft") -> Optional[Dict[str, Any]]:
    tools = parse_tools_field(row.get("tools"))
    names = set(tool_names(tools))
    turns: List[Dict[str, str]] = []
    for msg in row.get("messages") or []:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content or role == "system":
            continue
        content = content.replace("<TOOLCALL>", "<tool_call>").replace("</TOOLCALL>", "</tool_call>")
        turns.append({"role": "user" if role not in ("user", "assistant") else role, "content": content})
    if not any(t["role"] == "user" for t in turns) or not any(t["role"] == "assistant" for t in turns):
        return None
    calls, text = parsing.parse_tool_calls_from_content(turns[-1]["content"]) if turns[-1]["role"] == "assistant" else ([], "")
    calls = [c for c in calls if not names or c.get("name") in names]
    system = render_system(tools)
    if calls:
        behavior = "call"
    else:
        low = text.lower()
        if "?" in text and ("provide" in low or "which" in low or "what" in low or "how" in low or "missing" in low):
            behavior = "ask"
        elif any(k in low for k in ("cannot", "don't have", "no tool", "not able", "unable")):
            behavior = "refuse"
        else:
            behavior = "direct"
    meta = {"n_tool_calls": len(calls), "has_tool_response": False}
    return make_row(source, system, tools, turns, behavior, meta)


# ---------------------------------------------------------------------------
# MadeAgents/xlam-irrelevance-7.5k   (hard negatives: must NOT call)
# ---------------------------------------------------------------------------

def convert_irrelevance(row: Dict[str, Any], source: str = "xlam_irrelevance_75k") -> Optional[Dict[str, Any]]:
    tools = parse_tools_field(row.get("tools"))
    query = (row.get("query") or "").strip()
    if not query or not tools:
        return None
    refusal = _stable_pick(query, REFUSAL_TEMPLATES)
    system = render_system(tools)
    turns = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": refusal},
    ]
    meta = {"n_tool_calls": 0, "has_tool_response": False}
    return make_row(source, system, tools, turns, "refuse", meta)


# ---------------------------------------------------------------------------
# HuggingFaceTB/smol-smoltalk   (general chat slice, keeps non-tool skills)
# ---------------------------------------------------------------------------

def convert_smoltalk(row: Dict[str, Any], source: str = "smol_smoltalk_chat") -> Optional[Dict[str, Any]]:
    msgs = row.get("messages") or []
    if not msgs:
        return None
    base_system = None
    turns: List[Dict[str, str]] = []
    for msg in msgs:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system" and not turns:
            base_system = content
            continue
        if role not in ("user", "assistant"):
            continue
        turns.append({"role": role, "content": content})
    if not any(t["role"] == "user" for t in turns) or not any(t["role"] == "assistant" for t in turns):
        return None
    system = render_system([], base_system)
    return make_row(source, system, [], turns, "chat", {"n_tool_calls": 0})


CONVERTERS = {
    "xlam_function_calling_60k": convert_xlam,
    "synth_apigen_v01": convert_synapigen,
    "toolace": convert_toolace,
    "hermes_function_calling_v1": convert_hermes,
    "glaive_v2": convert_glaive,
    "when2call_sft": convert_when2call,
    "xlam_irrelevance_75k": convert_irrelevance,
    "smol_smoltalk_chat": convert_smoltalk,
}
