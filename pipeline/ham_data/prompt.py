"""System-prompt rendering and the unified Ham tool-call wire format.

Training-ready format (everything baked into plain message content so plain
ChatML templates render it without tool support):

    <|im_start|>system
    You are Ham, ... <tools>[...]</tools> ...rules... <|im_end|>
    <|im_start|>user ... <|im_end|>
    <|im_start|>assistant <tool_call>{"name":...,"arguments":{...}}</tool_call> <|im_end|>
    <|im_start|>user <tool_response>{...}</tool_response> <|im_end|>
    <|im_start|>assistant ... final answer ... <|im_end|>
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

PERSONA = "You are Ham, a helpful AI assistant."

TOOL_SYSTEM_TEMPLATE = (
    "{persona} You have access to the following tools:\n"
    "<tools>\n{tools_json}\n</tools>\n\n"
    "Tool use rules:\n"
    "- When you need a tool, reply with one or more <tool_call> blocks and nothing else.\n"
    '- Each tool call must be exactly: <tool_call>{{"name": "...", "arguments": {{...}}}}</tool_call>\n'
    "- Emit multiple <tool_call> blocks only for independent calls, then stop and wait.\n"
    "- After a <tool_response> arrives, use its contents to answer the user in plain text.\n"
    "- If no tool fits the request, or required parameters are missing, answer in plain text."
)


def render_system(tools: List[Dict[str, Any]], base_system: Optional[str] = None) -> str:
    """Build the system prompt. With tools: Ham persona + <tools> block + rules.
    Without tools: persona (+ preserved task-specific system text if any)."""
    if tools:
        body = TOOL_SYSTEM_TEMPLATE.format(
            persona=PERSONA,
            tools_json=json.dumps(tools, ensure_ascii=False),
        )
        if base_system:
            body = base_system.rstrip() + "\n\n" + body
        return body
    if base_system:
        base_system = base_system.strip()
        if PERSONA in base_system:
            return base_system
        return PERSONA + " " + base_system
    return PERSONA


def tool_call_block(name: str, arguments: Dict[str, Any]) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "</tool_call>"


def tool_response_block(content: str) -> str:
    return f"<tool_response>{content}</tool_response>"


def make_messages(system: str, turns: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [{"role": "system", "content": system}] + turns


def row_chars(row: Dict[str, Any]) -> int:
    """Approximate size guard (~chars/3.5 ~= tokens)."""
    chars = sum(len(m.get("content") or "") for m in row.get("messages", []))
    chars += len(json.dumps(row.get("tools") or [], ensure_ascii=False))
    return chars
