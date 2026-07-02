"""Hooks for safety, observability, and cost tracking.

* PreToolUse  -> block destructive / expensive Bash (rm -rf, git push, launching
  training, mass downloads), and log every tool call.
* SubagentStart / SubagentStop -> trace which phase is running.
"""

from __future__ import annotations

import re
from typing import Any

from claude_agent_sdk import HookMatcher

# Commands we never allow: destructive, network-pushing, or actually-run-the-experiment.
_BLOCK_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bgit\s+push\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bsudo\b",
    r"\bmkfs\b",
    r":\(\)\s*\{",  # fork bomb
    r"\bshutdown\b|\breboot\b",
    # Don't actually launch training/eval — we PLAN, we don't RUN.
    r"\bpython[0-9.]*\s+.*\b(train|pretrain|finetune|main)\.py\b",
    r"\btorchrun\b|\baccelerate\s+launch\b|\bdeepspeed\b",
    r"\bwget\b|\bcurl\b\s+.*\b(http|https)://",  # large downloads via shell
]


async def guard_bash(input_data: dict[str, Any], tool_use_id: str | None, context: Any) -> dict:
    """Block dangerous or experiment-launching shell commands."""
    if input_data.get("tool_name") != "Bash":
        return {}
    command = str(input_data.get("tool_input", {}).get("command", ""))
    for pat in _BLOCK_PATTERNS:
        if re.search(pat, command):
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": (
                        f"Blocked by Repo2Reproduce safety policy (pattern: {pat}). "
                        "This system plans commands; it does not run training, push to "
                        "git, perform destructive ops, or do mass downloads."
                    ),
                }
            }
    return {}


def _make_logger(label: str):
    async def _log(input_data: dict[str, Any], tool_use_id: str | None, context: Any) -> dict:
        name = input_data.get("tool_name") or input_data.get("hook_event_name") or label
        agent = input_data.get("agent_type")
        prefix = f"[{agent}] " if agent else ""
        print(f"  · {prefix}{label}: {name}")
        return {}

    return _log


def build_hooks() -> dict:
    """Assemble the hook configuration for ClaudeAgentOptions.hooks."""
    return {
        "PreToolUse": [
            HookMatcher(matcher="Bash", hooks=[guard_bash], timeout=30),
            HookMatcher(hooks=[_make_logger("pre-tool")]),
        ],
        "SubagentStart": [HookMatcher(hooks=[_make_logger("subagent-start")])],
        "SubagentStop": [HookMatcher(hooks=[_make_logger("subagent-stop")])],
    }
