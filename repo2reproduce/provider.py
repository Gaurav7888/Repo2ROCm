"""LLM provider wiring.

Repo2Reproduce runs on the Claude Agent SDK, which drives the Claude Code CLI
subprocess. The CLI (not our Python) makes the HTTP calls, so to route through AMD's
internal gateway we configure the CLI via environment variables:

* ``ANTHROPIC_BASE_URL``      -> the gateway's Anthropic-format endpoint
* ``ANTHROPIC_CUSTOM_HEADERS``-> AMD auth headers (Ocp-Apim-Subscription-Key + user)
* ``ENABLE_TOOL_SEARCH=true`` -> keep our custom mcp__r2r__* tools working when the
                                 base URL is a non-Anthropic host (tool search is
                                 disabled by default in that case).

The AMD gateway exposes real Claude models on its Anthropic endpoint (verified):
``claude-opus-4-1`` and ``claude-sonnet-4-5``. We map our reasoning/mapping tiers to
those by default.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


# AMD gateway: the Anthropic-format endpoint (the CLI speaks the Messages API).
AMD_BASE_URL = "https://redacted.internal.invalid/Anthropic"

# Default model mapping for the AMD gateway.
AMD_REASONING_MODEL = "claude-opus-4-1"
AMD_MAPPING_MODEL = "claude-sonnet-4-5"


def _read_amd_key() -> Optional[str]:
    """Resolve the AMD subscription key from env or the ~/.amd_llm_key file."""
    key = os.environ.get("AMD_LLM_KEY") or os.environ.get("OCP_APIM_SUBSCRIPTION_KEY")
    if key:
        return key.strip()
    key_file = os.environ.get("AMD_LLM_KEY_FILE", str(Path.home() / ".amd_llm_key"))
    p = Path(key_file)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return None


def ensure_runtime_path() -> None:
    """Make sure ~/.local/bin is on PATH so the SDK finds the `claude` binary even when
    the shell rc files do not export it."""
    local_bin = str(Path.home() / ".local" / "bin")
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if local_bin not in parts:
        os.environ["PATH"] = f"{local_bin}{os.pathsep}{os.environ.get('PATH', '')}"


def using_amd() -> bool:
    """True when the AMD gateway should be used (default unless R2R_PROVIDER=anthropic)."""
    provider = os.environ.get("R2R_PROVIDER", "amd").lower()
    return provider == "amd"


def amd_user() -> str:
    return os.environ.get("AMD_USER") or os.environ.get("USER") or "unknown"


def provider_env() -> dict[str, str]:
    """Environment overrides to pass to ClaudeAgentOptions.env for the chosen provider.

    For AMD, this injects the gateway base URL and the custom auth headers. For the
    default Anthropic provider, returns an empty dict (the SDK uses ANTHROPIC_API_KEY).
    """
    if not using_amd():
        return {}

    key = _read_amd_key()
    if not key:
        raise RuntimeError(
            "AMD provider selected but no subscription key found. Set AMD_LLM_KEY, "
            "OCP_APIM_SUBSCRIPTION_KEY, or place the key in ~/.amd_llm_key."
        )

    base_url = os.environ.get("R2R_AMD_BASE_URL", AMD_BASE_URL)
    custom_headers = "\n".join(
        [
            f"Ocp-Apim-Subscription-Key: {key}",
            f"user: {amd_user()}",
        ]
    )
    return {
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_CUSTOM_HEADERS": custom_headers,
        # AMD auth is via the custom header above; give the CLI a placeholder token so
        # it does not fall back to a saved subscription login.
        "ANTHROPIC_AUTH_TOKEN": "amd-gateway",
        # Our custom MCP tools must keep working behind a non-Anthropic base URL.
        "ENABLE_TOOL_SEARCH": "true",
    }


def reasoning_model() -> str:
    """Model alias for the heavy reasoning agents."""
    if using_amd():
        return os.environ.get("R2R_MODEL_REASONING", AMD_REASONING_MODEL)
    return os.environ.get("R2R_MODEL_REASONING", "opus")


def mapping_model() -> str:
    """Model alias for the mechanical mapping agents."""
    if using_amd():
        return os.environ.get("R2R_MODEL_MAPPING", AMD_MAPPING_MODEL)
    return os.environ.get("R2R_MODEL_MAPPING", "sonnet")
