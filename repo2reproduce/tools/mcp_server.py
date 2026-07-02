"""In-process MCP server exposing Repo2Reproduce's custom tools to the agents.

Tool names become ``mcp__r2r__<tool>``. The orchestrator passes ``RUN_DIR`` via env so
tools know where the per-run artifacts live.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from . import code as code_intel
from . import paper as paper_io
from .. import memory as mem


def _run_dir() -> Path:
    return Path(os.environ.get("R2R_RUN_DIR", "runs/_default"))


def _ok(text: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    out.update(extra)
    return out


def _err(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "is_error": True}


# --------------------------------------------------------------------------- #
# Ingestion + paper parsing (STRICT: OpenDataLoader PDF only)
# --------------------------------------------------------------------------- #
@tool(
    "ingest_paper",
    "Download a paper PDF from a URL (arXiv-aware) and parse it with OpenDataLoader PDF "
    "(the only permitted engine; deterministic, no torch). Uses tables (cluster), "
    "reading order, page separators, and figure extraction. Produces paper.md and "
    "paper_parse.json in the run dir. Returns the artifact paths and counts.",
    {"url": str},
)
async def ingest_paper(args: dict[str, Any]) -> dict[str, Any]:
    run = _run_dir()
    try:
        pdf = paper_io.download_pdf(args["url"], run / "paper" / "paper.pdf")
        parsed = paper_io.parse_paper(pdf, run / "paper")
    except Exception as e:  # keep the loop alive
        return _err(f"Paper ingestion failed: {e}")
    return _ok(
        json.dumps(
            {
                "pdf_path": parsed.pdf_path,
                "markdown_path": parsed.merged_markdown_path,
                "parse_json_path": parsed.parse_json_path,
                "num_blocks": len(parsed.blocks),
                "num_tables": len(parsed.tables),
                "num_headings": len(parsed.headings),
                "artifacts": parsed.opendataloader,
            },
            indent=2,
        )
    )


@tool(
    "verify_quote_in_paper",
    "Verify that a candidate quote appears VERBATIM (whitespace-insensitive) in the "
    "parsed paper, and return its page locator. Use this before putting any quote in a "
    "final output.",
    {"quote": str},
)
async def verify_quote_in_paper(args: dict[str, Any]) -> dict[str, Any]:
    parse_json = _run_dir() / "paper" / "paper_parse.json"
    if not parse_json.exists():
        return _err("paper_parse.json not found. Run ingest_paper first.")
    res = paper_io.find_quote(parse_json, args["quote"])
    return _ok(json.dumps(res, indent=2))


# --------------------------------------------------------------------------- #
# Code intelligence
# --------------------------------------------------------------------------- #
@tool(
    "clone_repo",
    "Shallow-clone a public GitHub repository into the run dir so it can be inspected.",
    {"repo_url": str},
)
async def clone_repo(args: dict[str, Any]) -> dict[str, Any]:
    dest = _run_dir() / "repo"
    try:
        meta = code_intel.clone_repo(args["repo_url"], dest)
    except Exception as e:
        return _err(f"Clone failed: {e}")
    return _ok(json.dumps(meta, indent=2), structuredContent=meta)


@tool(
    "map_repo",
    "Map the cloned repo: likely entry-point scripts, config files, and README command "
    "blocks. Returns a structured overview to guide deeper reading.",
    {},
)
async def map_repo(args: dict[str, Any]) -> dict[str, Any]:
    root = _run_dir() / "repo"
    if not root.exists():
        return _err("Repo not cloned yet. Run clone_repo first.")
    overview = {
        **code_intel.find_entry_points(root),
        **code_intel.scan_configs(root),
        **code_intel.find_readme_commands(root),
    }
    return _ok(json.dumps(overview, indent=2))


@tool(
    "extract_argparse",
    "Statically extract the REAL argparse CLI flags (names, defaults, types, choices) "
    "from a Python file in the repo. Use this to ground every command flag. Path is "
    "relative to the cloned repo root.",
    {"file_path": str},
)
async def extract_argparse(args: dict[str, Any]) -> dict[str, Any]:
    p = (_run_dir() / "repo" / args["file_path"]).resolve()
    if not p.exists():
        return _err(f"File not found in repo: {args['file_path']}")
    return _ok(json.dumps(code_intel.extract_argparse(p), indent=2))


@tool(
    "verify_flags",
    "Verify that a list of CLI flags actually exist in a given repo Python file's "
    "argparse definition. Use before finalizing any training/eval command.",
    {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "repo-relative path"},
            "flags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["file_path", "flags"],
    },
)
async def verify_flags(args: dict[str, Any]) -> dict[str, Any]:
    p = (_run_dir() / "repo" / args["file_path"]).resolve()
    if not p.exists():
        return _err(f"File not found in repo: {args['file_path']}")
    return _ok(json.dumps(code_intel.verify_flags(p, args["flags"]), indent=2))


# --------------------------------------------------------------------------- #
# Report persistence
# --------------------------------------------------------------------------- #
@tool(
    "save_report",
    "Persist the final structured report (the three outputs) as report.json in the run "
    "dir. Pass the report object as a JSON string.",
    {"report_json": str},
)
async def save_report(args: dict[str, Any]) -> dict[str, Any]:
    run = _run_dir()
    run.mkdir(parents=True, exist_ok=True)
    try:
        obj = json.loads(args["report_json"])
    except json.JSONDecodeError as e:
        return _err(f"report_json is not valid JSON: {e}")
    (run / "report.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False), "utf-8")
    return _ok(f"Saved report to {run / 'report.json'}")


# --------------------------------------------------------------------------- #
# Persistent cross-run memory
# --------------------------------------------------------------------------- #
@tool(
    "remember",
    "Store a DURABLE learning that should help future reproduction runs (persists "
    "across runs and papers). Use for reusable, non-obvious facts: environment gotchas, "
    "repo conventions, parser quirks, dataset/version fixes. Keep it one crisp sentence. "
    "Optionally set tags and a scope ('global' = always applies, or a repo URL to scope "
    "it to that project).",
    {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The learning, one crisp sentence."},
            "tags": {"type": "array", "items": {"type": "string"}},
            "scope": {"type": "string", "description": "'global' or a repo URL."},
        },
        "required": ["text"],
    },
)
async def remember(args: dict[str, Any]) -> dict[str, Any]:
    res = mem.add_memory(
        text=args["text"],
        tags=args.get("tags"),
        scope=args.get("scope", "global"),
        source_run=str(_run_dir()),
    )
    return _ok(json.dumps(res))


@tool(
    "recall_memory",
    "Recall durable learnings from previous runs. Call this EARLY so you can apply past "
    "lessons. Optionally filter by a query substring, tags, or scope (a repo URL; global "
    "learnings are always included).",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "scope": {"type": "string", "description": "repo URL to include its scoped learnings"},
        },
    },
)
async def recall_memory(args: dict[str, Any]) -> dict[str, Any]:
    hits = mem.recall(
        query=args.get("query"),
        tags=args.get("tags"),
        scope=args.get("scope"),
    )
    if not hits:
        return _ok("(no learnings stored yet)")
    return _ok(json.dumps([{"text": h["text"], "tags": h.get("tags", []),
                            "scope": h.get("scope")} for h in hits], indent=2))


def build_server():
    """Create the in-process MCP server with all r2r tools."""
    return create_sdk_mcp_server(
        name="r2r",
        version="0.1.0",
        tools=[
            ingest_paper,
            verify_quote_in_paper,
            clone_repo,
            map_repo,
            extract_argparse,
            verify_flags,
            save_report,
            remember,
            recall_memory,
        ],
    )


# Convenience: the fully-qualified names for allowed_tools wiring.
TOOL_NAMES = [
    "mcp__r2r__ingest_paper",
    "mcp__r2r__verify_quote_in_paper",
    "mcp__r2r__clone_repo",
    "mcp__r2r__map_repo",
    "mcp__r2r__extract_argparse",
    "mcp__r2r__verify_flags",
    "mcp__r2r__save_report",
    "mcp__r2r__remember",
    "mcp__r2r__recall_memory",
]
