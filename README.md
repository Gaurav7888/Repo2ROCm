# Repo2Reproduce

Give it a **paper** (arXiv/PDF URL) and its **GitHub code**. It reads the *whole* paper
and the code, picks the single most reproducible experiment, extracts the exact
configuration, and synthesizes the **grounded command(s)** to replicate the result.

It produces **three outputs**:

1. **Selected experiment** — the *exact* paper text and table used to choose it.
2. **Configuration** — all settings, hyperparameters, data, model, seed, hardware,
   environment — with the paper value and the code default reconciled (conflicts and
   gaps flagged).
3. **Replication commands** — the ordered command(s) to run, with every flag verified
   against the repository's real argparse / config definitions.

Everything is **evidence-grounded**: each claim is backed either by a verbatim paper
quote (with a page locator) or a real file path/flag in the code. The system *plans*
the reproduction; it does **not** launch training, push to git, or download datasets.

## How it works

A Claude Agent SDK orchestrator coordinates six specialized subagents:

| Phase | Subagent | Output |
|---|---|---|
| Read the full paper | `paper-analyst` | paper map (experiments, tables, hyperparams) |
| Map the repo | `code-cartographer` | entry points, CLI flags, configs, env |
<!-- paper reading: OpenDataLoader PDF only -->
| Choose the experiment | `experiment-selector` | **Output 1** |
| Extract & reconcile config | `config-extractor` | **Output 2** |
| Synthesize commands | `command-synthesizer` | **Output 3** |
| Audit grounding | `verifier` | gaps, assumptions, confidence |

**Paper reading is strict:** PDFs are parsed using **only**
[OpenDataLoader PDF](https://github.com/opendataloader-project/opendataloader-pdf) — a
deterministic, local-first, Java-based parser (no torch, no GPU, so it never disturbs a
ROCm/CUDA ML environment). We use its full feature set: Markdown + JSON + HTML,
cluster-based table extraction (merged cells), `xycut` reading order, page separators,
heading hierarchy, and figure extraction. The JSON carries page numbers and bounding
boxes for precise citation locators. No other PDF library is used anywhere.

SDK features used: subagents with per-agent model routing, custom in-process MCP tools
(`ingest_paper`, `verify_quote_in_paper`, `clone_repo`, `map_repo`, `extract_argparse`,
`verify_flags`, `save_report`), safety/observability hooks, structured JSON output,
and budget/turn guardrails.

## LLM provider

By default Repo2Reproduce routes the Claude Code CLI through **AMD's internal LLM
gateway** (`R2R_PROVIDER=amd`). The Agent SDK drives the Claude Code CLI, and the CLI
makes the HTTP calls, so the gateway is wired via CLI environment variables:

- `ANTHROPIC_BASE_URL=https://redacted.internal.invalid/Anthropic` (the Anthropic-format endpoint)
- `ANTHROPIC_CUSTOM_HEADERS` carrying `Ocp-Apim-Subscription-Key` + `user`
- `ENABLE_TOOL_SEARCH=true` (kept on so our custom `mcp__r2r__*` tools work behind a
  non-Anthropic base URL)

The subscription key is read from `~/.amd_llm_key` by default (or `AMD_LLM_KEY` /
`AMD_LLM_KEY_FILE`). Verified gateway models: `claude-opus-4-1` (reasoning tier) and
`claude-sonnet-4-5` (mapping tier).

To use the **public Anthropic API** instead, set `R2R_PROVIDER=anthropic` and provide
`ANTHROPIC_API_KEY`.

## Requirements

- **Python 3.10–3.13**
- The **`claude` engine binary** on PATH. This is *not* a separate tool we call — the
  Python Agent SDK runs the agent loop by launching the `claude` binary as a subprocess
  (its `_find_cli()` looks for it on PATH; without it the SDK raises
  `CLINotFoundError`). The TypeScript SDK bundles this binary; the Python SDK does not,
  so install it once:
  `curl -fsSL https://claude.ai/install.sh | bash` (installs to `~/.local/bin/claude`).
  The orchestrator automatically adds `~/.local/bin` to PATH at runtime.
- **Java 11+** (required by OpenDataLoader PDF, which shells out to `java`). Set
  `R2R_JAVA_HOME` to a Java 11+ home; its `bin/` is prepended to PATH for the parser.
- LLM access: either the **AMD gateway** key (default) or an **`ANTHROPIC_API_KEY`**.

## Install

```bash
cd Repo2Reproduce
python -m pip install -e .
# Paper parsing uses OpenDataLoader PDF (Java-based) — no torch is installed or changed.
```

## Configure

```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=...
```

## Run

```bash
r2r reproduce https://arxiv.org/abs/XXXX.XXXXX https://github.com/org/repo
# optionally target a specific result:
r2r reproduce <paper_url> <repo_url> --target "Table 2, CIFAR-10, Ours"
# live token streaming of progress:
r2r reproduce <paper_url> <repo_url> --stream
```

### Resume a run (reuse the parse + clone)

Each run saves its session id, so you can continue it without re-parsing the paper or
re-cloning the repo — e.g. to pick a different experiment or re-synthesize commands:

```bash
r2r resume runs/<timestamp>-<repo> "Pick a different experiment (Table 3) and update Outputs 2 and 3."
```

This uses the SDK's session `resume`, reusing all the context already built up.

### As a skill

The workflow is also packaged as a `/reproduce` skill (`.claude/skills/reproduce/`),
discovered automatically via `skills="all"`, so the agent can invoke the full pipeline
by name.

Artifacts (parsed paper, cloned repo, `report.json`, `report.md`) land in
`runs/<timestamp>-<repo>/`.

## Notes

- The safety hook blocks `rm -rf`, `git push`, `sudo`, mass downloads, and any command
  that would actually launch training/eval — by design.
- Tune cost/turn limits and model tiers in `.env`
  (`R2R_MAX_BUDGET_USD`, `R2R_MAX_TURNS`, `R2R_MODEL_REASONING`, `R2R_MODEL_MAPPING`).
