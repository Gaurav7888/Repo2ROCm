"""Command-line interface: `r2r reproduce <paper_url> <repo_url>`."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console

from .orchestrator import RunResult, load_session_id, reproduce, resume_run
from .report import render_markdown

app = typer.Typer(add_completion=False, help="Repo2Reproduce: paper + code -> grounded reproduction plan.")
console = Console()


def _slug(url: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", url)
    return s.strip("-")[:60] or "run"


def _emit_result(result: RunResult, run_dir: Path) -> None:
    """Write report.json + report.md and print the report; exit non-zero on failure."""
    console.print("\n")
    console.rule("[bold]Result")
    if result.cost_usd is not None:
        console.print(f"[dim]Estimated cost: ${result.cost_usd:.4f}[/dim]")

    if result.report is None:
        console.print("[red]No structured report produced.[/red]")
        if result.raw_result_text:
            (run_dir / "raw_result.txt").write_text(result.raw_result_text, "utf-8")
            console.print(f"[yellow]Raw output saved to {run_dir / 'raw_result.txt'}[/yellow]")
        raise typer.Exit(code=1)

    (run_dir / "report.json").write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False), "utf-8"
    )
    md = render_markdown(result.report)
    (run_dir / "report.md").write_text(md, "utf-8")
    console.print(f"[green]Report written to:[/green] {run_dir / 'report.md'}")
    console.print(f"[green]JSON written to  :[/green] {run_dir / 'report.json'}\n")
    console.print(md)


@app.command("reproduce")
def reproduce_cmd(
    paper_url: str = typer.Argument(..., help="arXiv/PDF URL of the paper."),
    repo_url: str = typer.Argument(..., help="GitHub URL of the official code."),
    target: Optional[str] = typer.Option(
        None, "--target", "-t", help="Specific experiment to reproduce (e.g. 'Table 2')."
    ),
    run_dir: Optional[Path] = typer.Option(
        None, "--run-dir", help="Where to store artifacts (default: runs/<timestamp>)."
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress streamed agent text."),
    stream: bool = typer.Option(False, "--stream", help="Live token streaming of progress."),
    amd: bool = typer.Option(
        False, "--amd", help="Also make the repo run on AMD ROCm GPUs (Track 2)."
    ),
    execute: bool = typer.Option(
        False, "--execute", help="With --amd: actually build the image and run the "
        "reproduction on the GPU (default: plan + Dockerfile only)."
    ),
):
    """Read the paper + code, choose an experiment, extract config, synthesize commands."""
    load_dotenv()

    if execute and not amd:
        console.print("[yellow]--execute requires --amd; enabling --amd.[/yellow]")
        amd = True

    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path("runs") / f"{stamp}-{_slug(repo_url)}"

    console.rule("[bold]Repo2Reproduce")
    console.print(f"[cyan]Paper:[/cyan] {paper_url}")
    console.print(f"[cyan]Code :[/cyan] {repo_url}")
    console.print(f"[cyan]Run  :[/cyan] {run_dir}")
    if amd:
        console.print(f"[cyan]Mode :[/cyan] AMD ROCm ({'execute' if execute else 'plan-only'})")
    console.print("")

    def _on_text(text: str):
        if not quiet and text.strip():
            console.print(text, end="")

    result = asyncio.run(
        reproduce(paper_url, repo_url, run_dir, target=target, on_text=_on_text,
                  stream=stream, amd=amd, execute=execute)
    )
    _emit_result(result, run_dir)


@app.command("seed-memory")
def seed_memory_cmd():
    """Seed the persistent memory with curated AMD/ROCm porting knowledge (idempotent)."""
    load_dotenv()
    from .amd_knowledge import seed_amd_memory

    res = seed_amd_memory()
    console.print(f"[green]AMD memory seeded:[/green] {res}")


@app.command("resume")
def resume_cmd(
    run_dir: Path = typer.Argument(..., help="A prior run dir (must contain session.json)."),
    instruction: str = typer.Argument(
        ..., help="What to redo, e.g. 'Pick a different experiment (Table 3) and update'."
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress streamed agent text."),
    stream: bool = typer.Option(False, "--stream", help="Live token streaming of progress."),
):
    """Continue a prior run in its original session (reuses the paper parse + repo clone)."""
    load_dotenv()
    if load_session_id(run_dir) is None:
        console.print(f"[red]No session.json in {run_dir}. Run `r2r reproduce` first.[/red]")
        raise typer.Exit(code=1)

    console.rule("[bold]Repo2Reproduce — resume")
    console.print(f"[cyan]Run :[/cyan] {run_dir}")
    console.print(f"[cyan]Ask :[/cyan] {instruction}\n")

    def _on_text(text: str):
        if not quiet and text.strip():
            console.print(text, end="")

    result = asyncio.run(resume_run(run_dir, instruction, on_text=_on_text, stream=stream))
    _emit_result(result, run_dir)


# Allow both `r2r reproduce ...` and a bare `r2r ...` invocation.
@app.callback(invoke_without_command=True)
def _default(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())


if __name__ == "__main__":
    app()
