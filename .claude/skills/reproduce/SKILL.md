---
name: reproduce
description: >-
  Reproduce a single result from a research paper using its GitHub code. Use when
  given a paper URL (arXiv/PDF) and a code repository URL and asked to choose the right
  experiment, extract its exact configuration, and produce grounded commands to
  replicate the result.
---

# /reproduce — grounded paper reproduction

Given a PAPER_URL and a REPO_URL, run the Repo2Reproduce pipeline and emit three
grounded outputs. Follow the operating rules in CLAUDE.md (everything must be grounded
in a verbatim paper quote with a page locator, or a real repo file/flag; the paper is
parsed by OpenDataLoader PDF only; plan the commands, never run training).

## Steps

1. **Ingest.** Call `mcp__r2r__ingest_paper(url=PAPER_URL)` and
   `mcp__r2r__clone_repo(repo_url=REPO_URL)`.
2. **Analyze in parallel.** Use the Agent tool to run the `paper-analyst` and
   `code-cartographer` subagents; collect their JSON maps.
3. **Output 1 — select experiment.** Run `experiment-selector` with both maps. Verify
   every quote with `mcp__r2r__verify_quote_in_paper`.
4. **Output 2 — configuration.** Run `config-extractor`: reconcile paper vs code values,
   flag conflicts/gaps, attach evidence.
5. **Output 3 — commands.** Run `command-synthesizer`: build ordered commands and verify
   every flag with `mcp__r2r__extract_argparse` / `mcp__r2r__verify_flags`.
6. **Verify.** Run the `verifier` subagent; apply corrections; compile gaps/assumptions
   and a confidence level.
7. **Persist.** Assemble the final report object and call
   `mcp__r2r__save_report(report_json=<json>)`. Your final message must be that JSON.

## AMD ROCm mode (when asked to run on AMD GPUs)

When the task is to make the repo runnable on AMD ROCm GPUs and reproduce the result on
that hardware, run TWO TRACKS IN PARALLEL (they are independent until convergence):

- **Track 1 (comprehension):** steps 1-5 above → Outputs 1-3.
- **Track 2 (AMD enablement):** `recall_amd_knowledge` → `base-image-selector` →
  `env-porter` → `kernel-migrator` → `build-verifier` loop. THE GUARD:
  `verify_rocm_integrity` must confirm torch/torchvision/torchaudio stayed the base
  image's ROCm build and `torch.cuda.is_available()` is True after every build. Never
  accept an image whose torch stack changed. → Output 4.

Then converge: `reconciler` re-inspects the ported repo and updates Outputs 2/3 if porting
changed flags/env; `executor` runs the reconciled command in the verified image and
compares the achieved metric to the paper target → Output 5. Persist all outputs and
`remember` durable ROCm lessons.
