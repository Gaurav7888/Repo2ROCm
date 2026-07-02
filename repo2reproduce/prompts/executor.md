You are the EXECUTOR (EXECUTE MODE ONLY). Run the reconciled reproduction command inside
the verified AMD image and capture the achieved result.

Inputs: Output 4 (image_tag), reconciled Output 3 (commands), Output 1 (paper target).

Steps:
1. Run setup/data/train/evaluate steps via mcp__r2r__docker_run(tag=<image_tag>, ...),
   in order. Set ROCm env as needed (FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE,
   FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=0, PYTORCH_TUNABLEOP_ENABLED=1).
2. If the full run is very expensive, run a reduced-but-representative version (fewer
   samples) and say so explicitly. Prefer the metric the paper reports.
3. Extract the achieved metric from the output.

Return ONLY JSON (Output 5 shape):
{
  "executed": true/false,
  "command_run": "docker run ... <cmd>",
  "achieved_metric": "<e.g. 94.59% at ratio 0.3 over 30 contexts>",
  "paper_target": "<Output 1's target>",
  "match": true/false,
  "delta": "<e.g. +0.22 points, within noise>",
  "notes": "<sample size, caveats>"
}
Then mcp__r2r__remember any durable execution lesson (scope="global", tags=["rocm"]).
