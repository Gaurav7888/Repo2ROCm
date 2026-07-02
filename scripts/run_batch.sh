#!/usr/bin/env bash
# Run r2r (free-choice) over a set of papers sequentially, logging each separately.
# Usage: bash scripts/run_batch.sh
set -u

export PATH="$HOME/.local/bin:$PATH"
export R2R_PROVIDER=amd AMD_USER=gsarkar AMD_LLM_KEY_FILE=/home/.amd_llm_key
export R2R_MODEL_REASONING=claude-opus-4-1 R2R_MODEL_MAPPING=claude-sonnet-4-5
export R2R_MAX_TURNS=300 R2R_MAX_BUDGET_USD=100

# name | paper_url | repo_url
PAPERS=(
  "dkd|https://arxiv.org/pdf/2203.08679|https://github.com/megvii-research/mdistiller"
  "itransformer|https://arxiv.org/pdf/2310.06625|https://github.com/thuml/iTransformer"
  "simvp|https://arxiv.org/pdf/2206.05099|https://github.com/chengtan9907/OpenSTL"
)

mkdir -p runs
for entry in "${PAPERS[@]}"; do
  IFS='|' read -r name paper repo <<< "$entry"
  echo "=== [$(date +%H:%M:%S)] START $name ==="
  python -m repo2reproduce.cli reproduce "$paper" "$repo" \
    --run-dir "runs/$name" --quiet > "runs_${name}.log" 2>&1
  echo "=== [$(date +%H:%M:%S)] DONE $name (exit $?) ==="
done
echo "=== BATCH COMPLETE ==="
