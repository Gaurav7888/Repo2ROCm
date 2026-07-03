#!/usr/bin/env bash
# Benchmark scheduler: run all 13 papers with `r2r reproduce --amd --execute`,
# one per AMD GPU, max NGPU concurrent, refilling as GPUs free up.
#
# Each run is pinned to a single GPU via HIP_VISIBLE_DEVICES, which docker_run
# forwards into the container. Usage: bash scripts/run_benchmark.sh
set -u

export PATH="$HOME/.local/bin:$PATH"
export R2R_PROVIDER=amd AMD_USER=gsarkar AMD_LLM_KEY_FILE="$HOME/.amd_llm_key"
export R2R_MODEL_REASONING=claude-opus-4-1 R2R_MODEL_MAPPING=claude-sonnet-4-5
export R2R_MAX_TURNS=400 R2R_MAX_BUDGET_USD=100

# Concurrency: run at most CONCURRENCY papers at once (pinned to GPUs 0..CONCURRENCY-1),
# refilling as each finishes. 8-wide overwhelmed the shared host (concurrent docker
# builds + claude engines -> "Stream closed"); a smaller pool is far more robust and the
# 8 GPUs are still plenty for one training job each.
CONCURRENCY="${R2R_BENCH_CONCURRENCY:-3}"
NGPU="$CONCURRENCY"
STAGGER="${R2R_BENCH_STAGGER:-30}"   # seconds between launches to avoid build stampede
LOGDIR="bench_logs"
mkdir -p "$LOGDIR" runs

# name | paper_url | repo_url
PAPERS=(
  "iebins|https://arxiv.org/pdf/2309.14137|https://github.com/ShuweiShao/IEBins"
  "itransformer|https://arxiv.org/pdf/2310.06625|https://github.com/thuml/iTransformer"
  "dkd|https://arxiv.org/pdf/2203.08679|https://github.com/megvii-research/mdistiller"
  "simvp|https://arxiv.org/pdf/2206.05099|https://github.com/chengtan9907/OpenSTL"
  "humanmac|https://arxiv.org/pdf/2302.03665|https://github.com/LinghaoChan/HumanMAC"
  "sfnet|https://mediatum.ub.tum.de/doc/1699660/yl3cbk0lip7t82hcqnpjvzchl.6167_selective_frequency_network_fo.pdf|https://github.com/c-yn/SFNet"
  "lsm|https://arxiv.org/pdf/2301.12664|https://github.com/thuml/Latent-Spectral-Models"
  "swinunet|https://arxiv.org/pdf/2105.05537|https://github.com/HuCaoFighting/Swin-Unet"
  "tdgnn-w|https://arxiv.org/pdf/2108.11022|https://github.com/YuWVandy/TDGNN"
  "timevae|https://arxiv.org/pdf/2111.08095|https://github.com/abudesai/timeVAE"
  "wcdm|https://arxiv.org/pdf/2306.00306|https://github.com/JianghaiSCU/Diffusion-Low-Light"
  "bspm|https://arxiv.org/pdf/2211.09324|https://github.com/jeongwhanchoi/BSPM"
  "dat-s|https://arxiv.org/pdf/2308.03364|https://github.com/zhengchen1999/DAT"
)

# gpu_pid[g] holds the PID currently running on GPU g (empty if free).
declare -A gpu_pid

launch () {  # $1=gpu  $2=name  $3=paper  $4=repo
  local gpu="$1" name="$2" paper="$3" repo="$4"
  # Skip papers that already produced a valid report (resume-friendly).
  if [[ -f "runs/bench-$name/report.json" ]]; then
    echo "[$(date +%H:%M:%S)] skip $name (already has report.json)"
    gpu_pid[$gpu]=""
    return
  fi
  echo "[$(date +%H:%M:%S)] GPU$gpu <- $name"
  HIP_VISIBLE_DEVICES="$gpu" r2r reproduce "$paper" "$repo" \
      --amd --execute --run-dir "runs/bench-$name" --quiet \
      > "$LOGDIR/$name.log" 2>&1 &
  gpu_pid[$gpu]=$!
}

idx=0
total=${#PAPERS[@]}

# Prime the pool (staggered so docker builds don't all start at once).
for ((g=0; g<NGPU && idx<total; g++)); do
  IFS='|' read -r name paper repo <<< "${PAPERS[$idx]}"
  launch "$g" "$name" "$paper" "$repo"
  idx=$((idx+1))
  (( idx < NGPU )) && sleep "$STAGGER"
done

# Refill as GPUs free up (a slot is free if it has no PID, or its PID has exited).
while (( idx < total )); do
  sleep 15
  for ((g=0; g<NGPU && idx<total; g++)); do
    pid=${gpu_pid[$g]:-}
    if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
      gpu_pid[$g]=""
      IFS='|' read -r name paper repo <<< "${PAPERS[$idx]}"
      launch "$g" "$name" "$paper" "$repo"
      idx=$((idx+1))
    fi
  done
done

# Wait for the last wave.
wait
echo "[$(date +%H:%M:%S)] BENCHMARK COMPLETE"
