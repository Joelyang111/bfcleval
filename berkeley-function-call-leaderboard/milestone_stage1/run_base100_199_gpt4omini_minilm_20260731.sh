#!/usr/bin/env bash
# Build and evaluate multi_turn_base_100--199 with four concurrent workers.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base100_199_gpt4omini_minilm_20260731"
config="milestone_stage1/config.base100_199.gpt4omini.minilm.json"
# The requested embedding model is cached locally; avoid optional Hub requests.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"

run_case() {
  local n="$1"
  local case_id="multi_turn_base:multi_turn_base_${n}"
  local graph="$batch/graphs/multi_turn_base_${n}.json"

  python3 -u -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/base_${n}_build.log" 2>&1
  local build_status=$?
  echo "base_${n} build_exit=$build_status" >>"$batch/status.log"
  if [ "$build_status" -ne 0 ]; then
    return
  fi

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 5 --mode baseline \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_baseline_5" \
    >"$batch/logs/base_${n}_baseline_5.log" 2>&1
  echo "base_${n} baseline_exit=$?" >>"$batch/status.log"

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 5 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_full_5" \
    >"$batch/logs/base_${n}_full_5.log" 2>&1
  echo "base_${n} full_exit=$?" >>"$batch/status.log"
}

for worker in 0 1 2 3; do
  (
    for n in $(seq $((100 + worker)) 4 199); do
      run_case "$n"
    done
  ) &
done
wait

python3 -u -m milestone_stage1.log_to_html "$batch" -o "$batch/dashboard.html" \
  >"$batch/logs/html.log" 2>&1
echo "html_exit=$?" >>"$batch/status.log"
touch "$batch/COMPLETE"
