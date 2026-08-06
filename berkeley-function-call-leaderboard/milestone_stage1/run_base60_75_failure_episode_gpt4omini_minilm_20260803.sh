#!/usr/bin/env bash
# Run base60--75 with Failure Episode Memory: 4 workers, baseline x2, full x4.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base60_75_failure_episode_gpt4omini_minilm_20260803"
config="milestone_stage1/config.base60_75.gpt4omini.minilm.20260803.json"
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
    --graph "$graph" --case-id "$case_id" --episodes 2 --mode baseline \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_baseline_2" \
    >"$batch/logs/base_${n}_baseline_2.log" 2>&1
  echo "base_${n} baseline_exit=$?" >>"$batch/status.log"

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_full_4" \
    >"$batch/logs/base_${n}_full_4.log" 2>&1
  echo "base_${n} full_exit=$?" >>"$batch/status.log"
}

for worker in 0 1 2 3; do
  (
    for n in $(seq $((60 + worker)) 4 75); do
      run_case "$n"
    done
  ) &
done
wait

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
echo "html_exit=$?" >>"$batch/status.log"
touch "$batch/COMPLETE"
