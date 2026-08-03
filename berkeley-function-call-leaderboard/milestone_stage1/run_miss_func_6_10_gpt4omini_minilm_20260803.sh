#!/usr/bin/env bash
# Evaluate multi_turn_miss_func_6--10 with three concurrent case workers.
set -u

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

batch="milestone_stage1/artifacts/miss_func_6_10_gpt4omini_minilm_20260803"
config="milestone_stage1/config.miss_func_6_10.gpt4omini.minilm.20260803.json"
model="gpt-4o-mini-2024-07-18"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"
: >"$batch/status.log"

run_case() {
  local number="$1"
  local case_id="multi_turn_miss_func:multi_turn_miss_func_${number}"
  local graph="$batch/graphs/multi_turn_miss_func_${number}.json"
  local run_name
  local exit_code

  python3 -u -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/multi_turn_miss_func_${number}_build.log" 2>&1
  exit_code=$?
  printf 'case_%s build_exit=%s\n' "$number" "$exit_code" >>"$batch/status.log"
  if [ "$exit_code" -ne 0 ]; then
    return
  fi

  run_name="multi_turn_miss_func_${number}_baseline_2"
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 2 --mode baseline \
    --agent model --agent-model "$model" \
    --output-dir "$batch/results/$run_name" \
    >"$batch/logs/${run_name}.log" 2>&1
  printf 'case_%s baseline_exit=%s\n' "$number" "$?" >>"$batch/status.log"

  run_name="multi_turn_miss_func_${number}_full_4"
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 4 --mode full \
    --agent model --agent-model "$model" \
    --output-dir "$batch/results/$run_name" \
    >"$batch/logs/${run_name}.log" 2>&1
  printf 'case_%s full_exit=%s\n' "$number" "$?" >>"$batch/status.log"
}

for worker in 0 1 2; do
  (
    for number in $(seq "$((6 + worker))" 3 10); do
      run_case "$number"
    done
  ) &
done
wait

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
printf 'html_exit=%s\n' "$?" >>"$batch/status.log"
touch "$batch/COMPLETE"
