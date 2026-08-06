#!/usr/bin/env bash
# Build and evaluate multi_turn_miss_param_0--40 using ten concurrent workers.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/miss_param_0_40_gpt5mini_gpt4omini_minilm_20260804"
config="milestone_stage1/config.miss_param_0_40.gpt5mini.gpt4omini.minilm.20260804.json"
model="gpt-4o-mini-2024-07-18"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"
: >"$batch/status.log"

run_case() {
  local number="$1"
  local case_id="multi_turn_miss_param:multi_turn_miss_param_${number}"
  local graph="$batch/graphs/multi_turn_miss_param_${number}.json"

  python3 -u -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/multi_turn_miss_param_${number}_build.log" 2>&1
  local build_status=$?
  printf 'case_%s build_exit=%s\n' "$number" "$build_status" >>"$batch/status.log"
  if [ "$build_status" -ne 0 ]; then
    return "$build_status"
  fi

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 2 --mode baseline \
    --agent model --agent-model "$model" \
    --output-dir "$batch/results/multi_turn_miss_param_${number}_baseline_2" \
    >"$batch/logs/multi_turn_miss_param_${number}_baseline_2.log" 2>&1
  local baseline_status=$?
  printf 'case_%s baseline_exit=%s\n' "$number" "$baseline_status" >>"$batch/status.log"

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 7 --mode full \
    --agent model --agent-model "$model" \
    --output-dir "$batch/results/multi_turn_miss_param_${number}_full_7" \
    >"$batch/logs/multi_turn_miss_param_${number}_full_7.log" 2>&1
  local full_status=$?
  printf 'case_%s full_exit=%s\n' "$number" "$full_status" >>"$batch/status.log"
  return $((baseline_status || full_status))
}

workers_status=0
for worker in $(seq 0 9); do
  (
    worker_status=0
    for number in $(seq "$worker" 10 40); do
      run_case "$number" || worker_status=1
    done
    exit "$worker_status"
  ) &
done
for job in $(jobs -p); do
  wait "$job" || workers_status=1
done

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
html_status=$?
printf 'workers_exit=%s html_exit=%s\n' "$workers_status" "$html_status" >>"$batch/status.log"
if [ "$workers_status" -eq 0 ] && [ "$html_status" -eq 0 ]; then
  touch "$batch/COMPLETE"
fi
exit $((workers_status || html_status))
