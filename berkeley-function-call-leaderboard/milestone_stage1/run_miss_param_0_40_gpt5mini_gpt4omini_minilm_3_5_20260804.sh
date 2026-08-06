#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
batch="milestone_stage1/artifacts/miss_param_0_40_gpt5mini_gpt4omini_minilm_3_5_20260804"
config="milestone_stage1/config.miss_param_0_40.gpt5mini.gpt4omini.minilm.3_5.20260804.json"
model="gpt-4o-mini-2024-07-18"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"
: >"$batch/status.log"
run_case() {
  local n="$1"
  local case_id="multi_turn_miss_param:multi_turn_miss_param_${n}"
  local graph="$batch/graphs/multi_turn_miss_param_${n}.json"
  python3 -u -m milestone_stage1.cli --config "$config" build-gt --case-id "$case_id" --output "$graph" >"$batch/logs/multi_turn_miss_param_${n}_build.log" 2>&1
  local build=$?; printf 'case_%s build_exit=%s\n' "$n" "$build" >>"$batch/status.log"
  [ "$build" -eq 0 ] || return "$build"
  python3 -u -m milestone_stage1.cli --config "$config" run --graph "$graph" --case-id "$case_id" --episodes 3 --mode baseline --agent model --agent-model "$model" --output-dir "$batch/results/multi_turn_miss_param_${n}_baseline_3" >"$batch/logs/multi_turn_miss_param_${n}_baseline_3.log" 2>&1
  local baseline=$?; printf 'case_%s baseline_exit=%s\n' "$n" "$baseline" >>"$batch/status.log"
  python3 -u -m milestone_stage1.cli --config "$config" run --graph "$graph" --case-id "$case_id" --episodes 5 --mode full --agent model --agent-model "$model" --output-dir "$batch/results/multi_turn_miss_param_${n}_full_5" >"$batch/logs/multi_turn_miss_param_${n}_full_5.log" 2>&1
  local full=$?; printf 'case_%s full_exit=%s\n' "$n" "$full" >>"$batch/status.log"
  return $((baseline || full))
}
workers=0
for worker in $(seq 0 9); do
  (
    worker_status=0
    for n in $(seq "$worker" 10 40); do run_case "$n" || worker_status=1; done
    exit "$worker_status"
  ) &
done
for job in $(jobs -p); do wait "$job" || workers=1; done
python3 -u -m milestone_stage1.log_to_html "$batch" -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
html=$?; printf 'workers_exit=%s html_exit=%s\n' "$workers" "$html" >>"$batch/status.log"
[ "$workers" -eq 0 ] && [ "$html" -eq 0 ] && touch "$batch/COMPLETE"
exit $((workers || html))
