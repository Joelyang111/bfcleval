#!/usr/bin/env bash
set -u

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

batch="milestone_stage1/artifacts/miss_param_0_1_gpt4omini_20260730_rerun1"
config="milestone_stage1/config.base41_50.gpt4omini.json"
model="gpt-4o-mini-2024-07-18"

mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"
: >"$batch/status.log"

build_graph() {
  local number="$1"
  local case_id="multi_turn_miss_param:multi_turn_miss_param_${number}"
  local graph="$batch/graphs/multi_turn_miss_param_${number}.json"

  python3 -u -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/multi_turn_miss_param_${number}_build.log" 2>&1
  printf 'case_%s build_exit=%s\n' "$number" "$?" >>"$batch/status.log"
}

run_mode() {
  local number="$1"
  local mode="$2"
  local episodes="$3"
  local case_id="multi_turn_miss_param:multi_turn_miss_param_${number}"
  local graph="$batch/graphs/multi_turn_miss_param_${number}.json"
  local run_name="multi_turn_miss_param_${number}_${mode}_${episodes}"

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes "$episodes" \
    --mode "$mode" --agent model --agent-model "$model" \
    --output-dir "$batch/results/$run_name" \
    >"$batch/logs/${run_name}.log" 2>&1
  printf 'case_%s %s_exit=%s\n' "$number" "$mode" "$?" >>"$batch/status.log"
}

build_graph 0 &
pid_0=$!
build_graph 1 &
pid_1=$!
wait "$pid_0"
wait "$pid_1"

if rg -q 'build_exit=[^0]' "$batch/status.log"; then
  printf 'graph_build_failed\n' >>"$batch/status.log"
  exit 1
fi

run_mode 0 baseline 1 &
pid_0_baseline=$!
run_mode 0 full 4 &
pid_0_full=$!
run_mode 1 baseline 1 &
pid_1_baseline=$!
run_mode 1 full 4 &
pid_1_full=$!
wait "$pid_0_baseline"
wait "$pid_0_full"
wait "$pid_1_baseline"
wait "$pid_1_full"

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
printf 'html_exit=%s\n' "$?" >>"$batch/status.log"
