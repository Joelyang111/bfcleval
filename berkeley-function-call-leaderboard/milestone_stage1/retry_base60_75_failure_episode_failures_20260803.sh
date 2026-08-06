#!/usr/bin/env bash
# Retry the four incomplete case/mode runs from the Failure Episode batch.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base60_75_failure_episode_gpt4omini_minilm_20260803"
config="milestone_stage1/config.base60_75.gpt4omini.minilm.20260803.json"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_new_case() {
  local n="$1"
  local case_id="multi_turn_base:multi_turn_base_${n}"
  local graph="$batch/graphs/multi_turn_base_${n}.json"
  local tag="retry1"

  python3 -u -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/base_${n}_build_${tag}.log" 2>&1
  local build_status=$?
  echo "base_${n} ${tag}_build_exit=$build_status" >>"$batch/status.log"
  if [ "$build_status" -ne 0 ]; then return; fi

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 2 --mode baseline \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_baseline_2_${tag}" \
    >"$batch/logs/base_${n}_baseline_2_${tag}.log" 2>&1
  echo "base_${n} ${tag}_baseline_exit=$?" >>"$batch/status.log"

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_full_4_${tag}" \
    >"$batch/logs/base_${n}_full_4_${tag}.log" 2>&1
  echo "base_${n} ${tag}_full_exit=$?" >>"$batch/status.log"
}

run_full_retry_72() {
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$batch/graphs/multi_turn_base_72.json" \
    --case-id multi_turn_base:multi_turn_base_72 --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_72_full_4_retry1" \
    >"$batch/logs/base_72_full_4_retry1.log" 2>&1
  echo "base_72 retry1_full_exit=$?" >>"$batch/status.log"
}

run_new_case 68 &
run_new_case 73 &
run_new_case 74 &
run_full_retry_72 &
wait

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html_retry1.log" 2>&1
echo "html_retry1_exit=$?" >>"$batch/status.log"
touch "$batch/COMPLETE_RETRY1"
