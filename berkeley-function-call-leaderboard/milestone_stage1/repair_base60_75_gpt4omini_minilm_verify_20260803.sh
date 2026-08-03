#!/usr/bin/env bash
# Repair transient build/run failures from the base60--75 verifier batch.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base60_75_gpt4omini_minilm_verify_20260803"
config="milestone_stage1/config.base60_75.gpt4omini.minilm.verify_retry.json"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_case() {
  local n="$1"
  local case_id="multi_turn_base:multi_turn_base_${n}"
  local graph="$batch/graphs/multi_turn_base_${n}.json"
  python3 -u -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/base_${n}_build_retry1.log" 2>&1
  local build_status=$?
  echo "base_${n} build_retry1_exit=$build_status" >>"$batch/status.log"
  if [ "$build_status" -ne 0 ]; then
    return "$build_status"
  fi
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 2 --mode baseline \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_baseline_2" \
    >"$batch/logs/base_${n}_baseline_2_retry1.log" 2>&1
  local baseline_status=$?
  echo "base_${n} baseline_retry1_exit=$baseline_status" >>"$batch/status.log"
  if [ "$baseline_status" -ne 0 ]; then
    return "$baseline_status"
  fi
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_full_4" \
    >"$batch/logs/base_${n}_full_4_retry1.log" 2>&1
  local full_status=$?
  echo "base_${n} full_retry1_exit=$full_status" >>"$batch/status.log"
  return "$full_status"
}

run_full_66() {
  local result="$batch/results/base_66_full_4"
  if [ -d "$result" ]; then
    mv "$result" "${result}_failed_initial"
  fi
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$batch/graphs/multi_turn_base_66.json" \
    --case-id multi_turn_base:multi_turn_base_66 --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$result" >"$batch/logs/base_66_full_4_retry1.log" 2>&1
  local status=$?
  echo "base_66 full_retry1_exit=$status" >>"$batch/status.log"
  return "$status"
}

worker_status=0
(run_full_66 && run_case 74) &
(run_case 68 && run_case 75) &
(run_case 72) &
(run_case 73) &
for job in $(jobs -p); do
  wait "$job" || worker_status=1
done

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html_repaired.log" 2>&1
html_status=$?
echo "repair_workers_exit=$worker_status html_repaired_exit=$html_status" >>"$batch/status.log"
if [ "$worker_status" -eq 0 ] && [ "$html_status" -eq 0 ]; then
  touch "$batch/COMPLETE"
fi

exit $((worker_status || html_status))
