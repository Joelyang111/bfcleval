#!/usr/bin/env bash
# Build and evaluate multi_turn_base_60--99 using ten concurrent workers.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base60_99_gpt56luna_gpt4omini_minilm_20260804"
config="milestone_stage1/config.base60_99.gpt56luna.gpt4omini.minilm.20260804.json"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"
: >"$batch/status.log"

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
    return "$build_status"
  fi

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 2 --mode baseline \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_baseline_2" \
    >"$batch/logs/base_${n}_baseline_2.log" 2>&1
  local baseline_status=$?
  echo "base_${n} baseline_exit=$baseline_status" >>"$batch/status.log"

  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_full_4" \
    >"$batch/logs/base_${n}_full_4.log" 2>&1
  local full_status=$?
  echo "base_${n} full_exit=$full_status" >>"$batch/status.log"
  return $((baseline_status || full_status))
}

worker_status=0
for worker in $(seq 0 9); do
  (
    for n in $(seq $((60 + worker)) 10 99); do
      run_case "$n" || exit 1
    done
  ) &
done
for job in $(jobs -p); do
  wait "$job" || worker_status=1
done

python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
html_status=$?
echo "workers_exit=$worker_status html_exit=$html_status" >>"$batch/status.log"
if [ "$worker_status" -eq 0 ] && [ "$html_status" -eq 0 ]; then
  touch "$batch/COMPLETE"
fi

exit $((worker_status || html_status))
