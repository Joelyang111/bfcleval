#!/usr/bin/env bash
# Wait for the main batch, repair incomplete runs, then write the final dashboard.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base100_199_gpt4omini_minilm_20260731"
config="milestone_stage1/config.base100_199.gpt4omini.minilm.json"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

while ! test -f "$batch/COMPLETE"; do
  sleep 50
done

run_cli() {
  python3 -u -m milestone_stage1.cli --config "$config" "$@"
}

has_completed_run() {
  local base="$1"
  test -f "$base/summary.json" && return 0
  find "$(dirname "$base")" -maxdepth 2 -path "${base}_retry*/summary.json" \
    -print -quit | grep -q .
}

for n in $(seq 100 199); do
  case_id="multi_turn_base:multi_turn_base_${n}"
  graph="$batch/graphs/multi_turn_base_${n}.json"
  baseline="$batch/results/base_${n}_baseline_5"
  full="$batch/results/base_${n}_full_5"

  for attempt in 1 2 3; do
    test -f "$graph" && break
    run_cli build-gt --case-id "$case_id" --output "$graph" \
      >"$batch/logs/base_${n}_build_retry${attempt}.log" 2>&1
    echo "base_${n} build_retry${attempt}_exit=$?" >>"$batch/status.log"
  done
  if ! test -f "$graph"; then
    continue
  fi
  for attempt in 1 2 3; do
    has_completed_run "$baseline" && break
    retry_dir="${baseline}_retry${attempt}"
    test -f "$retry_dir/summary.json" && break
    run_cli run --graph "$graph" --case-id "$case_id" --episodes 5 \
      --mode baseline --agent model --agent-model gpt-4o-mini-2024-07-18 \
      --output-dir "$retry_dir" \
      >"$batch/logs/base_${n}_baseline_5_retry${attempt}.log" 2>&1
    echo "base_${n} baseline_retry${attempt}_exit=$?" >>"$batch/status.log"
  done
  for attempt in 1 2 3; do
    has_completed_run "$full" && break
    retry_dir="${full}_retry${attempt}"
    test -f "$retry_dir/summary.json" && break
    run_cli run --graph "$graph" --case-id "$case_id" --episodes 5 \
      --mode full --agent model --agent-model gpt-4o-mini-2024-07-18 \
      --output-dir "$retry_dir" \
      >"$batch/logs/base_${n}_full_5_retry${attempt}.log" 2>&1
    echo "base_${n} full_retry${attempt}_exit=$?" >>"$batch/status.log"
  done
done

python3 -u -m milestone_stage1.log_to_html "$batch" -o "$batch/dashboard.html" \
  >"$batch/logs/html_final.log" 2>&1
echo "html_final_exit=$?" >>"$batch/status.log"
touch "$batch/COMPLETE_FINAL"
