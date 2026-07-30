#!/usr/bin/env bash
# Run the base42--50 milestone batch and retain one log per command.
set -u

cd "$(dirname "$0")/.."

batch="milestone_stage1/artifacts/base42_50_gpt4omini_20260729_final"
config="milestone_stage1/config.base41_50.gpt4omini.json"
mkdir -p "$batch/graphs" "$batch/results" "$batch/logs"

for n in 42 43 44 45 46 47 48 49 50; do
  case_id="multi_turn_base:multi_turn_base_${n}"
  graph="$batch/graphs/multi_turn_base_${n}.json"

  python3 -m milestone_stage1.cli --config "$config" build-gt \
    --case-id "$case_id" --output "$graph" \
    >"$batch/logs/base_${n}_build.log" 2>&1
  build_status=$?
  echo "base_${n} build_exit=$build_status" >>"$batch/status.log"

  if [ "$build_status" -ne 0 ]; then
    continue
  fi

  python3 -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 3 --mode baseline \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_baseline_3" \
    >"$batch/logs/base_${n}_baseline_3.log" 2>&1
  echo "base_${n} baseline_exit=$?" >>"$batch/status.log"

  python3 -m milestone_stage1.cli --config "$config" run \
    --graph "$graph" --case-id "$case_id" --episodes 10 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_${n}_full_10" \
    >"$batch/logs/base_${n}_full_10.log" 2>&1
  echo "base_${n} full_exit=$?" >>"$batch/status.log"
done

touch "$batch/COMPLETE"
