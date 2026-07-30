#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
batch="milestone_stage1/artifacts/base42_50_gpt4omini_milestones_only_20260730"
config="milestone_stage1/config.base41_50.gpt4omini.json"
for spec in "48 retry2" "45 retry1" "49 retry1"; do
  set -- $spec
  n="$1"; retry="$2"
  python3 -m milestone_stage1.cli --config "$config" run --graph "$batch/graphs/multi_turn_base_${n}.json" --case-id "multi_turn_base:multi_turn_base_${n}" --episodes 10 --mode full --agent model --agent-model gpt-4o-mini-2024-07-18 --output-dir "$batch/results/base_${n}_full_10_${retry}" >"$batch/logs/base_${n}_full_10_${retry}.log" 2>&1
  echo "base_${n} full_${retry}_exit=$?" >>"$batch/status.log"
done
python3 -m milestone_stage1.log_to_html "$batch" -o "$batch/dashboard.html" >"$batch/logs/html.log" 2>&1
echo "html_exit=$?" >>"$batch/status.log"
touch "$batch/COMPLETE"
