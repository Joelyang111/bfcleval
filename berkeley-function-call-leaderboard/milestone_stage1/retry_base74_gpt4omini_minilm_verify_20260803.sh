#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
batch="milestone_stage1/artifacts/base60_75_gpt4omini_minilm_verify_20260803"
config="milestone_stage1/config.base74.gpt4omini.minilm.retry2.json"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
result="$batch/results/base_74_baseline_2"
if [ -d "$result" ]; then
  mv "$result" "${result}_failed_retry1"
fi
python3 -u -m milestone_stage1.cli --config "$config" run \
  --graph "$batch/graphs/multi_turn_base_74.json" \
  --case-id multi_turn_base:multi_turn_base_74 --episodes 2 --mode baseline \
  --agent model --agent-model gpt-4o-mini-2024-07-18 \
  --output-dir "$result" >"$batch/logs/base_74_baseline_2_retry2.log" 2>&1
baseline_status=$?
echo "base_74 baseline_retry2_exit=$baseline_status" >>"$batch/status.log"
if [ "$baseline_status" -eq 0 ]; then
  python3 -u -m milestone_stage1.cli --config "$config" run \
    --graph "$batch/graphs/multi_turn_base_74.json" \
    --case-id multi_turn_base:multi_turn_base_74 --episodes 4 --mode full \
    --agent model --agent-model gpt-4o-mini-2024-07-18 \
    --output-dir "$batch/results/base_74_full_4" \
    >"$batch/logs/base_74_full_4_retry2.log" 2>&1
  full_status=$?
else
  full_status=1
fi
echo "base_74 full_retry2_exit=$full_status" >>"$batch/status.log"
python3 -u -m milestone_stage1.log_to_html "$batch" \
  -o "$batch/dashboard.html" >"$batch/logs/html_final.log" 2>&1
html_status=$?
echo "html_final_exit=$html_status" >>"$batch/status.log"
exit $((baseline_status || full_status || html_status))
