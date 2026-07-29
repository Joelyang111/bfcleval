# Log to HTML

把 Milestone 实验日志或批次目录转换成一个可离线打开的 HTML 看板。

## 使用

在仓库根目录运行：

```bash
python3 -m milestone_stage1.log_to_html <日志文件或批次目录> -o dashboard.html
```

例如：

```bash
python3 -m milestone_stage1.log_to_html \
  milestone_stage1/artifacts/base35_39_gtcompare_20260728-201131 \
  -o milestone_stage1/artifacts/dashboard.html
```

省略 `-o` 时，HTML 会生成在输入文件或目录旁边。单个运行日志会自动查找同题的 Baseline、Full 和相邻结构化产物。

Tool Summary 的模型输出协议是 JSON；写入 `graph.json` 和
`episode_traces.jsonl` 前会校验并转换为结构化的 `key_insights` 与
`checklist`。看板展示解析后的结构，并能从边版本和
`failure_trajectory_ids` 重建边级失败学习记录。
