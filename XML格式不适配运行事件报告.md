# Base 42–50 运行时 XML 格式不适配事件报告

## 摘要

原始批次中发生 2 次 XML 解析中断，均来自模型生成的记忆更新文本不满足协议，而不是 BFCL 工具调用或运行环境故障。两次事件均使当次 Full 提前退出；随后以独立输出目录重跑，base_48 与 base_49 均成功完成 10 个 episodes。

本轮没有修改 XML 解析器或核心方法代码。采取的是运行编排层面的修复：保留原始失败日志与不完整产物，使用相同配置、图和模型在新的 `retry1` 目录中完整重跑；HTML 看板按最新完整结构化结果自动选取 retry 产物。

## 事件清单

| 题目 | 阶段 | 已完成 episode | 异常 | 影响 | 最终处置 |
|---|---|---:|---|---|---|
| base_48 | `full_10` 初次运行 | 2/10 | `trajectory_summary` XML 标签不匹配 | 进程 exit=1，未生成完整 summary | 重跑至 `base_48_full_10_retry1`，完成 10/10、准确率 80% |
| base_49 | `full_10` 初次运行 | 7/10 | `tool_summary_update` XML 含非法 token | 进程 exit=1，未生成完整 summary | 重跑至 `base_49_full_10_retry1`，完成 10/10、准确率 90% |

## 事件 1：base_48 的 trajectory_summary 标签不匹配

### 现象

日志 `logs/base_48_full_10.log` 报错：

```text
ValueError: Invalid trajectory_summary XML output: mismatched tag: line 9, column 133
```

异常发生在失败轨迹写回阶段：`record_failure → write_trajectory_summary → parse_trajectory_summary_xml`。前 2 个 episode 已成功完成，随后模型输出的 `<trajectory_summary>` 文本存在成对标签不匹配，`xml.etree.ElementTree` 无法解析，异常向上冒泡并终止该次 CLI 运行。

### 影响与原因

- 这不是任务轨迹本身的 BFCL 验证失败；是辅助的记忆总结协议失效。
- 解析器采用严格 XML 语法，未提供容错降级路径；因此一次格式偏差使整轮 10-episode 运行中断。
- 该阶段要求模型在复杂失败轨迹、参考成功轨迹和结构化模板之间输出 XML，内容中出现未转义字符或错误闭合标签的风险较高。

### 采取的修改/处置

1. 保留原始目录 `results/base_48_full_10/` 与对应日志，确保失败可追溯。
2. 不覆盖原结果，使用相同 graph/config/model 启动独立重跑：`results/base_48_full_10_retry1/`。
3. 重跑成功生成 `summary.json`、10 条 `episode_traces.jsonl`、图和失败/成功轨迹文件；最终 Full 为 8/10。
4. HTML 生成器按结果目录的最新修改时间选择同一 case/mode 的最新完整产物，因此看板使用 `retry1` 而非不完整初跑。

## 事件 2：base_49 的 tool_summary_update 含非法 token

### 现象

日志 `logs/base_49_full_10.log` 报错：

```text
ValueError: Invalid tool_summary_update XML output: not well-formed (invalid token): line 6, column 2
```

异常发生在成功轨迹的摘要合并阶段：`record_success → merge_tool_summary → parse_tool_summary_merge_xml`。程序先尝试解析，然后依照已有回退逻辑再次调用同一解析器；两次均因相同非法 token 失败，最终使运行退出。初次运行已写入 7 个 episode。

### 影响与原因

- 这是另一种协议错误：根元素/内容包含 XML 不允许的字符或未转义文本，而非标签不匹配。
- 现有回退路径没有改变输入格式或要求模型重写，因而不能修复同一份原始响应。
- 与 base_48 一样，记忆生成的格式失败被当作致命运行错误，影响了与任务正确性无关的后续 episode。

### 采取的修改/处置

1. 保留初次的 7-episode 轨迹与异常日志。
2. 使用相同 graph/config/model 在 `results/base_49_full_10_retry1/` 完整重跑，而不混合初跑和重跑 episode。
3. 重跑完成全部 10 个 episode，生成完整 summary，准确率 90%。
4. 更新后的 HTML 看板选择 `base_49_full_10_retry1` 作为最终 Full 结果。

## 建议的代码级修复

当前的操作性重跑保证了本批次交付，但不能消除协议脆弱性。建议后续按优先级实施：

1. **受约束输出。** 对 `trajectory_summary` 和 `tool_summary_update` 使用 JSON schema / structured output，或至少用函数调用而非自由文本 XML。
2. **解析前清洗与局部修复。** 统一转义 `&`、`<` 等文本字符；仅在能安全识别根元素和字段边界时尝试补全闭合标签，并保存原始响应供审计。
3. **单次重写重试。** XML 解析失败时，将解析错误和原协议简要反馈给模型，请其只重发有效结构；限制重试次数，避免无限循环。
4. **降级而非终止。** 若重写仍失败，把该条记忆更新标记为 `parse_failed`、跳过写入，继续当前 episode/后续 episode；运行汇总应报告降级次数。
5. **端到端测试。** 为标签不匹配、未转义字符、控制字符、额外解释文本、缺失根元素等建立测试集，覆盖 `trajectory_summary` 和 `tool_summary_update` 两个解析入口。
6. **监控指标。** 在 summary 中增加 XML 生成次数、解析失败数、修复成功数、降级跳过数，区分“任务失败”和“辅助记忆协议失败”。

## 相关产物

- 批次根目录：`berkeley-function-call-leaderboard/milestone_stage1/artifacts/base42_50_gpt4omini_20260729_final/`
- 原始异常日志：`logs/base_48_full_10.log`、`logs/base_49_full_10.log`
- 重跑结果：`results/base_48_full_10_retry1/`、`results/base_49_full_10_retry1/`
- 最终看板：`dashboard.html`
