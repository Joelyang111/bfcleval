# Tool Summary Score 修改报告

## 修改范围

修改位于 `berkeley-function-call-leaderboard/milestone_stage1`，为边上的
Tool Summary 三类条目增加分数维护：

- `key_insights`：`id`、`content`、`score`
- `rules`：`id`、`condition`、`action`、`reason`、`score`
- `checklist`：`id`、`content`、`score`

`checklist` 原先是字符串数组。现在统一为带 `id` 和 `score` 的对象数组，
从旧图文件读取字符串数组时会自动转换，初始分数为 `2.0`。

## 分数规则

1. `ADD` 新增条目、`REFINE` 或 `EDIT` 更新条目时，分数重置为 `2.0`。
2. 只有 Tool Summary 已由检索边注入 agent 本轮输入时，才会在本轮 BFCL
   校验后计分。上一条边轨迹结果与当前结果构成转换：

| 上一轮 -> 当前轮 | 本轮产生/更新条目 | 其他已有条目 |
| --- | ---: | ---: |
| 对 -> 错 | -2.0 | -0.5 |
| 错 -> 错 | -0.5 | -0.5 |
| 对 -> 对 | +0.5 | +0.5 |
| 错 -> 对 | +2.0 | +0.5 |

3. 累计后 `score < 0` 的条目会被删除；分数恰为 `0` 时保留。
4. 评分结果和被删除的条目 id 会写入边版本的
   `merge_update.score_update`，因此可在 graph、episode trace 和 HTML
   追踪中审计。

## Embedding 合并

语义去重/embedding 合并时，insight、rule、checklist 都按更小的 `id`
保留；保留条目的 `score` 也随该更小 id 的条目保留。为满足这一规则，原先
rule 去重时偏向更详细文本的选择逻辑已移除。

## 兼容性

- 旧摘要中没有 `score` 的条目读入后设为 `2.0`。
- 带有旧 `confidence` 字段的数据仍可读取，`confidence` 不会写回。
- 旧 checklist 字符串会获得连续 id，现有 LLM 合并协议仍只传递 checklist
  文本，id 和 score 由本地更新逻辑维护。

## 验证

执行：

```bash
cd berkeley-function-call-leaderboard
python3 -m unittest discover -s milestone_stage1/tests -v
python3 -m compileall -q milestone_stage1
```

结果：31 个测试全部通过。新增/更新的测试覆盖 score 初始化、四种结果转换、
负分删除、小 id 合并及其 score 保留，以及通过 `EpisodeRunner` 实际注入的
对 -> 对计分路径。
