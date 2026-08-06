# Milestone BFCL2

这是按 `milestone-stage2` 说明重新设计的独立实现。Stage 1 不是本项目的代码骨架；仅复用它已经验证过的 BFCL case/session 和模型调用适配层。图结构、在线建图、检索、cluster、insight、并发调度、串行合并和报告均由本项目重新实现。

## 核心语义

- milestone 表示一个 turn 边界上的 `env + next query + confirmed progress`。
- source 是当前 turn 执行前的边界。
- destination 是执行后的环境、下一 turn query 和新确认进度；最后一轮使用 `<END_OF_TASK>` 并设置 `terminal=true`。
- tool summary 是 source → destination 的有向边知识。
- success trajectory 保存两个 milestone 之间的原始正确轨迹；失败轨迹默认只保留最近 2 条。
- 每个 milestone 的 cluster 最多包含 5 个节点（包括自身），成员还必须超过相似度阈值。
- insight 是 cluster 中 tool-summary edge 和轨迹支持的高层规则，并记录明确的 support edge。

## Episode 级并发

每个 repetition 形成一个批次：

1. 冻结当前图快照。
2. 所有 case 的完整 episode 基于同一个快照并发执行。
3. 批内 episode 看不到其他 episode 产生的新知识。
4. 收齐结果后，按 `case_id → repetition → worker_id → episode_id` 串行合并。
5. 默认每一波并发 episode 形成一个小批次；例如并发为 5，就每收齐 5 个 episode 后立即重建 cluster/insight，下一波使用新图版本。`graph_rebuild_interval` 可显式覆盖这个默认值。

`concurrency` 控制最大并发 episode 数，默认图更新批大小跟随并发波次；`graph_rebuild_interval` 控制多少个 episode 收齐后重建一次图，`repetitions_per_case` 就是每条 case 的可配置运行次数 `m`。

## 图更新

- 成功 turn：创建/匹配 destination、保存原始成功轨迹、创建/更新 tool-summary edge。
- 失败 turn：更新本轮实际检索的 edge；没有可定位 edge 时先挂在 source 节点，后续成功建边时再合并。
- tool summary 使用最新错误轨迹和最新正确轨迹；本边没有正确轨迹时，可使用阈值以上最相似的正确轨迹。
- cluster 变化立即触发 insight 的 `ADD/EDIT/DELETE` 更新，但不重置 tool-summary 变化计数。
- tool summary 的重大变化/矛盾立即触发 insight 更新；小变化达到 `ceil(0.6 × cluster_k)` 后触发并清零。

## 记忆注入

- 当前 milestone 的直接 tool summary 和成功轨迹置信度最高。
- 注入 top-2 相似 milestone 的 tool summary。
- 只有相似度达到 `trajectory_injection_threshold` 才注入相似节点的原始成功轨迹。
- 从 top-5 相关 milestone 检索 insight。
- 每段证据都标注来源、相似度、置信度和粒度。

## 运行

BFCL 依赖已经安装在相邻 BFCL 项目的虚拟环境中，建议使用它的 Python：

```bash
cd milestone-bfcl2

../berkeley-function-call-leaderboard/.venv/bin/python \
  -m milestone_bfcl2 validate-config --config config.example.json

../berkeley-function-call-leaderboard/.venv/bin/python \
  -m milestone_bfcl2 run --config config.example.json
```

默认配置使用：

- `agent.provider=gt`：用 BFCL ground truth 验证整个流程；
- `generator.provider=rule`：不调用外部 LLM；
- `embedding.provider=sentence_transformers`：本地使用 `all-MiniLM-L6-v2`，不调用外部 embedding API。

真实实验可把 agent 改为 `model`，把 generator/embedding 改成 `openai_compatible`，并通过相应 `api_key_env` 提供密钥。

本项目也提供了 ZJUAPI 配置模板：[config.zjuapi.gpt5mini.json](config.zjuapi.gpt5mini.json)。它使用 `gpt-4o-mini-2024-07-18` 执行 BFCL，使用可用的具体版本 `gpt-5-mini-2025-08-07` 提取 milestone、tool summary 和 insight；四个 multi-turn 类别各选择 0–49，5 路 episode 并发，每题运行 3 次，每收齐一波 5 个 episode 重建一次图。API key 只从环境变量读取，不写入配置文件。

```bash
export ZJU_API_KEY='your-key'
/home/yangj/gorilla/berkeley-function-call-leaderboard/.venv/bin/python \
  -m milestone_bfcl2 run --config config.zjuapi.gpt5mini.json
```

## 输出

每次运行目录包含：

- `config.json`
- `graph.json`
- `baseline_episode_traces.jsonl`
- `stage2_episode_traces.jsonl`
- `trajectories.jsonl`
- `graph_update_events.jsonl`
- `summary.json`
- `dashboard.html`

`dashboard.html` 是自包含、响应式页面，展示 Baseline/Stage2 对照、每个 turn 的执行与注入证据、图结构、cluster、tool-summary/insight 版本、并发批次和串行合并顺序。

## 测试

```bash
python3 -m unittest discover -s tests -v
```
