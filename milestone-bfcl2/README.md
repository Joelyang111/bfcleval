# Milestone BFCL2

这是按 `milestone-stage2` 说明重新设计的独立实现。Stage 1 不是本项目的代码骨架；仅复用它已经验证过的 BFCL case/session 和模型调用适配层。图结构、逐 turn 在线建图、检索、cluster、insight、并发调度和报告均由本项目重新实现。

## 官方 BFCL 计分对齐

Stage 2 不再使用 Stage 1 的自定义 `validate_turn` 计分。每个 episode 先生成
完整调用轨迹，再直接交给上游
`bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker` 重放评分；
`summary.json` 和 dashboard 中的正确率只使用这个最终 verdict。

逐 turn 的图诊断同样调用该官方 checker 重放当前前缀，不会额外加入空 GT turn、
函数缺失或参数缺失的自定义判错规则。即使中间前缀失败，Stage 2 仍会继续生成后续
turn；只有 BFCL 意义上的 force termination（步数耗尽、请求失败等）才会提前结束并
使该 entry 失败。`terminate_episode_on_failure` 为读取历史配置而保留，不再改变评分流程。

## 核心语义

- milestone 表示一个 turn 边界上的 `env + next query + confirmed progress`。
- milestone 身份匹配使用严格阈值（默认 `0.98`）；只有结构化内容相同或 embedding 基本相同才复用节点。普通相似只用于 cluster、相关记忆与 insight，不会合并 milestone。
- source 是当前 turn 执行前的边界。
- destination 是执行后的环境、下一 turn query 和新确认进度；最后一轮使用 `<END_OF_TASK>` 并设置 `terminal=true`。
- tool summary 是 source → destination 的有向边知识；失败尚未产生 destination 时，终点允许暂为 `null`。
- success trajectory 保存两个 milestone 之间的原始正确轨迹；失败轨迹默认只保留最近 2 条。
- 每个 milestone 的 cluster 最多包含 5 个节点（包括自身），成员还必须超过相似度阈值。
- insight 是 cluster 中 tool-summary edge 和轨迹支持的高层规则，并记录明确的 support edge。

## Episode 级并发与在线建图

每个 repetition 形成一个批次：

1. 每个 turn 执行前先在共享图中严格匹配并创建/保留 source milestone，再读取一个一致的最新图快照用于检索。
2. 成功 turn 一结束就创建/保留 destination、边和成功轨迹；失败 turn 一结束就把失败轨迹挂到已有成功边，或创建 `source → null` 边。
3. 同一并发波次中，后续开始的 turn 能看到已经在线提交的节点、边和原始成功轨迹；Tool Summary、cluster 和 Insight 在本波结束后统一更新。
4. 一波收齐后，以 source milestone 为单位并行提取 Tool Summary，再并行计算 cluster 和提取 Insight，最终按 id 写入派生结果。
5. 默认每一波并发 episode 形成一个小批次；例如并发为 5，就每收齐 5 个 episode 后完成一次派生更新，下一波使用完整的新图版本。`graph_rebuild_interval` 可显式覆盖这个默认值。

`concurrency` 控制最大并发 episode 数，默认图更新批大小跟随并发波次；`graph_rebuild_interval` 控制多少个 episode 收齐后重建一次图，`repetitions_per_case` 就是每条 case 的可配置运行次数 `m`。

## 图更新

- 成功 turn：创建/匹配 destination、保存原始成功轨迹、创建/更新 tool-summary edge。
- 失败 turn：如果 source 已有带成功轨迹的边，失败轨迹直接挂到该边；否则立即创建/复用 `source → null` Tool Summary edge。后续成功时在同一条边上设置 destination。
- 基础节点、边和轨迹逐 turn 在线写入；Tool Summary 在一波结束后按 source 并行更新。
- 一个 source 通常只有一条出边；少数多出边场景会同步所有出边的成功/失败轨迹、Tool Summary 版本和 Insight support，保证完全一致。
- Tool Summary 使用结构化的 `key_insights`、`rules` 和
  `checklist`。每次批末更新保持
  `trajectory writer → merger → verifier → change assessment` 流水线。
- writer 分别处理本边最近 2 条成功轨迹和最近 1 条失败轨迹；本边没有
  成功轨迹时，改用超过 `tool_summary_injection_threshold` 的最多 2 条
  相似成功轨迹。各 writer 输出去重汇总后，再进入一次 merger。
- cluster 变化立即触发 insight 的 `ADD/EDIT/DELETE` 更新，但不重置 tool-summary 变化计数。
- tool summary 的重大变化/矛盾立即触发 insight 更新；小变化达到 `ceil(0.6 × cluster_k)` 后触发并清零。

## 记忆注入

- 当前 milestone 的直接 Tool Summary 和成功轨迹置信度最高。Tool
  Summary 以结构化 JSON 注入：`key_insights` 用于决策，`rules`
  按 condition/action/reason 判断适用性，`checklist` 用于确认完成状态。
- Tool Summary 使用独立的 `tool_summary_injection_threshold`（默认 `0.85`），只从超过该阈值的 top-2 相似 milestone 注入。
- 相似成功轨迹按相似度从高到低扫描：遇到没有成功轨迹的 milestone 会继续向下查找，直到收集 2 条去重轨迹，或相似度低于 `trajectory_injection_threshold`（默认 `0.90`）时停止。
- 从 top-5 相似 milestone 反向查询 cluster membership：凡是 owner cluster 包含这些 milestone 的 Insight 都会被注入，并按 Insight ID 去重；不再只取“相似 milestone 自己拥有的 Insight”。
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
- `embedding.provider=sentence_transformers`、`model=all-MiniLM-L6-v2`：默认使用本地 MiniLM（384 维、归一化向量）。

真实实验可把 agent/generator 改成相应的模型 provider；embedding 默认保持本地 MiniLM，也可显式改成 `openai_compatible` 并通过 `api_key_env` 提供密钥。

本项目也提供了 ZJUAPI 配置模板：[config.zjuapi.gpt5mini.json](config.zjuapi.gpt5mini.json)。它使用 `gpt-4o-mini-2024-07-18` 执行 BFCL，使用可用的具体版本 `gpt-5-mini-2025-08-07` 提取 milestone、tool summary 和 insight，并用本地 `all-MiniLM-L6-v2` 生成 embedding；四个 multi-turn 类别各选择 0–49，5 路 episode 并发，每题运行 3 次，每收齐一波 5 个 episode 重建一次图。API key 只从环境变量读取，不写入配置文件。

```bash
export ZJU_API_KEY='your-key'
../berkeley-function-call-leaderboard/.venv/bin/python \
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

`dashboard.html` 是自包含、响应式页面，展示 Baseline/Stage2 对照、每个 turn 的执行与注入证据、图结构、cluster、tool-summary/insight 版本，以及在线建图和批末派生更新结果。

## 测试

```bash
python3 -m unittest discover -s tests -v
```
