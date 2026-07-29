# BFCL Multi-turn Milestone 项目运行指南

本文说明如何在一台新机器上安装、验证并运行阶段一实验。

## 1. 需要上传哪些文件

建议直接上传完整目录：

```text
berkeley-function-call-leaderboard/
├── bfcl_eval/                   # BFCL 官方代码、数据、后端和 checker
├── milestone_stage1/            # 本项目代码
├── scripts/
│   └── evaluate_bfcl_multi_turn.py
├── pyproject.toml
└── .env                         # 可选，不建议上传到公开仓库
```

只上传 `milestone_stage1/` 不能独立运行，因为项目会直接导入：

- BFCL 数据集；
- BFCL multi-turn backend；
- BFCL 官方 `state_checker` 和 `response_checker`；
- `scripts/evaluate_bfcl_multi_turn.py` 中的真实模型客户端。

推荐使用 Linux、WSL 或其他与 Linux 接近的 Python 环境。

## 2. 进入项目根目录

后续命令都应在 BFCL 仓库根目录执行：

```bash
cd berkeley-function-call-leaderboard
```

可用以下命令确认当前位置：

```bash
test -f pyproject.toml
test -d bfcl_eval
test -d milestone_stage1
```

三条命令均无报错即可继续。

## 3. 创建 Python 环境

### Linux、macOS 或 WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

默认 embedding 使用本地 sentence-transformers 模型；如果没有通过项目依赖安装，请执行：

```bash
python3 -m pip install sentence-transformers
```

## 4. 先运行无 API 测试

执行：

```bash
python3 -m unittest discover -s milestone_stage1/tests -v
```

预期结果类似：

```text
Ran 8 tests

OK
```

这些测试不调用真实模型 API，主要检查：

- GT milestone 图构建；
- Situation Summary 在当前节点全部出边中的检索；
- BFCL 当前 turn 验证后沿所选边导航；
- 自环节点；
- 相同情景更新边和不同情景新增平行边；
- 成功和失败轨迹先提炼候选知识，再通过 `ADD/REFINE/EDIT` 演化对应边的 Tool Summary；
- 同一个 BFCL turn 内失败后重试；
- 报告和图数据的基本结构。

## 5. 配置文件

默认示例配置位于：

```text
milestone_stage1/config.example.json
```

默认配置使用：

```text
generator.provider = openai_compatible
embedding.provider = sentence_transformers
embedding.model = all-MiniLM-L6-v2
agent.provider = gt
```

默认使用 OpenAI-compatible LLM 生成 milestone 和 Tool Summary，并使用本地
`all-MiniLM-L6-v2` 生成 384 维归一化 embedding。

结构化输出格式为：milestone、Situation Summary、轨迹知识提炼和
Tool Summary 合并均使用 JSON。Tool Summary 包含带稳定 ID 的 insight、条件化 rule
和 checklist。执行时注入检索到的完整 Tool Summary，不限制 insight、rule 或
checklist 的条数。Writer 与 Merger 的中间结果同时写入边版本和 HTML 报告。

主要参数：

```json
{
  "episodes": 30,
  "mode": "full",
  "terminate_on_first_failure": true,
  "thresholds": {
    "situation_merge": 0.9,
    "situation_retrieval": 0.0,
    "insight_dedup": 0.92,
    "checklist_dedup": 0.92,
    "rule_dedup": 0.86,
    "rule_action_dedup": 0.88
  },
  "agent": {
    "max_steps_per_turn": 20
  }
}
```

参数含义：

- `episodes`：重复运行同一 BFCL case 的次数；
- `mode`：`baseline`、`milestone_only` 或 `full`；
- `terminate_on_first_failure=true`：一次失败后立即结束当前 episode，开始下一轮；
- `situation_merge`：新成功情景与已有边情景的合并阈值；
- `situation_retrieval`：执行前检索边时的最低情景相似度；
- `insight_dedup`：每轮更新后 Insight 语义去重阈值；
- `checklist_dedup`：每轮更新后 Checklist 语义去重阈值；
- `rule_action_dedup`：Rule 的 action 语义相似度阈值；
- `rule_dedup`：Rule 完整文本的组合语义相似度阈值；
- `max_steps_per_turn`：BFCL turn 的步数设置，代码会限制在 BFCL 官方上限内。

BFCL 官方设置为 `MAXIMUM_STEP_LIMIT=20`。官方实现使用 `range(limit + 1)`，因此实际允许索引 `0..20` 的最多 21 次累计模型查询机会。失败重试不会刷新这份预算。

## 6. 使用 GT 构建 milestone 图

先创建输出目录：

```bash
mkdir -p milestone_stage1/artifacts
```

构建 `multi_turn_base_0`：

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.example.json \
  build-gt \
  --case-id multi_turn_base:multi_turn_base_0 \
  --output milestone_stage1/artifacts/base_0_graph.json
```

成功后会显示：

```text
Graph written to milestone_stage1/artifacts/base_0_graph.json
nodes=... edges=... turns=...
```

case selector 格式为：

```text
BFCL_CATEGORY:CASE_ID
```

例如：

```text
multi_turn_base:multi_turn_base_0
multi_turn_miss_func:multi_turn_miss_func_0
multi_turn_miss_param:multi_turn_miss_param_0
multi_turn_long_context:multi_turn_long_context_0
```

## 7. 使用 GT agent 验证完整流程

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.example.json \
  run \
  --graph milestone_stage1/artifacts/base_0_graph.json \
  --case-id multi_turn_base:multi_turn_base_0 \
  --episodes 3 \
  --mode full \
  --agent gt \
  --output-dir milestone_stage1/artifacts/base_0_gt_validation
```

注意：

- `--graph` 的 case 必须与 `--case-id` 相同；
- `--output-dir` 不能是已经存在的目录；
- CLI 不会覆盖旧实验目录；
- 输入 GT 图不会被原地修改，更新后的图写入输出目录。

检查图信息：

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.example.json \
  inspect \
  --graph milestone_stage1/artifacts/base_0_graph.json
```

## 8. 配置真实模型

复制一份配置：

```bash
cp milestone_stage1/config.example.json \
  milestone_stage1/config.real.json
```

将 `config.real.json` 中的 provider 改为真实模型：

```json
{
  "generator": {
    "provider": "openai_compatible",
    "model": "YOUR_MILESTONE_MODEL",
    "base_url": "https://YOUR_ENDPOINT/v1",
    "api_key_env": "OPENAI_API_KEY",
    "temperature": 0.0,
    "timeout_seconds": 120,
    "max_retries": 3
  },
  "embedding": {
    "provider": "openai_compatible",
    "model": "YOUR_EMBEDDING_MODEL",
    "base_url": "https://YOUR_ENDPOINT/v1",
    "api_key_env": "OPENAI_API_KEY",
    "timeout_seconds": 120
  },
  "agent": {
    "provider": "model",
    "model": "YOUR_AGENT_MODEL",
    "temperature": 0.001,
    "ollama_base_url": "http://127.0.0.1:11434",
    "ollama_num_ctx": 8192,
    "max_steps_per_turn": 20
  }
}
```

`dimensions` 只控制本地 `hash` embedding 的长度；使用
`openai_compatible` 或 `sentence_transformers` 时会直接采用服务返回的向量。

在仓库根目录创建 `.env`：

```env
OPENAI_API_KEY=YOUR_API_KEY
OPENAI_BASE_URL=https://YOUR_ENDPOINT/v1
```

程序启动时会读取仓库根目录的 `.env`。环境变量 `OPENAI_BASE_URL` 会覆盖配置文件中的 `base_url`。

不要将包含真实密钥的 `.env` 提交到公开仓库。

## 9. 正式构建 GT 图

正式实验的 milestone 文本和 embedding 应由真实 provider 生成，因此需要使用真实配置重新建图：

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.real.json \
  build-gt \
  --case-id multi_turn_base:multi_turn_base_0 \
  --output milestone_stage1/artifacts/base_0_real_graph.json
```

不要使用 rule/hash 构建的验证图作为正式语义实验图。

图文件会记录 embedding provider 和模型。运行时配置的 embedding provider/model 必须与建图时一致。

## 10. 运行三个实验组

三个实验组必须从同一份不可变的 GT 初始图开始。

### Baseline

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.real.json \
  run \
  --graph milestone_stage1/artifacts/base_0_real_graph.json \
  --case-id multi_turn_base:multi_turn_base_0 \
  --episodes 30 \
  --mode baseline \
  --agent model \
  --output-dir milestone_stage1/artifacts/base_0_baseline
```

### Milestone-only

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.real.json \
  run \
  --graph milestone_stage1/artifacts/base_0_real_graph.json \
  --case-id multi_turn_base:multi_turn_base_0 \
  --episodes 30 \
  --mode milestone_only \
  --agent model \
  --output-dir milestone_stage1/artifacts/base_0_milestone_only
```

### Full

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.real.json \
  run \
  --graph milestone_stage1/artifacts/base_0_real_graph.json \
  --case-id multi_turn_base:multi_turn_base_0 \
  --episodes 30 \
  --mode full \
  --agent model \
  --output-dir milestone_stage1/artifacts/base_0_full
```

不要把 `base_0_full/graph.json` 再交给 baseline 或 milestone-only，否则实验组的初始知识不一致。

## 11. 当前在线执行行为

每个 BFCL user turn 的流程为：

```text
使用 timeline target milestone 生成 pending_objective
    ↓
对当前节点的全部出边计算 Situation Summary 相似度
    ↓
选择最相似出边并取得该边 Tool Summary
    ↓
模型执行工具
    ↓
生成 online milestone，作为轨迹证据
    ↓
BFCL 校验当前 turn 自己的 state/response
    ↓
BFCL 是否成功？
    ├── 成功：沿所选边转移到 edge.target，并允许 full 组更新边
    └── 失败：
          失败轨迹关联到所选边并更新该边 Tool Summary
          保留原目标边、环境状态和模型上下文
          注入更新后的 Tool Summary 并重试同一 turn
          达到 BFCL 累计步数上限才结束 episode
```

任务成功率只使用 BFCL checker。Situation Summary 出边检索控制 Tool Summary
选择和图导航；online milestone 不再参与节点匹配。

## 12. 输出文件

每次 `run` 会生成：

```text
OUTPUT_DIR/
├── config.json
├── graph.json
├── episode_traces.jsonl
├── episode_metrics.csv
├── edge_metrics.csv
├── success_trajectories.jsonl
├── failure_trajectories.jsonl
├── summary.json
└── learning_curve.svg
```

主要文件：

- `summary.json`：总体正确率、边数量、失败数量、token 和调用统计；
- `episode_metrics.csv`：每个 episode 的结果、滚动正确率、尝试次数和步数；
- `episode_traces.jsonl`：每个 turn 的调用、匹配与 BFCL 验证详情；
- `graph.json`：实验结束后的 milestone 图和边版本；
- `failure_trajectories.jsonl`：按 source/target 边记录的失败尝试；
- `edge_metrics.csv`：每条边的支持次数、版本和成功失败统计；
- `learning_curve.svg`：十轮滚动正确率曲线。

## 13. 常见问题

### `ModuleNotFoundError: milestone_stage1`

确认当前目录是 BFCL 根目录，并执行：

```bash
python3 -m pip install -e .
```

### `OPENAI_API_KEY is not set`

确认 `.env` 位于：

```text
berkeley-function-call-leaderboard/.env
```

或者在当前终端设置：

```bash
export OPENAI_API_KEY=YOUR_API_KEY
export OPENAI_BASE_URL=https://YOUR_ENDPOINT/v1
```

### `Embedding dimensions do not match`

建图与运行使用了不同 embedding 模型或维数。必须：

1. 使用同一个 embedding provider；
2. 使用同一个 embedding model；
3. 如果使用 `hash` provider，确保 `dimensions` 相同；
4. 更换模型后重新执行 `build-gt`。

### 输出目录已经存在

CLI 为防止覆盖实验结果，会拒绝已有目录。更换名称：

```bash
--output-dir milestone_stage1/artifacts/base_0_full_run2
```

### 为什么失败后没有立即结束

`terminate_on_first_failure` 默认是 `true`。失败轨迹会更新本轮所选边的 Tool Summary，
然后立即结束当前 episode；下一轮检索到该边时会使用演化后的摘要。

如果需要在同一 BFCL turn 内继续重试，可以在配置中显式设置：

```json
{
  "terminate_on_first_failure": false
}
```

### 为什么已经 BFCL 成功却没有更新边

任务成功和图更新是两个条件：

```text
任务成功 = BFCL checker 通过

允许更新边 =
    BFCL checker 通过
    且已通过 Situation Summary 确定所选出边
```

如果没有边通过检索阈值，本轮不注入 Tool Summary；BFCL 成功后使用不可变
timeline target 作为导航 fallback，并可据此创建或更新对应情景边。

## 14. 推荐的正式实验顺序

```text
安装环境
    ↓
运行 unittest
    ↓
配置真实 milestone/embedding/agent 模型
    ↓
使用真实配置 build-gt
    ↓
保存不可变 GT 初始图
    ↓
分别运行 baseline、milestone-only、full
    ↓
比较 summary.json、episode_metrics.csv 和 learning_curve.svg
    ↓
检查 failure_trajectories 和 edge 版本，解释学习曲线变化
```
