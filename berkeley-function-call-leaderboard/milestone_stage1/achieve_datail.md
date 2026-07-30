# BFCL Multi-turn Milestone 阶段一实验流程

## 1. 实验目标

阶段一在同一个 BFCL multi-turn 测试场景上进行重复实验，验证两个问题：

1. 在每轮工具执行前向 agent 提供当前 milestone，是否能提高早期任务正确率。
2. 将成功轨迹总结为边知识并跨 episode 累积后，后续 episode 的正确率是否逐渐提高。

milestone 的粒度是 **一次完整 turn 执行尝试对应一个 milestone 判断**，不是每次工具调用对应一个 milestone；同一 turn 失败后重试时会为新尝试重新生成。

任务成功与否只使用 BFCL 官方 ground truth checker 判断。Embedding 用于
Situation Summary 出边检索和边合并，不作为任务成功指标。

---

## 2. 使用 BFCL GT 建立初始 milestone 图

首先选择一个 BFCL multi-turn case，重放该场景的官方 ground truth。

初始环境状态建立为 `m0`。此后每执行完一个 user turn，生成一次 turn-level milestone。

生成 milestone 时使用：

```json
{
  "current_query": "当前轮用户请求",
  "previous_milestones": ["此前已经生成的 milestone"],
  "state_before": "当前轮执行前的 BFCL state_info",
  "state_after": "当前轮执行后的 BFCL state_info",
  "tool_calls": "BFCL ground_truth 中的工具调用",
  "tool_results": "BFCL role=tool 的工具返回结果"
}
```

GT 建图阶段的 `tool_calls` 使用 BFCL ground truth；在线执行阶段则必须使用模型实际产生的工具调用。

有新进展时输出固定 JSON：

```json
{
  "stage": "简短的 snake_case 阶段名",
  "progress": ["此前已完成且仍有效的前提，以及本轮新完成或确认的进展"],
  "current_state": ["执行后的当前环境状态"]
}
```

如果本轮产生了新的关键状态，则建立新 milestone 节点：

```text
m0 → m1 → m2
```

如果本轮没有产生新的关键状态，milestone generator 输出：

```text
NO_NEW_MILESTONE
```

图中将其表示为当前节点的自环：

```text
m2 → m2
```

因此，一条完整的 GT milestone 路径可能为：

```text
m0 → m1 → m2 → m2 → m3 → m4
                ↑
          NO_NEW_MILESTONE
```

---

## 3. 为 milestone 转移建立边知识

每条 GT 转移边至少包含：

```json
{
  "source": "m_i",
  "target": "m_j",
  "situation_summary": "什么情况下应执行这条转移",
  "tool_summary": "应如何选择、组织和调用工具"
}
```

### 3.1 Situation Summary

Situation Summary 描述走这条边之前的情景，包括：

- `user_goal`：当前 turn 的具体目标；
- `current_stage`：执行前所处的宏观阶段；
- `current_environment`：与当前 turn 有关的已确认环境事实；
- `pending_objective`：这条边需要立即完成的目标；
- `constraints`：当前 turn 的显式要求与限制；
- `available_tools`：与完成该目标有关的工具及其简短能力。

生成 Prompt 额外接收 `target_milestone`，并主要根据它生成
`pending_objective`；`target_milestone` 本身不出现在 Situation Summary
输出中。其余内容来自已有 Situation Summary、历史 milestone、
`state_before`、对话历史、当前用户请求和可用函数，不能使用
`state_after`、tool results 或已经观察到的成功结果。

### 3.2 Tool Summary

Tool Summary 描述完成该状态转移时有用的操作经验，包括：

- `key_insights`：跨工具和执行顺序复用的高层决策原则；
- `rules`：包含适用条件、具体操作指导和因果原因的规则；
- `checklist`：完成状态转移前必须确认的可观察条件。

### 3.3 平行边

同一对 source、target 节点之间允许存在多条边：

```text
m1 -- 情景A + 工具经验A --> m2
m1 -- 情景B + 工具经验B --> m2
```

即使起点和终点相同，只要 Situation Summary 的语义不同，就新增一条平行边。

---

## 4. 建立三个独立实验组

三个实验组都必须从同一份不可变的 GT 初始图副本开始：

### 4.1 Baseline

- 不向模型提供 milestone；
- 不向模型提供 Tool Summary；
- 不使用失败经验；
- 不更新图。

### 4.2 Milestone-only

- 向模型提供当前 milestone；
- 可以提供目标 milestone；
- 不提供边上的 Tool Summary；
- 不更新图。

### 4.3 Full

- 提供当前 milestone；
- 检索并提供匹配边的 Tool Summary；
- 成功轨迹可以通过 `ADD/REFINE/EDIT` 更新边；
- 失败轨迹关联到所选边，并将可复用的避免失败知识写入 Tool Summary。

三个实验组必须使用不同的输出目录。不能把 full 实验已经更新过的图交给 baseline 或 milestone-only。

---

## 5. 每个 episode 的初始化

每个 episode 开始时：

1. 将 BFCL 环境重置到该 case 的初始状态；
2. 清空模型的对话历史；
3. 将当前位置设为 `m0`；
4. 保留 full 组在以前 episode 中积累的边知识和失败经验。

这样，每个 episode 解决的是同一个 BFCL 场景，但 full 组可以跨 episode 学习。

---

## 6. 每个 user turn 的在线执行流程

### 6.1 确定当前图位置

实验控制器维护最后一个已经确认的 milestone 节点 `mi`。

“已经确认”表示：

- 对应 BFCL turn 已通过官方 checker；或者
- 初始位置为 `m0`。

不能仅凭模型生成的 milestone 文本就认定环境已经到达新节点。

### 6.2 检索当前情景对应的边

根据当前用户请求、`state_before`、已有 milestone、当前 turn 的
`target_milestone` 和可用函数生成在线 Situation Summary。

当前 BFCL 实验从不可变 timeline 的目标节点取得该
`target_milestone`。因此这里评估的是“已知目标状态时，从当前节点的
全部出边中检索最合适的执行情景”，不是未知目标条件下的纯预测。

将该 Summary 与所有从 `mi` 出发的边进行 embedding 比较，选择最符合当前情景的边。

如果没有可检索边，或者最高相似度低于检索阈值，则本轮不注入 Tool Summary，模型只根据当前请求、环境信息和允许的 milestone 信息自行执行。

### 6.3 向模型注入记忆

不同模式注入不同内容：

```text
baseline:
    不注入 milestone memory

milestone_only:
    当前 milestone

full:
    当前 milestone
    检索边的 Tool Summary
```

`target_milestone` 只作为 Situation Summary prompt 的输入，用来生成
`pending_objective`；它不直接注入执行 agent，也不出现在 Situation Summary 输出中。

失败经验不会以原始轨迹单独注入。Writer 只根据失败轨迹、失败原因、工具结果、
状态变化、验证证据以及 source/target milestone 自行定位 Breakpoint，并提炼
correction rule、insight 和 checklist；Writer 不接收同 turn 的 GT 成功轨迹。
Merger 再结合全图 Tool Summary 生成 `ADD/REFINE/EDIT`，通过更新后的摘要注入。

### 6.4 模型执行工具

模型完成当前整个 user turn，过程中可以进行一次或多次工具调用。

需要保存：

- 模型原始响应；
- 模型实际工具调用；
- 工具实际返回结果；
- 执行前后的 BFCL 环境状态；
- token 使用量；
- 调用延迟。

---

## 7. 生成 online milestone

本轮工具执行结束后，使用以下信息生成 online milestone：

```json
{
  "current_query": "当前轮用户请求",
  "previous_milestones": ["此前已经确认的 milestone"],
  "state_before": "模型执行前的 BFCL 状态",
  "state_after": "模型实际执行后的 BFCL 状态",
  "tool_calls": "模型实际工具调用",
  "tool_results": "模型实际工具返回结果"
}
```

online milestone 使用与 GT milestone 相同的三字段 JSON（`stage`、
`progress`、`current_state`）。它表达模型实际完成了
什么，不能使用 GT 工具调用替代模型调用。

---

## 8. Situation Summary 选边，边决定导航

在线执行不再使用 online milestone 与全图节点做 embedding 匹配。新的顺序为：

1. 执行前生成 Situation Summary。
2. 只在当前 `current_node` 的全部出边中计算 Situation Summary cosine。
3. 选择相似度最高且达到 `situation_retrieval` 阈值的边。
4. 将该边的 Tool Summary 注入 agent。
5. agent 执行当前 BFCL turn。
6. BFCL 使用当前 `turn_index` 自己的 state/response checker 验证。
7. 验证成功后沿所选边转移到 `edge.target`。

```text
current_node 的全部出边
    ↓ Situation Summary cosine
最相似 edge
    ↓
edge.tool_summary → agent
    ↓
执行并验证当前 BFCL turn
    ├── 成功：current_node = edge.target
    └── 失败：保持 current_node
```

online milestone 仍然在执行后生成，但只作为成功/失败轨迹的语义证据和日志，
不再控制节点选择、BFCL 状态校验或图导航。

---

## 9. BFCL 官方验证与边导航分离

每轮分别保留：

```text
bfcl_success
    当前 BFCL turn 的 state/response checker 是否通过

edge_selection
    当前情景从 current_node 的所有出边中选择了哪一条
```

最终任务正确率只由 `bfcl_success` 决定。边选择决定本轮注入的 Tool Summary、
成功后转移到哪个 milestone，以及成功经验更新到哪一对 source/target。

---

## 10. 无边和失败时的处理

如果没有出边或最高相似度低于检索阈值，本轮不注入 Tool Summary。为了让不完整图
仍可运行，BFCL 验证成功后使用不可变 GT timeline 的 target 作为导航 fallback。

如果 BFCL 验证失败：

1. 不移动当前节点；
2. 将失败轨迹关联到本轮选择的 `source → transition_target` 边；
3. 根据失败原因和可观察证据更新该边的 Tool Summary；
4. 配置允许时，保留当前环境和上下文并重试同一个 BFCL turn。

如果所选边的 target 与 timeline expected target 不同，本轮 BFCL 结果仍只反映当前
turn 是否完成；导航会忠实地沿所选边前进，下一 turn 的 source guard 会暴露错误路由。

| BFCL checker | 出边检索 | 图位置 | 更新边 |
|---|---|---|---|
| 成功 | 选中边 | 转移到 `edge.target` | full 模式允许 |
| 成功 | 无边 | fallback 到 timeline target | full 模式允许创建/更新 |
| 失败 | 选中边或 fallback target | 保持当前节点 | 更新边的失败知识 |

---

## 11. 轨迹如何更新边

只有 full 模式下的轨迹才会演化边知识。

成功轨迹和失败轨迹都使用已选择的 `transition_target`；没有检索到边时使用
timeline fallback target。

满足这些条件后，比较新 Situation Summary 与同 source、target 已有边的 Situation Summary。

当前情景合并阈值：

```text
situation_merge = 0.90
```

### 11.1 情景相同

如果相似度不低于 `0.90`，更新已有边的 Tool Summary：

- `ADD`：增加新的可复用 insight 或 rule，并分配各自稳定的 ID；
- `REFINE`：保留正确核心，对已有 insight 或 rule 补充条件、操作约束或原因；
- `EDIT`：修正错误、冲突、不安全或具有误导性的已有 insight 或 rule；
- 空 operations：已有知识不需要改变；LLM 不返回重写后的 Tool Summary。

更新拆成两次模型调用。Writer 先输出：

```json
{
  "analysis": "...",
  "insights": ["..."],
  "rules": [
    {
      "condition": "...",
      "action": "...",
      "reason": "..."
    }
  ],
  "checklist": ["..."]
}
```

Merger 的 system context 包含全图 Tool Summary，并只允许修改标记的目标边；
其 JSON 只输出 insight operations、rule operations 和 checklist operations，
最终 Tool Summary 由本地代码确定性应用这些操作后生成。
运行时注入完整 Tool Summary，不限制各区块的条数。每轮应用完成后，本地代码
使用配置的 embedding 对 Insight、Checklist 和 Rule 分别执行 cosine 语义去重；
Rule 在 action 相似度不低于 `0.88` 且完整规则文本相似度不低于 `0.86` 时视为
重复，不再把 condition 或 reason 作为单独硬门槛。重复项中优先保留操作步骤更
完整、参数更具体且适用条件更明确的规则；完整度相同才保留较小的稳定 ID。
阶段一的 analysis 与阶段二操作均保存在边版本中。

同时记录：

- support 次数；
- 更新操作；
- Tool Summary 版本历史；
- 来源 episode 和 turn。

### 11.2 情景不同

如果相似度低于 `0.90`，新增一条平行边，并保存独立的：

- Situation Summary；
- Tool Summary；
- embedding；
- 支持次数和版本记录。

---

## 12. 失败轨迹如何保存和学习

BFCL 验证失败时，失败轨迹记录明确的 `source_node` 和
`target_node=transition_target`，并保存到图的全局 `failed_trajectories`。
其 ID 同时挂到对应边的 `failure_trajectory_ids`。

例如，模型从 `m0` 出发后仍处在某个已有状态，但没有达到当前 BFCL turn 的 expected target：

```text
m0
└── 目标边 m0 → m1
    ├── 成功轨迹 ID
    ├── 失败轨迹 ID
    └── 由正反证据共同演化的 Tool Summary
```

保存内容包括：

- 用户请求；
- `state_before` 和 `state_after`；
- 模型实际工具调用；
- 工具返回结果；
- online milestone；
- Situation 出边检索分数；
- BFCL 失败原因。

当配置允许同 turn 重试时，系统重新构造 memory：

```text
当前确认节点 mi
    + 已吸收失败经验的 mi → transition_target Tool Summary
```

随后让 agent 继续同一个 user turn。模型状态和上下文保留，因此可以利用已经完成的部分工作进行纠错，而不是从头执行。

整个 turn 的模型查询次数使用累计预算，重试不会刷新预算。当前代码直接采用 BFCL 官方 `MAXIMUM_STEP_LIMIT=20` 的边界行为，即最多使用索引 `0..20` 的 21 次查询机会。达到上限仍未通过 BFCL checker 时，才把该 turn 记为最终失败并终止 episode。

`terminate_on_first_failure` 的默认值为 `true`。首次失败会先完成边级
Tool Summary 更新，再结束当前 episode；如需在同一 turn 内立即使用更新后的摘要
继续重试，可显式设为 `false`。

---

## 13. 重复 episode 与结果统计

对同一个 BFCL case 重复运行多个 episode，例如 20～50 次。

每个 episode 都重置 BFCL 环境，但 full 组保留图知识。

需要统计：

- episode 是否通过 BFCL；
- 每轮 BFCL 正确率；
- 滚动正确率；
- 首次失败发生在哪一轮；
- Situation 出边路由与 timeline target 的一致率；
- 无可检索边的比例；
- 错误出边路由次数；
- 每个 turn 的尝试次数；
- 达到 BFCL 步数上限的次数；
- 边数量；
- 平行边数量；
- `KEEP / ADD / REFINE / EDIT` 次数；
- 边版本变化；
- 成功和失败轨迹数量；
- 工具调用数量；
- token 使用量；
- 推理延迟。

其中 BFCL 正确率是主要任务指标；Situation 出边路由一致率是导航模块指标，
二者应分别报告。

---

## 14. 阶段一预期验证结果

阶段一主要检查：

1. `milestone_only` 前几个 episode 的 BFCL 正确率是否高于 baseline，验证 milestone 提示本身是否有用。
2. full 组后期 BFCL 正确率是否高于前期，验证边更新和失败经验是否有效。
3. full 是否优于 milestone-only，验证提升是否来自可学习的边知识，而不只是 milestone 文本。
4. 多条出边下的 Situation 路由错误是否随着 prompt 和 embedding 改进而下降。
5. 错误但语义相似的轨迹是否都被 BFCL checker 阻止，避免错误边知识自我强化。

不能预设“前十轮一定低、后面一定高”。正确做法是运行固定数量 episode 后，根据学习曲线和置信区间验证这一假设。

---

## 15. 总体流程

```text
BFCL GT 回放
    ↓
建立 turn-level milestone 节点
    ↓
生成 GT Situation Summary 和 Tool Summary
    ↓
得到三个实验组共享的初始图
    ↓
重置环境，开始一个 episode
    ↓
根据当前 mi 和执行前情景检索边
    ↓
按实验模式向 agent 注入 milestone/边知识/失败经验
    ↓
agent 执行当前 user turn
    ↓
生成 online milestone，仅保存为轨迹证据
    ↓
执行当前 BFCL turn 的官方 state/response validation
    ↓
BFCL turn 是否成功？
    ├── 成功：
    │       沿检索边转移到 edge.target
    │       full 模式允许更新该 source/target 的边知识
    └── 失败：
            将失败轨迹写入所选边并演化 Tool Summary
            保留原目标边、模型状态和上下文
            注入更新后的 Tool Summary 并重试同一 turn
            达到 BFCL 步数上限仍失败才终止 episode
    ↓
重复 episode
    ↓
分别分析 BFCL 学习曲线和 milestone 导航指标
```
