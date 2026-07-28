# BFCL Multi-turn Milestone 阶段一实验流程

## 1. 实验目标

阶段一在同一个 BFCL multi-turn 测试场景上进行重复实验，验证两个问题：

1. 在每轮工具执行前向 agent 提供当前 milestone，是否能提高早期任务正确率。
2. 将成功轨迹总结为边知识并跨 episode 累积后，后续 episode 的正确率是否逐渐提高。

milestone 的粒度是 **一个 user turn 对应一个 milestone 判断**，不是每次工具调用对应一个 milestone。

任务成功与否只使用 BFCL 官方 ground truth checker 判断。Embedding 只用于 milestone 定位、导航和边更新，不作为任务成功指标。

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
  "tool_results": "BFCL role=tool 的工具返回结果",
  "available_functions": "当前轮可以使用的函数"
}
```

GT 建图阶段的 `tool_calls` 使用 BFCL ground truth；在线执行阶段则必须使用模型实际产生的工具调用。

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

- 当前用户请求；
- 当前 milestone；
- 已经完成的 milestone；
- 执行前环境状态；
- 当前可用工具；
- 与工具选择有关的限制条件。

Situation Summary 使用执行前信息生成，不能把 `state_after` 或已经观察到的成功结果泄漏到检索条件中。

### 3.2 Tool Summary

Tool Summary 描述完成该状态转移时有用的操作经验，包括：

- 应使用哪些工具；
- 推荐的工具调用顺序；
- 重要参数如何填写；
- 哪些状态必须检查；
- 容易出现的错误和注意事项。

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
- 提供当前节点上相关的历史失败经验；
- 成功轨迹可以更新边；
- 失败轨迹保存在最后确认的节点。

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

根据当前用户请求、`state_before`、已有 milestone 和可用函数生成在线 Situation Summary。

将该 Summary 与所有从 `mi` 出发的边进行 embedding 比较，选择最符合当前情景的边。

如果没有可检索边，或者最高相似度低于检索阈值，则本轮不注入 Tool Summary，模型只根据当前请求、环境信息和允许的 milestone 信息自行执行。

### 6.3 向模型注入记忆

不同模式注入不同内容：

```text
baseline:
    不注入 milestone memory

milestone_only:
    当前 milestone
    目标 milestone

full:
    当前 milestone
    目标 milestone
    检索边的 Tool Summary
    当前节点上的相关失败经验
```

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
  "tool_results": "模型实际工具返回结果",
  "available_functions": "当前轮可用函数"
}
```

online milestone 表达的是模型实际完成了什么，不能使用 GT 工具调用替代模型调用。

---

## 8. 先进行 BFCL GT 状态验证，再使用 embedding 消歧

online milestone 不再直接与固定的 `mi`、`mi+1`、`mi+2` 做阈值匹配。

新的选择顺序为：

1. 使用 BFCL 官方 `state_checker`，将模型当前真实环境状态与已经建立的各个 GT milestone 状态比较。
2. 删除所有未通过 BFCL 状态验证的节点。
3. 如果没有状态相同的节点，返回 `NO_GT_STATE_MATCH`。
4. 如果只有一个状态相同节点，直接选择该节点，不使用 embedding 阈值。
5. 如果存在多个状态相同节点，才计算 online milestone 与这些节点的 embedding，相似度最高者胜出。

```text
模型当前真实状态
    ↓
BFCL state_checker
    ↓
GT 状态相同节点集合
    ├── 0 个：NO_GT_STATE_MATCH
    ├── 1 个：直接选择
    └── 多个：embedding 最高者
```

多个 milestone 可能具有相同 BFCL 状态，例如：

- 自环前后状态没有改变；
- 不同 turn 只产生了响应，没有改变持久环境；
- stateless function 场景；
- 不同语义阶段恰好对应相同的可观察状态。

在这些情况下，embedding 只负责在 BFCL 已经认可的等价状态中进行语义消歧。Embedding 不能把 BFCL checker 判定为不同状态的节点加入候选集合。

原有的 `stay_absolute`、`next_absolute`、`skip_absolute`、`update_absolute` 和相应 margin 已从当前配置删除。现在只保留 Situation Summary 检索与边合并所需的相似度参数。

---

## 9. BFCL 官方验证与 milestone 匹配分离

每轮执行结束后分别计算两个结果：

```text
bfcl_success
    BFCL 官方 state/response checker 是否通过

milestone_match
    BFCL 状态相同的节点中最终选择了哪个节点
```

最终任务正确率只由 `bfcl_success` 决定。

milestone 匹配结果只决定：

- 图导航是否可信；
- 是否允许更新边；
- 是否记录 milestone 定位异常。

两者不能合并成同一个 `turn_success`。

---

## 10. 没有 GT 状态相同 milestone 时的处理

“没有匹配到”现在只表示：模型当前状态与所有已建立 GT milestone 状态均不相同。

此时匹配结果记为：

```text
NO_GT_STATE_MATCH
matched_node = null
```

同时保留：

- online milestone 原文；
- BFCL GT 状态比较结果；
- BFCL checker 结果；
- 实际工具调用和状态变化。

### 10.1 BFCL 成功，但 milestone 没有匹配

处理原则：

1. 本轮仍计为任务成功；
2. 不更新边，因为无法可靠确定应把经验写到哪条边；
3. 将样本记录为 `milestone_unmatched`，用于检查 GT 状态索引；
4. 实验控制器根据 BFCL 已验证的 GT turn，将当前位置同步到该轮 expected target；
5. 下一轮继续执行，不终止 episode。

这里的 GT 同步只发生在实验控制器内部，用来恢复图位置，不把 GT 工具调用或答案提供给 agent。

因为 BFCL turn validation 自身包含状态检查，这种组合正常情况下不应出现；若出现，通常表示 GT 状态索引或节点映射存在实现问题。

### 10.2 BFCL 失败，并且 milestone 没有匹配

处理原则：

1. 当前尝试验证失败，但不会立即终止整个 episode；
2. 不更新正向边；
3. 将本次失败轨迹保存在最后一个确认节点 `mi`；
4. 当前节点不前进，并继续使用此前的 `mi → target` 边；
5. 重新生成 memory prompt，使其同时包含原 Tool Summary 和刚新增的失败轨迹；
6. 保留当前环境状态和 agent 上下文，继续完成同一个 BFCL user turn；
7. 只有累计达到 BFCL 官方步数上限仍未通过时，才终止 episode。

### 10.3 BFCL 成功，但 milestone 匹配到错误节点

这也是 milestone 定位异常：

1. 本轮任务仍计为成功；
2. 不按错误匹配结果更新边；
3. 记录 `milestone_mismatch`；
4. 由实验控制器同步到 BFCL GT 对应的 expected target；
5. 下一轮继续。

### 10.4 BFCL 失败，但状态匹配到某个已有节点

这通常表示模型仍停留在某个已有 GT 状态，但没有完成当前 turn 的目标：

1. 本轮任务失败；
2. 不更新边；
3. 不移动当前确认节点；
4. 将轨迹作为失败经验保存在 `mi`。

这一步可以防止错误轨迹污染边知识。

四种情况汇总如下：

| BFCL checker | milestone 定位 | 任务指标 | 图位置 | 更新边 |
|---|---|---|---|---|
| 成功 | 正确匹配 | 成功 | 前进到 GT target | 满足更新阈值时允许 |
| 成功 | 无匹配/错误选择 | 成功 | teacher-sync 到 GT target | 不允许 |
| 失败 | 匹配到某个 GT 状态 | 当前尝试失败 | 保持最后确认节点并重试 | 不允许 |
| 失败 | `NO_GT_STATE_MATCH` | 当前尝试失败 | 保持最后确认节点并重试 | 不允许 |

---

## 11. 成功轨迹如何更新边

只有 full 模式下的轨迹才可能更新图，并且必须同时满足：

1. BFCL 官方 checker 通过；
2. milestone 正确匹配 expected target；

BFCL 状态验证已经成为硬门槛，因此不再使用原有的 `update_absolute` 和 `update_margin`。如果多个 GT 状态相同节点经 embedding 消歧后选错 expected target，则本轮仍算 BFCL 成功，但不更新边。

满足这些条件后，比较新 Situation Summary 与同 source、target 已有边的 Situation Summary。

当前情景合并阈值：

```text
situation_merge = 0.90
```

### 11.1 情景相同

如果相似度不低于 `0.90`，更新已有边的 Tool Summary：

- `KEEP`：已有经验已经足够；
- `REFINE`：修正、重写或提高已有经验的准确性；
- `ADD`：增加新的有效工具经验。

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

## 12. 失败轨迹如何保存

BFCL 验证失败时，失败轨迹保存在最后确认 milestone 节点，而不是模型预测到的节点。

例如，模型从 `m0` 出发后仍处在某个已有状态，但没有达到当前 BFCL turn 的 expected target：

```text
m0
├── 正确边：真正到达 m1 的经验
└── 失败经验：看似到达 m1、实际状态错误的操作
```

保存内容包括：

- 用户请求；
- `state_before` 和 `state_after`；
- 模型实际工具调用；
- 工具返回结果；
- online milestone；
- milestone 匹配分数；
- BFCL 失败原因。

失败保存后不会立刻结束当前 episode。系统重新构造 memory：

```text
当前确认节点 mi
    + 原有 mi → target 边的 Tool Summary
    + mi 节点上刚新增的失败轨迹
```

随后让 agent 继续同一个 user turn。模型状态和上下文保留，因此可以利用已经完成的部分工作进行纠错，而不是从头执行。

整个 turn 的模型查询次数使用累计预算，重试不会刷新预算。当前代码直接采用 BFCL 官方 `MAXIMUM_STEP_LIMIT=20` 的边界行为，即最多使用索引 `0..20` 的 21 次查询机会。达到上限仍未通过 BFCL checker 时，才把该 turn 记为最终失败并终止 episode。

`terminate_on_first_failure` 的默认值为 `true`。首次失败会结束当前 episode，并在下一轮使用已记录的失败轨迹；如需在同一 turn 内继续重试，可显式设为 `false`。

---

## 13. 重复 episode 与结果统计

对同一个 BFCL case 重复运行多个 episode，例如 20～50 次。

每个 episode 都重置 BFCL 环境，但 full 组保留图知识。

需要统计：

- episode 是否通过 BFCL；
- 每轮 BFCL 正确率；
- 滚动正确率；
- 首次失败发生在哪一轮；
- milestone 正确匹配率；
- `NO_GT_STATE_MATCH` 比例；
- milestone 错误匹配率；
- teacher-sync 次数；
- 每个 turn 的尝试次数；
- 达到 BFCL 步数上限的次数；
- 边数量；
- 平行边数量；
- `KEEP / REFINE / ADD` 次数；
- 边版本变化；
- 成功和失败轨迹数量；
- 工具调用数量；
- token 使用量；
- 推理延迟。

其中 BFCL 正确率是主要任务指标；milestone 匹配率和 `NO_GT_STATE_MATCH` 比例是导航模块指标，二者应分别报告。

---

## 14. 阶段一预期验证结果

阶段一主要检查：

1. `milestone_only` 前几个 episode 的 BFCL 正确率是否高于 baseline，验证 milestone 提示本身是否有用。
2. full 组后期 BFCL 正确率是否高于前期，验证边更新和失败经验是否有效。
3. full 是否优于 milestone-only，验证提升是否来自可学习的边知识，而不只是 milestone 文本。
4. 多个 GT 等价状态下的 milestone 消歧错误是否随着 prompt 和 embedding 改进而下降。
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
先执行 BFCL 官方 state/response 验证
    ↓
使用 state_checker 找到状态相同的 GT milestone
    ├── 一个：直接选择
    ├── 多个：用 online milestone embedding 取最高者
    └── 没有：NO_GT_STATE_MATCH
    ↓
BFCL turn 是否成功？
    ├── 成功：
    │       进入下一 turn；milestone 选对时允许更新边
    └── 失败：
            在当前节点新增失败轨迹
            保留原目标边、模型状态和上下文
            注入更新后的失败记忆并重试同一 turn
            达到 BFCL 步数上限仍失败才终止 episode
    ↓
重复 episode
    ↓
分别分析 BFCL 学习曲线和 milestone 导航指标
```
