# Milestone Stage 1 实验分析与无 Ground Truth 的 Milestone 构建方案

## 范围与结论

本报告分析 `berkeley-function-call-leaderboard/milestone_stage1/artifacts/base42_50_gpt4omini_milestones_only_20260730/dashboard.html` 及其配套轨迹。实验对象为 GPT-4o-mini；Full 模式在同一题目的连续 episode 中维护 milestone 图、成功轨迹摘要及失败记录，Baseline 不使用该记忆。

仪表盘报告 Baseline 总正确率为 **25.9%**、Full 为 **83.1%**，即相差 **57.2 个百分点**。其中页面标注的“总体学习增益 +22.9 个百分点”是 Full 运行前半程（71.8%）到后半程（94.7%）的提升，不应与 Baseline-vs-Full 的差值混为一谈。

核心判断是：该方法在**重复执行同一类任务**、错误可归结为稳定的路径/参数/工具选择规则、且成功经历可压缩为明确阶段时最有效。它对依赖严格环境不变量的操作改善有限，也还没有证明能泛化到未见任务。

## 结果概览

| 题目 | Baseline | Full | 结论 |
| --- | ---: | ---: | --- |
| 42 | 3/3 | 8/10 | 未改善；Full 有轻微回退 |
| 43 | 0/3 | 9/10 | 显著改善 |
| 44 | 0/3 | 10/10 | 显著改善，但归因较弱 |
| 45 | 0/3 | 9/10 | 显著改善 |
| 46 | 1/3 | 4/10 | 仅边际改善，仍不稳定 |
| 47 | 0/3 | 9/10 | 显著改善 |
| 48 | 0/3 | 9/10 | 显著改善 |
| 49 | 0/3 | 1/2 | 有改善迹象，但 Full 数据不完整 |
| 50 | 3/3 | 10/10 | 保持正确；没有可观察的质量收益 |

注：42、46、50 在题目层面仍至少有 Full 成功 episode，所以 dashboard 的“Baseline 正确、Full 错误题目号”为“无”；这不代表逐 episode 正确率没有下降。

## 方法在哪些情形有效

### 1. 有固定阶段顺序的路径与工作目录任务

题目 43、45 的提升最能说明这一点。

- 题目 43：首个 Full episode 在读取报告时直接 `cat(annual_report.txt)`，后又使用不被接口接受的 `cat(Documents/annual_report.txt)`；后续 episode 稳定采用 `cd(Documents)` 后再 `cat(annual_report.txt)`，并完成后续消息发送。
- 题目 45：首个 Full episode 在复制文件时给出了不正确的源/目标路径组合；后续改为 `cd(ResearchDocs)`，再执行 `cp(summary_draft.docx, ultimate_draft.docx)`。

原因是此类任务的有效策略可以表达为低歧义的状态转移：**已定位资源 → 进入正确目录 → 在当前目录调用文件工具**。Milestone 图把“目前位于哪个工作状态”和“下一步的有效工具调用”绑定，降低模型每一轮重新猜测路径语义的概率。

### 2. 自然语言实体与工具参数之间存在稳定映射

题目 47 中，模型最初把用户所说的 `student record` 原样传给 `find`，没有命中真实文件 `student_record.txt`。后续 episode 能稳定使用正确文件名，并完成读取、均值和标准差计算。

这类问题通常不缺高级推理，而是需要把自然语言描述映射到环境中的规范实体。成功轨迹可作为该映射的可复用证据。

### 3. 可辨识的工具选择错误

题目 48 中，目标是更新已有工单 654321 的优先级。首轮 Full 错误地进行了登录并 `create_ticket`，新增了一张不该存在的工单；后续则稳定使用 `edit_ticket(ticket_id=654321, updates={'priority': 2})`。

这说明 milestone 对“已有资源应更新而非创建”的模式有效，前提是该资源身份、目标状态与成功操作都可从执行结果中稳定观察到。

### 4. 可重复的参数约束

题目 49 将 `logarithm` 的 precision 从错误的 5 改为 2，表现出参数模板的复用能力。但该 Full 运行只保留了两条 trace，不能据此作强结论。

## 哪些情形没有改善，以及原因

### 1. 初始策略已经正确时，记忆可能引入冗余动作

题目 42 的 Baseline 为 3/3，Full 为 8/10。Full 的第 2、3 个 episode 在已有 `Lectures` 的环境中额外调用 `mkdir('Lectures')`，创建了嵌套目录，最终造成环境状态不匹配。

这说明成功轨迹记忆不天然等价于“最小安全动作集”：当当前状态已经满足某个前置条件时，复用历史步骤仍可能造成重复副作用。系统需要显式表示“目录已存在时禁止创建”之类的 guard。

### 2. 正确性依赖严格的环境不变量时，文本 milestone 不够强

题目 46 要求删除 `Drafts` 目录及其中内容，Full 仅为 4/10。失败围绕以下问题反复出现：在子目录内删除目录、未正确处理当前工作目录、重复删除，或混用相对/绝对路径。

这里的关键不是“曾经成功删除过”，而是必须同时满足：目录已清空、当前不在该目录内、路径解析一致。若 milestone 只记录“删除了文件/目录”的叙述性事实，无法稳定施加这些前置条件，所以即使后续出现成功，也仍高度波动。

### 3. Full 的高分并不总能归因于记忆学习

题目 44 虽从 0/3 到 10/10，但 Full 的第一个 episode 已经成功。这可能反映采样、提示上下文或运行条件差异，而非由前序 milestone 学得。因此，该题应作为“Full 表现好”的证据，而不应单独作为“记忆导致学习”的因果证据。

题目 50 在 Baseline 和 Full 中都保持全对，说明对简单、稳定、一次即可正确完成的任务，记忆没有带来质量收益，却仍会产生维护与检索开销。

## 当前方案的局限

1. **跨 episode 学习，而非失败当场恢复。** Dashboard 的“失败后恢复成功率”为 0%。失败 turn 会终止 episode，成功依赖下一次完整重跑；这限制了真实在线 agent 的可用性。
2. **路由正确不等于动作正确。** Situation 出边路由准确率为 100%，但题目 42、46 仍失败，说明定位 milestone 节点后，动作生成、参数校验和副作用控制仍是独立难题。
3. **缺少负向约束与状态校验。** 成功轨迹告诉系统“曾怎样做成”，却未充分表达“哪些条件下不能这样做”。
4. **成本较高。** Full 模式引入额外输入 token、检索和图更新时间；在题目 50 这类简单任务上没有收益。
5. **评测设计不能证明泛化。** Baseline 只跑 3 次，而 Full 目标为 10 次，并允许同题累积经验；它主要评估 repeated-task adaptation，而不是未见任务上的 generalization。
6. **工件数据不完整。** 题目 49 的 Full 目录仅有两条 `episode_traces.jsonl`，缺少 `episode_metrics.csv`、`summary.json` 等；不应把它作为与完整 10-episode 结果同等强度的统计证据。

## 没有 Ground Truth 时，Milestone 从哪里来

没有 GT 时，milestone 不应被视为“标准答案的中间步骤”，而应定义为：

> 由用户目标、工具 schema 和可验证执行观察共同导出的、已确认环境事实与下一步完成条件。

GT 可以从“生成 milestone 的唯一来源”退回为仅用于离线评估。在线运行中，milestone 的证据来源可分为以下四类。

### 1. 从用户目标反推可验证子目标

先将最终请求写成后置条件，而不是预先猜测唯一动作序列。例如“把 `summary_draft.docx` 复制到 `ResearchDocs` 并命名为 `ultimate_draft.docx`”可得到：

- 源文件存在且可读；
- 目标目录存在；
- 目标文件存在；
- 目标内容或元数据与请求一致。

这些是由用户请求和工具接口语义推出的任务契约，不依赖 GT 轨迹。

### 2. 从工具调用结果中抽取状态事实

每次调用后，使用确定性 parser 或受约束的 state extractor 从“调用参数 + 工具返回值”抽取增删事实：

```json
{
  "facts_added": [
    ["file_exists", "ResearchDocs/ultimate_draft.docx"],
    ["cwd", "ResearchDocs"]
  ],
  "facts_removed": [],
  "confidence": 0.98,
  "evidence": "ls result / copy result"
}
```

只有当工具结果确认后置条件时，才将“复制完成”固化为 milestone。模型语言上的自我报告不能作为唯一证据。

### 3. 从失败结果中归纳前置条件和禁止规则

失败不应只被保存为失败轨迹，而要编译成可执行的 guard：

| 失败信号 | 可学习的约束 |
| --- | --- |
| `No such file or directory` | 当前路径/资源名假设不成立，先发现或验证资源 |
| `Not authenticated` | 敏感操作要求已认证状态 |
| `Directory not empty` | 删除目录前须清空内容 |
| 状态与预期不匹配 | 检查是否执行了多余动作或选错了资源 |

例如题目 46 应得到的不是“执行过 `rmdir(Drafts)`”，而是：`delete_directory(Drafts)` 的前置条件为“Drafts 为空且 cwd 不在 Drafts 内”。

### 4. 以探索—验证闭环建立候选 milestone

对于未知工具或未知环境，可采用如下闭环：

```text
目标与当前已知状态
  → 生成候选子目标和低风险动作
  → 执行并观察工具结果
  → 提取状态差异
  → 验证子目标是否满足
  → 将经验证的状态转移写入 milestone 图
```

候选 milestone 应带置信度和证据。仅被单次模型推断支持的内容应保持临时状态；被工具结果确认、或在独立 episode 多次复现的模式才晋升为稳定策略。对删除、发消息、支付等不可逆动作，应优先采用 dry-run、sandbox 或显式确认。

## 建议的 Milestone / Edge 数据结构

相比仅保存自然语言摘要和成功动作，建议把图边升级为“状态谓词 + 动作模板 + 前后置条件 + 证据”的结构：

```json
{
  "source_state": [
    "cwd=/",
    "file_exists=ResearchDocs/summary_draft.docx"
  ],
  "goal_predicate": [
    "file_exists=ResearchDocs/ultimate_draft.docx"
  ],
  "action_template": [
    "cd(ResearchDocs)",
    "cp(summary_draft.docx, ultimate_draft.docx)"
  ],
  "preconditions": [
    "source exists",
    "destination absent or overwrite permitted"
  ],
  "postconditions": [
    "destination exists"
  ],
  "negative_guards": [
    "do not create a new resource when the requested resource already exists",
    "do not delete the current working directory"
  ],
  "evidence": [
    {"tool_result": "...", "verified": true}
  ],
  "confidence": 0.93
}
```

执行时应先匹配 `source_state`，再校验 `preconditions` 与 `negative_guards`，调用工具后以 `postconditions` 验证。验证失败则撤销该边的置信度、记录反例，而不是把这次行为继续作为成功经验泛化。

## 建议的验证实验

1. 固定相同 episode 数和随机种子，比较 Baseline 与 Full，避免 3 次对 10 次的不可比性。
2. 单独报告首个 Full episode 与后续 episode，区分“模型本来会做”和“从经验中学会”。
3. 加入任务改写、目录/实体重命名和不同初始状态，测量跨表述、跨环境泛化。
4. 对破坏性任务加入前置条件检查，重点观察题目 42、46 一类的冗余副作用是否下降。
5. 分别消融成功边、失败 guard、状态验证和检索模块，确定性能提升的真实来源。

