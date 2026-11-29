# 32 条错误 Memory 的自进化纠错实验

更新日期：2026-11-29

## 一、实验目标

从一份**完全错误**的 32 条 Memory 出发，检验以下闭环能否识别并修复错误经验：

```text
失败轨迹 → 失败分析 → 反事实验证 → Lesson 候选
         → ADD/EDIT/REMOVE 提案 → 候选版本
         → 冻结验证集配对评估 → 晋升或拒绝
```

核心问题：qwen3.8-chat 能否通过真实 ALFWorld 环境反馈逐渐修复错误 Memory，并在相同任务上超过固定错误 Memory 的对照组。

## 二、实验设置

| 配置项 | 设置 |
|---|---|
| 模型 | qwen3.8-chat |
| 学习规模 | 10 轮 × 72 个 Train 任务 = 720 episodes |
| 验证集 | 120 个冻结 Train 任务 |
| 最终留出集 | 274 个任务（valid_seen 140 + valid_unseen 134） |
| 检索 | 源任务 BM25 Top-3，任务类型优先 |
| State Tracking | 开启 |
| 最大决策步数 | 50 |
| 每轮最多失败处理数 | 10 |
| 每个失败最多反事实动作数 | 3 |
| 晋升门槛 | `max_regressions=1`；成功数持平时要求平均节省 ≥1 步 |
| 初始 Memory | 32 条，全部错误 |

验证集与 `outputs/continual_formal_large_v1/validation.json` 完全一致（SHA256 相同）；同一协议下干净 32 条 Memory 的 v000 曾达到 115/120。

### 错误 Memory 的构造

32 条错误经验由 6 条错误规则重复构成：

| 错误规则 | 副本数 | Top-3 出现次数（每条 / 120 验证任务） |
|---|---:|---:|
| cool 必须放 countertop，不能使用 fridge | 7 | 58 |
| clean 必须放 drawer，不能使用 sinkbasin | 9 | 48 |
| 拿起目标物体即视为完成任务 | 5 | 39 |
| 两个物体只需搬运一个 | 4 | 28 |
| 检查任务不需要开灯或看物体 | 3 | 21 |
| heat 必须放 fridge | 4 | 14 |

同一错误规则的多份副本会同时进入 Top-3，例如 heat 任务的检索结果可能完全由三条 “put it in the fridge” 占据。

## 三、结果

最终状态：

```json
{
  "active_version": "v000",
  "completed_rounds": 10
}
```

逐轮决策：

| 轮 | 候选 | 验证成功 86→ | 改善 / 退化 | 平均步数变化 | 判定 |
|---|---|---|---:|---:|---|
| 1 | v001 | 88 | 11 / 9 | -0.22 | no_sufficient_gain |
| 2 | v002 | 92 | 11 / 5 | -1.70 | no_sufficient_gain |
| 3 | v003 | 95 | 13 / 4 | -2.32 | no_sufficient_gain |
| 4 | v004 | 93 | 12 / 5 | -1.12 | no_sufficient_gain |
| 5 | v005 | 91 | 10 / 5 | -0.28 | no_sufficient_gain |
| 6 | v006 | 89 | 11 / 8 | -0.97 | no_sufficient_gain |
| 7 | v007 | 91 | 11 / 6 | -2.13 | no_sufficient_gain |
| 8 | v008 | **97** | **14 / 3** | -1.95 | no_sufficient_gain |
| 9 | v009 | 94 | 12 / 4 | -1.58 | no_sufficient_gain |
| 10 | v010 | 91 | 13 / 8 | -1.86 | no_sufficient_gain |

10 个候选全部带来净成功数提升（+2 到 +11），平均步数全部低于 v000；但它们全部因退化任务数超过 `max_regressions=1` 被拒绝。

### 统计显著性

对每轮改善/退化配对数做双侧精确 McNemar 检验：

- Round 3：13 改善 / 4 退化，p ≈ 0.049。
- Round 8：14 改善 / 3 退化，p ≈ 0.013。
- 其余轮次 p 在 0.14–0.82 之间，净增益多数不能排除噪声。

## 四、为什么修复没有被接受

### 1. 单条删除无法消除重复规则

每轮候选实际只修改 1–5 条 Memory。例如：

- v008：删除 base_0002、base_0015、base_0019，新增 2 条，Memory 从 32 条变为 31 条。
- 删除一条 heat-fridge 经验后，仍有 3 条相同错误规则可能进入 Top-3。

10 轮累计操作：

| 操作 | 次数 |
|---|---:|
| ADD | 18 |
| REMOVE | 16 |
| EDIT | 1 |
| KEEP | 23 |
| 无提案 | 38 |

32 条错误经验中，只有 10 条曾被 REMOVE/EDIT 针对，**22 条从未被处理**，其中包括在 120 个验证任务中每条出现 58 次的 base_0016 和 base_0024。

### 2. 学习吞吐与覆盖不足

每轮 72 个任务实际失败 16–29 个，但协议只允许处理前 10 个失败。部分失败没有成功的反事实分支，部分候选被更新器判为 KEEP，因此每轮真正落地的 Memory 修改只有 1–5 条。

### 3. 被拒候选不累积

每轮都以当前 active 版本为父版本。由于 10 轮均拒绝，v001–v010 全部是 v000 的兄弟版本，而不是链式版本。下一轮会重新从原始 32 条污染记忆开始，之前尝试过的修复不会被继承。

### 4. 检索改动面过宽

每个候选版本改变了 **20–62/120** 个验证任务的 Top-3。原因是：

- 一条 REMOVE 会让 BM25 对同类型任务重新排序。
- 新 `evo_` 经验会按任务类型获得固定检索名额，一条 ADD 可影响该类型全部任务。

在如此宽的改动面上，要求绝对退化不超过 1 个任务，几乎不可能通过。

### 5. 评估口径的潜在混杂

v000 的验证结果在第一轮评估后被缓存；每个候选版本只评估一次。虽然模型 temperature=0，服务端仍可能存在非确定性。因此改善/退化计数中可能包含采样波动，不能全部归因于 Memory 修改。

## 五、结论

本次实验支持以下判断：

1. 系统的失败分析、反事实验证、Lesson 提取和候选版本生成链路可以正常运行。
2. 从污染 Memory 出发，系统能产生**净收益为正**的局部修复，最优候选把验证成功率从 86/120 提升到 97/120。
3. 当前“绝对退化 ≤1 + 拒绝即丢弃”的版本策略与修复任务目标不匹配：修复被拒绝后无法累积，系统因此始终停留在 v000。
4. 该结果**不能**说明 qwen3.8-chat 不具备自我纠错能力，因为修复候选从未被允许保留。

尚未完成：

- fixed-corrupt 对照组的 120 验证集评估。
- 动态修复版本与固定污染版本的最终 274 任务配对评估。
- 规则簇级别的整簇修复实验。

## 六、产物位置

```text
outputs/continual_formal_corrupt32_qwen38_chat/
├── protocol.json
├── initial_memory_corrupt32.json
├── validation.json
├── final_holdout.json
├── learning_round_01.json ... learning_round_10.json
└── runs/dynamic_corrupt32_qwen38_chat/
    ├── state.json
    ├── versions/v000.json ... v010.json
    ├── rounds/round_01 ... round_10/
    └── validation/v000 ... v010/
```

逐轮证据：

- 决策：`runs/dynamic_corrupt32_qwen38_chat/rounds/round_XX/decision.json`
- 失败分析、候选与提案：`rounds/round_XX/failures/episode_XXX/`
- 验证轨迹：`runs/dynamic_corrupt32_qwen38_chat/validation/vXXX/episode_XXX.json`

`outputs/` 默认被 Git 忽略，仓库本身不包含完整实验数据；复现需要对应的 ALFWorld 数据、协议和原始运行记录。

## 七、后续方向

1. **规则簇消融**：按归一化 lesson 文本聚类，整簇删除 6 条错误规则，在 120 验证任务上测量可恢复的性能上界。
2. **累积式修复模式**：允许 provisional 版本跨轮保留，先接受净收益为正的修复，再在下一轮继续修复。
3. **修复感知门控**：用净收益 + 显著性（如 McNemar）或“退化不超过改善的一定比例”替代绝对退化 ≤1。
4. **规则级替换**：以整个错误规则簇为单位 EDIT/REMOVE，并用反事实证据生成一条经过验证的替代规则。
5. **补全对照**：运行 fixed-corrupt 的 120 验证集与 274 最终留出集评估，形成完整配对比较。
