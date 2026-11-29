# 32 条错误 Memory 的累积式自愈闭环设计

- 日期：2026-11-29
- 状态：已确认，待实现
- 范围：仅针对 `outputs/continual_formal_corrupt32_qwen38_chat` 这一实验代际
- 目标：打通“错误 Memory 自愈闭环”，为通用 LLM Agent 自进化系统提供可验证的修复机制

## 1. 背景与问题

现有 corrupt32 实验（qwen3.8-chat，10 轮 × 72 任务，120 验证任务）暴露了两个明确问题：

1. **修复粒度不足**：32 条错误 Memory 是 6 条错误规则的重复副本，多个副本占满 BM25 Top-3；每轮只删除/修改 1–5 条，无法消除整条错误规则。
2. **修复无法累积**：10 个候选都带来净成功提升（86/120 → 88–97/120），但全部因 `regressed > max_regressions=1` 被拒；被拒候选不保留，下一轮仍从 v000 开始。

本设计只解决这两个问题，不改变模型、环境、检索方式或已有冻结实验。

## 2. 目标与验收标准

### 2.1 目标

在 corrupt32 实验代际上，实现：

- 规则簇级修复：整簇 REMOVE 或 REPLACE，而不是逐条修改。
- 跨轮累积：被接受的修复成为下一轮父版本。
- 修复感知门控：允许净收益为正、退化受控的修复版本被保留。
- 完整证据链：每个修复计划、版本、门控结果、被拒尝试都可审计。

### 2.2 验收标准

以下条件全部满足才算打通闭环：

1. 至少 **2 个被接受并累积**的修复版本：版本快照中 `acceptance_status` 为 `ACCEPTED_STABLE` 或 `ACCEPTED_PROVISIONAL`，且该版本实际成为过 `active_version`。
2. 最佳稳定版本在 120 验证任务上 **≥105/120**。
3. 相对污染 v000（86/120）的配对精确 McNemar **p<0.05**。
4. 与干净 v000（115/120）差距 **≤10 个任务**（由条件 2 覆盖）。
5. 274 最终留出集在达标后只评估一次；不参与调参。
6. 现有 118 项单元测试全部通过，新增测试覆盖核心机制。

### 2.3 非目标

- 不证明自进化优于干净 32 条 Memory。
- 不更新 LLM 参数。
- 不迁移到其他环境或模型。
- 不修改 `outputs/continual_formal_large_v1`、`unified_evolution_v*` 等历史冻结实验。
- 不把 validation、final holdout 或 repair-dev 数据放入学习反馈队列。

## 3. 总体架构

```text
学习任务执行（72/轮，使用 active memory）
   │
   ├─ 失败轨迹 ──> FailurePlanner 归因：该任务 Top-3 命中的规则簇
   │                  │
   │                  └─> RepairPlanner
   │                         ├─ 汇总现有 FailureAnalyzer / 反事实候选 / UpdateProposal
   │                         ├─ 单条 REMOVE/EDIT → 整簇 REMOVE/REPLACE
   │                         ├─ 高失败归因但无提案的簇 → REMOVE_CLUSTER 假设
   │                         └─ 每轮最多 3 个簇级操作
   │
   ▼
cluster-level candidate memory
   │
   ├─ 检索变化预检（120 验证任务）
   ├─ 配对评估（120 验证任务，父版本结果优先复用缓存）
   └─ RepairGate → ACCEPTED_STABLE / ACCEPTED_PROVISIONAL / REJECTED
                         │
              ACCEPT → active_version 推进，下一轮以此为父版本
              REJECT → 记录 repair_rejection，父版本不变
```

新增文件（不修改已有 `src/evolution/controller.py`，避免破坏历史 `run_config.json` 的代码哈希）：

| 文件 | 职责 |
|---|---|
| `src/evolution/memory_clusters.py` | 规则簇识别、整簇删除/替换、确定性 ID |
| `src/evolution/repair_planner.py` | 失败归因、簇优先级、簇级修复计划 |
| `src/evolution/repair_gate.py` | 修复感知门控与 McNemar 检验 |
| `src/evolution/repair_controller.py` | 继承 `EvolutionController`，实现累积版本与 repair 流程 |
| `scripts/plan_repair_experiment.py` | 冻结 repair-dev 任务集与 repair 协议 |
| `scripts/run_cluster_ablation.py` | 离线整簇消融诊断（不作为学习方法） |
| `scripts/run_repair_evolution.py` | 10 轮累积修复实验入口 |
| `scripts/evaluate_repair_final.py` | fixed-corrupt 120 对照 + 274 最终留出评估 |

## 4. 规则簇识别与操作

### 4.1 簇识别

`memory_clusters.py` 提供：

```python
@dataclass(frozen=True)
class MemoryCluster:
    cluster_id: str          # c000, c001, ... 按首次出现排序
    member_ids: tuple[str, ...]
    normalized_lesson: str   # 代表文本
    task_types: tuple[str, ...]

def cluster_memories(
    memory: list[MemoryItem],
    *,
    similarity_threshold: float = 0.85,
) -> list[MemoryCluster]
```

规则：

1. 对 lesson 做小写化、去标点、折叠空白，得到 `normalized_lesson`。
2. 完全相同 normalized text 直接合并。
3. 近重复使用 token Jaccard ≥ `similarity_threshold` 合并；只在同一任务类型内合并，避免把不同任务规则误并。
4. 簇 ID 按成员首次出现顺序编号，保证确定性。
5. 每个簇记录成员 ID、代表文本、涉及的任务类型。

### 4.2 整簇操作

```python
def apply_cluster_removal(
    memory: list[MemoryItem],
    cluster: MemoryCluster,
) -> list[MemoryItem]

def apply_cluster_replacement(
    memory: list[MemoryItem],
    cluster: MemoryCluster,
    *,
    new_lesson: str,
    source_task: str,
    event_id: str,
) -> list[MemoryItem]
```

- REMOVE：删除簇内全部成员。
- REPLACE：删除全部成员，插入一条新 `MemoryItem`，ID 为 `evo_repair_{event_id}_{cluster_id}`；若新 lesson 与现有非簇成员重复则拒绝。`evo_` 前缀使运行时 `ExperienceStore` 把修复经验当作新经验，按任务类型优先进入 Top-K。
- 操作后重新计算 `memory_hash`，任何 ID 重复或 lesson 重复都抛错。
- 操作是纯函数；写入由 controller 负责。

## 5. 失败归因与 RepairPlanner

### 5.1 失败归因

对每个失败轨迹：

1. 用当前 active memory 构造 `ExperienceStore`。
2. 对 `trace.task` 做 `retrieve(task, top_k)`。
3. 命中的 lesson 映射到簇 ID；只有簇的 `task_types` 包含该任务类型时才计数。
4. 记录 `{cluster_id: failure_count}`，并保存每个失败任务的 `(episode_index, cluster_ids)` 证据。

该过程不调用 LLM。

### 5.2 修复计划

```python
@dataclass(frozen=True)
class ClusterOperation:
    cluster_id: str | None         # ADD 操作没有簇
    operation: str                 # REMOVE_CLUSTER / REPLACE_CLUSTER / ADD
    member_ids: tuple[str, ...]
    new_lesson: str | None
    source_task: str | None
    evidence_event_ids: tuple[str, ...]
    reason: str

@dataclass(frozen=True)
class RepairPlan:
    round_id: int
    parent_version: str
    parent_memory_sha256: str
    operations: tuple[ClusterOperation, ...]

def plan_repairs(
    *,
    parent_memory: list[MemoryItem],
    failed_episodes: list[tuple[int, Trajectory]],
    failure_events: list[dict],
    top_k: int = 3,
    max_cluster_operations: int = 3,
    min_attributed_failures: int = 3,
) -> RepairPlan
```

选择规则：

1. 先聚类，再统计失败归因。
2. 遍历 `failure_events`（来自现有 `process_failure` 的 `candidate`/`proposal`）：
   - `REMOVE`/`EDIT` 的 `target_id` 命中某簇 → 升级为该簇的 `REPLACE_CLUSTER`（若有可用新 lesson）或 `REMOVE_CLUSTER`。
   - `ADD` 的新 lesson 与某簇的 normalized text/任务类型高度相似 → 升级为 `REPLACE_CLUSTER`；否则保留为普通 `ADD`（不计入每轮最多 3 个簇级操作，但每轮最多 3 条）。
3. 对 `failure_count >= min_attributed_failures` 且没有任何事件提案的簇，生成 `REMOVE_CLUSTER` 假设；该假设必须经过门控，不直接上线。
4. 同一簇每轮最多一个操作；操作按 `failure_count` 降序、再按 `cluster_id` 升序排序，取前 `max_cluster_operations` 个。
5. 若同一簇有多个 REPLACE 候选，选择证据更强的：
   - 反事实分支成功者优先；
   - 续跑步数更少者优先；
   - 再按 `evidence_event_id` 字典序稳定排序。
6. 若计划为空 → 本轮 `no_memory_change`，不创建候选版本。

Planner 只产出计划，不写文件；controller 负责冻结 `repair_plans/round_XX.json`。

**证据来源说明**：RepairController 复用现有 `EvolutionController.process_failure` 生成失败分析、反事实验证、候选与提案。为避免单条 proposal 直接改写 active memory，controller 传入一份 `parent_memory` 的临时副本并顺序应用这些单条 proposal，仅用于满足现有事件哈希校验和生成缓存证据；返回的临时 memory 被丢弃。实际候选 memory 由 `parent_memory` 加上 `RepairPlan` 的簇级操作重新计算。

## 6. 累积版本与 RepairGate

### 6.1 版本状态

`repair_controller.py` 维护：

```json
{
  "active_version": "v001",
  "stable_version": "v001",
  "completed_rounds": 1
}
```

- 每轮以 `active_version` 为父版本。
- `ACCEPTED_STABLE` / `ACCEPTED_PROVISIONAL` 都推进 `active_version`。
- 只有 `ACCEPTED_STABLE` 推进 `stable_version`。
- 被拒候选不推进；追加写入独立文件 `repair_rejections.json`（不放进 `state.json`）：
  `{round, parent_version, parent_memory_sha256, cluster_id, operation, validation_result_sha256, reason}`。
- 同一 `(cluster_id, parent_memory_sha256)` 已拒绝时，后续轮次跳过该操作，除非出现新的反事实证据（新 `evidence_event_id`）。
- 版本快照新增顶层字段 `acceptance_status`；`memory` 内容不变。
- `rollback` 只允许回到 stable 祖先；回滚后 `active_version = stable_version = target`。

### 6.2 门控公式

`repair_gate.py`：

```python
def repair_gate(
    base_results: list[dict],
    cand_results: list[dict],
    *,
    stable_min_net_gain: int = 5,
    stable_alpha: float = 0.05,
    provisional_min_net_gain: int = 4,
    provisional_alpha: float = 0.10,
    max_regression_ratio: float = 0.5,
    max_step_penalty: float = 2.0,
) -> dict
```

计算：

```text
improved = 基线失败且候选成功
regressed = 基线成功且候选失败
net_gain = improved - regressed
regression_limit = ceil(improved * max_regression_ratio)
p = 双侧精确 McNemar(improved, regressed)
delta = mean(candidate_steps - baseline_steps)
```

判定顺序：

```text
STABLE:
  net_gain >= stable_min_net_gain
  regressed <= regression_limit
  delta <= max_step_penalty
  p <= stable_alpha

PROVISIONAL:
  net_gain >= provisional_min_net_gain
  regressed <= regression_limit
  delta <= max_step_penalty
  p <= provisional_alpha

否则 REJECTED
```

- 输入必须按 `game_id` 对齐且长度一致；否则抛错。
- 退化比例中的 `ceil` 至少为 1：`regression_limit = max(1, ceil(improved * ratio))`。
- 阈值写入冻结协议 `repair_policy`，代码默认值仅用于测试。
- 旧 `gate()` 保持不动，历史实验不受影响。

### 6.3 回测

用当前 10 轮 corrupt32 数据验证阈值：

- Round 3（13:4, p≈0.049）→ STABLE
- Round 8（14:3, p≈0.013）→ STABLE
- Round 9（12:4, p≈0.077）→ PROVISIONAL
- Round 1/6/7/10 → 因退化比例或 p 值拒绝

该回测只用于确认阈值行为，不改变实验数据。

## 7. 数据划分与防泄漏

| 数据 | 规模 | 用途 | 是否可进入学习 |
|---|---:|---|---|
| 学习任务 | 10 轮 × 72（沿用 corrupt32） | 失败反馈与修复 | 是 |
| 验证集 | 120（20/类型，沿用） | 仅门控 | 否 |
| repair-dev | 120（20/类型，新建冻结；允许复用历史 Train） | 仅离线簇消融诊断 | 否 |
| 最终留出 | 274（valid_seen 140 + valid_unseen 134） | 达标后只评估一次 | 否 |

repair-dev 选择规则：

1. 从 ALFWorld Train 发现所有可解游戏。
2. **只排除当前实验**（corrupt32）的学习、验证、最终留出 ID；不排除历史 Train 实验 ID。原因：严格排除历史 ID 后 `look_at_obj_in_light` 仅剩 6 个可用游戏（总数 308，历史实验占用 302），无法组成均衡 dev 集。repair-dev 只用于离线簇消融诊断，不参与学习、门控或最终结论；最终 120 验证与 274 留出仍保持干净。
3. 按任务类型各取 20 个，使用固定 seed 打乱；总数不足 120 时降级为 60（10/类型），并在报告中注明统计功效下降。
4. 协议记录 `repair_dev_policy = "HISTORICAL_TRAIN_REUSE_ALLOWED"` 和 `dev_historical_overlap_count`（repair-dev 与历史 Train ID 的重叠数）；审计要求当前实验 ID 与 repair-dev 不相交，并重新计算重叠数。
5. 冻结 `repair_dev.json`、`protocol.json`、每个游戏文件的 SHA256；审计时重新校验。
6. repair-dev 只被 `run_cluster_ablation.py` 使用；`run_repair_evolution.py` 不读取它。

## 8. 实验协议

### 8.1 协议字段

```json
{
  "schema": "continual_repair_v1",
  "status": "FROZEN",
  "model": "qwen3.8-chat",
  "max_steps": 50,
  "top_k": 3,
  "rounds": 10,
  "learning_tasks_per_round": 72,
  "validation_tasks": 120,
  "repair_dev_tasks": 120,
  "repair_dev_policy": "HISTORICAL_TRAIN_REUSE_ALLOWED",
  "dev_historical_overlap_count": 69,
  "max_failures_per_round": 10,
  "max_counterfactual_actions_per_failure": 3,
  "max_cluster_operations_per_round": 3,
  "max_plain_adds_per_round": 3,
  "min_attributed_failures": 3,
  "repair_target_successes": 105,
  "repair_target_alpha": 0.05,
  "repair_policy": {
    "stable_min_net_gain": 5,
    "stable_alpha": 0.05,
    "provisional_min_net_gain": 4,
    "provisional_alpha": 0.10,
    "max_regression_ratio": 0.5,
    "max_step_penalty": 2.0
  },
  "initial_memory": "outputs/continual_formal_corrupt32_qwen38_chat/initial_memory_corrupt32.json",
  "initial_memory_sha256": "820ed690d140034e152f8d979074ec1be4b321e43dfb392f8e714d4fa29eb944",
  "manifests": {"learning_round_01.json": "<sha256>", "...": "<sha256>"},
  "game_asset_sha256": {"<absolute game path>": "<sha256>"}
}
```

### 8.2 阶段

| 阶段 | 时间 | 内容 | LLM 成本 |
|---|---|---|---:|
| S0 | 0.5 天 | 实现组件、单元测试、冻结 repair-dev/protocol | 0 |
| S1 | 1 天 | 整簇消融：baseline + 7 簇 × 120 dev（8 条件 × 120） | ~960 episodes |
| S2 | 3–5 天 | 10 轮累积修复；达标可提前停止 | ~720 学习 + 最多 1200 验证 |
| S3 | 1–2 天 | fixed-corrupt 120 对照 + 274 最终留出 | ~548 episodes |
| S4 | 1 天 | 报告、README、简历更新 | 0 |

### 8.3 S1：整簇消融诊断

`run_cluster_ablation.py`：

- 输入：冻结的 repair-dev manifest、初始 corrupt32 memory。
- 运行 8 个条件：baseline（v000）+ 7 个簇各自整簇删除。注意：6 条错误规则因措辞差异可能聚成 7 个簇（例如 heat 任务下的两条不同错误 lesson 各自成簇），因此条件数按实际聚类结果动态确定。
- 每个条件 120 个 dev 任务，缓存轨迹。
- 输出 `ablation/summary.json`：每个条件的成功数、平均步数、与 baseline 的配对改善/退化、Top-3 变化数。
- 该结果只用于诊断毒性排序和给出“规则级删除可恢复多少”的上界，**不反馈给 RepairController**。

### 8.4 S2：10 轮累积修复

`run_repair_evolution.py`：

- 复用 corrupt32 的 10 个学习 manifest 和 120 验证 manifest。
- 每轮：
  1. 运行 72 个学习任务（缓存优先）。
  2. 对最多 10 个失败执行现有分析/反事实验证/候选提取，生成证据。
  3. Planner 生成簇级修复计划。
  4. 应用计划，得到候选 memory；无变化则 `no_memory_change`。
  5. 检索变化预检；为 0 则 `same_validation_prompts` 拒绝。
  6. 评估父版本（缓存）与候选版本（120 任务）。
  7. RepairGate 判定；ACCEPT 推进 active/stable，REJECT 记录。
- 停止条件（任一满足）：
  1. `stable_version` 的 120 验证成功数 ≥ `repair_target_successes`（105），且相对 v000（86/120）的配对 McNemar p < `repair_target_alpha`（0.05）；
  2. 跑满 10 轮。
- 每轮写 `decision.json`，包含 `repair_plan`、门控指标、版本状态、证据哈希。

### 8.5 S3：最终对照

`evaluate_repair_final.py`：

1. fixed-corrupt 对照：复用 corrupt32 v000 的 120 验证缓存（86/120）；缺失时重新评估。
2. 274 最终留出：对 corrupt32 v000 与最佳 stable 版本各评估一次，缓存轨迹。
3. 输出配对比较、McNemar p 值、步数差、逐任务变化。
4. 最终留出只运行一次；运行后不再根据其结果修改方法或阈值。

## 9. 证据、错误处理与可恢复性

- 所有 JSON 写入使用临时文件 + `os.replace`，禁止部分写入。
- 协议、manifest、版本、修复计划、门控结果均记录 SHA256。
- Repair run 的 `frozen_config.schema` 为 `continual_repair_v1`，`code_sha256` 覆盖新增的 4 个 `src/evolution/*.py`、4 个 `scripts/*.py` 以及被复用的 `react_agent.py`、`updater.py`、`verifier.py`、`store.py`、`state_tracker.py`。
- 启动时校验：协议哈希、manifest 哈希、初始 Memory 哈希、代码哈希、父版本哈希、缓存轨迹游戏匹配。
- 任一校验失败立即抛错，不自动修复、不静默跳过。
- 断点恢复：已有且哈希匹配的分析/验证/候选/门控证据直接复用；不匹配则失败。
- LLM 调用预算：沿用 V3 的 `PersistentLLMBudget` 思路，修复模式每轮设置显式上限（默认 16 次/失败），超限抛错，不退还额度。
- 失败任务事件只作为证据；repair 模式下不直接把单条 proposal 应用于 active memory。

## 10. 测试策略

新增测试文件：

- `tests/test_memory_clusters.py`
  - 精确重复合并
  - 近重复 Jaccard 合并
  - 不同任务类型不误合并
  - 确定性 ID 与顺序
  - 整簇删除/替换、重复 lesson 拒绝
- `tests/test_repair_planner.py`
  - Top-3 失败归因、任务类型过滤
  - REMOVE/EDIT → 整簇升级
  - ADD → REPLACE 判定
  - 高归因无提案 → REMOVE_CLUSTER 假设
  - 每轮最多 3 个操作、稳定排序
  - 同一簇多候选的证据选择
- `tests/test_repair_gate.py`
  - STABLE / PROVISIONAL / REJECTED 边界
  - 退化比例 `ceil` 与最少 1
  - McNemar 精确值
  - 输入未对齐/长度不一致抛错
- `tests/test_repair_controller.py`
  - 累积父版本链
  - active/stable 分别推进
  - 被拒尝试记录与同父版本跳过
  - 回滚只到 stable 祖先
  - 协议/manifest/代码哈希校验
  - 缓存恢复
- `tests/test_repair_split.py`
  - repair-dev 与学习/验证/留出/历史 ID 不重叠
  - 120/60 降级逻辑
  - manifest 与游戏 SHA256 审计

所有测试使用 fake LLM / fake env，不产生真实 API 调用。现有 118 项测试必须继续通过。

## 11. 风险与回退

| 风险 | 缓解 |
|---|---|
| 多次使用 120 验证集门控导致选择偏差 | 阈值预声明；最多 10 轮；最终 274 只评估一次；报告中明确标注开发集结果 |
| 簇识别误合并 | Jaccard 0.85 + 同任务类型限制 + 簇报告可审计；误合并候选会被门控拒绝 |
| 修复仍无法达到 105/120 | 保留全部被拒尝试与消融证据；回退到纯簇消融上界（方案 B）或效用学习（方案 C）；不调阈值凑结果 |
| API 成本超预算 | S1 可降级为 60 dev 任务；S2 早停；优先复用缓存 |
| 修改现有代码破坏历史实验 | 新组件独立成文件；`controller.py` 不变；repair 协议使用新 schema |
| 学习任务失败太少，修复信号不足 | 失败归因使用 Top-3 命中；必要时提高 `max_failures_per_round` 到 20（需在协议中预声明，不能中途改） |

## 12. 实现顺序

1. `memory_clusters.py` + tests
2. `repair_gate.py` + tests
3. `repair_planner.py` + tests
4. `repair_controller.py` + tests
5. `plan_repair_experiment.py` + 冻结 repair-dev/protocol
6. `run_cluster_ablation.py`
7. `run_repair_evolution.py`
8. `evaluate_repair_final.py`
9. 端到端 dry run（fake LLM/env）
10. S0-S4 实验与报告

## 13. 已确认决策

- 采用方案 A：规则簇级修复 + 累积式版本 + 修复感知门控。
- repair-dev：优先 120（20/类型），不足降级 60（10/类型）。
- 门控：provisional `net≥4, p≤0.10`；stable `net≥5, p≤0.05`；退化 ≤ 改善的 50%；平均步数不劣化超过 2。
- 最终留出集只在达标后评估一次。
