# 简历项目文案：Agent Self-Evolution

> 使用说明：以下内容可直接粘贴到简历的“项目经历”部分。时间、角色请按实际情况调整；如果简历空间有限，使用“精简版”。

## 项目基本信息

- **项目名称**：Agent Self-Evolution — 免训练 LLM Agent 自进化系统
- **项目类型**：个人研究项目 / 强化学习与 LLM Agent 交叉方向
- **时间**：2026.09 – 2026.11
- **技术栈**：Python 3.11、uv、OpenAI-compatible LLM API、ALFWorld / TextWorld、ReAct、BM25、反事实重放、SHA-256 证据链、unittest
- **代码规模**：`src/` + `scripts/` 约 1.6 万行 Python；118 项单元测试（33 个测试文件）

## 中文简历版（推荐，5 条）

**Agent Self-Evolution — 免训练 LLM Agent 自进化系统**　|　个人研究项目　|　2026.09 – 2026.11

基于 ALFWorld 的免参数更新智能体自进化框架：Agent 从真实环境反馈中提炼经验记忆与条件化技能，并通过反事实验证和版本门控持续改进决策。

- 设计并实现完整自进化闭环：ReAct 执行 → 失败/低效轨迹路由 → 反事实环境重放 → LLM 提炼 Lesson/Skill → 候选版本 → 冻结验证集配对评估 → 晋升/拒绝/回滚；核心代码约 1.6 万行。
- 构建可复现实验基础设施：冻结任务清单、SHA-256 证据链、轨迹缓存、断点恢复、持久化 LLM 调用预算与 Review 进程锁，支撑 10 轮 × 72 任务连续学习实验及 274 任务配对评估。
- 设计保守能力晋升机制：候选经验必须在真实 ALFWorld 中重放验证，并通过成功率/决策步数配对门控；实现 ADD/EDIT/REMOVE/KEEP、ABSTAIN、版本回滚与拒绝路径，避免未验证知识进入活跃策略。
- 完成 32 条全错误 Memory 的纠错实验：10 轮候选将验证成功率从 86/120 提升至最高 97/120，并定位“重复错误规则占满 BM25 Top-3 + 被拒版本不累积”导致修复无法被接受的机制，为 repair-mode 与门控重设计提供依据。
- 编写 118 项单元测试，覆盖状态追踪、反事实重放、记忆更新、版本恢复、反馈路由、在线调度、持久化预算与 Review 缓存；实现在线任务到 Memory/Skill Review 的自动分流。

**量化成果**：720 个 Train episode 连续学习；274 任务最终配对评估；32 条错误 Memory × 10 轮纠错实验；6 类 ALFWorld 任务；118 项单元测试。

## 中文精简版（2–3 条，适合空间有限）

**Agent Self-Evolution — 免训练 LLM Agent 自进化系统**　|　个人研究项目　|　2026.09 – 2026.11

- 基于 ALFWorld 实现免参数更新的自进化闭环：ReAct 执行、BM25 经验检索、反事实环境重放、Lesson/Skill 候选生成、版本晋升与回滚，Python 约 1.6 万行，118 项单元测试。
- 构建冻结协议、SHA-256 证据链、轨迹缓存、断点恢复与持久化 LLM 预算，完成 10 轮 × 72 任务实验和 274 任务配对评估。
- 设计 32 条全错误 Memory 纠错实验：候选将验证成功率从 86/120 提升至最高 97/120，定位重复错误规则占满 Top-3、被拒版本不累积等关键失效机制。

## English version (5 bullets)

**Agent Self-Evolution — Training-Free Self-Evolution for LLM Agents**　|　Personal Research Project　|　Sep 2026 – Nov 2026

A training-free self-evolution framework for LLM agents on ALFWorld: the agent distills reusable lessons and conditional skills from real environment feedback, validates them through counterfactual replay, and promotes them through versioned gates.

- Built the end-to-end self-evolution loop: ReAct execution → failure/inefficiency routing → counterfactual environment replay → LLM-based lesson/skill extraction → candidate versions → paired evaluation on frozen validation sets → promotion/rejection/rollback (~16k LOC Python).
- Engineered a reproducible experiment stack with frozen manifests, SHA-256 provenance, trajectory caching, resumable runs, persistent LLM-call budgets, and per-review file locks; supported 10 rounds × 72 tasks and a 274-task paired evaluation.
- Designed conservative capability promotion: every candidate must be replayed and verified in the real ALFWorld environment and pass paired success/step gates; implemented ADD/EDIT/REMOVE/KEEP, ABSTAIN, rollback, and rejection paths to keep unverified knowledge out of the active policy.
- Ran a 32-lesson fully corrupted memory repair study: candidates improved validation success from 86/120 to up to 97/120, and analysis identified duplicate-rule Top-3 saturation plus non-accumulating rejected versions as the mechanisms blocking gate acceptance.
- Wrote 118 unit tests covering state tracking, counterfactual replay, memory updates, version recovery, feedback routing, online scheduling, persistent budgets, and review caching; implemented automatic routing from online episodes to Memory/Skill review jobs.

**Metrics**: 720 training episodes; 274-task final paired evaluation; 32 corrupted memories × 10 repair rounds; 6 ALFWorld task types; 118 unit tests.

## 面试可展开的 3 个技术点

1. **反事实验证**：从失败轨迹中定位关键决策步，在真实 TextWorld 环境中重放到该状态，替换动作后继续执行；只有真实成功续跑的分支才能进入 Lesson 提炼。
2. **保守晋升门控**：候选能力必须经过冻结验证集配对评估；支持 success-gain / efficiency-gain 两种判据，失败时保留父版本，并支持祖先版本回滚。
3. **负结果分析**：正式实验中自动晋升的 v001 未超过 v000（267 vs 269/274，McNemar p=1.0）；32 条错误 Memory 实验中 10 个候选均有净提升但全部被绝对退化门槛拒绝，说明“能产生修复”与“能保留修复”是两件事。
