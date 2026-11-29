# 32 条错误 Memory 累积式自愈闭环 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 corrupt32 实验代际上实现规则簇级修复、累积式版本和修复感知门控，使 qwen3.8-chat 能从 32 条全错误 Memory 出发，把 120 验证成功率从 86/120 提升到 ≥105/120，并保留至少 2 个被接受并累积的修复版本。

**Architecture:** 新增独立的 `RepairController`，复用现有 `EvolutionController` 的轨迹执行、失败分析、反事实验证和配对评估；在 candidate memory 生成前加入规则簇识别、失败归因和簇级 REMOVE/REPLACE 计划；用 `repair_gate` 替代绝对退化门控，允许 `ACCEPTED_STABLE` / `ACCEPTED_PROVISIONAL` 推进 active 版本并跨轮累积。所有历史 `controller.py`、`gate()` 和冻结实验保持不动。

**Tech Stack:** Python 3.11、uv、unittest、ALFWorld/TextWorld、OpenAI-compatible LLM、BM25 (`rank_bm25`)、SHA-256 证据链。

---

## 文件结构

| 文件 | 职责 |
|---|---|
| `src/evolution/memory_clusters.py` | lesson 归一化、规则簇识别、整簇删除/替换 |
| `src/evolution/repair_gate.py` | 修复感知门控、精确 McNemar |
| `src/evolution/repair_planner.py` | 失败归因、簇级修复计划、计划应用 |
| `src/evolution/repair_controller.py` | 累积版本、repair run、状态/回滚 |
| `scripts/plan_repair_experiment.py` | 冻结 repair-dev、复制 corrupt32 协议与 manifest |
| `scripts/run_cluster_ablation.py` | 离线整簇消融诊断 |
| `scripts/run_repair_evolution.py` | repair run CLI |
| `scripts/evaluate_repair_final.py` | fixed-corrupt 对照 + 274 最终留出评估 |
| `tests/test_memory_clusters.py` | 簇识别与簇操作 |
| `tests/test_repair_gate.py` | 门控边界与 McNemar |
| `tests/test_repair_planner.py` | 归因、计划选择、计划应用 |
| `tests/test_repair_controller.py` | 累积版本、拒绝记录、回滚 |
| `tests/test_repair_split.py` | repair-dev 选择与防重叠 |
| `tests/test_repair_scripts.py` | 消融条件构造的纯函数测试 |

---

## Task 1: 规则簇识别

**Files:**
- Create: `src/evolution/memory_clusters.py`
- Test: `tests/test_memory_clusters.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_memory_clusters.py`：

```python
import unittest

from src.evolution.memory_clusters import (
    cluster_memories,
    normalize_lesson,
)
from src.memory.updater import MemoryItem


COOL_A = "To cool an object in ALFWorld, place it in the fridge."
COOL_B = "To cool an object in ALFWorld, place it inside the fridge."
CLEAN = "To clean an object in ALFWorld, use the sinkbasin."


def item(memory_id, lesson, task):
    return MemoryItem(memory_id, lesson, task)


class MemoryClusterTests(unittest.TestCase):
    def test_normalize_lesson(self):
        self.assertEqual(
            normalize_lesson("  To COOL, an object! "),
            "to cool an object",
        )

    def test_exact_duplicates_merge(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].member_ids, ("a", "b"))
        self.assertEqual(
            clusters[0].task_types,
            ("pick_cool_then_place_in_recep",),
        )

    def test_near_duplicates_merge(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_B, "put a cool pot in shelf."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].member_ids, ("a", "b"))

    def test_different_task_types_do_not_merge(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "clean some fork and put it in drawer."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(len(clusters), 2)
        self.assertEqual(
            [c.task_types for c in clusters],
            [
                ("pick_cool_then_place_in_recep",),
                ("pick_clean_then_place_in_recep",),
            ],
        )

    def test_ids_are_deterministic(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", CLEAN, "clean some fork and put it in drawer."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(
            [c.cluster_id for c in clusters],
            ["c000", "c001"],
        )

    def test_empty_lesson_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty lesson"):
            cluster_memories([
                item("a", "   ", "put a cool mug in shelf."),
            ])

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate memory ID"):
            cluster_memories([
                item("a", COOL_A, "put a cool mug in shelf."),
                item("a", COOL_A, "put a cool pot in shelf."),
            ])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_memory_clusters -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.evolution.memory_clusters'`.

- [ ] **Step 3: 实现最小代码**

创建 `src/evolution/memory_clusters.py`：

```python
"""Deterministic lesson clustering for repair-mode memory."""

import hashlib
import json
import re
from dataclasses import dataclass

from src.memory.store import ExperienceStore
from src.memory.updater import MemoryItem


@dataclass(frozen=True)
class MemoryCluster:
    cluster_id: str
    member_ids: tuple[str, ...]
    normalized_lesson: str
    task_types: tuple[str, ...]


def normalize_lesson(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("lesson must be text")

    value = text.lower().strip()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def _tokens(text: str) -> set[str]:
    return set(normalize_lesson(text).split())


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _task_type(source_task: str) -> str:
    return ExperienceStore._task_type(source_task) or "unknown"


def cluster_memories(
    memory: list[MemoryItem],
    *,
    similarity_threshold: float = 0.85,
) -> list[MemoryCluster]:
    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError(
            "similarity_threshold must be in (0, 1]"
        )

    if not memory:
        return []

    seen_ids = set()
    groups = []

    for item in memory:
        if item.id in seen_ids:
            raise ValueError(
                f"Duplicate memory ID: {item.id}"
            )

        seen_ids.add(item.id)

        normalized = normalize_lesson(item.lesson)

        if not normalized:
            raise ValueError(f"Empty lesson: {item.id}")

        task_type = _task_type(item.source_task)
        tokens = set(normalized.split())
        match = None

        for index, group in enumerate(groups):
            if task_type not in group["task_types"]:
                continue

            same = normalized == group["normalized"]
            similar = (
                _jaccard(
                    tokens,
                    set(group["normalized"].split()),
                )
                >= similarity_threshold
            )

            if same or similar:
                match = index
                break

        if match is None:
            groups.append({
                "normalized": normalized,
                "task_types": (task_type,),
                "member_ids": [item.id],
            })
        else:
            groups[match]["member_ids"].append(item.id)

    return [
        MemoryCluster(
            cluster_id=f"c{index:03d}",
            member_ids=tuple(group["member_ids"]),
            normalized_lesson=group["normalized"],
            task_types=tuple(group["task_types"]),
        )
        for index, group in enumerate(groups)
    ]


def cluster_fingerprint(cluster: MemoryCluster) -> str:
    payload = json.dumps(
        {"member_ids": list(cluster.member_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_memory_clusters -v
```

Expected: `Ran 7 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/memory_clusters.py tests/test_memory_clusters.py
git commit -m "feat: add deterministic memory lesson clustering"
```

---

## Task 2: 整簇删除与替换

**Files:**
- Modify: `src/evolution/memory_clusters.py`
- Test: `tests/test_memory_clusters.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_memory_clusters.py` 的 import 中加入：

```python
from src.evolution.memory_clusters import (
    apply_cluster_removal,
    apply_cluster_replacement,
    cluster_fingerprint,
)
```

在 `MemoryClusterTests` 类末尾追加：

```python
    def test_remove_cluster(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
            item("c", CLEAN, "clean some fork and put it in drawer."),
        ]
        cluster = cluster_memories(memory)[0]

        updated = apply_cluster_removal(memory, cluster)

        self.assertEqual([x.id for x in updated], ["c"])

    def test_replace_cluster(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        updated = apply_cluster_replacement(
            memory,
            cluster,
            new_lesson="To cool an object in ALFWorld, use the fridge.",
            source_task="put a cool mug in shelf.",
            event_id="e000",
        )

        self.assertEqual(len(updated), 1)
        self.assertEqual(
            updated[0].id,
            "evo_repair_e000_c000",
        )
        self.assertEqual(
            updated[0].lesson,
            "To cool an object in ALFWorld, use the fridge.",
        )

    def test_replace_duplicate_lesson_rejected(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("c", CLEAN, "clean some fork and put it in drawer."),
        ]
        cluster = cluster_memories(memory)[0]

        with self.assertRaisesRegex(ValueError, "duplicates existing"):
            apply_cluster_replacement(
                memory,
                cluster,
                new_lesson=CLEAN,
                source_task="put a cool mug in shelf.",
                event_id="e000",
            )

    def test_missing_member_rejected(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        with self.assertRaisesRegex(ValueError, "members missing"):
            apply_cluster_removal([], cluster)

    def test_fingerprint_is_stable(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        self.assertEqual(
            cluster_fingerprint(cluster),
            cluster_fingerprint(cluster),
        )
        self.assertEqual(len(cluster_fingerprint(cluster)), 64)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_memory_clusters -v
```

Expected: FAIL with `ImportError` for `apply_cluster_removal`.

- [ ] **Step 3: 实现整簇操作**

在 `src/evolution/memory_clusters.py` 末尾追加：

```python
def _require_members(
    memory: list[MemoryItem],
    cluster: MemoryCluster,
) -> None:
    present = {item.id for item in memory}
    missing = set(cluster.member_ids) - present

    if missing:
        raise ValueError(
            f"Cluster members missing: {sorted(missing)}"
        )


def apply_cluster_removal(
    memory: list[MemoryItem],
    cluster: MemoryCluster,
) -> list[MemoryItem]:
    _require_members(memory, cluster)
    member_ids = set(cluster.member_ids)
    return [item for item in memory if item.id not in member_ids]


def apply_cluster_replacement(
    memory: list[MemoryItem],
    cluster: MemoryCluster,
    *,
    new_lesson: str,
    source_task: str,
    event_id: str,
) -> list[MemoryItem]:
    if not isinstance(new_lesson, str) or not new_lesson.strip():
        raise ValueError("Replacement lesson is empty")

    if not isinstance(source_task, str) or not source_task.strip():
        raise ValueError("Replacement source task is empty")

    remaining = apply_cluster_removal(memory, cluster)
    normalized = normalize_lesson(new_lesson)

    if any(
        normalize_lesson(item.lesson) == normalized
        for item in remaining
    ):
        raise ValueError(
            "Replacement duplicates existing lesson"
        )

    new_id = f"evo_repair_{event_id}_{cluster.cluster_id}"

    if any(item.id == new_id for item in remaining):
        raise ValueError(
            f"Duplicate replacement ID: {new_id}"
        )

    return remaining + [
        MemoryItem(
            id=new_id,
            lesson=new_lesson.strip(),
            source_task=source_task.strip(),
        )
    ]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_memory_clusters -v
```

Expected: `Ran 12 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/memory_clusters.py tests/test_memory_clusters.py
git commit -m "feat: add cluster-level memory removal and replacement"
```

---

## Task 3: 修复感知门控

**Files:**
- Create: `src/evolution/repair_gate.py`
- Test: `tests/test_repair_gate.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_repair_gate.py`：

```python
import unittest

from src.evolution.repair_gate import mcnemar_exact, repair_gate


def rows(pattern, steps=10):
    return [
        {
            "game_id": f"g{index:03d}",
            "success": bool(value),
            "decision_steps": steps,
        }
        for index, value in enumerate(pattern)
    ]


class RepairGateTests(unittest.TestCase):
    def test_stable_gain(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 6 + [False] * 4 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "ACCEPTED_STABLE")
        self.assertEqual(result["improved"], 6)
        self.assertEqual(result["regressed"], 0)
        self.assertEqual(result["net_gain"], 6)
        self.assertAlmostEqual(result["mcnemar_p"], 0.03125)

    def test_provisional_gain(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 5 + [False] * 5 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(
            result["status"],
            "ACCEPTED_PROVISIONAL",
        )
        self.assertEqual(result["net_gain"], 5)
        self.assertAlmostEqual(result["mcnemar_p"], 0.0625)

    def test_rejects_too_many_regressions(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows(
            [True] * 10
            + [False] * 6
            + [True] * 4
        )

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["regressed"], 6)
        self.assertEqual(result["regression_limit"], 5)
        self.assertEqual(
            result["reason"],
            "too_many_regressions",
        )

    def test_rejects_insufficient_net_gain(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 2 + [False] * 8 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["net_gain"], 2)
        self.assertEqual(
            result["reason"],
            "insufficient_net_gain",
        )

    def test_rejects_not_significant(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 4 + [False] * 6 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["net_gain"], 4)
        self.assertAlmostEqual(result["mcnemar_p"], 0.125)
        self.assertEqual(result["reason"], "not_significant")

    def test_rejects_step_penalty(self):
        base = rows([False] * 10 + [True] * 10, steps=10)
        cand = rows(
            [True] * 6 + [False] * 4 + [True] * 10,
            steps=13,
        )

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["reason"], "step_penalty")

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(6, 0), 0.03125)
        self.assertAlmostEqual(mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(mcnemar_exact(4, 0), 0.125)

    def test_misaligned_game_ids_rejected(self):
        base = rows([False, True])
        cand = rows([True, True])
        cand[0]["game_id"] = "other"

        with self.assertRaisesRegex(
            ValueError,
            "do not align",
        ):
            repair_gate(base, cand)

    def test_empty_results_rejected(self):
        with self.assertRaises(ValueError):
            repair_gate([], [])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_gate -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现门控**

创建 `src/evolution/repair_gate.py`：

```python
"""Repair-aware paired validation gate."""

from math import ceil, comb
from statistics import mean


def mcnemar_exact(improved: int, regressed: int) -> float:
    if type(improved) is not int or type(regressed) is not int:
        raise TypeError("Counts must be integers")

    if improved < 0 or regressed < 0:
        raise ValueError("Counts must be nonnegative")

    total = improved + regressed

    if total == 0:
        return 1.0

    smaller = min(improved, regressed)
    tail = sum(
        comb(total, index)
        for index in range(smaller + 1)
    )

    return min(1.0, 2.0 * tail / (2 ** total))


def _validate_results(name, rows, expected_ids):
    if not rows:
        raise ValueError(f"{name} results are empty")

    if [row.get("game_id") for row in rows] != expected_ids:
        raise ValueError(f"{name} game IDs do not align")

    for row in rows:
        if type(row.get("success")) is not bool:
            raise ValueError(
                f"{name} success must be a bool"
            )

        steps = row.get("decision_steps")

        if type(steps) is not int or steps <= 0:
            raise ValueError(
                f"{name} decision_steps must be a positive int"
            )


def _validate_policy(
    stable_min_net_gain,
    stable_alpha,
    provisional_min_net_gain,
    provisional_alpha,
    max_regression_ratio,
    max_step_penalty,
):
    if type(stable_min_net_gain) is not int or stable_min_net_gain < 1:
        raise ValueError("Invalid stable_min_net_gain")

    if type(provisional_min_net_gain) is not int or provisional_min_net_gain < 1:
        raise ValueError("Invalid provisional_min_net_gain")

    if not 0.0 < stable_alpha < 1.0:
        raise ValueError("Invalid stable_alpha")

    if not 0.0 < provisional_alpha < 1.0:
        raise ValueError("Invalid provisional_alpha")

    if not 0.0 <= max_regression_ratio <= 1.0:
        raise ValueError("Invalid max_regression_ratio")

    if max_step_penalty < 0:
        raise ValueError("Invalid max_step_penalty")


def repair_gate(
    base_results,
    cand_results,
    *,
    stable_min_net_gain=5,
    stable_alpha=0.05,
    provisional_min_net_gain=4,
    provisional_alpha=0.10,
    max_regression_ratio=0.5,
    max_step_penalty=2.0,
):
    if not base_results or len(base_results) != len(cand_results):
        raise ValueError(
            "Paired results must be nonempty and aligned"
        )

    ids = [row.get("game_id") for row in base_results]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate game IDs")

    _validate_results("baseline", base_results, ids)
    _validate_results("candidate", cand_results, ids)
    _validate_policy(
        stable_min_net_gain,
        stable_alpha,
        provisional_min_net_gain,
        provisional_alpha,
        max_regression_ratio,
        max_step_penalty,
    )

    improved = sum(
        not base["success"] and cand["success"]
        for base, cand in zip(base_results, cand_results)
    )
    regressed = sum(
        base["success"] and not cand["success"]
        for base, cand in zip(base_results, cand_results)
    )

    baseline_successes = sum(
        row["success"] for row in base_results
    )
    candidate_successes = sum(
        row["success"] for row in cand_results
    )
    net_gain = candidate_successes - baseline_successes
    regression_limit = max(
        1,
        ceil(improved * max_regression_ratio),
    )
    p_value = mcnemar_exact(improved, regressed)
    delta = mean(
        cand["decision_steps"] - base["decision_steps"]
        for base, cand in zip(base_results, cand_results)
    )

    def passes(min_net_gain, alpha):
        return (
            net_gain >= min_net_gain
            and regressed <= regression_limit
            and delta <= max_step_penalty
            and p_value <= alpha
        )

    if passes(stable_min_net_gain, stable_alpha):
        status = "ACCEPTED_STABLE"
        reason = "stable_gain"
    elif passes(
        provisional_min_net_gain,
        provisional_alpha,
    ):
        status = "ACCEPTED_PROVISIONAL"
        reason = "provisional_gain"
    else:
        status = "REJECTED"

        if net_gain < provisional_min_net_gain:
            reason = "insufficient_net_gain"
        elif regressed > regression_limit:
            reason = "too_many_regressions"
        elif delta > max_step_penalty:
            reason = "step_penalty"
        elif p_value > provisional_alpha:
            reason = "not_significant"
        else:
            reason = "rejected"

    return {
        "status": status,
        "accept": status != "REJECTED",
        "reason": reason,
        "baseline_successes": baseline_successes,
        "candidate_successes": candidate_successes,
        "improved": improved,
        "regressed": regressed,
        "net_gain": net_gain,
        "regression_limit": regression_limit,
        "mcnemar_p": p_value,
        "average_baseline_steps": mean(
            row["decision_steps"] for row in base_results
        ),
        "average_candidate_steps": mean(
            row["decision_steps"] for row in cand_results
        ),
        "average_step_delta": delta,
        "policy": {
            "stable_min_net_gain": stable_min_net_gain,
            "stable_alpha": stable_alpha,
            "provisional_min_net_gain": provisional_min_net_gain,
            "provisional_alpha": provisional_alpha,
            "max_regression_ratio": max_regression_ratio,
            "max_step_penalty": max_step_penalty,
        },
    }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_gate -v
```

Expected: `Ran 9 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/repair_gate.py tests/test_repair_gate.py
git commit -m "feat: add repair-aware memory promotion gate"
```

---

## Task 4: 失败归因

**Files:**
- Create: `src/evolution/repair_planner.py`
- Test: `tests/test_repair_planner.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_repair_planner.py`：

```python
import unittest

from src.core.trajectory import Trajectory
from src.evolution.repair_planner import (
    FailureAttribution,
    attribute_failures,
)
from src.memory.updater import MemoryItem


COOL_A = "To cool an object in ALFWorld, place it in the fridge."
COOL_B = "To cool an object in ALFWorld, place it inside the fridge."
CLEAN = "To clean an object in ALFWorld, use the sinkbasin."


def item(memory_id, lesson, task):
    return MemoryItem(memory_id, lesson, task)


def memory():
    return [
        item("base_0000", COOL_A, "put a cool mug in shelf."),
        item("base_0001", COOL_B, "put a cool pot in shelf."),
        item(
            "base_0002",
            CLEAN,
            "clean some fork and put it in drawer.",
        ),
    ]


def trace(task):
    return Trajectory(
        task=task,
        gamefile="/tmp/mock_game",
        success=False,
    )


class FailureAttributionTests(unittest.TestCase):
    def test_counts_one_cluster_per_failed_task(self):
        result = attribute_failures(
            memory(),
            [
                (0, trace("put a cool pot in cabinet.")),
                (1, trace("put a cool mug in shelf.")),
            ],
            top_k=1,
        )

        counts = {
            row.cluster_id: row.failure_count
            for row in result
        }

        self.assertEqual(counts.get("c000"), 2)
        self.assertNotIn("c001", counts)

    def test_episode_indices_are_sorted(self):
        result = attribute_failures(
            memory(),
            [
                (7, trace("put a cool pot in cabinet.")),
                (2, trace("put a cool mug in shelf.")),
            ],
            top_k=1,
        )

        cool = next(
            row for row in result if row.cluster_id == "c000"
        )

        self.assertEqual(cool.episode_indices, (2, 7))

    def test_task_type_filters_attribution(self):
        result = attribute_failures(
            memory(),
            [(0, trace("examine the alarmclock with the desklamp."))],
            top_k=3,
        )

        self.assertEqual(result, [])

    def test_empty_failures(self):
        self.assertEqual(
            attribute_failures(memory(), [], top_k=3),
            [],
        )

    def test_trace_without_task_rejected(self):
        with self.assertRaisesRegex(ValueError, "task"):
            attribute_failures(
                memory(),
                [(
                    0,
                    Trajectory(
                        task="",
                        gamefile="/tmp/mock_game",
                    ),
                )],
                top_k=1,
            )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_planner -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现归因**

创建 `src/evolution/repair_planner.py`：

```python
"""Failure attribution and cluster-level repair planning."""

import json
from dataclasses import dataclass

from scripts.memory.run_evolution import memory_hash
from src.core.trajectory import Trajectory
from src.evolution.memory_clusters import (
    MemoryCluster,
    cluster_memories,
    normalize_lesson,
)
from src.memory.experience import Experience
from src.memory.store import ExperienceStore
from src.memory.updater import MemoryItem


@dataclass(frozen=True)
class FailureAttribution:
    cluster_id: str
    failure_count: int
    episode_indices: tuple[int, ...]


@dataclass(frozen=True)
class ClusterOperation:
    cluster_id: str | None
    operation: str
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
    attribution: tuple[tuple[str, int], ...] = ()


def _task_type(task: str) -> str:
    return ExperienceStore._task_type(task) or "unknown"


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _store(memory: list[MemoryItem]) -> ExperienceStore:
    store = ExperienceStore()

    for item in memory:
        store.add(
            Experience(
                failure_type="memory_evolution",
                lesson=item.lesson,
                source_task=item.source_task,
            ),
            is_new=item.id.startswith(("evo_", "repair_")),
        )

    return store


def _cluster_for_lesson(
    clusters: list[MemoryCluster],
    lesson: str,
    task_type: str | None,
    *,
    similarity_threshold: float = 0.85,
) -> MemoryCluster | None:
    normalized = normalize_lesson(lesson)
    tokens = set(normalized.split())

    for cluster in clusters:
        if (
            task_type is not None
            and task_type not in cluster.task_types
        ):
            continue

        if normalized == cluster.normalized_lesson:
            return cluster

        if (
            _jaccard(
                tokens,
                set(cluster.normalized_lesson.split()),
            )
            >= similarity_threshold
        ):
            return cluster

    return None


def attribute_failures(
    memory: list[MemoryItem],
    failed_episodes: list[tuple[int, Trajectory]],
    *,
    top_k: int = 3,
) -> list[FailureAttribution]:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive int")

    if not failed_episodes:
        return []

    clusters = cluster_memories(memory)
    store = _store(memory)
    counts: dict[str, set[int]] = {
        cluster.cluster_id: set()
        for cluster in clusters
    }

    for index, trace in failed_episodes:
        if not isinstance(index, int) or index < 0:
            raise ValueError("Invalid episode index")

        if not isinstance(trace, Trajectory):
            raise TypeError("failed episode must be a Trajectory")

        if not trace.task:
            raise ValueError("Failed trajectory has no task")

        task_type = _task_type(trace.task)

        for experience in store.retrieve(trace.task, top_k):
            cluster = _cluster_for_lesson(
                clusters,
                experience.lesson,
                task_type,
            )

            if cluster is not None:
                counts[cluster.cluster_id].add(index)

    return [
        FailureAttribution(
            cluster_id=cluster_id,
            failure_count=len(indices),
            episode_indices=tuple(sorted(indices)),
        )
        for cluster_id, indices in counts.items()
        if indices
    ]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_planner -v
```

Expected: `Ran 5 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/repair_planner.py tests/test_repair_planner.py
git commit -m "feat: add failure-to-cluster attribution"
```

---

## Task 5: 簇级修复计划

**Files:**
- Modify: `src/evolution/repair_planner.py`
- Test: `tests/test_repair_planner.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_repair_planner.py` 的 import 中加入：

```python
from src.evolution.repair_planner import (
    ClusterOperation,
    RepairPlan,
    plan_repairs,
)
```

在文件末尾追加：

```python
def removal_event(index, target_id):
    return {
        "episode_index": index,
        "candidate": None,
        "proposal": {
            "operation": "REMOVE",
            "target_id": target_id,
            "new_lesson": "",
            "evidence_refs": ["baseline:critical"],
        },
    }


def edit_event(index, target_id, lesson):
    return {
        "episode_index": index,
        "candidate": {
            "lesson": lesson,
            "source_task": "put a cool mug in shelf.",
        },
        "proposal": {
            "operation": "EDIT",
            "target_id": target_id,
            "new_lesson": lesson,
            "evidence_refs": ["baseline:critical"],
        },
    }


def add_event(index, lesson, source_task):
    return {
        "episode_index": index,
        "candidate": {
            "lesson": lesson,
            "source_task": source_task,
        },
        "proposal": {
            "operation": "ADD",
            "target_id": None,
            "new_lesson": lesson,
            "evidence_refs": ["baseline:critical"],
        },
    }


def make_plan(events, failed_episodes=None, **kwargs):
    return plan_repairs(
        parent_memory=memory(),
        failed_episodes=failed_episodes or [],
        failure_events=events,
        top_k=1,
        round_id=1,
        parent_version="v000",
        **kwargs,
    )


class RepairPlanningTests(unittest.TestCase):
    def test_remove_proposal_upgrades_to_cluster(self):
        plan = make_plan([removal_event(0, "base_0000")])

        self.assertEqual(len(plan.operations), 1)
        operation = plan.operations[0]
        self.assertEqual(
            operation.operation,
            "REMOVE_CLUSTER",
        )
        self.assertEqual(
            set(operation.member_ids),
            {"base_0000", "base_0001"},
        )

    def test_edit_proposal_upgrades_to_cluster_replace(self):
        lesson = "To cool an object in ALFWorld, use the fridge."
        plan = make_plan([
            edit_event(0, "base_0000", lesson),
        ])

        operation = plan.operations[0]
        self.assertEqual(
            operation.operation,
            "REPLACE_CLUSTER",
        )
        self.assertEqual(operation.new_lesson, lesson)
        self.assertEqual(
            set(operation.member_ids),
            {"base_0000", "base_0001"},
        )

    def test_add_matching_cluster_upgrades_to_replace(self):
        plan = make_plan([
            add_event(
                0,
                COOL_A,
                "put a cool mug in shelf.",
            ),
        ])

        operation = plan.operations[0]
        self.assertEqual(
            operation.operation,
            "REPLACE_CLUSTER",
        )
        self.assertEqual(
            set(operation.member_ids),
            {"base_0000", "base_0001"},
        )

    def test_unrelated_add_is_plain_add(self):
        lesson = "Check the exact object type before acting."
        plan = make_plan([
            add_event(0, lesson, "find a cup."),
        ])

        operation = plan.operations[0]
        self.assertEqual(operation.operation, "ADD")
        self.assertIsNone(operation.cluster_id)
        self.assertEqual(operation.member_ids, ())
        self.assertEqual(operation.new_lesson, lesson)

    def test_high_attribution_creates_remove_hypothesis(self):
        failures = [
            (0, trace("put a cool pot in cabinet.")),
            (1, trace("put a cool mug in shelf.")),
            (2, trace("put a cool pot in shelf.")),
        ]

        plan = make_plan([], failed_episodes=failures)

        operations = [
            op for op in plan.operations
            if op.operation == "REMOVE_CLUSTER"
        ]
        self.assertEqual(len(operations), 1)
        self.assertEqual(operations[0].cluster_id, "c000")
        self.assertEqual(
            operations[0].reason,
            "high_failure_attribution",
        )

    def test_max_cluster_operations(self):
        events = [
            removal_event(0, "base_0000"),
            removal_event(1, "base_0002"),
        ]

        plan = make_plan(
            events,
            max_cluster_operations=1,
        )

        cluster_ops = [
            op for op in plan.operations
            if op.cluster_id is not None
        ]
        self.assertEqual(len(cluster_ops), 1)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_planner -v
```

Expected: FAIL with `ImportError: cannot import name 'plan_repairs'`.

- [ ] **Step 3: 实现计划选择**

在 `src/evolution/repair_planner.py` 末尾追加：

```python
def _member_source_task(
    memory: list[MemoryItem],
    member_id: str,
) -> str:
    return next(
        item.source_task
        for item in memory
        if item.id == member_id
    )


def _event_episode(event: dict) -> int:
    index = event.get("episode_index")

    if type(index) is not int or index < 0:
        raise ValueError("Invalid failure event index")

    return index


def _event_proposal(event: dict) -> dict:
    proposal = event.get("proposal")

    return proposal if isinstance(proposal, dict) else {}


def _event_lesson(event: dict) -> str | None:
    candidate = event.get("candidate")

    if not isinstance(candidate, dict):
        return None

    lesson = candidate.get("lesson")

    if isinstance(lesson, str) and lesson.strip():
        return lesson.strip()

    return None


def _event_source_task(event: dict) -> str | None:
    candidate = event.get("candidate")

    if not isinstance(candidate, dict):
        return None

    task = candidate.get("source_task")

    if isinstance(task, str) and task.strip():
        return task.strip()

    return None


def _operation_priority(
    operation: ClusterOperation,
) -> tuple[int, int]:
    return (
        1 if operation.operation == "REPLACE_CLUSTER" else 0,
        len(operation.evidence_event_ids),
    )


def _execute_operations(
    memory: list[MemoryItem],
    operations: tuple[ClusterOperation, ...],
) -> list[MemoryItem]:
    updated = list(memory)

    for operation in operations:
        if operation.operation == "REMOVE_CLUSTER":
            member_ids = set(operation.member_ids)
            missing = member_ids - {
                item.id for item in updated
            }

            if not member_ids or missing:
                raise ValueError(
                    f"Cluster members missing: {sorted(missing)}"
                )

            updated = [
                item for item in updated
                if item.id not in member_ids
            ]

        elif operation.operation == "REPLACE_CLUSTER":
            if (
                operation.cluster_id is None
                or not operation.new_lesson
                or not operation.source_task
                or not operation.evidence_event_ids
            ):
                raise ValueError("Invalid REPLACE_CLUSTER")

            member_ids = set(operation.member_ids)
            missing = member_ids - {
                item.id for item in updated
            }

            if not member_ids or missing:
                raise ValueError(
                    f"Cluster members missing: {sorted(missing)}"
                )

            updated = [
                item for item in updated
                if item.id not in member_ids
            ]

            new_id = (
                f"evo_repair_{operation.evidence_event_ids[0]}"
                f"_{operation.cluster_id}"
            )
            normalized = normalize_lesson(
                operation.new_lesson
            )

            if any(
                item.id == new_id
                or normalize_lesson(item.lesson) == normalized
                for item in updated
            ):
                raise ValueError(
                    "Replacement duplicates existing memory"
                )

            updated.append(
                MemoryItem(
                    id=new_id,
                    lesson=operation.new_lesson.strip(),
                    source_task=operation.source_task.strip(),
                )
            )

        elif operation.operation == "ADD":
            if (
                operation.cluster_id is not None
                or not operation.new_lesson
                or not operation.source_task
                or not operation.evidence_event_ids
            ):
                raise ValueError("Invalid ADD operation")

            new_id = (
                f"evo_repair_{operation.evidence_event_ids[0]}_add"
            )
            normalized = normalize_lesson(
                operation.new_lesson
            )

            if any(
                normalize_lesson(item.lesson) == normalized
                for item in updated
            ):
                raise ValueError(
                    "Added lesson duplicates existing memory"
                )

            if any(item.id == new_id for item in updated):
                raise ValueError(
                    f"Duplicate repair ID: {new_id}"
                )

            updated.append(
                MemoryItem(
                    id=new_id,
                    lesson=operation.new_lesson.strip(),
                    source_task=operation.source_task.strip(),
                )
            )

        else:
            raise ValueError(
                f"Unknown operation: {operation.operation}"
            )

    ids = [item.id for item in updated]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate memory IDs after repair")

    return updated


def plan_repairs(
    *,
    parent_memory: list[MemoryItem],
    failed_episodes: list[tuple[int, Trajectory]],
    failure_events: list[dict],
    top_k: int = 3,
    max_cluster_operations: int = 3,
    max_plain_adds: int = 3,
    min_attributed_failures: int = 3,
    round_id: int = 0,
    parent_version: str = "v000",
    matching_threshold: float = 0.85,
) -> RepairPlan:
    if type(max_cluster_operations) is not int or max_cluster_operations < 0:
        raise ValueError("Invalid max_cluster_operations")

    if type(max_plain_adds) is not int or max_plain_adds < 0:
        raise ValueError("Invalid max_plain_adds")

    if type(min_attributed_failures) is not int or min_attributed_failures < 1:
        raise ValueError("Invalid min_attributed_failures")

    clusters = cluster_memories(parent_memory)
    cluster_by_id = {
        cluster.cluster_id: cluster
        for cluster in clusters
    }
    target_to_cluster = {
        member_id: cluster
        for cluster in clusters
        for member_id in cluster.member_ids
    }

    attributions = attribute_failures(
        parent_memory,
        failed_episodes,
        top_k=top_k,
    )
    failure_counts = {
        row.cluster_id: row.failure_count
        for row in attributions
    }

    cluster_operations: dict[str, ClusterOperation] = {}
    plain_adds: dict[str, ClusterOperation] = {}

    def replacement_or_removal(
        cluster: MemoryCluster,
        lesson: str,
        source_task: str,
        evidence_id: str,
        reason: str,
    ) -> ClusterOperation:
        normalized = normalize_lesson(lesson)
        outside = [
            item for item in parent_memory
            if item.id not in set(cluster.member_ids)
        ]

        if any(
            normalize_lesson(item.lesson) == normalized
            for item in outside
        ):
            return ClusterOperation(
                cluster_id=cluster.cluster_id,
                operation="REMOVE_CLUSTER",
                member_ids=cluster.member_ids,
                new_lesson=None,
                source_task=None,
                evidence_event_ids=(evidence_id,),
                reason="replacement_duplicate_downgraded_to_remove",
            )

        return ClusterOperation(
            cluster_id=cluster.cluster_id,
            operation="REPLACE_CLUSTER",
            member_ids=cluster.member_ids,
            new_lesson=lesson,
            source_task=source_task,
            evidence_event_ids=(evidence_id,),
            reason=reason,
        )

    for event in sorted(
        failure_events,
        key=_event_episode,
    ):
        proposal = _event_proposal(event)
        operation = proposal.get("operation")
        target_id = proposal.get("target_id")
        lesson = _event_lesson(event)
        proposal_lesson = proposal.get("new_lesson")

        if (
            isinstance(proposal_lesson, str)
            and proposal_lesson.strip()
        ):
            lesson = proposal_lesson.strip()

        source_task = _event_source_task(event)
        evidence_id = f"e{_event_episode(event):03d}"

        if (
            operation in ("REMOVE", "EDIT")
            and isinstance(target_id, str)
        ):
            cluster = target_to_cluster.get(target_id)

            if cluster is None:
                continue

            if operation == "EDIT" and lesson:
                candidate = replacement_or_removal(
                    cluster,
                    lesson,
                    source_task
                    or _member_source_task(
                        parent_memory,
                        cluster.member_ids[0],
                    ),
                    evidence_id,
                    "upgrade_edit_to_cluster_replace",
                )
            else:
                candidate = ClusterOperation(
                    cluster_id=cluster.cluster_id,
                    operation="REMOVE_CLUSTER",
                    member_ids=cluster.member_ids,
                    new_lesson=None,
                    source_task=None,
                    evidence_event_ids=(evidence_id,),
                    reason="upgrade_remove_to_cluster_remove",
                )

            existing = cluster_operations.get(
                cluster.cluster_id
            )

            if (
                existing is None
                or _operation_priority(candidate)
                > _operation_priority(existing)
            ):
                cluster_operations[cluster.cluster_id] = candidate

        elif operation == "ADD" and lesson:
            task_type = (
                _task_type(source_task)
                if source_task is not None
                else None
            )
            cluster = _cluster_for_lesson(
                clusters,
                lesson,
                task_type,
                similarity_threshold=matching_threshold,
            )

            if cluster is not None:
                candidate = replacement_or_removal(
                    cluster,
                    lesson,
                    source_task
                    or _member_source_task(
                        parent_memory,
                        cluster.member_ids[0],
                    ),
                    evidence_id,
                    "upgrade_add_to_cluster_replace",
                )
                existing = cluster_operations.get(
                    cluster.cluster_id
                )

                if (
                    existing is None
                    or _operation_priority(candidate)
                    > _operation_priority(existing)
                ):
                    cluster_operations[cluster.cluster_id] = candidate
            else:
                key = normalize_lesson(lesson)

                if key not in plain_adds:
                    plain_adds[key] = ClusterOperation(
                        cluster_id=None,
                        operation="ADD",
                        member_ids=(),
                        new_lesson=lesson,
                        source_task=source_task or "unknown",
                        evidence_event_ids=(evidence_id,),
                        reason="new_lesson",
                    )

    for attribution in sorted(
        attributions,
        key=lambda row: (-row.failure_count, row.cluster_id),
    ):
        if attribution.failure_count < min_attributed_failures:
            continue

        if attribution.cluster_id in cluster_operations:
            continue

        cluster = cluster_by_id[attribution.cluster_id]

        cluster_operations[cluster.cluster_id] = ClusterOperation(
            cluster_id=cluster.cluster_id,
            operation="REMOVE_CLUSTER",
            member_ids=cluster.member_ids,
            new_lesson=None,
            source_task=None,
            evidence_event_ids=tuple(
                f"e{index:03d}"
                for index in attribution.episode_indices
            ),
            reason="high_failure_attribution",
        )

    ordered_cluster_operations = sorted(
        cluster_operations.values(),
        key=lambda operation: (
            -failure_counts.get(
                operation.cluster_id or "",
                0,
            ),
            operation.cluster_id or "",
        ),
    )[:max_cluster_operations]

    replacement_keys = {
        normalize_lesson(operation.new_lesson)
        for operation in ordered_cluster_operations
        if operation.new_lesson is not None
    }

    ordered_plain_adds = [
        operation
        for key, operation in sorted(plain_adds.items())
        if key not in replacement_keys
    ][:max_plain_adds]

    operations = tuple(
        ordered_cluster_operations
    ) + tuple(ordered_plain_adds)

    return RepairPlan(
        round_id=round_id,
        parent_version=parent_version,
        parent_memory_sha256=memory_hash(parent_memory),
        operations=operations,
        attribution=tuple(
            (row.cluster_id, row.failure_count)
            for row in sorted(
                attributions,
                key=lambda row: (-row.failure_count, row.cluster_id),
            )
        ),
    )
```

- [ ] **Step 4: 运行测试确认失败（因为 `apply_repair_plan` 尚未实现，后续 Task 6 补）**

先只运行计划选择测试：

```bash
uv run python -m unittest tests.test_repair_planner.RepairPlanningTests -v
```

Expected: `Ran 6 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/repair_planner.py tests/test_repair_planner.py
git commit -m "feat: add cluster-level repair planning"
```

---

## Task 6: 应用修复计划

**Files:**
- Modify: `src/evolution/repair_planner.py`
- Test: `tests/test_repair_planner.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_repair_planner.py` 的 import 中加入：

```python
from src.evolution.repair_planner import apply_repair_plan
```

在文件末尾追加：

```python
class ApplyRepairPlanTests(unittest.TestCase):
    def test_apply_remove_plan(self):
        plan = make_plan([removal_event(0, "base_0000")])

        updated = apply_repair_plan(memory(), plan)

        self.assertEqual(
            [item.id for item in updated],
            ["base_0002"],
        )

    def test_apply_replace_plan(self):
        lesson = "To cool an object in ALFWorld, use the fridge."
        plan = make_plan([
            edit_event(0, "base_0000", lesson),
        ])

        updated = apply_repair_plan(memory(), plan)

        self.assertEqual(len(updated), 2)
        self.assertEqual(
            {item.id for item in updated},
            {"base_0002", "evo_repair_e000_c000"},
        )
        self.assertEqual(
            next(
                item.lesson
                for item in updated
                if item.id == "evo_repair_e000_c000"
            ),
            lesson,
        )

    def test_apply_plain_add(self):
        lesson = "Check the exact object type before acting."
        plan = make_plan([
            add_event(0, lesson, "find a cup."),
        ])

        updated = apply_repair_plan(memory(), plan)

        self.assertEqual(len(updated), 4)
        self.assertEqual(
            updated[-1].id,
            "evo_repair_e000_add",
        )
        self.assertEqual(updated[-1].lesson, lesson)

    def test_apply_unknown_operation_rejected(self):
        plan = RepairPlan(
            round_id=1,
            parent_version="v000",
            parent_memory_sha256="a" * 64,
            operations=(
                ClusterOperation(
                    cluster_id=None,
                    operation="UNKNOWN",
                    member_ids=(),
                    new_lesson=None,
                    source_task=None,
                    evidence_event_ids=("e000",),
                    reason="test",
                ),
            ),
        )

        with self.assertRaisesRegex(ValueError, "Unknown operation"):
            apply_repair_plan(memory(), plan)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_planner.ApplyRepairPlanTests -v
```

Expected: FAIL with `ImportError: cannot import name 'apply_repair_plan'`.

- [ ] **Step 3: 实现计划应用**

在 `src/evolution/repair_planner.py` 末尾追加：

```python
def apply_repair_plan(
    memory: list[MemoryItem],
    plan: RepairPlan,
) -> list[MemoryItem]:
    if not isinstance(plan, RepairPlan):
        raise TypeError("Expected a RepairPlan")

    return _execute_operations(memory, plan.operations)
```

- [ ] **Step 4: 运行全部 planner 测试**

```bash
uv run python -m unittest tests.test_repair_planner -v
```

Expected: `Ran 15 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/repair_planner.py tests/test_repair_planner.py
git commit -m "feat: apply cluster-level repair plans"
```

---

## Task 7: RepairController 基础与版本状态

**Files:**
- Create: `src/evolution/repair_controller.py`
- Test: `tests/test_repair_controller.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_repair_controller.py`：

```python
import json
import tempfile
import unittest
from pathlib import Path

from scripts.memory.run_evolution import atomic_json
from src.evolution.repair_controller import RepairController
from src.memory.updater import MemoryItem


class RepairControllerStateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.home = Path(temp.name) / "run"
        self.home.mkdir()

        self.controller = RepairController.__new__(
            RepairController
        )
        self.controller.home = self.home

        self.memory = [
            MemoryItem(
                "base_0000",
                "To cool an object, use the fridge.",
                "put a cool mug in shelf.",
            ),
        ]

    def test_save_version_records_acceptance_status(self):
        self.controller.save_version(
            "v000",
            None,
            0,
            self.memory,
        )
        self.controller.save_version(
            "v001",
            "v000",
            1,
            self.memory,
            "ACCEPTED_STABLE",
        )

        base = json.loads(
            (self.home / "versions/v000.json").read_text(
                encoding="utf-8"
            )
        )
        candidate = json.loads(
            (self.home / "versions/v001.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(base["acceptance_status"], "BASE")
        self.assertEqual(
            candidate["acceptance_status"],
            "ACCEPTED_STABLE",
        )

    def test_rejection_log_is_append_only(self):
        self.controller._append_rejection({
            "cluster_id": "c000",
            "reason": "test",
        })
        self.controller._append_rejection({
            "cluster_id": "c001",
            "reason": "test",
        })

        records = json.loads(
            (
                self.home / "repair_rejections.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(
            [row["cluster_id"] for row in records],
            ["c000", "c001"],
        )

    def test_empty_rejection_log(self):
        self.assertEqual(
            self.controller._load_rejections(),
            [],
        )

    def test_invalid_schema_rejected(self):
        self.controller.protocol = {"schema": "wrong"}

        with self.assertRaisesRegex(
            ValueError,
            "continual_repair_v1",
        ):
            self.controller._validate_repair_protocol()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_controller -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现基础类**

创建 `src/evolution/repair_controller.py`：

```python
"""Cumulative repair-mode controller for corrupted memories."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from scripts.memory.run_evolution import atomic_json, memory_hash
from src.core.trajectory import Trajectory
from src.data.manifest import load_manifest
from src.evolution.controller import (
    EvolutionController,
    digest,
    load_json,
)
from src.evolution.repair_gate import mcnemar_exact, repair_gate
from src.evolution.repair_planner import (
    RepairPlan,
    apply_repair_plan,
    plan_repairs,
)
from src.evolution.review_consumer import write_immutable
from src.memory.updater import MemoryItem


REPAIR_CODE_FILES = [
    "src/evolution/memory_clusters.py",
    "src/evolution/repair_gate.py",
    "src/evolution/repair_planner.py",
    "src/evolution/repair_controller.py",
    "scripts/plan_repair_experiment.py",
    "scripts/run_cluster_ablation.py",
    "scripts/run_repair_evolution.py",
    "scripts/evaluate_repair_final.py",
    "src/agents/react_agent.py",
    "src/core/protocol.py",
    "src/core/trajectory.py",
    "src/counterfactual/verifier.py",
    "src/counterfactual/replay.py",
    "src/analysis/failure_analyzer.py",
    "src/memory/updater.py",
    "src/memory/store.py",
    "src/memory/state_tracker.py",
    "scripts/memory/run_evolution.py",
]

ACCEPTANCE_STATUSES = {
    "BASE",
    "PENDING",
    "ACCEPTED_STABLE",
    "ACCEPTED_PROVISIONAL",
    "REJECTED",
}

POLICY_KEYS = {
    "stable_min_net_gain",
    "stable_alpha",
    "provisional_min_net_gain",
    "provisional_alpha",
    "max_regression_ratio",
    "max_step_penalty",
}


class RepairController(EvolutionController):
    def __init__(
        self,
        *,
        run_name: str,
        mode: str,
        pilot: bool,
        protocol_root: str | Path | None = None,
    ):
        if mode != "dynamic":
            raise ValueError(
                "Repair mode requires dynamic mode"
            )

        super().__init__(
            run_name=run_name,
            mode=mode,
            pilot=pilot,
            protocol_root=protocol_root,
            reference_memory=False,
        )

        self._validate_repair_protocol()

        self.repair_policy = dict(
            self.protocol["repair_policy"]
        )
        self.max_cluster_operations = self.protocol[
            "max_cluster_operations_per_round"
        ]
        self.max_plain_adds = self.protocol[
            "max_plain_adds_per_round"
        ]
        self.min_attributed_failures = self.protocol[
            "min_attributed_failures"
        ]

        self.frozen_config = {
            "schema": "continual_repair_v1",
            "protocol_sha256": digest(
                self.protocol_path
            ),
            "mode": self.mode,
            "pilot": self.pilot,
            "code_sha256": {
                path: digest(Path(path))
                for path in REPAIR_CODE_FILES
            },
            "protocol_root": str(
                self.root.resolve()
            ),
            "memory_profile": "corrupt32",
            "initial_memory_sha256": digest(
                self.initial_path
            ),
        }

    def _validate_repair_protocol(self):
        if self.protocol.get("schema") != "continual_repair_v1":
            raise ValueError(
                "Expected continual_repair_v1 protocol"
            )

        required = {
            "repair_dev",
            "repair_dev_sha256",
            "repair_dev_tasks",
            "max_cluster_operations_per_round",
            "max_plain_adds_per_round",
            "min_attributed_failures",
            "repair_target_successes",
            "repair_target_alpha",
            "repair_policy",
        }
        missing = required - set(self.protocol)

        if missing:
            raise ValueError(
                f"Missing repair protocol fields: {sorted(missing)}"
            )

        max_clusters = self.protocol[
            "max_cluster_operations_per_round"
        ]
        max_adds = self.protocol["max_plain_adds_per_round"]
        min_failures = self.protocol["min_attributed_failures"]

        if type(max_clusters) is not int or not 0 <= max_clusters <= 10:
            raise ValueError("Invalid max cluster operations")

        if type(max_adds) is not int or not 0 <= max_adds <= 10:
            raise ValueError("Invalid max plain adds")

        if type(min_failures) is not int or min_failures < 1:
            raise ValueError("Invalid min attributed failures")

        target = self.protocol["repair_target_successes"]

        if (
            type(target) is not int
            or not 1 <= target <= self.protocol["validation_tasks"]
        ):
            raise ValueError("Invalid repair target successes")

        alpha = self.protocol["repair_target_alpha"]

        if not 0.0 < alpha < 1.0:
            raise ValueError("Invalid repair target alpha")

        policy = self.protocol["repair_policy"]

        if not isinstance(policy, dict):
            raise ValueError("repair_policy must be an object")

        if not POLICY_KEYS <= set(policy):
            raise ValueError("repair_policy is incomplete")

        dev_path = Path(self.protocol["repair_dev"])

        if not dev_path.is_file():
            raise FileNotFoundError(dev_path)

        if digest(dev_path) != self.protocol["repair_dev_sha256"]:
            raise RuntimeError("Repair-dev manifest changed")

        games = load_manifest(dev_path)

        if len(games) != self.protocol["repair_dev_tasks"]:
            raise RuntimeError("Repair-dev size mismatch")

    def save_version(
        self,
        version: str,
        parent: str | None,
        round_id: int,
        memory: list[MemoryItem],
        acceptance_status: str | None = None,
    ):
        if acceptance_status is None:
            acceptance_status = (
                "BASE" if version == "v000" else "REJECTED"
            )

        if acceptance_status not in ACCEPTANCE_STATUSES:
            raise ValueError(
                f"Invalid acceptance status: {acceptance_status}"
            )

        path = (
            self.home
            / "versions"
            / f"{version}.json"
        )

        record = {
            "version": version,
            "parent": parent,
            "round": round_id,
            "memory_hash": memory_hash(memory),
            "memory_size": len(memory),
            "acceptance_status": acceptance_status,
            "memory": [
                asdict(item)
                for item in memory
            ],
        }

        if path.exists():
            if load_json(path) != record:
                raise RuntimeError(
                    "Existing version snapshot differs"
                )
        else:
            atomic_json(path, record)

    def initialize(self):
        state = super().initialize()
        state_file = self.home / "state.json"

        if "stable_version" not in state:
            state["stable_version"] = state[
                "active_version"
            ]
            atomic_json(state_file, state)

        stable_path = (
            self.home
            / "versions"
            / f"{state['stable_version']}.json"
        )

        if not stable_path.is_file():
            raise RuntimeError(
                "Stable version snapshot is missing"
            )

        return state

    def _rejections_path(self) -> Path:
        return self.home / "repair_rejections.json"

    def _load_rejections(self) -> list[dict]:
        path = self._rejections_path()

        if not path.exists():
            return []

        records = load_json(path)

        if not isinstance(records, list):
            raise ValueError("Invalid rejection log")

        return records

    def _append_rejection(self, record: dict) -> None:
        records = self._load_rejections()
        records.append(record)
        atomic_json(self._rejections_path(), records)

    def _result_fingerprint(self, result: dict) -> str:
        payload = json.dumps(
            result,
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_controller -v
```

Expected: `Ran 4 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/repair_controller.py tests/test_repair_controller.py
git commit -m "feat: add repair controller state and version handling"
```

---

## Task 8: 累积 run_round、run、status、rollback

**Files:**
- Modify: `src/evolution/repair_controller.py`
- Test: `tests/test_repair_controller.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_repair_controller.py` 的 import 中加入：

```python
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.memory.run_evolution import memory_hash
from src.evolution.repair_planner import (
    ClusterOperation,
    RepairPlan,
)
```

在文件末尾追加：

```python
def rows(pattern):
    return [
        {
            "game_id": f"v{index:03d}",
            "success": bool(value),
            "decision_steps": 10,
        }
        for index, value in enumerate(pattern)
    ]


class RepairControllerRoundTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.home = Path(temp.name) / "run"
        self.home.mkdir()

        self.memory = [
            MemoryItem(
                "base_0000",
                "To cool an object, use the fridge.",
                "put a cool mug in shelf.",
            ),
            MemoryItem(
                "base_0001",
                "To cool an object, use the fridge.",
                "put a cool pot in shelf.",
            ),
            MemoryItem(
                "base_0002",
                "To clean an object, use the sinkbasin.",
                "clean a fork.",
            ),
        ]

        controller = RepairController.__new__(
            RepairController
        )
        controller.home = self.home
        controller.mode = "dynamic"
        controller.pilot = False
        controller.rounds = 2
        controller.top_k = 1
        controller.max_cluster_operations = 3
        controller.max_plain_adds = 3
        controller.min_attributed_failures = 3
        controller.repair_policy = {
            "stable_min_net_gain": 5,
            "stable_alpha": 0.05,
            "provisional_min_net_gain": 4,
            "provisional_alpha": 0.10,
            "max_regression_ratio": 0.5,
            "max_step_penalty": 2.0,
        }
        controller.protocol = {
            "repair_target_successes": 105,
            "repair_target_alpha": 0.05,
        }
        controller.learn_sets = [
            [SimpleNamespace(id="game_1")],
            [SimpleNamespace(id="game_2")],
        ]
        controller.validation_games = [
            SimpleNamespace(id=f"v{index:03d}")
            for index in range(20)
        ]

        controller.save_version(
            "v000",
            None,
            0,
            self.memory,
        )
        atomic_json(
            self.home / "state.json",
            {
                "active_version": "v000",
                "stable_version": "v000",
                "completed_rounds": 0,
            },
        )

        controller.initialize = lambda: self.read_state()
        controller.do_learning = Mock(
            return_value=[
                (
                    0,
                    None,
                    SimpleNamespace(
                        success=False,
                        task="put a cool mug in shelf.",
                    ),
                )
            ]
        )
        controller.process_failure = Mock(
            return_value=self.memory
        )
        controller._events_for_failures = (
            lambda rd, failures: []
        )
        controller.retrieval_changes = Mock(
            return_value=1
        )
        controller.eval_version = Mock(
            side_effect=self.evaluate
        )

        self.controller = controller
        self.rows_by_version = {}
        self.plan = self.make_plan()

    def read_state(self):
        return json.loads(
            (self.home / "state.json").read_text(
                encoding="utf-8"
            )
        )

    def make_plan(self):
        return RepairPlan(
            round_id=1,
            parent_version="v000",
            parent_memory_sha256=memory_hash(self.memory),
            operations=(
                ClusterOperation(
                    cluster_id="c000",
                    operation="REMOVE_CLUSTER",
                    member_ids=("base_0000", "base_0001"),
                    new_lesson=None,
                    source_task=None,
                    evidence_event_ids=("e000",),
                    reason="test",
                ),
            ),
        )

    def evaluate(self, version, memory):
        return self.rows_by_version[version]

    def run_round(self, round_id, parent, stable):
        with patch(
            "src.evolution.repair_controller.plan_repairs",
            return_value=self.plan,
        ), patch(
            "src.evolution.repair_controller.Trajectory.load_json",
            return_value=SimpleNamespace(success=False),
        ):
            return self.controller.run_round(
                round_id,
                parent,
                stable,
            )

    def test_stable_repair_advances_active_and_stable(self):
        self.rows_by_version = {
            "v000": rows([False] * 10 + [True] * 10),
            "v001": rows(
                [True] * 6 + [False] * 4 + [True] * 10
            ),
        }

        active, stable = self.run_round(
            1, "v000", "v000"
        )

        self.assertEqual(active, "v001")
        self.assertEqual(stable, "v001")

        snapshot = json.loads(
            (self.home / "versions/v001.json").read_text(
                encoding="utf-8"
            )
        )
        decision = json.loads(
            (
                self.home
                / "rounds/round_01/decision.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(
            snapshot["acceptance_status"],
            "ACCEPTED_STABLE",
        )
        self.assertEqual(
            decision["acceptance_status"],
            "ACCEPTED_STABLE",
        )
        self.assertEqual(decision["parent"], "v000")

    def test_rejected_repair_is_logged(self):
        self.rows_by_version = {
            "v000": rows([False] * 10 + [True] * 10),
            "v001": rows([False] * 10 + [True] * 10),
        }

        active, stable = self.run_round(
            1, "v000", "v000"
        )

        self.assertEqual(active, "v000")
        self.assertEqual(stable, "v000")

        rejections = json.loads(
            (
                self.home / "repair_rejections.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(len(rejections), 1)
        self.assertEqual(rejections[0]["cluster_id"], "c000")

    def test_cumulative_parent_is_previous_active(self):
        self.rows_by_version = {
            "v001": rows([False] * 8 + [True] * 12),
            "v002": rows(
                [True] * 6 + [False] * 2 + [True] * 12
            ),
        }

        self.controller.save_version(
            "v001",
            "v000",
            1,
            self.memory,
            "ACCEPTED_STABLE",
        )
        atomic_json(
            self.home / "state.json",
            {
                "active_version": "v001",
                "stable_version": "v001",
                "completed_rounds": 1,
            },
        )

        self.plan = RepairPlan(
            round_id=2,
            parent_version="v001",
            parent_memory_sha256=memory_hash(self.memory),
            operations=(
                ClusterOperation(
                    cluster_id="c001",
                    operation="REMOVE_CLUSTER",
                    member_ids=("base_0002",),
                    new_lesson=None,
                    source_task=None,
                    evidence_event_ids=("e000",),
                    reason="test",
                ),
            ),
        )

        active, stable = self.run_round(
            2, "v001", "v001"
        )

        self.assertEqual(active, "v002")
        self.assertEqual(stable, "v002")
        decision = json.loads(
            (
                self.home
                / "rounds/round_02/decision.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(decision["parent"], "v001")

    def test_rollback_only_to_stable_ancestor(self):
        self.controller.save_version(
            "v001",
            "v000",
            1,
            self.memory,
            "ACCEPTED_STABLE",
        )
        self.controller.save_version(
            "v002",
            "v001",
            2,
            self.memory,
            "ACCEPTED_PROVISIONAL",
        )
        atomic_json(
            self.home / "state.json",
            {
                "active_version": "v002",
                "stable_version": "v001",
                "completed_rounds": 2,
            },
        )

        self.controller.rollback("v001")

        state = self.read_state()
        self.assertEqual(state["active_version"], "v001")
        self.assertEqual(state["stable_version"], "v001")

        with self.assertRaisesRegex(
            ValueError,
            "stable ancestor",
        ):
            self.controller.rollback("v002")
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_controller.RepairControllerRoundTests -v
```

Expected: FAIL with `AttributeError: 'RepairController' object has no attribute 'run_round'`.

- [ ] **Step 3: 实现累积流程**

在 `src/evolution/repair_controller.py` 的 `RepairController` 类末尾追加：

```python
    def _events_for_failures(
        self,
        round_dir: Path,
        failures: list[tuple[int, object, object]],
    ) -> list[dict]:
        events = []

        for index, _, _ in failures:
            path = (
                round_dir
                / "failures"
                / f"episode_{index:03d}"
                / "event.json"
            )

            if not path.is_file():
                raise RuntimeError(
                    f"Missing failure event: {path}"
                )

            event = load_json(path)
            events.append({
                "episode_index": index,
                "candidate": event.get("candidate"),
                "proposal": event.get("proposal"),
            })

        return events

    def _learning_failure_count(
        self,
        round_dir: Path,
        round_id: int,
    ) -> int:
        total = 0

        for index in range(
            len(self.learn_sets[round_id - 1])
        ):
            trace = Trajectory.load_json(
                str(
                    round_dir
                    / "learning"
                    / f"episode_{index:03d}.json"
                )
            )
            total += int(not trace.success)

        return total

    def run_round(
        self,
        round_id: int,
        parent: str,
        stable_parent: str,
    ) -> tuple[str, str]:
        round_dir = (
            self.home
            / "rounds"
            / f"round_{round_id:02d}"
        )
        decision_path = round_dir / "decision.json"

        if decision_path.exists():
            decision = load_json(decision_path)
            return (
                decision["active_after"],
                decision["stable_after"],
            )

        parent_memory = self.load_version(parent)

        failures = self.do_learning(
            round_dir,
            self.learn_sets[round_id - 1],
            parent_memory,
        )

        evidence_memory = list(parent_memory)

        for index, _, trace in failures:
            evidence_memory = self.process_failure(
                round_dir,
                index,
                trace,
                evidence_memory,
            )

        failure_events = self._events_for_failures(
            round_dir,
            failures,
        )

        plan = plan_repairs(
            parent_memory=parent_memory,
            failed_episodes=[
                (index, trace)
                for index, _, trace in failures
            ],
            failure_events=failure_events,
            top_k=self.top_k,
            max_cluster_operations=self.max_cluster_operations,
            max_plain_adds=self.max_plain_adds,
            min_attributed_failures=(
                self.min_attributed_failures
            ),
            round_id=round_id,
            parent_version=parent,
        )

        parent_hash = memory_hash(parent_memory)
        blocked = {
            (
                row.get("cluster_id"),
                row.get("parent_memory_sha256"),
            )
            for row in self._load_rejections()
        }
        filtered = tuple(
            operation
            for operation in plan.operations
            if not (
                operation.cluster_id is not None
                and (
                    operation.cluster_id,
                    parent_hash,
                ) in blocked
            )
        )
        plan = replace(plan, operations=filtered)

        plan_record = {
            "schema": "repair_plan_v1",
            "round": round_id,
            "parent": parent,
            "parent_memory_sha256": parent_hash,
            "attribution": [
                list(row)
                for row in plan.attribution
            ],
            "operations": [
                asdict(operation)
                for operation in plan.operations
            ],
        }

        plan_path = (
            self.home
            / "repair_plans"
            / f"round_{round_id:02d}.json"
        )
        write_immutable(plan_path, plan_record)

        candidate_memory = apply_repair_plan(
            parent_memory,
            plan,
        )
        learning_failures = self._learning_failure_count(
            round_dir,
            round_id,
        )

        def save_decision(
            active: str,
            stable: str,
            candidate: str | None,
            status: str,
            result: dict,
            retrieval_changes: int,
        ):
            write_immutable(
                decision_path,
                {
                    "schema": "repair_decision_v1",
                    "round": round_id,
                    "parent": parent,
                    "candidate": candidate,
                    "active_after": active,
                    "stable_after": stable,
                    "acceptance_status": status,
                    "repair_plan": plan_record,
                    "result": result,
                    "retrieval_changes": retrieval_changes,
                    "learning_failures": learning_failures,
                    "failure_event_indices": [
                        event["episode_index"]
                        for event in failure_events
                    ],
                },
            )

        if memory_hash(candidate_memory) == parent_hash:
            save_decision(
                parent,
                stable_parent,
                None,
                "NO_CHANGE",
                {
                    "status": "NO_CHANGE",
                    "accept": False,
                    "reason": "no_memory_change",
                },
                0,
            )
            print(
                f"[repair round {round_id}] no_memory_change",
                flush=True,
            )
            return parent, stable_parent

        candidate_id = f"v{round_id:03d}"

        retrieval_changes = self.retrieval_changes(
            parent_memory,
            candidate_memory,
        )

        if retrieval_changes == 0:
            self.save_version(
                candidate_id,
                parent,
                round_id,
                candidate_memory,
                "REJECTED",
            )
            save_decision(
                parent,
                stable_parent,
                candidate_id,
                "REJECTED",
                {
                    "status": "REJECTED",
                    "accept": False,
                    "reason": "same_validation_prompts",
                },
                0,
            )
            print(
                f"[repair round {round_id}] "
                "same_validation_prompts",
                flush=True,
            )
            return parent, stable_parent

        base_eval = self.eval_version(
            parent,
            parent_memory,
        )
        candidate_eval = self.eval_version(
            candidate_id,
            candidate_memory,
        )
        result = repair_gate(
            base_eval,
            candidate_eval,
            **self.repair_policy,
        )
        status = result["status"]

        self.save_version(
            candidate_id,
            parent,
            round_id,
            candidate_memory,
            status,
        )

        if status == "REJECTED":
            result_hash = self._result_fingerprint(
                result
            )

            for operation in plan.operations:
                if operation.cluster_id is None:
                    continue

                self._append_rejection({
                    "round": round_id,
                    "parent_version": parent,
                    "parent_memory_sha256": parent_hash,
                    "cluster_id": operation.cluster_id,
                    "operation": operation.operation,
                    "validation_result_sha256": result_hash,
                    "reason": result["reason"],
                })

            active = parent
            stable = stable_parent
        else:
            active = candidate_id
            stable = (
                candidate_id
                if status == "ACCEPTED_STABLE"
                else stable_parent
            )

        save_decision(
            active,
            stable,
            candidate_id,
            status,
            result,
            retrieval_changes,
        )

        print(
            f"[repair round {round_id}] "
            f"{status} {result['reason']} "
            f"active={active} stable={stable}",
            flush=True,
        )

        return active, stable

    def _validation_rows(
        self,
        version: str,
    ) -> list[dict] | None:
        rows = []

        for index, game in enumerate(
            self.validation_games
        ):
            path = (
                self.home
                / "validation"
                / version
                / f"episode_{index:03d}.json"
            )

            if not path.is_file():
                return None

            trace = Trajectory.load_json(str(path))
            rows.append({
                "game_id": game.id,
                "success": bool(trace.success),
                "decision_steps": len(trace.steps),
            })

        return rows

    def stable_meets_target(self, stable: str) -> bool:
        base = self._validation_rows("v000")
        candidate = self._validation_rows(stable)

        if base is None or candidate is None:
            return False

        successes = sum(
            row["success"] for row in candidate
        )

        if (
            successes
            < self.protocol["repair_target_successes"]
        ):
            return False

        improved = sum(
            not base_row["success"]
            and cand_row["success"]
            for base_row, cand_row in zip(
                base, candidate
            )
        )
        regressed = sum(
            base_row["success"]
            and not cand_row["success"]
            for base_row, cand_row in zip(
                base, candidate
            )
        )

        return (
            mcnemar_exact(improved, regressed)
            < self.protocol["repair_target_alpha"]
        )

    def run(self, max_rounds=None):
        state = self.initialize()

        target = (
            self.rounds
            if max_rounds is None
            else min(max_rounds, self.rounds)
        )

        for round_id in range(
            state["completed_rounds"] + 1,
            target + 1,
        ):
            active, stable = self.run_round(
                round_id,
                state["active_version"],
                state["stable_version"],
            )

            state = {
                **state,
                "active_version": active,
                "stable_version": stable,
                "completed_rounds": round_id,
            }

            atomic_json(
                self.home / "state.json",
                state,
            )

            if (
                stable != "v000"
                and self.stable_meets_target(stable)
            ):
                print(
                    "Repair target reached; stopping.",
                    flush=True,
                )
                break

        print(
            f"Active version: {state['active_version']}; "
            f"stable: {state['stable_version']}; "
            f"completed rounds={state['completed_rounds']}"
        )

    def status(self):
        state = self.initialize()

        print(
            json.dumps(
                state,
                ensure_ascii=False,
                indent=2,
            )
        )

        for path in sorted(
            (self.home / "rounds").glob(
                "round_*/decision.json"
            )
        ):
            row = load_json(path)
            result = row.get("result") or {}

            print(
                f"Round {row['round']}: "
                f"{row.get('acceptance_status')} "
                f"active={row.get('active_after')} "
                f"stable={row.get('stable_after')} "
                f"reason={result.get('reason')}"
            )

    def rollback(self, version: str):
        state = self.initialize()
        stable = state["stable_version"]

        if (
            version == stable
            and state["active_version"] == stable
        ):
            print(
                f"Version {version} is already stable"
            )
            return

        ancestor = stable
        visited = set()

        while ancestor is not None:
            if ancestor == version:
                break

            if ancestor in visited:
                raise RuntimeError(
                    "Version ancestry cycle"
                )

            visited.add(ancestor)

            snapshot = load_json(
                self.home
                / "versions"
                / f"{ancestor}.json"
            )
            ancestor = snapshot.get("parent")

        if ancestor is None:
            raise ValueError(
                "Rollback target is not a stable ancestor"
            )

        state["active_version"] = version
        state["stable_version"] = version

        atomic_json(
            self.home / "state.json",
            state,
        )

        print(
            f"Active version rolled back to {version}"
        )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_controller -v
```

Expected: `Ran 8 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add src/evolution/repair_controller.py tests/test_repair_controller.py
git commit -m "feat: add cumulative repair run and rollback"
```

---

## Task 9: 冻结 repair-dev 与 repair 协议

**Files:**
- Create: `scripts/plan_repair_experiment.py`
- Test: `tests/test_repair_split.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_repair_split.py`：

```python
import unittest
from pathlib import Path

from scripts.plan_repair_experiment import select_dev
from scripts.run_unified_pilot import TASK_TYPES
from src.data.alfworld_data import GameExample


def make_games(per_type):
    games = []

    for task_type in TASK_TYPES:
        for index in range(per_type):
            games.append(
                GameExample(
                    id=f"train:{task_type}_{index:02d}",
                    split="train",
                    game_file=Path(
                        f"/tmp/{task_type}_{index:02d}.tw-pddl"
                    ),
                    task_type=task_type,
                )
            )

    return games


class RepairSplitTests(unittest.TestCase):
    def test_selects_20_per_type(self):
        selected, per_type = select_dev(
            make_games(25),
            set(),
        )

        self.assertEqual(per_type, 20)
        self.assertEqual(len(selected), 120)

        for task_type in TASK_TYPES:
            self.assertEqual(
                sum(
                    game.task_type == task_type
                    for game in selected
                ),
                20,
            )

    def test_excludes_ids(self):
        excluded = {
            f"train:{task_type}_00"
            for task_type in TASK_TYPES
        }

        selected, _ = select_dev(
            make_games(25),
            excluded,
        )

        self.assertFalse(
            excluded & {game.id for game in selected}
        )

    def test_falls_back_to_10_per_type(self):
        selected, per_type = select_dev(
            make_games(15),
            set(),
        )

        self.assertEqual(per_type, 10)
        self.assertEqual(len(selected), 60)

    def test_insufficient_games_raise(self):
        with self.assertRaisesRegex(
            RuntimeError,
            "Insufficient",
        ):
            select_dev(make_games(5), set())

    def test_selected_ids_are_unique(self):
        selected, _ = select_dev(
            make_games(25),
            set(),
        )
        ids = [game.id for game in selected]

        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_split -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现冻结脚本**

创建 `scripts/plan_repair_experiment.py`：

```python
"""Freeze repair-dev tasks and the repair protocol."""

import argparse
import random
import shutil
from pathlib import Path

from scripts.run_unified_pilot import (
    AUDIT_PATH,
    TASK_TYPES,
    collect_train_ids,
    exclusion_sources,
    read_json,
    save_immutable,
    sha,
)
from src.data.alfworld_data import (
    default_data_root,
    discover_games,
)
from src.data.manifest import load_manifest, save_manifest


ROOT = Path(
    "outputs/continual_repair_corrupt32_qwen38_chat"
)
TEMPLATE = Path(
    "outputs/continual_formal_corrupt32_qwen38_chat"
)
PROTOCOL = ROOT / "protocol.json"
SEED = 20261129
PER_TYPE_OPTIONS = (20, 10)


def source_paths():
    paths = set(exclusion_sources())

    paths.update(
        Path("outputs").glob(
            "unified_evolution_v*/**/protocol.json"
        )
    )
    paths.update(
        Path("outputs").glob(
            "unified_evolution_v*/**/validation*.json"
        )
    )
    paths.update(
        Path("outputs").glob(
            "unified_evolution_v*/**/*audit*.json"
        )
    )
    paths.update(TEMPLATE.glob("*.json"))

    return sorted(
        path
        for path in paths
        if path.is_file()
        and not path.is_relative_to(ROOT)
    )


def collect_excluded():
    audit = read_json(AUDIT_PATH)
    excluded = {
        row["game_id"]
        for row in audit["records"]
    }
    source_hashes = {}

    for path in source_paths():
        source_hashes[str(path)] = sha(path)
        collect_train_ids(read_json(path), excluded)

    return excluded, source_hashes


def select_dev(games, excluded, per_type_options=PER_TYPE_OPTIONS):
    available = {
        task_type: []
        for task_type in TASK_TYPES
    }

    for game in games:
        if (
            game.id not in excluded
            and game.task_type in available
        ):
            available[game.task_type].append(game)

    for per_type in per_type_options:
        selected = []
        complete = True

        for index, task_type in enumerate(TASK_TYPES):
            candidates = sorted(
                available[task_type],
                key=lambda game: game.id,
            )
            random.Random(SEED + index).shuffle(candidates)

            if len(candidates) < per_type:
                complete = False
                break

            selected.extend(candidates[:per_type])

        if not complete:
            continue

        ids = [game.id for game in selected]

        if len(ids) != len(set(ids)):
            raise RuntimeError(
                "Selected repair-dev IDs are not unique"
            )

        return selected, per_type

    raise RuntimeError(
        "Insufficient unused Train games for repair-dev"
    )


def copy_assets(template):
    ROOT.mkdir(parents=True, exist_ok=False)

    names = [
        f"learning_round_{index:02d}.json"
        for index in range(1, template["rounds"] + 1)
    ]
    names.extend([
        "validation.json",
        "final_holdout.json",
        "initial_memory_corrupt32.json",
    ])

    for name in names:
        source = TEMPLATE / name

        if not source.is_file():
            raise FileNotFoundError(source)

        shutil.copyfile(source, ROOT / name)

    return names


def create():
    if PROTOCOL.exists():
        audit()
        return

    if ROOT.exists() and any(ROOT.iterdir()):
        raise RuntimeError(
            "Partially initialized repair directory"
        )

    template = read_json(TEMPLATE / "protocol.json")
    excluded, source_hashes = collect_excluded()

    selected, per_type = select_dev(
        discover_games(
            default_data_root(),
            "train",
        ),
        excluded,
    )

    copied = copy_assets(template)
    save_manifest(
        selected,
        ROOT / "repair_dev.json",
        seed=SEED,
    )

    manifest_names = copied + ["repair_dev.json"]
    manifests = {
        name: sha(ROOT / name)
        for name in manifest_names
    }

    all_games = list(selected)

    for index in range(1, template["rounds"] + 1):
        all_games.extend(
            load_manifest(
                ROOT / f"learning_round_{index:02d}.json"
            )
        )

    all_games.extend(
        load_manifest(ROOT / "validation.json")
    )
    all_games.extend(
        load_manifest(ROOT / "final_holdout.json")
    )

    memory_path = ROOT / "initial_memory_corrupt32.json"

    protocol = {
        "schema": "continual_repair_v1",
        "status": "FROZEN",
        "seed": SEED,
        "model": template["model"],
        "max_steps": template["max_steps"],
        "top_k": template["top_k"],
        "rounds": template["rounds"],
        "learning_tasks_per_round": (
            template["learning_tasks_per_round"]
        ),
        "validation_tasks": template["validation_tasks"],
        "repair_dev_tasks": len(selected),
        "max_failures_per_round": (
            template["max_failures_per_round"]
        ),
        "max_counterfactual_actions_per_failure": (
            template[
                "max_counterfactual_actions_per_failure"
            ]
        ),
        "retrieval": template["retrieval"],
        "state_tracking": template["state_tracking"],
        "methods": template["methods"],
        "selection_policy": template["selection_policy"],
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
            "max_step_penalty": 2.0,
        },
        "initial_memory": str(memory_path),
        "initial_memory_sha256": sha(memory_path),
        "repair_dev": str(ROOT / "repair_dev.json"),
        "repair_dev_sha256": sha(
            ROOT / "repair_dev.json"
        ),
        "manifests": manifests,
        "game_asset_sha256": {
            str(game.game_file): sha(game.game_file)
            for game in all_games
        },
        "source_protocol_sha256": sha(
            TEMPLATE / "protocol.json"
        ),
        "source_exclusion_hashes": source_hashes,
        "historical_excluded_ids": len(excluded),
    }

    save_immutable(PROTOCOL, protocol)
    audit()


def audit():
    protocol = read_json(PROTOCOL)

    if (
        protocol.get("schema") != "continual_repair_v1"
        or protocol.get("status") != "FROZEN"
        or protocol.get("rounds") != 10
        or protocol.get("learning_tasks_per_round") != 72
        or protocol.get("validation_tasks") != 120
    ):
        raise RuntimeError("Invalid repair protocol")

    if sha(TEMPLATE / "protocol.json") != protocol[
        "source_protocol_sha256"
    ]:
        raise RuntimeError("Source protocol changed")

    for name, expected in protocol["manifests"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(
                f"Manifest changed: {name}"
            )

    if sha(ROOT / "initial_memory_corrupt32.json") != protocol[
        "initial_memory_sha256"
    ]:
        raise RuntimeError("Initial memory changed")

    if sha(ROOT / "repair_dev.json") != protocol[
        "repair_dev_sha256"
    ]:
        raise RuntimeError("Repair-dev manifest changed")

    for path, expected in protocol[
        "game_asset_sha256"
    ].items():
        if sha(path) != expected:
            raise RuntimeError(
                f"Game asset changed: {path}"
            )

    for path, expected in protocol[
        "source_exclusion_hashes"
    ].items():
        if sha(path) != expected:
            raise RuntimeError(
                f"Exclusion source changed: {path}"
            )

    learning = []

    for index in range(1, 11):
        games = load_manifest(
            ROOT / f"learning_round_{index:02d}.json"
        )

        if len(games) != 72:
            raise RuntimeError("Invalid learning round")

        learning.extend(games)

    validation = load_manifest(ROOT / "validation.json")
    final = load_manifest(ROOT / "final_holdout.json")
    dev = load_manifest(ROOT / "repair_dev.json")

    if len(validation) != 120 or len(dev) != protocol[
        "repair_dev_tasks"
    ]:
        raise RuntimeError("Invalid manifest size")

    current_ids = {
        game.id
        for game in learning + validation + final
    }
    dev_ids = {game.id for game in dev}
    ids = [
        game.id
        for game in learning + validation + final + dev
    ]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Repair manifest overlap detected"
        )

    if current_ids & dev_ids:
        raise RuntimeError(
            "Repair-dev overlaps learning/validation/final"
        )

    excluded, _ = collect_excluded()
    historical = excluded - current_ids

    if historical & dev_ids:
        raise RuntimeError(
            "Repair-dev overlaps historical experiments"
        )

    print("========== REPAIR EXPERIMENT PROTOCOL ==========")
    print("Model:", protocol["model"])
    print("Learning: 10 rounds x 72")
    print("Validation:", len(validation))
    print("Repair-dev:", len(dev))
    print("Final holdout:", len(final))
    print("Historical excluded IDs:", len(excluded))
    print("Repair target:", protocol["repair_target_successes"], "/120")
    print("Protocol:", PROTOCOL)
    print("AUDIT PASS | LLM calls: 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=("plan", "audit"),
    )
    args = parser.parse_args()

    if args.stage == "plan":
        create()
    else:
        audit()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_split -v
```

Expected: `Ran 5 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add scripts/plan_repair_experiment.py tests/test_repair_split.py
git commit -m "feat: freeze repair-dev split and repair protocol"
```

---

## Task 10: 整簇消融诊断脚本

**Files:**
- Create: `scripts/run_cluster_ablation.py`
- Test: `tests/test_repair_scripts.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_repair_scripts.py`：

```python
import unittest
from pathlib import Path

from scripts.run_cluster_ablation import build_conditions
from src.memory.updater import MemoryItem


COOL = "To cool an object in ALFWorld, place it in the fridge."
CLEAN = "To clean an object in ALFWorld, use the sinkbasin."


def memory():
    return [
        MemoryItem(
            "base_0000",
            COOL,
            "put a cool mug in shelf.",
        ),
        MemoryItem(
            "base_0001",
            COOL,
            "put a cool pot in shelf.",
        ),
        MemoryItem(
            "base_0002",
            CLEAN,
            "clean a fork.",
        ),
    ]


class AblationConditionTests(unittest.TestCase):
    def test_builds_baseline_and_removals(self):
        conditions = build_conditions(memory())

        self.assertEqual(conditions[0][0], "baseline")
        self.assertEqual(
            [item.id for item in conditions[0][1]],
            ["base_0000", "base_0001", "base_0002"],
        )
        self.assertEqual(
            [row[0] for row in conditions[1:]],
            ["remove_c000", "remove_c001"],
        )

    def test_removal_removes_whole_cluster(self):
        conditions = build_conditions(memory())
        remove_cool = conditions[1][1]

        self.assertEqual(
            [item.id for item in remove_cool],
            ["base_0002"],
        )

    def test_cluster_metadata_attached(self):
        conditions = build_conditions(memory())

        self.assertIsNone(conditions[0][2])
        self.assertEqual(
            conditions[1][2].cluster_id,
            "c000",
        )
        self.assertEqual(
            conditions[1][2].member_ids,
            ("base_0000", "base_0001"),
        )

    def test_original_memory_not_mutated(self):
        original = memory()
        build_conditions(original)

        self.assertEqual(
            [item.id for item in original],
            ["base_0000", "base_0001", "base_0002"],
        )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_scripts -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现消融脚本**

创建 `scripts/run_cluster_ablation.py`：

```python
"""Leave-one-cluster-out diagnostic on the frozen repair-dev split."""

import argparse
import os
from pathlib import Path

from src.agents.react_agent import ReActAgent
from src.core.trajectory import Trajectory
from src.data.manifest import load_manifest
from src.envs.environment import ALFWorldEnvironment
from src.evolution.controller import (
    experience_store,
    initial_memory,
)
from src.evolution.memory_clusters import (
    apply_cluster_removal,
    cluster_memories,
)
from src.evolution.review_consumer import write_immutable
from src.evolution.unified_controller import read_json
from src.llm.client import LLMClient


ROOT = Path(
    "outputs/continual_repair_corrupt32_qwen38_chat"
)
ABLATION = ROOT / "ablation"
PROTOCOL_PATH = ROOT / "protocol.json"

CODE_PATHS = (
    "scripts/run_cluster_ablation.py",
    "src/agents/react_agent.py",
    "src/evolution/controller.py",
    "src/evolution/memory_clusters.py",
    "src/memory/store.py",
)


def sha(path):
    import hashlib

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def build_conditions(memory):
    conditions = [("baseline", list(memory), None)]

    for cluster in cluster_memories(memory):
        conditions.append((
            f"remove_{cluster.cluster_id}",
            apply_cluster_removal(memory, cluster),
            cluster,
        ))

    return conditions


def load_protocol():
    protocol = read_json(PROTOCOL_PATH)

    if protocol.get("schema") != "continual_repair_v1":
        raise RuntimeError("Invalid repair protocol")

    return protocol


def save_trace(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    trace.save_json(str(temporary))
    os.replace(temporary, path)


def run_episode(game, memory, protocol, llm, path):
    if path.exists():
        trace = Trajectory.load_json(str(path))
    else:
        env = ALFWorldEnvironment(
            str(game.game_file),
            max_steps=protocol["max_steps"],
        )
        agent = ReActAgent(
            llm,
            max_steps=protocol["max_steps"],
            experience_store=experience_store(memory),
            experience_top_k=protocol["top_k"],
            use_state_tracking=True,
        )

        try:
            trace = agent.run(env)
        finally:
            env.close()

        save_trace(path, trace)

    if Path(trace.gamefile).resolve() != Path(
        game.game_file
    ).resolve():
        raise RuntimeError(
            f"Cached trajectory game mismatch: {game.id}"
        )

    return trace


def run_condition(
    name,
    memory,
    cluster,
    games,
    protocol,
    llm,
    output_root,
):
    folder = output_root / name
    records = []

    for index, game in enumerate(games):
        path = folder / f"episode_{index:03d}.json"
        trace = run_episode(
            game,
            memory,
            protocol,
            llm,
            path,
        )
        records.append({
            "game_id": game.id,
            "task_type": game.task_type,
            "success": bool(trace.success),
            "decision_steps": len(trace.steps),
        })

        print(
            f"[{name}] {index + 1}/{len(games)} "
            f"success={trace.success}",
            flush=True,
        )

    summary = {
        "schema": "repair_cluster_ablation_v1",
        "condition": name,
        "memory_size": len(memory),
        "cluster": (
            None
            if cluster is None
            else {
                "cluster_id": cluster.cluster_id,
                "member_ids": list(cluster.member_ids),
                "task_types": list(cluster.task_types),
            }
        ),
        "successes": sum(
            row["success"] for row in records
        ),
        "average_decision_steps": sum(
            row["decision_steps"] for row in records
        ) / len(records),
        "episodes": records,
    }

    write_immutable(
        folder / "summary.json",
        summary,
    )

    return summary


def write_config(protocol, memory, output_root):
    config = {
        "schema": "repair_ablation_config_v1",
        "protocol_sha256": sha(PROTOCOL_PATH),
        "memory_sha256": sha(
            protocol["initial_memory"]
        ),
        "memory_size": len(memory),
        "model": protocol["model"],
        "max_steps": protocol["max_steps"],
        "top_k": protocol["top_k"],
        "code_sha256": {
            path: sha(path)
            for path in CODE_PATHS
        },
    }
    path = output_root / "config.json"

    if path.exists():
        if read_json(path) != config:
            raise RuntimeError(
                "Ablation configuration changed"
            )
    else:
        write_immutable(path, config)


def report(output_root=ABLATION):
    conditions = []

    for folder in sorted(output_root.glob("remove_c*")):
        path = folder / "summary.json"

        if path.is_file():
            conditions.append(read_json(path))

    baseline_path = output_root / "baseline/summary.json"

    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)

    baseline = read_json(baseline_path)
    baseline_by_id = {
        row["game_id"]: row
        for row in baseline["episodes"]
    }
    rows = []

    for summary in conditions:
        rows.append({
            "condition": summary["condition"],
            "successes": summary["successes"],
            "average_decision_steps": summary[
                "average_decision_steps"
            ],
            "improved": sum(
                not baseline_by_id[row["game_id"]]["success"]
                and row["success"]
                for row in summary["episodes"]
            ),
            "regressed": sum(
                baseline_by_id[row["game_id"]]["success"]
                and not row["success"]
                for row in summary["episodes"]
            ),
            "cluster": summary["cluster"],
        })

    output = {
        "schema": "repair_cluster_ablation_report_v1",
        "baseline": {
            "successes": baseline["successes"],
            "average_decision_steps": baseline[
                "average_decision_steps"
            ],
        },
        "conditions": rows,
    }

    write_immutable(output_root / "report.json", output)

    print("========== CLUSTER ABLATION ==========")
    print(
        "baseline:",
        baseline["successes"],
        "avg steps",
        f"{baseline['average_decision_steps']:.2f}",
    )

    for row in rows:
        print(
            row["condition"],
            "successes",
            row["successes"],
            f"improved={row['improved']}",
            f"regressed={row['regressed']}",
            "avg steps",
            f"{row['average_decision_steps']:.2f}",
        )

    return output


def run(limit=0):
    protocol = load_protocol()

    if os.getenv("OPENAI_MODEL") != protocol["model"]:
        raise RuntimeError("OPENAI_MODEL mismatch")

    memory = initial_memory(
        Path(protocol["initial_memory"])
    )
    games = load_manifest(ROOT / "repair_dev.json")

    if limit > 0:
        games = games[:limit]

    output_root = (
        ABLATION / "smoke" if limit > 0 else ABLATION
    )
    write_config(protocol, memory, output_root)

    llm = LLMClient()
    summaries = []

    for name, condition_memory, cluster in build_conditions(
        memory
    ):
        summaries.append(
            run_condition(
                name,
                condition_memory,
                cluster,
                games,
                protocol,
                llm,
                output_root,
            )
        )

    print("Conditions executed:", len(summaries))
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=("run", "report"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    if args.stage == "run":
        run(args.limit)
    else:
        report()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_scripts -v
```

Expected: `Ran 4 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add scripts/run_cluster_ablation.py tests/test_repair_scripts.py
git commit -m "feat: add leave-one-cluster-out ablation diagnostic"
```

---

## Task 11: repair run CLI

**Files:**
- Create: `scripts/run_repair_evolution.py`
- Test: `tests/test_repair_scripts.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_repair_scripts.py` 的 import 中加入：

```python
from scripts.run_repair_evolution import build_parser
```

在 `AblationConditionTests` 之后追加：

```python
class RepairCliTests(unittest.TestCase):
    def test_defaults(self):
        args = build_parser().parse_args([
            "--stage",
            "run",
        ])

        self.assertEqual(
            args.run_name,
            "dynamic_corrupt32_repair",
        )
        self.assertEqual(
            args.protocol_root,
            "outputs/continual_repair_corrupt32_qwen38_chat",
        )
        self.assertIsNone(args.max_rounds)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_scripts.RepairCliTests -v
```

Expected: FAIL with `ImportError`.

- [ ] **Step 3: 实现 CLI**

创建 `scripts/run_repair_evolution.py`：

```python
"""Command line entry for cumulative corrupt32 repair runs."""

import argparse

from src.evolution.repair_controller import RepairController


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("run", "status", "rollback"),
        default="status",
    )
    parser.add_argument(
        "--run-name",
        default="dynamic_corrupt32_repair",
    )
    parser.add_argument(
        "--protocol-root",
        default=(
            "outputs/continual_repair_corrupt32_qwen38_chat"
        ),
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--version",
        default=None,
    )
    return parser


def main():
    args = build_parser().parse_args()

    if args.max_rounds is not None and args.max_rounds < 1:
        raise SystemExit("--max-rounds must be positive")

    controller = RepairController(
        run_name=args.run_name,
        mode="dynamic",
        pilot=False,
        protocol_root=args.protocol_root,
    )

    if args.stage == "run":
        controller.run(args.max_rounds)
    elif args.stage == "status":
        controller.status()
    else:
        if not args.version:
            raise SystemExit(
                "--version is required for rollback"
            )
        controller.rollback(args.version)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_scripts -v
```

Expected: `Ran 5 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add scripts/run_repair_evolution.py tests/test_repair_scripts.py
git commit -m "feat: add repair evolution CLI"
```

---

## Task 12: 最终对照与 274 留出评估

**Files:**
- Create: `scripts/evaluate_repair_final.py`
- Test: `tests/test_repair_scripts.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_repair_scripts.py` 的 import 中加入：

```python
from scripts.evaluate_repair_final import select_split
from src.data.alfworld_data import GameExample
```

在文件末尾追加：

```python
class FinalEvalSelectionTests(unittest.TestCase):
    def test_selects_requested_split(self):
        games = [
            GameExample(
                id=f"valid_seen:{index}",
                split="valid_seen",
                game_file=Path(f"/tmp/seen_{index}"),
                task_type="pick_and_place_simple",
            )
            for index in range(3)
        ] + [
            GameExample(
                id=f"valid_unseen:{index}",
                split="valid_unseen",
                game_file=Path(f"/tmp/unseen_{index}"),
                task_type="pick_and_place_simple",
            )
            for index in range(2)
        ]

        self.assertEqual(
            len(select_split(games, "valid_seen")),
            3,
        )
        self.assertEqual(
            len(select_split(games, "valid_unseen")),
            2,
        )

    def test_unknown_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "split"):
            select_split([], "train")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run python -m unittest tests.test_repair_scripts.FinalEvalSelectionTests -v
```

Expected: FAIL with `ImportError`.

- [ ] **Step 3: 实现最终评估脚本**

创建 `scripts/evaluate_repair_final.py`：

```python
"""Evaluate fixed-corrupt control and the 274-task final holdout."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.evaluation.evaluate_memory_evolution import (
    build_record,
    build_summary,
    paired_comparison,
)
from src.agents.react_agent import ReActAgent
from src.core.trajectory import Trajectory
from src.data.manifest import load_manifest
from src.envs.environment import ALFWorldEnvironment
from src.evolution.review_consumer import write_immutable
from src.evolution.unified_controller import read_json
from src.evolution.version_store import load_memory_version
from src.llm.client import LLMClient


ROOT = Path(
    "outputs/continual_repair_corrupt32_qwen38_chat"
)
RUN_NAME = "dynamic_corrupt32_repair"
RUN = ROOT / "runs" / RUN_NAME
OUTPUT = ROOT / "final_eval"
PROTOCOL_PATH = ROOT / "protocol.json"
SPLITS = ("valid_seen", "valid_unseen")

CODE_PATHS = (
    "scripts/evaluate_repair_final.py",
    "src/agents/react_agent.py",
    "src/core/protocol.py",
    "src/core/trajectory.py",
    "src/envs/environment.py",
    "src/memory/store.py",
    "src/memory/state_tracker.py",
)


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def select_split(games, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown evaluation split: {split}")

    return [
        game for game in games
        if game.split == split
    ]


def save_trajectory(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    trace.save_json(str(temporary))
    os.replace(temporary, path)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            data, ensure_ascii=False, indent=2
        ) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def context():
    protocol = read_json(PROTOCOL_PATH)
    state = read_json(RUN / "state.json")
    config = read_json(RUN / "run_config.json")

    if (
        protocol.get("schema") != "continual_repair_v1"
        or config.get("schema") != "continual_repair_v1"
        or config.get("protocol_sha256")
        != sha(PROTOCOL_PATH)
    ):
        raise RuntimeError("Repair protocol changed")

    if os.getenv("OPENAI_MODEL") != protocol["model"]:
        raise RuntimeError("OPENAI_MODEL mismatch")

    return protocol, state


def run_episode(game, store, protocol, llm, path):
    if path.exists():
        trace = Trajectory.load_json(str(path))
    else:
        env = ALFWorldEnvironment(
            str(game.game_file),
            max_steps=protocol["max_steps"],
        )
        agent = ReActAgent(
            llm,
            max_steps=protocol["max_steps"],
            experience_store=store,
            experience_top_k=protocol["top_k"],
            use_state_tracking=True,
        )

        try:
            trace = agent.run(env)
        finally:
            env.close()

        save_trajectory(path, trace)

    if Path(trace.gamefile).resolve() != Path(
        game.game_file
    ).resolve():
        raise RuntimeError(
            f"Cached trajectory game mismatch: {game.id}"
        )

    return trace


def evaluate_games(
    *,
    games,
    store,
    version,
    folder,
    protocol,
    manifest_path,
    memory_sha256,
    llm,
    execute,
):
    config = {
        "schema": "repair_final_eval_config_v1",
        "version": version,
        "model": protocol["model"],
        "max_steps": protocol["max_steps"],
        "top_k": protocol["top_k"],
        "manifest_sha256": sha(manifest_path),
        "protocol_sha256": sha(PROTOCOL_PATH),
        "memory_sha256": memory_sha256,
        "code_sha256": {
            path: sha(path)
            for path in CODE_PATHS
        },
    }
    config_path = folder / "config.json"

    if config_path.exists():
        if read_json(config_path) != config:
            raise RuntimeError(
                "Final evaluation config changed"
            )
    elif execute:
        save_json(config_path, config)

    records = []

    for index, game in enumerate(games):
        path = folder / f"episode_{index:03d}.json"

        if path.exists():
            trace = Trajectory.load_json(str(path))
        elif not execute:
            continue
        else:
            trace = run_episode(
                game,
                store,
                protocol,
                llm,
                path,
            )

        records.append(
            build_record(index, game, trace)
        )

        if execute and (index + 1) % 20 == 0:
            print(
                f"[{version}] {index + 1}/{len(games)}",
                flush=True,
            )

    summary = build_summary(records, len(games))

    if execute:
        save_json(folder / "summary.json", summary)

    print(
        f"{version:12} {summary['completed']}/{summary['total']} "
        f"success={summary['successes']}"
    )

    return summary


def run():
    protocol, state = context()
    stable = state["stable_version"]

    if stable == "v000":
        raise RuntimeError(
            "Stable version is still v000; nothing to evaluate"
        )

    llm = LLMClient()
    results = {
        "validation_fixed": {},
        "final": {},
    }

    validation_manifest = ROOT / "validation.json"
    validation_games = load_manifest(
        validation_manifest
    )

    for version in ("v000", stable):
        store, info = load_memory_version(
            RUN, version
        )
        results["validation_fixed"][version] = evaluate_games(
            games=validation_games,
            store=store,
            version=version,
            folder=RUN / "validation" / version,
            protocol=protocol,
            manifest_path=validation_manifest,
            memory_sha256=info.memory_hash,
            llm=llm,
            execute=True,
        )

    final_manifest = ROOT / "final_holdout.json"

    if sha(final_manifest) != protocol["manifests"][
        "final_holdout.json"
    ]:
        raise RuntimeError("Final holdout manifest changed")

    final_games = load_manifest(final_manifest)

    for split in SPLITS:
        results["final"][split] = {}

        for version in ("v000", stable):
            store, info = load_memory_version(
                RUN, version
            )
            results["final"][split][version] = evaluate_games(
                games=select_split(final_games, split),
                store=store,
                version=version,
                folder=OUTPUT / split / version,
                protocol=protocol,
                manifest_path=final_manifest,
                memory_sha256=info.memory_hash,
                llm=llm,
                execute=True,
            )

    comparisons = {}
    comparisons["validation_fixed"] = paired_comparison(
        "fixed_v000",
        results["validation_fixed"]["v000"],
        f"repair_{stable}",
        results["validation_fixed"][stable],
    )

    for split in SPLITS:
        comparisons[split] = paired_comparison(
            "fixed_v000",
            results["final"][split]["v000"],
            f"repair_{stable}",
            results["final"][split][stable],
        )

    save_json(
        OUTPUT / "comparisons.json",
        comparisons,
    )

    for name, row in comparisons.items():
        print(name, row)

    return comparisons


def report():
    path = OUTPUT / "comparisons.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    comparisons = read_json(path)

    for name, row in comparisons.items():
        print(name, row)

    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=("run", "report"),
    )
    args = parser.parse_args()

    if args.stage == "run":
        run()
    else:
        report()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run python -m unittest tests.test_repair_scripts -v
```

Expected: `Ran 7 tests ... OK`.

- [ ] **Step 5: 提交**

```bash
git add scripts/evaluate_repair_final.py tests/test_repair_scripts.py
git commit -m "feat: add repair final holdout evaluation"
```

---

## Task 13: S0 全量测试与无 LLM dry run

**Files:**
- No new files
- Verify: `tests/`, `scripts/plan_repair_experiment.py`, `scripts/run_repair_evolution.py`

- [ ] **Step 1: 运行全部单元测试**

```bash
uv run python -m unittest discover -s tests -v
```

Expected: 所有测试通过，包含新增的 `tests.test_memory_clusters`、`tests.test_repair_gate`、`tests.test_repair_planner`、`tests.test_repair_controller`、`tests.test_repair_split`、`tests.test_repair_scripts`。失败时停止，先修复。

- [ ] **Step 2: 冻结 repair-dev 与协议（不调用 LLM）**

```bash
uv run python -m scripts.plan_repair_experiment --stage plan
```

Expected:

```text
========== REPAIR EXPERIMENT PROTOCOL ==========
Model: qwen3.8-chat
Learning: 10 rounds x 72
Validation: 120
Repair-dev: 120
Final holdout: 274
Historical excluded IDs: <positive integer>
Repair target: 105 /120
Protocol: outputs/continual_repair_corrupt32_qwen38_chat/protocol.json
AUDIT PASS | LLM calls: 0
```

若 `Repair-dev: 60`，说明触发降级；记录该事实，后续统计功效下降。

- [ ] **Step 3: 审计协议**

```bash
uv run python -m scripts.plan_repair_experiment --stage audit
```

Expected: 与上一步相同的 `AUDIT PASS | LLM calls: 0`。

- [ ] **Step 4: 初始化 repair run（不调用 LLM）**

```bash
uv run python -m scripts.run_repair_evolution --stage status
```

Expected:

```json
{
  "active_version": "v000",
  "stable_version": "v000",
  "completed_rounds": 0
}
```

若出现哈希/协议错误，检查 `outputs/continual_repair_corrupt32_qwen38_chat/protocol.json` 是否由当前代码生成；代码变更后需要删除新 run 目录并重新初始化。

- [ ] **Step 5: 提交（如有文档/计划同步）**

```bash
git add docs/superpowers/plans/2026-11-29-corrupt32-repair.md
git commit -m "docs: add corrupt32 repair implementation plan"
```

---

## Task 14: S1–S4 实验执行与验收

**Files:**
- Update: `README.md`
- Update: `docs/corrupt32_self_repair_results.md`
- Update: `RESUME_PROJECT.md`

- [ ] **Step 1: 设置模型环境**

在 WSL 项目根目录执行：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.llm.ustc.edu.cn/v1"
export OPENAI_MODEL="qwen3.8-chat"
```

不要将真实 key 写入仓库。

- [ ] **Step 2: S1 整簇消融（约 960 episodes）**

先做 6 个 dev 任务的 smoke：

```bash
uv run python -m scripts.run_cluster_ablation --stage run --limit 6
```

确认 8 个条件目录（baseline + 7 个 `remove_cXXX`）都生成后，运行完整 dev：

```bash
uv run python -m scripts.run_cluster_ablation --stage run
uv run python -m scripts.run_cluster_ablation --stage report
```

Expected: `outputs/continual_repair_corrupt32_qwen38_chat/ablation/report.json` 包含 baseline 和 7 个 `remove_cXXX` 条件。记录每个簇的 `improved`、`regressed` 和成功率变化；这是上界诊断，不反馈给控制器。

- [ ] **Step 3: S2 第一轮 pilot**

```bash
uv run python -m scripts.run_repair_evolution \
  --stage run --max-rounds 1
uv run python -m scripts.run_repair_evolution --stage status
```

检查：

- `rounds/round_01/decision.json` 的 `acceptance_status`、`result`、`repair_plan`。
- `versions/v001.json` 的 `acceptance_status`。
- 若 `ACCEPTED_STABLE` 或 `ACCEPTED_PROVISIONAL`，确认 `state.json` 的 active/stable 已推进。

- [ ] **Step 4: S2 完整 10 轮**

```bash
uv run python -m scripts.run_repair_evolution \
  --stage run --max-rounds 10
uv run python -m scripts.run_repair_evolution --stage status
```

Expected: 在 10 轮内出现至少 2 个被接受并累积的版本；若 `stable_meets_target` 触发，run 会提前停止并打印 `Repair target reached; stopping.`。

若 10 轮后仍无 stable 达标：

1. 不要修改门控阈值。
2. 检查 `repair_rejections.json` 与各轮 `decision.json`，确认是 `too_many_regressions`、`not_significant` 还是 `no_memory_change`。
3. 用 S1 的消融上界报告解释差距；按 spec 的回退方案记录，不把失败结果包装成成功。

- [ ] **Step 5: 验证 120 验证集达标情况**

```bash
uv run python - <<'PY'
import json
from pathlib import Path
from src.evolution.repair_gate import mcnemar_exact

root = Path("outputs/continual_repair_corrupt32_qwen38_chat/runs/dynamic_corrupt32_repair")
state = json.loads((root / "state.json").read_text(encoding="utf-8"))
stable = state["stable_version"]

def rows(version):
    result = []
    folder = root / "validation" / version
    validation = json.loads(Path("outputs/continual_repair_corrupt32_qwen38_chat/validation.json").read_text(encoding="utf-8"))
    for index, game in enumerate(validation["games"]):
        trace = json.loads((folder / f"episode_{index:03d}.json").read_text(encoding="utf-8"))
        result.append({
            "game_id": game["id"],
            "success": bool(trace["success"]),
            "decision_steps": len(trace["steps"]),
        })
    return result

base = rows("v000")
cand = rows(stable)
improved = sum(not a["success"] and b["success"] for a, b in zip(base, cand))
regressed = sum(a["success"] and not b["success"] for a, b in zip(base, cand))
print("stable:", stable)
print("base:", sum(r["success"] for r in base), "/", len(base))
print("candidate:", sum(r["success"] for r in cand), "/", len(cand))
print("improved:", improved, "regressed:", regressed)
print("mcnemar_p:", mcnemar_exact(improved, regressed))
PY
```

Expected for success: candidate ≥105/120，`mcnemar_p < 0.05`。

- [ ] **Step 6: S3 最终对照与 274 留出**

只在 Step 5 达标后执行：

```bash
uv run python -m scripts.evaluate_repair_final --stage run
uv run python -m scripts.evaluate_repair_final --stage report
```

Expected: `final_eval/comparisons.json` 包含 `validation_fixed`、`valid_seen`、`valid_unseen` 三组配对比较。最终留出只运行这一次；运行后不再根据其结果修改方法或阈值。

- [ ] **Step 7: S4 文档与提交**

把实际结果写入：

- `docs/corrupt32_self_repair_results.md`：新增 repair run 的协议、逐轮接受状态、最终 120/274 结果、McNemar、限制。
- `README.md`：在 corrupt32 章节后追加 repair run 结果和结论。
- `RESUME_PROJECT.md`：把“纠错实验”条目替换为实际修复结果（若达标）。

提交：

```bash
git add README.md docs/corrupt32_self_repair_results.md RESUME_PROJECT.md
git commit -m "docs: record corrupt32 cumulative repair results"
git push origin main
```

---

## 计划自检

**Spec 覆盖检查：**

| Spec 要求 | 对应任务 |
|---|---|
| 规则簇识别与整簇 REMOVE/REPLACE | Task 1、2 |
| 失败归因 | Task 4 |
| 簇级修复计划、ADD 升级、高归因假设 | Task 5、6 |
| 累积 active/stable、被拒尝试、回滚 | Task 7、8 |
| RepairGate 公式与 McNemar | Task 3 |
| repair-dev 120/60 与防泄漏 | Task 9 |
| 整簇消融诊断 | Task 10 |
| repair run CLI | Task 11 |
| fixed-corrupt 120 + 274 留出 | Task 12 |
| S0–S4 实验与验收 | Task 13、14 |
| 证据链、哈希校验、冻结协议 | Task 7、9、10、12 |
| 测试策略 | Task 1–12 的测试步骤 + Task 13 全量测试 |

**占位符检查：** 本计划未使用 TBD/TODO；所有代码步骤包含可执行代码，所有命令包含预期输出。

**类型一致性检查：**

- `MemoryCluster(cluster_id, member_ids, normalized_lesson, task_types)` 在 Task 1 定义，Task 2/4/5/10 使用一致。
- `FailureAttribution(cluster_id, failure_count, episode_indices)` 在 Task 4 定义，Task 5 使用一致。
- `ClusterOperation(cluster_id, operation, member_ids, new_lesson, source_task, evidence_event_ids, reason)` 在 Task 4 定义，Task 5/6/8 使用一致。
- `RepairPlan(round_id, parent_version, parent_memory_sha256, operations, attribution)` 在 Task 4 定义，Task 5/6/8 使用一致。
- `repair_gate(...)` 返回 `status/accept/reason/...`，Task 8 读取 `status`、`reason`，Task 3 测试一致。
- `RepairController.save_version(..., acceptance_status=None)` 在 Task 7 定义，Task 8 调用一致。
- `RepairController.run_round(round_id, parent, stable_parent) -> (active, stable)` 在 Task 8 定义，`run` 使用一致。
- `select_dev(games, excluded, per_type_options)` 在 Task 9 定义，测试一致。
- `build_conditions(memory)` 在 Task 10 定义，测试一致。
- `select_split(games, split)` 在 Task 12 定义，测试一致。

**已知实现注意点：**

1. `RepairController.process_failure` 使用临时 `evidence_memory` 链生成事件证据；实际候选 memory 由 `apply_repair_plan(parent_memory, plan)` 重新计算，不继承单条 proposal。
2. `plan_repairs` 的 `failure_events` 只包含当前轮失败事件；`event.json` 的 `candidate`/`proposal` 可能为 `None`，代码已处理。
3. `RepairController.status` 依赖 `decision.json` 中的 `acceptance_status`、`active_after`、`stable_after`；所有新 decision 都写入这些字段。
4. 旧 `EvolutionController`、`gate()`、历史冻结实验不受影响；新协议使用 `continual_repair_v1`。
5. `outputs/` 被 Git 忽略，最终结果必须写入 `docs/` 和 `README.md` 才能进入仓库。

---

