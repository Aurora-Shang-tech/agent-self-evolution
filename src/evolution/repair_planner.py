"""Failure attribution and cluster-level repair planning."""

from dataclasses import dataclass, replace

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
    operations: tuple[tuple[int, ClusterOperation], ...],
    *,
    round_id: int,
) -> list[MemoryItem]:
    updated = list(memory)

    for operation_index, operation in operations:
        if (
            operation.new_lesson is not None
            and not normalize_lesson(operation.new_lesson)
        ):
            raise ValueError("Lesson normalizes to empty")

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
                f"evo_repair_r{round_id:02d}_"
                f"{operation.evidence_event_ids[0]}"
                f"_{operation.cluster_id}_{operation_index:02d}"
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
                f"evo_repair_r{round_id:02d}_"
                f"{operation.evidence_event_ids[0]}"
                f"_add_{operation_index:02d}"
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

        if not normalized:
            return ClusterOperation(
                cluster_id=cluster.cluster_id,
                operation="REMOVE_CLUSTER",
                member_ids=cluster.member_ids,
                new_lesson=None,
                source_task=None,
                evidence_event_ids=(evidence_id,),
                reason="empty_replacement_downgraded_to_remove",
            )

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
                existing = {
                    normalize_lesson(item.lesson)
                    for item in parent_memory
                }

                if not key or key in existing:
                    continue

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

    sorted_cluster_operations = sorted(
        cluster_operations.values(),
        key=lambda operation: (
            -failure_counts.get(
                operation.cluster_id or "",
                0,
            ),
            operation.cluster_id or "",
        ),
    )

    deduped_cluster_operations = []
    replacement_lessons = set()

    for operation in sorted_cluster_operations:
        if (
            operation.operation != "REPLACE_CLUSTER"
            or operation.new_lesson is None
        ):
            deduped_cluster_operations.append(operation)
            continue

        key = normalize_lesson(operation.new_lesson)

        if key in replacement_lessons:
            deduped_cluster_operations.append(
                replace(
                    operation,
                    operation="REMOVE_CLUSTER",
                    new_lesson=None,
                    source_task=None,
                    reason="duplicate_replacement_downgraded_to_remove",
                )
            )
        else:
            replacement_lessons.add(key)
            deduped_cluster_operations.append(operation)

    ordered_cluster_operations = deduped_cluster_operations[
        :max_cluster_operations
    ]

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


def apply_repair_plan(
    memory: list[MemoryItem],
    plan: RepairPlan,
) -> list[MemoryItem]:
    if not isinstance(plan, RepairPlan):
        raise TypeError("Expected a RepairPlan")

    if plan.parent_memory_sha256 != memory_hash(memory):
        raise ValueError("Stale repair plan")

    return _execute_operations(
        memory,
        tuple(enumerate(plan.operations)),
        round_id=plan.round_id,
    )
