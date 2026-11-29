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
