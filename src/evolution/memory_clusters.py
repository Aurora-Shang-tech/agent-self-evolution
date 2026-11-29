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

    normalized = normalize_lesson(new_lesson)

    if not normalized:
        raise ValueError(
            "Replacement lesson normalizes to empty"
        )

    remaining = apply_cluster_removal(memory, cluster)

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

