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
