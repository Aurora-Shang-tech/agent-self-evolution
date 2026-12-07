"""Assemble the mixed-model completion report for the frozen S3 holdout.

The first 114 valid_unseen pairs were already evaluated with qwen3.8-chat.
The remaining 20 pairs are evaluated on qwen3.8-flash-next with thinking
disabled. Both arms are matched within each task, but the 134-task unseen
aggregate is a matched mixed-model estimate, not a single-model result.
"""

import hashlib
import json
from pathlib import Path

from scripts.evaluation.evaluate_memory_evolution import (
    build_record,
    build_summary,
    paired_comparison,
)
from scripts.evaluate_repair_final import (
    ROOT,
    RUN,
    select_split,
)
from src.core.trajectory import Trajectory
from src.data.manifest import load_manifest
from src.evolution.review_consumer import write_immutable
from src.evolution.unified_controller import read_json


QWEN_MODEL = "qwen3.8-chat"
SUCCESSOR_MODEL = "qwen3.8-flash-next"
TAIL_START = 114
TAIL_END = 134
QWEN_TAIL = range(0, TAIL_START)
SUCCESSOR_TAIL = range(TAIL_START, TAIL_END)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_summary(folder):
    return read_json(folder / "summary.json")


def cached_records(version, games, indices):
    folder = ROOT / "final_eval" / "valid_unseen" / version
    records = []
    for index in indices:
        game = games[index]
        path = folder / f"episode_{index:03d}.json"
        trace = Trajectory.load_json(str(path))
        records.append(build_record(index, game, trace))
    return records


def combine(*record_lists):
    records = []
    seen = set()
    for items in record_lists:
        for record in items:
            key = record["game_id"]
            if key in seen:
                raise RuntimeError(f"Duplicate game: {key}")
            seen.add(key)
            records.append(record)
    records.sort(key=lambda item: (item["episode"], item["game_id"]))
    return records


def main():
    protocol = read_json(ROOT / "protocol.json")
    state = read_json(RUN / "state.json")
    candidate = state["active_version"]
    manifest_path = ROOT / "final_holdout.json"
    games = select_split(load_manifest(manifest_path), "valid_unseen")
    if len(games) != TAIL_END:
        raise RuntimeError(f"Unexpected valid_unseen size: {len(games)}")

    successor_root = (
        ROOT / "final_eval" / "successor_extension" / "flash_next_tail"
    )
    successor = {
        version: load_summary(successor_root / version)
        for version in ("v000", candidate)
    }
    for version, summary in successor.items():
        expected = list(SUCCESSOR_TAIL)
        actual = [record["episode"] for record in summary["episodes"]]
        if actual != expected:
            raise RuntimeError(
                f"Successor tail mismatch for {version}: {actual}"
            )

    unseen_qwen = {
        version: build_summary(
            cached_records(version, games, QWEN_TAIL),
            len(list(QWEN_TAIL)),
        )
        for version in ("v000", candidate)
    }
    unseen_mixed = {
        version: build_summary(
            combine(
                unseen_qwen[version]["episodes"],
                successor[version]["episodes"],
            ),
            TAIL_END,
        )
        for version in ("v000", candidate)
    }

    valid_seen = {
        version: load_summary(
            ROOT / "final_eval" / "valid_seen" / version
        )
        for version in ("v000", candidate)
    }
    validation = {
        version: load_summary(
            RUN / "validation" / version
        )
        for version in ("v000", candidate)
    }

    comparisons = {}
    comparisons["validation_fixed_qwen_chat"] = paired_comparison(
        "fixed_v000", validation["v000"], f"repair_{candidate}", validation[candidate]
    )
    comparisons["valid_seen_qwen_chat"] = paired_comparison(
        "fixed_v000", valid_seen["v000"], f"repair_{candidate}", valid_seen[candidate]
    )
    comparisons["valid_unseen_qwen_chat_first_114"] = paired_comparison(
        "fixed_v000", unseen_qwen["v000"], f"repair_{candidate}", unseen_qwen[candidate]
    )
    comparisons["valid_unseen_flash_next_last_20"] = paired_comparison(
        "fixed_v000", successor["v000"], f"repair_{candidate}", successor[candidate]
    )
    comparisons["valid_unseen_matched_mixed_134"] = paired_comparison(
        "fixed_v000", unseen_mixed["v000"], f"repair_{candidate}", unseen_mixed[candidate]
    )

    final_qwen = {
        version: build_summary(
            combine(
                valid_seen[version]["episodes"],
                unseen_qwen[version]["episodes"],
            ),
            254,
        )
        for version in ("v000", candidate)
    }
    comparisons["final_holdout_qwen_chat_254"] = paired_comparison(
        "fixed_v000",
        final_qwen["v000"],
        f"repair_{candidate}",
        final_qwen[candidate],
    )

    final_mixed = {
        version: build_summary(
            combine(
                valid_seen[version]["episodes"],
                unseen_mixed[version]["episodes"],
            ),
            274,
        )
        for version in ("v000", candidate)
    }
    comparisons["final_holdout_matched_mixed_274"] = paired_comparison(
        "fixed_v000",
        final_mixed["v000"],
        f"repair_{candidate}",
        final_mixed[candidate],
    )

    def totals(summary):
        return {
            "completed": summary["completed"],
            "total": summary["total"],
            "successes": summary["successes"],
            "success_rate": summary["success_rate"],
            "average_decision_steps": summary["average_decision_steps"],
        }

    report = {
        "schema": "repair_successor_completion_report_v1",
        "frozen_model": protocol["model"],
        "successor_model": SUCCESSOR_MODEL,
        "successor_thinking": False,
        "protocol_sha256": sha(ROOT / "protocol.json"),
        "manifest_sha256": sha(manifest_path),
        "original_model_status": (
            "qwen3.8-chat was blocked by the API provider after 114/134 "
            "valid_unseen pairs had been evaluated"
        ),
        "matching_policy": (
            "valid_seen and validation use qwen3.8-chat for both arms; "
            "valid_unseen indices 0-113 use qwen3.8-chat for both arms; "
            "valid_unseen indices 114-133 use qwen3.8-flash-next with "
            "thinking disabled for both arms"
        ),
        "totals": {
            "validation": {
                version: totals(validation[version])
                for version in validation
            },
            "valid_seen": {
                version: totals(valid_seen[version])
                for version in valid_seen
            },
            "valid_unseen_qwen_chat_first_114": {
                version: totals(unseen_qwen[version])
                for version in unseen_qwen
            },
            "valid_unseen_flash_next_last_20": {
                version: totals(successor[version])
                for version in successor
            },
            "valid_unseen_matched_mixed_134": {
                version: totals(unseen_mixed[version])
                for version in unseen_mixed
            },
            "final_holdout_qwen_chat_254": {
                version: totals(final_qwen[version])
                for version in final_qwen
            },
            "final_holdout_matched_mixed_274": {
                version: totals(final_mixed[version])
                for version in final_mixed
            },
        },
        "comparisons": comparisons,
    }

    output = ROOT / "final_eval" / "successor_completion_report.json"
    write_immutable(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
