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
