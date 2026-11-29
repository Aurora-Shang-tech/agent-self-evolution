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
    "src/evolution/controller.py",
    "src/evolution/review_consumer.py",
    "src/data/manifest.py",
    "src/envs/environment.py",
    "src/llm/client.py",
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
            if version != "v000":
                raise ValueError(
                    "acceptance_status is required"
                )

            acceptance_status = "BASE"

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

        for row in records:
            if not isinstance(row, dict):
                raise ValueError(
                    "Invalid rejection log row"
                )

        return records

    def _append_rejection(self, record: dict) -> None:
        records = self._load_rejections()
        records.append(record)
        atomic_json(self._rejections_path(), records)

    def _log_rejections(
        self,
        plan,
        parent: str,
        parent_hash: str,
        reason: str,
        result_hash: str,
    ) -> None:
        for operation in plan.operations:
            if operation.cluster_id is None:
                continue

            self._append_rejection({
                "round": plan.round_id,
                "parent_version": parent,
                "parent_memory_sha256": parent_hash,
                "cluster_id": operation.cluster_id,
                "operation": operation.operation,
                "validation_result_sha256": result_hash,
                "reason": reason,
            })

    def _result_fingerprint(self, result: dict) -> str:
        payload = json.dumps(
            result,
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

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
            result = {
                "status": "REJECTED",
                "accept": False,
                "reason": "same_validation_prompts",
            }
            save_decision(
                parent,
                stable_parent,
                candidate_id,
                "REJECTED",
                result,
                0,
            )
            self._log_rejections(
                plan,
                parent,
                parent_hash,
                "same_validation_prompts",
                self._result_fingerprint(result),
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

        if status == "REJECTED":
            self._log_rejections(
                plan,
                parent,
                parent_hash,
                result["reason"],
                self._result_fingerprint(result),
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

        pending = (
            self.home
            / "rounds"
            / f"round_{state['completed_rounds'] + 1:02d}"
            / "decision.json"
        )

        if pending.exists():
            raise RuntimeError(
                "A completed round decision is pending state recovery; "
                "resume the run before rollback"
            )

        events = state.setdefault("rollback_events", [])

        if not isinstance(events, list):
            raise ValueError("Invalid rollback event history")

        events.append({
            "after_round": state["completed_rounds"],
            "from": state["active_version"],
            "to": version,
        })

        state["active_version"] = version
        state["stable_version"] = version

        atomic_json(
            self.home / "state.json",
            state,
        )

        print(
            f"Active version rolled back to {version}"
        )
