import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.memory.run_evolution import atomic_json
from scripts.memory.run_evolution import memory_hash
from src.evolution.repair_controller import RepairController
from src.evolution.repair_planner import (
    ClusterOperation,
    RepairPlan,
)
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
        self.assertEqual(
            state["rollback_events"],
            [{
                "after_round": 2,
                "from": "v002",
                "to": "v001",
            }],
        )

        with self.assertRaisesRegex(
            ValueError,
            "stable ancestor",
        ):
            self.controller.rollback("v002")

    def test_same_validation_prompts_logs_rejection(self):
        self.rows_by_version = {}
        self.controller.retrieval_changes = Mock(
            return_value=0
        )

        active, stable = self.run_round(
            1, "v000", "v000"
        )

        self.assertEqual((active, stable), ("v000", "v000"))

        rejections = json.loads(
            (
                self.home / "repair_rejections.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(len(rejections), 1)
        self.assertEqual(
            rejections[0]["reason"],
            "same_validation_prompts",
        )

        decision = json.loads(
            (
                self.home
                / "rounds/round_01/decision.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            decision["acceptance_status"], "REJECTED"
        )

    def test_provisional_advances_active_not_stable(self):
        self.rows_by_version = {
            "v000": rows([False] * 5 + [True] * 15),
            "v001": rows([True] * 20),
        }

        active, stable = self.run_round(
            1, "v000", "v000"
        )

        self.assertEqual((active, stable), ("v001", "v000"))

        snapshot = json.loads(
            (
                self.home / "versions/v001.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            snapshot["acceptance_status"],
            "ACCEPTED_PROVISIONAL",
        )

    def test_blocked_cluster_is_skipped(self):
        atomic_json(
            self.home / "repair_rejections.json",
            [
                {
                    "round": 1,
                    "parent_version": "v000",
                    "parent_memory_sha256": memory_hash(
                        self.memory
                    ),
                    "cluster_id": "c000",
                    "operation": "REMOVE_CLUSTER",
                    "validation_result_sha256": "prior",
                    "reason": "prior",
                }
            ],
        )

        self.plan = RepairPlan(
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
                ClusterOperation(
                    cluster_id="c001",
                    operation="REMOVE_CLUSTER",
                    member_ids=("base_0002",),
                    new_lesson=None,
                    source_task=None,
                    evidence_event_ids=("e001",),
                    reason="test",
                ),
            ),
        )
        self.rows_by_version = {
            "v000": rows([False] * 10 + [True] * 10),
            "v001": rows(
                [True] * 6 + [False] * 4 + [True] * 10
            ),
        }

        active, stable = self.run_round(
            1, "v000", "v000"
        )

        self.assertEqual((active, stable), ("v001", "v001"))

        decision = json.loads(
            (
                self.home
                / "rounds/round_01/decision.json"
            ).read_text(encoding="utf-8")
        )
        operations = decision["repair_plan"]["operations"]

        self.assertEqual(len(operations), 1)
        self.assertEqual(operations[0]["cluster_id"], "c001")

    def test_run_persists_state_and_resumes(self):
        self.controller.run_round = Mock(
            side_effect=[
                ("v001", "v001"),
                ("v002", "v002"),
            ]
        )
        self.controller.stable_meets_target = Mock(
            return_value=False
        )

        self.controller.run(max_rounds=2)

        state = self.read_state()
        self.assertEqual(state["active_version"], "v002")
        self.assertEqual(state["stable_version"], "v002")
        self.assertEqual(state["completed_rounds"], 2)

    def test_decision_resume_uses_recorded_versions(self):
        atomic_json(
            self.home
            / "rounds/round_01/decision.json",
            {
                "schema": "repair_decision_v1",
                "round": 1,
                "parent": "v000",
                "candidate": "v001",
                "active_after": "v001",
                "stable_after": "v001",
                "acceptance_status": "ACCEPTED_STABLE",
            },
        )

        with patch(
            "src.evolution.repair_controller.plan_repairs"
        ) as plan_mock:
            result = self.controller.run_round(
                1,
                "v000",
                "v000",
            )

        self.assertEqual(result, ("v001", "v001"))
        plan_mock.assert_not_called()
        self.controller.do_learning.assert_not_called()

    def test_rollback_rejects_pending_decision(self):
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
                "completed_rounds": 0,
            },
        )
        atomic_json(
            self.home
            / "rounds/round_01/decision.json",
            {
                "round": 1,
                "active_after": "v001",
                "stable_after": "v001",
            },
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "pending state recovery",
        ):
            self.controller.rollback("v000")


if __name__ == "__main__":
    unittest.main()
