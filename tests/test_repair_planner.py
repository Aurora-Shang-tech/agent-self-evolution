import unittest

from scripts.memory.run_evolution import memory_hash
from src.core.trajectory import Trajectory
from src.evolution.repair_planner import (
    ClusterOperation,
    FailureAttribution,
    RepairPlan,
    apply_repair_plan,
    attribute_failures,
    plan_repairs,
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

    def test_duplicate_replacement_downgraded_to_remove(self):
        lesson = "Use the correct receptacle for the transformation."
        plan = make_plan([
            edit_event(0, "base_0000", lesson),
            edit_event(1, "base_0002", lesson),
        ])

        replace_ops = [
            op for op in plan.operations
            if op.operation == "REPLACE_CLUSTER"
        ]
        remove_ops = [
            op for op in plan.operations
            if op.operation == "REMOVE_CLUSTER"
        ]

        self.assertEqual(len(replace_ops), 1)
        self.assertEqual(len(remove_ops), 1)
        self.assertEqual(
            remove_ops[0].reason,
            "duplicate_replacement_downgraded_to_remove",
        )
        self.assertIsNone(remove_ops[0].new_lesson)

        updated = apply_repair_plan(memory(), plan)

        self.assertEqual(
            [item.id for item in updated],
            ["evo_repair_r01_e000_c000_00"],
        )

    def test_empty_normalized_add_is_skipped(self):
        plan = make_plan([
            add_event(0, "使用冰箱", "find a cup."),
        ])

        self.assertEqual(plan.operations, ())

    def test_add_exact_duplicate_other_task_type_is_skipped(self):
        plan = make_plan([
            add_event(0, CLEAN, "put a cool mug in shelf."),
        ])

        self.assertEqual(plan.operations, ())

        updated = apply_repair_plan(memory(), plan)

        self.assertEqual(
            [item.id for item in updated],
            [item.id for item in memory()],
        )

    def test_empty_normalized_edit_downgraded_to_remove(self):
        plan = make_plan([
            edit_event(0, "base_0000", "使用冰箱"),
        ])

        operation = plan.operations[0]
        self.assertEqual(operation.operation, "REMOVE_CLUSTER")
        self.assertEqual(
            operation.reason,
            "empty_replacement_downgraded_to_remove",
        )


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
            {"base_0002", "evo_repair_r01_e000_c000_00"},
        )
        self.assertEqual(
            next(
                item.lesson
                for item in updated
                if item.id == "evo_repair_r01_e000_c000_00"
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
            "evo_repair_r01_e000_add_00",
        )
        self.assertEqual(updated[-1].lesson, lesson)

    def test_apply_unknown_operation_rejected(self):
        plan = RepairPlan(
            round_id=1,
            parent_version="v000",
            parent_memory_sha256=memory_hash(memory()),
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

    def test_apply_stale_plan_rejected(self):
        plan = make_plan([removal_event(0, "base_0000")])

        with self.assertRaisesRegex(ValueError, "Stale repair plan"):
            apply_repair_plan(memory()[:-1], plan)

    def test_apply_empty_normalized_lesson_rejected(self):
        plan = RepairPlan(
            round_id=1,
            parent_version="v000",
            parent_memory_sha256=memory_hash(memory()),
            operations=(
                ClusterOperation(
                    cluster_id=None,
                    operation="ADD",
                    member_ids=(),
                    new_lesson="使用冰箱",
                    source_task="find a cup.",
                    evidence_event_ids=("e000",),
                    reason="test",
                ),
            ),
        )

        with self.assertRaisesRegex(
            ValueError,
            "normalizes to empty",
        ):
            apply_repair_plan(memory(), plan)

    def test_apply_two_adds_same_episode_get_distinct_ids(self):
        plan = make_plan([
            add_event(
                0,
                "Always confirm the receptacle before placing.",
                "find a cup.",
            ),
            add_event(
                0,
                "Check the exact object type before acting.",
                "find a cup.",
            ),
        ])

        updated = apply_repair_plan(memory(), plan)

        new_ids = [
            item.id
            for item in updated
            if item.id.startswith("evo_repair_")
        ]
        self.assertEqual(
            set(new_ids),
            {
                "evo_repair_r01_e000_add_00",
                "evo_repair_r01_e000_add_01",
            },
        )


if __name__ == "__main__":
    unittest.main()
