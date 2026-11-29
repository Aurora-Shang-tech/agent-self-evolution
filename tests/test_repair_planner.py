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
