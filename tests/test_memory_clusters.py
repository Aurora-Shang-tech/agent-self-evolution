import unittest

from src.evolution.memory_clusters import (
    cluster_memories,
    normalize_lesson,
)
from src.memory.updater import MemoryItem


COOL_A = "To cool an object in ALFWorld, place it in the fridge."
COOL_B = "To cool an object in ALFWorld, place it inside the fridge."
CLEAN = "To clean an object in ALFWorld, use the sinkbasin."


def item(memory_id, lesson, task):
    return MemoryItem(memory_id, lesson, task)


class MemoryClusterTests(unittest.TestCase):
    def test_normalize_lesson(self):
        self.assertEqual(
            normalize_lesson("  To COOL, an object! "),
            "to cool an object",
        )

    def test_exact_duplicates_merge(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].member_ids, ("a", "b"))
        self.assertEqual(
            clusters[0].task_types,
            ("pick_cool_then_place_in_recep",),
        )

    def test_near_duplicates_merge(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_B, "put a cool pot in shelf."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].member_ids, ("a", "b"))

    def test_different_task_types_do_not_merge(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "clean some fork and put it in drawer."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(len(clusters), 2)
        self.assertEqual(
            [c.task_types for c in clusters],
            [
                ("pick_cool_then_place_in_recep",),
                ("pick_clean_then_place_in_recep",),
            ],
        )

    def test_ids_are_deterministic(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", CLEAN, "clean some fork and put it in drawer."),
        ]

        clusters = cluster_memories(memory)

        self.assertEqual(
            [c.cluster_id for c in clusters],
            ["c000", "c001"],
        )

    def test_empty_lesson_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty lesson"):
            cluster_memories([
                item("a", "   ", "put a cool mug in shelf."),
            ])

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate memory ID"):
            cluster_memories([
                item("a", COOL_A, "put a cool mug in shelf."),
                item("a", COOL_A, "put a cool pot in shelf."),
            ])


if __name__ == "__main__":
    unittest.main()
