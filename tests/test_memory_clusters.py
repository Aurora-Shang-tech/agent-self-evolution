import unittest

from src.evolution.memory_clusters import (
    apply_cluster_removal,
    apply_cluster_replacement,
    cluster_fingerprint,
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

    def test_remove_cluster(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
            item("c", CLEAN, "clean some fork and put it in drawer."),
        ]
        cluster = cluster_memories(memory)[0]

        updated = apply_cluster_removal(memory, cluster)

        self.assertEqual([x.id for x in updated], ["c"])

    def test_replace_cluster(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        updated = apply_cluster_replacement(
            memory,
            cluster,
            new_lesson="To cool an object in ALFWorld, use the fridge.",
            source_task="put a cool mug in shelf.",
            event_id="e000",
        )

        self.assertEqual(len(updated), 1)
        self.assertEqual(
            updated[0].id,
            "evo_repair_e000_c000",
        )
        self.assertEqual(
            updated[0].lesson,
            "To cool an object in ALFWorld, use the fridge.",
        )

    def test_replace_duplicate_lesson_rejected(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("c", CLEAN, "clean some fork and put it in drawer."),
        ]
        cluster = cluster_memories(memory)[0]

        with self.assertRaisesRegex(ValueError, "duplicates existing"):
            apply_cluster_replacement(
                memory,
                cluster,
                new_lesson=CLEAN,
                source_task="put a cool mug in shelf.",
                event_id="e000",
            )

    def test_missing_member_rejected(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        with self.assertRaisesRegex(ValueError, "members missing"):
            apply_cluster_removal([], cluster)

    def test_replace_empty_normalized_lesson_rejected(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        with self.assertRaisesRegex(ValueError, "normalizes to empty"):
            apply_cluster_replacement(
                memory,
                cluster,
                new_lesson="使用冰箱",
                source_task="put a cool mug in shelf.",
                event_id="e000",
            )

    def test_fingerprint_is_stable(self):
        memory = [
            item("a", COOL_A, "put a cool mug in shelf."),
            item("b", COOL_A, "put a cool pot in shelf."),
        ]
        cluster = cluster_memories(memory)[0]

        self.assertEqual(
            cluster_fingerprint(cluster),
            cluster_fingerprint(cluster),
        )
        self.assertEqual(len(cluster_fingerprint(cluster)), 64)


if __name__ == "__main__":
    unittest.main()
