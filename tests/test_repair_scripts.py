import unittest
from pathlib import Path

from scripts.evaluate_repair_final import select_split
from scripts.run_cluster_ablation import build_conditions
from scripts.run_repair_evolution import build_parser
from src.data.alfworld_data import GameExample
from src.memory.updater import MemoryItem


COOL = "To cool an object in ALFWorld, place it in the fridge."
CLEAN = "To clean an object in ALFWorld, use the sinkbasin."


def memory():
    return [
        MemoryItem(
            "base_0000",
            COOL,
            "put a cool mug in shelf.",
        ),
        MemoryItem(
            "base_0001",
            COOL,
            "put a cool pot in shelf.",
        ),
        MemoryItem(
            "base_0002",
            CLEAN,
            "clean a fork.",
        ),
    ]


class AblationConditionTests(unittest.TestCase):
    def test_builds_baseline_and_removals(self):
        conditions = build_conditions(memory())

        self.assertEqual(conditions[0][0], "baseline")
        self.assertEqual(
            [item.id for item in conditions[0][1]],
            ["base_0000", "base_0001", "base_0002"],
        )
        self.assertEqual(
            [row[0] for row in conditions[1:]],
            ["remove_c000", "remove_c001"],
        )

    def test_removal_removes_whole_cluster(self):
        conditions = build_conditions(memory())
        remove_cool = conditions[1][1]

        self.assertEqual(
            [item.id for item in remove_cool],
            ["base_0002"],
        )

    def test_cluster_metadata_attached(self):
        conditions = build_conditions(memory())

        self.assertIsNone(conditions[0][2])
        self.assertEqual(
            conditions[1][2].cluster_id,
            "c000",
        )
        self.assertEqual(
            conditions[1][2].member_ids,
            ("base_0000", "base_0001"),
        )

    def test_original_memory_not_mutated(self):
        original = memory()
        build_conditions(original)

        self.assertEqual(
            [item.id for item in original],
            ["base_0000", "base_0001", "base_0002"],
        )


class RepairCliTests(unittest.TestCase):
    def test_defaults(self):
        args = build_parser().parse_args([
            "--stage",
            "run",
        ])

        self.assertEqual(
            args.run_name,
            "dynamic_corrupt32_repair",
        )
        self.assertEqual(
            args.protocol_root,
            "outputs/continual_repair_corrupt32_qwen38_chat",
        )
        self.assertIsNone(args.max_rounds)


class FinalEvalSelectionTests(unittest.TestCase):
    def test_selects_requested_split(self):
        games = [
            GameExample(
                id=f"valid_seen:{index}",
                split="valid_seen",
                game_file=Path(f"/tmp/seen_{index}"),
                task_type="pick_and_place_simple",
            )
            for index in range(3)
        ] + [
            GameExample(
                id=f"valid_unseen:{index}",
                split="valid_unseen",
                game_file=Path(f"/tmp/unseen_{index}"),
                task_type="pick_and_place_simple",
            )
            for index in range(2)
        ]

        self.assertEqual(
            len(select_split(games, "valid_seen")),
            3,
        )
        self.assertEqual(
            len(select_split(games, "valid_unseen")),
            2,
        )

    def test_unknown_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "split"):
            select_split([], "train")


if __name__ == "__main__":
    unittest.main()
