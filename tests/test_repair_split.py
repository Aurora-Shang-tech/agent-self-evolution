import unittest
from pathlib import Path

from scripts.plan_repair_experiment import (
    historical_overlap_count,
    select_dev,
)
from scripts.run_unified_pilot import TASK_TYPES
from src.data.alfworld_data import GameExample


def make_games(per_type):
    games = []

    for task_type in TASK_TYPES:
        for index in range(per_type):
            games.append(
                GameExample(
                    id=f"train:{task_type}_{index:02d}",
                    split="train",
                    game_file=Path(
                        f"/tmp/{task_type}_{index:02d}.tw-pddl"
                    ),
                    task_type=task_type,
                )
            )

    return games


class RepairSplitTests(unittest.TestCase):
    def test_selects_20_per_type(self):
        selected, per_type = select_dev(
            make_games(25),
            set(),
        )

        self.assertEqual(per_type, 20)
        self.assertEqual(len(selected), 120)

        for task_type in TASK_TYPES:
            self.assertEqual(
                sum(
                    game.task_type == task_type
                    for game in selected
                ),
                20,
            )

    def test_excludes_ids(self):
        excluded = {
            f"train:{task_type}_00"
            for task_type in TASK_TYPES
        }

        selected, _ = select_dev(
            make_games(25),
            excluded,
        )

        self.assertFalse(
            excluded & {game.id for game in selected}
        )

    def test_falls_back_to_10_per_type(self):
        selected, per_type = select_dev(
            make_games(15),
            set(),
        )

        self.assertEqual(per_type, 10)
        self.assertEqual(len(selected), 60)

    def test_insufficient_games_raise(self):
        with self.assertRaisesRegex(
            RuntimeError,
            "Insufficient",
        ):
            select_dev(make_games(5), set())

    def test_selected_ids_are_unique(self):
        selected, _ = select_dev(
            make_games(25),
            set(),
        )
        ids = [game.id for game in selected]

        self.assertEqual(len(ids), len(set(ids)))


class HistoricalOverlapTests(unittest.TestCase):
    def test_counts_only_historical_ids(self):
        dev_ids = {
            "train:look_at_obj_in_light_00",
            "train:pick_and_place_simple_00",
        }
        all_excluded = {
            "train:look_at_obj_in_light_00",
            "train:pick_and_place_simple_00",
            "train:pick_cool_then_place_in_recep_00",
        }
        current_ids = {
            "train:pick_cool_then_place_in_recep_00",
        }

        self.assertEqual(
            historical_overlap_count(
                dev_ids,
                all_excluded,
                current_ids,
            ),
            2,
        )

    def test_current_ids_are_not_historical(self):
        self.assertEqual(
            historical_overlap_count(
                {"train:pick_heat_then_place_in_recep_00"},
                {"train:pick_heat_then_place_in_recep_00"},
                {"train:pick_heat_then_place_in_recep_00"},
            ),
            0,
        )

    def test_no_overlap(self):
        self.assertEqual(
            historical_overlap_count(
                {"train:pick_two_obj_and_place_00"},
                {"train:look_at_obj_in_light_00"},
                set(),
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
