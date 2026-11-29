import json
import tempfile
import unittest
from pathlib import Path

from scripts.memory.run_evolution import atomic_json
from src.evolution.repair_controller import RepairController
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


if __name__ == "__main__":
    unittest.main()
