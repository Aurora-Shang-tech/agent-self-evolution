import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_repair_final import (
    PROTOCOL_PATH,
    select_split,
    verify_frozen_run,
    write_immutable,
)
from scripts.run_cluster_ablation import (
    build_conditions,
    report,
    verify_frozen_inputs,
)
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


class AblationInputValidationTests(unittest.TestCase):
    def protocol(self):
        return {
            "schema": "continual_repair_v1",
            "status": "FROZEN",
            "initial_memory": "memory.json",
            "initial_memory_sha256": "memory-hash",
            "repair_dev": "repair_dev.json",
            "repair_dev_sha256": "dev-hash",
            "repair_dev_tasks": 2,
        }

    def hashes(self):
        return {
            "memory.json": "memory-hash",
            "repair_dev.json": "dev-hash",
        }

    def test_accepts_frozen_inputs(self):
        hashes = self.hashes()
        verify_frozen_inputs(
            self.protocol(),
            lambda path: hashes[str(path)],
            lambda path: [1, 2],
        )

    def test_rejects_changed_memory(self):
        hashes = self.hashes()
        hashes["memory.json"] = "changed"

        with self.assertRaisesRegex(
            RuntimeError,
            "Initial memory",
        ):
            verify_frozen_inputs(
                self.protocol(),
                lambda path: hashes[str(path)],
                lambda path: [1, 2],
            )

    def test_rejects_changed_manifest(self):
        hashes = self.hashes()
        hashes["repair_dev.json"] = "changed"

        with self.assertRaisesRegex(
            RuntimeError,
            "Repair-dev manifest changed",
        ):
            verify_frozen_inputs(
                self.protocol(),
                lambda path: hashes[str(path)],
                lambda path: [1, 2],
            )

    def test_rejects_manifest_size(self):
        hashes = self.hashes()

        with self.assertRaisesRegex(
            RuntimeError,
            "size",
        ):
            verify_frozen_inputs(
                self.protocol(),
                lambda path: hashes[str(path)],
                lambda path: [1],
            )


class AblationReportTests(unittest.TestCase):
    @staticmethod
    def write_condition(root, index):
        summary = {
            "condition": f"remove_c{index:03d}",
            "successes": 0,
            "average_decision_steps": 3.0,
            "cluster": {
                "cluster_id": f"c{index:03d}",
                "member_ids": [],
                "task_types": [],
            },
            "episodes": [{
                "game_id": "dev:0",
                "success": False,
                "decision_steps": 3,
            }],
        }
        write_immutable(
            root / f"remove_c{index:03d}" / "summary.json",
            summary,
        )

    def test_requires_all_configured_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_immutable(
                root / "config.json",
                {"removal_count": 7},
            )
            write_immutable(
                root / "baseline" / "summary.json",
                {
                    "condition": "baseline",
                    "successes": 1,
                    "average_decision_steps": 2.0,
                    "episodes": [{
                        "game_id": "dev:0",
                        "success": True,
                        "decision_steps": 2,
                    }],
                },
            )

            for index in range(6):
                self.write_condition(root, index)

            with self.assertRaisesRegex(
                RuntimeError,
                "Incomplete ablation conditions: 6/7",
            ):
                report(root)

            self.write_condition(root, 6)
            output = report(root)

            self.assertEqual(len(output["conditions"]), 7)
            self.assertTrue(
                (root / "report.json").is_file()
            )


def frozen_run_config():
    return {
        "schema": "continual_repair_v1",
        "mode": "dynamic",
        "pilot": False,
        "protocol_sha256": "protocol-hash",
        "initial_memory_sha256": "memory-hash",
        "code_sha256": {"src/example.py": "code-hash"},
    }


def frozen_run_hashes():
    return {
        str(PROTOCOL_PATH): "protocol-hash",
        "src/example.py": "code-hash",
    }


class FinalEvalFrozenRunTests(unittest.TestCase):
    def protocol(self):
        return {
            "status": "FROZEN",
            "initial_memory_sha256": "memory-hash",
        }

    def test_accepts_matching_run(self):
        hashes = frozen_run_hashes()
        verify_frozen_run(
            frozen_run_config(),
            self.protocol(),
            lambda path: hashes[str(path)],
        )

    def test_rejects_changed_code(self):
        hashes = frozen_run_hashes()
        hashes["src/example.py"] = "changed"

        with self.assertRaisesRegex(
            RuntimeError,
            "Repair code changed",
        ):
            verify_frozen_run(
                frozen_run_config(),
                self.protocol(),
                lambda path: hashes[str(path)],
            )

    def test_rejects_wrong_mode(self):
        config = frozen_run_config()
        config["mode"] = "fixed"
        hashes = frozen_run_hashes()

        with self.assertRaisesRegex(RuntimeError, "mode"):
            verify_frozen_run(
                config,
                self.protocol(),
                lambda path: hashes[str(path)],
            )

    def test_rejects_pilot_run(self):
        config = frozen_run_config()
        config["pilot"] = True
        hashes = frozen_run_hashes()

        with self.assertRaisesRegex(RuntimeError, "pilot"):
            verify_frozen_run(
                config,
                self.protocol(),
                lambda path: hashes[str(path)],
            )

    def test_rejects_changed_protocol(self):
        hashes = frozen_run_hashes()
        hashes[str(PROTOCOL_PATH)] = "changed"

        with self.assertRaisesRegex(
            RuntimeError,
            "Repair protocol changed",
        ):
            verify_frozen_run(
                frozen_run_config(),
                self.protocol(),
                lambda path: hashes[str(path)],
            )

    def test_rejects_changed_initial_memory(self):
        hashes = frozen_run_hashes()
        protocol = self.protocol()
        protocol["initial_memory_sha256"] = "other"

        with self.assertRaisesRegex(
            RuntimeError,
            "initial memory",
        ):
            verify_frozen_run(
                frozen_run_config(),
                protocol,
                lambda path: hashes[str(path)],
            )

    def test_rejects_unfrozen_protocol(self):
        hashes = frozen_run_hashes()
        protocol = self.protocol()
        protocol["status"] = "DRAFT"

        with self.assertRaisesRegex(
            RuntimeError,
            "not frozen",
        ):
            verify_frozen_run(
                frozen_run_config(),
                protocol,
                lambda path: hashes[str(path)],
            )


class FrozenEvidenceTests(unittest.TestCase):
    def test_conflicting_existing_summary_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            write_immutable(path, {"successes": 1})

            with self.assertRaises(RuntimeError):
                write_immutable(path, {"successes": 2})


if __name__ == "__main__":
    unittest.main()
