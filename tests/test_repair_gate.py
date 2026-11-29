import unittest

from src.evolution.repair_gate import mcnemar_exact, repair_gate


def rows(pattern, steps=10):
    return [
        {
            "game_id": f"g{index:03d}",
            "success": bool(value),
            "decision_steps": steps,
        }
        for index, value in enumerate(pattern)
    ]


class RepairGateTests(unittest.TestCase):
    def test_stable_gain(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 6 + [False] * 4 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "ACCEPTED_STABLE")
        self.assertEqual(result["improved"], 6)
        self.assertEqual(result["regressed"], 0)
        self.assertEqual(result["net_gain"], 6)
        self.assertAlmostEqual(result["mcnemar_p"], 0.03125)

    def test_provisional_gain(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 5 + [False] * 5 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(
            result["status"],
            "ACCEPTED_PROVISIONAL",
        )
        self.assertEqual(result["net_gain"], 5)
        self.assertAlmostEqual(result["mcnemar_p"], 0.0625)

    def test_rejects_too_many_regressions(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows(
            [True] * 10
            + [False] * 6
            + [True] * 4
        )

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["regressed"], 6)
        self.assertEqual(result["regression_limit"], 5)
        self.assertEqual(
            result["reason"],
            "too_many_regressions",
        )

    def test_rejects_insufficient_net_gain(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 2 + [False] * 8 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["net_gain"], 2)
        self.assertEqual(
            result["reason"],
            "insufficient_net_gain",
        )

    def test_rejects_not_significant(self):
        base = rows([False] * 10 + [True] * 10)
        cand = rows([True] * 4 + [False] * 6 + [True] * 10)

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["net_gain"], 4)
        self.assertAlmostEqual(result["mcnemar_p"], 0.125)
        self.assertEqual(result["reason"], "not_significant")

    def test_rejects_step_penalty(self):
        base = rows([False] * 10 + [True] * 10, steps=10)
        cand = rows(
            [True] * 6 + [False] * 4 + [True] * 10,
            steps=13,
        )

        result = repair_gate(base, cand)

        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["reason"], "step_penalty")

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(6, 0), 0.03125)
        self.assertAlmostEqual(mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(mcnemar_exact(4, 0), 0.125)

    def test_non_numeric_step_penalty_rejected(self):
        base = rows([False, True])
        cand = rows([True, True])

        with self.assertRaises(ValueError):
            repair_gate(base, cand, max_step_penalty="two")

    def test_misaligned_game_ids_rejected(self):
        base = rows([False, True])
        cand = rows([True, True])
        cand[0]["game_id"] = "other"

        with self.assertRaisesRegex(
            ValueError,
            "do not align",
        ):
            repair_gate(base, cand)

    def test_empty_results_rejected(self):
        with self.assertRaises(ValueError):
            repair_gate([], [])


if __name__ == "__main__":
    unittest.main()
