"""Host-only checks for conversation and background probe diagnostics."""
import unittest

from report_kirin_pair import meta_opening, ARITHMETIC, arithmetic_summary, validate_arithmetic
from report_kirin_pair import document_pair_ms, probe_summary, shared_han_pct, validate_probe, verify_cost


class Diagnostics(unittest.TestCase):
    def test_arithmetic(self):
        rows = [dict(case=k, limit=16, request=m, correct=True if v else "", first=600)
                for m in ("LES2", "Top-8") for k, v in ARITHMETIC.items()]
        validate_arithmetic(rows)
        rows[0]["correct"] = False
        self.assertEqual(arithmetic_summary(rows), dict(correct=21, total=22, errors=["books"],
                                                        ungraded=2, first_ms=600))
        with self.assertRaises(ValueError):
            validate_arithmetic(rows[1:])
        rows[0]["correct"] = ""
        with self.assertRaises(ValueError):
            arithmetic_summary(rows)

    def test_answer_opening(self):
        self.assertEqual(meta_opening("  ## 思考过程：\n用户要求"), 1)
        self.assertEqual(meta_opening("**用户希望**我改写"), 1)
        self.assertEqual(meta_opening("老师：猜猜用户希望什么？"), 0)
        self.assertEqual(meta_opening("**家长建议**"), 0)
        self.assertEqual(meta_opening(""), 0)

    def test_pair_time(self):
        rows = [dict(case=c, wall_ms=i, request="Top-8") for i, c in
                enumerate(("doc24", "doc24live", "doc64", "doc64live"), 1)]
        self.assertEqual(document_pair_ms(rows), 5)
        self.assertIsNone(document_pair_ms(rows[:-1]))
        self.assertIsNone(document_pair_ms([rows[0], rows[3]]))
        rows[1]["request"] = "LES2"
        self.assertIsNone(document_pair_ms(rows))

    def test_verify_cost(self):
        rows = [dict(output=1, rounds=1, rows=2, tps=0),
                dict(output=5, rounds=2, rows=6, tps=2),
                dict(output=7, rounds=3, rows=8, tps=6)]
        self.assertIsNone(verify_cost(rows[:1])["decode"])
        self.assertEqual(verify_cost(rows), dict(generated=10, rounds=6, rows=16,
                                                 rounds_per100=60, decode=10 / 3))

    def test_shared_han_coverage(self):
        text = "甲乙丙丁戊己庚辛壬癸"
        self.assertEqual(shared_han_pct(text, []), 0)
        self.assertEqual(shared_han_pct(text, [text[:4], text[4:]]), 0)
        self.assertEqual(shared_han_pct(text, [text[:8]]), 80)
        self.assertEqual(shared_han_pct(text, [text[:9], text[1:]]), 100)
        self.assertEqual(shared_han_pct("**甲乙**丙，丁戊己庚辛", [text]), 100)
        self.assertEqual(shared_han_pct("0123456789", ["0123456789"]), 0)

    def test_late_probe(self):
        batch = [dict(turn=i, case=f"turn{i}" if i < 7 else "short", request="LES2",
                      limit=80 if i < 7 else 16, delay_ms="" if i < 5 else 0,
                      sched=1, sched_unknown=0, nap_bg=0, end="length", correct=True)
                 for i in range(1, 8)]
        validate_probe(batch)
        result = probe_summary(batch)
        self.assertEqual(result["delay_turn"], 5)
        self.assertEqual(result["allowance_ms"], 0)
        batch[4]["delay_ms"] = ""
        with self.assertRaises(ValueError):
            validate_probe(batch)

    def test_mixed_probe(self):
        batch = [dict(turn=i, sched=3, sched_unknown=0, nap_bg=n, tps=4,
                      end="length", output=80, delay_ms=5000, correct=True)
                 for i, n in enumerate([0, 2, 3, 0, 0, 0, 0], 1)]
        batch[2].update(end="im_end", output=52)
        batch[-1].update(end="im_end", output=1, nap_bg=3, tps=0)
        for row in batch:
            row["guarded_rounds"] = 2 if row["nap_bg"] else 0
        summary = probe_summary(batch)
        self.assertEqual(summary["mixed"], [2])
        self.assertEqual(summary["all_nap_samples"], [(3, 4)])
        self.assertEqual(summary["non_budget_ends"], [(3, 52, "im_end")])
        self.assertIsNone(summary["rescues"])
        self.assertEqual(summary["guarded_rounds"], 4)
        self.assertEqual(summary["nap_bg"], 8)
        self.assertEqual(summary["all_background_samples"], [])
        for row, samples in zip(batch, (0, 1, 0, 3, 2, 0, 0)):
            row["background"] = samples
        batch[0]["sched"] = 0
        self.assertEqual(probe_summary(batch)["all_background_samples"], [(4, 4)])


if __name__ == "__main__":
    unittest.main()
