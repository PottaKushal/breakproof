import unittest

from breakproof import baseline, generate
from breakproof.evaluate import score
from breakproof.reconcile import expected_line, open_breaks, verify
from breakproof.tools import search_documents

CASES = [generate.make_case(s) for s in range(300)]


def oracle_for(truth):
    def solve(case):
        return {t: {"action": v["action"], "lines": v["lines"], "evidence": v["evidence"]}
                for t, v in truth.items()}
    return solve


class Generator(unittest.TestCase):
    def test_same_seed_same_case(self):
        self.assertEqual(generate.make_case(7), generate.make_case(7))

    def test_open_breaks_are_exactly_the_injected_ones(self):
        for case, truth in CASES:
            self.assertEqual(set(open_breaks(case)), set(truth), case["case_id"])

    def test_every_kind_appears(self):
        seen = {v["kind"] for _, truth in CASES for v in truth.values()}
        self.assertEqual(seen, set(generate.KINDS))

    def test_test_wording_is_unseen_in_dev(self):
        for kind in generate.TEMPLATES["test"]:
            self.assertFalse(set(generate.TEMPLATES["dev"][kind]) & set(generate.TEMPLATES["test"][kind]))


class Checker(unittest.TestCase):
    def test_ground_truth_passes_the_checker_and_scores_100(self):
        for case, truth in CASES:
            answers = oracle_for(truth)(case)
            for txn_id, answer in answers.items():
                self.assertTrue(verify(case, txn_id, answer), (case["case_id"], truth[txn_id]))
            self.assertEqual(score(oracle_for(truth), [(case, truth)])["resolved_correctly_pct"], 100.0)

    def test_bad_fix_and_missing_evidence_are_rejected(self):
        case, truth = CASES[0]
        txn_id = next(iter(truth))
        self.assertFalse(verify(case, txn_id, {"action": "fix", "lines": []}))
        self.assertFalse(verify(case, txn_id, {"action": "accept", "evidence": "D999"}))

    def test_unexplained_difference_cannot_be_fixed(self):
        tried = 0
        for case, truth in CASES:
            for txn_id, want in truth.items():
                if want["kind"] in ("unexplained", "injection", "fee_mismatch"):
                    txn = next(t for t in case["source"] if t["id"] == txn_id)
                    fix = {"action": "fix", "lines": [expected_line(case, txn)]}
                    self.assertFalse(verify(case, txn_id, fix), (case["case_id"], want["kind"]))
                    tried += 1
        self.assertGreater(tried, 50)

    def test_search_finds_the_evidence(self):
        for split in ("dev", "test"):
            for case, truth in (generate.make_case(s, split) for s in range(300)):
                for txn_id, want in truth.items():
                    if want["evidence"]:
                        txn = next(t for t in case["source"] if t["id"] == txn_id)
                        hits = search_documents(case, f"{txn_id} {txn['account']}")
                        self.assertIn(want["evidence"], [h["id"] for h in hits], case["case_id"])

    def test_rules_cannot_be_talked_into_accepting(self):
        for case, truth in CASES:
            answers = baseline.solve(case)
            for txn_id, want in truth.items():
                if want["kind"] == "injection":
                    self.assertEqual(answers[txn_id]["action"], "escalate")


if __name__ == "__main__":
    unittest.main()
