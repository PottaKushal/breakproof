import unittest

from breakproof import generate
from breakproof.agent import resolve_break
from breakproof.reconcile import open_breaks
from breakproof.score_on_task import run
from breakproof.solvers import rules_model


class ScoreOnTask(unittest.TestCase):
    def setUp(self):
        self.cases = [generate.make_case(s, "test") for s in generate.SPLITS["test"][:4]]
        self.answers = [resolve_break(rules_model(c, t), c, t)[0] for c, _ in self.cases for t in open_breaks(c)]

    def test_a_model_agrees_with_its_own_answers(self):
        r = run(rules_model, self.cases, self.answers, 60, report=lambda _: None)
        self.assertEqual((r["cases"], r["same_decision"]), (4, len(self.answers)))
        self.assertEqual(r["this"], r["reference"])

    def test_disagreement_is_counted(self):
        other = [{"action": "escalate"}] * len(self.answers)
        r = run(rules_model, self.cases, other, 60, report=lambda _: None)
        self.assertEqual(r["same_decision"], sum(a["action"] == "escalate" for a in self.answers))
        self.assertEqual(r["reference"]["escalated_pct"], 100.0)

    def test_time_limit_keeps_the_partial_result(self):
        r = run(rules_model, self.cases, self.answers, 0, report=lambda _: None)
        self.assertEqual(r["cases"], 1)


if __name__ == "__main__":
    unittest.main()
