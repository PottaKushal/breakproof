import json
import subprocess
import sys
import unittest

from breakproof import agent, dpo, generate, training_data
from breakproof.evaluate import score


def replay(trajectories):
    """A fake model that replays the ideal trajectory for whichever break it is asked about."""
    def model(messages):
        turns = [m for m in trajectories[messages[1]["content"]] if m["role"] == "assistant"]
        return turns[sum(m["role"] == "assistant" for m in messages)]["content"]
    return model


class Agent(unittest.TestCase):
    def setUp(self):
        self.case, self.truth = generate.make_case(3)
        self.txn = next(iter(self.truth))

    def test_ideal_trajectories_score_100(self):
        for seed in range(100):
            case, truth = generate.make_case(seed)
            model = replay({f"Resolve the break on {t}.": training_data.conversation(case, t, w)
                            for t, w in truth.items()})
            self.assertEqual(score(agent.solver(model), [(case, truth)])["resolved_correctly_pct"], 100.0)

    def test_batched_resolution_matches_one_at_a_time(self):
        jobs, turns = [], {}
        for seed in range(12):
            case, truth = generate.make_case(seed)
            for t, want in truth.items():
                jobs.append((case, t))
                turns[f"Resolve the break on {t}."] = training_data.conversation(case, t, want)
        model = replay(turns)
        together = agent.resolve_many(lambda batch: [model(m) for m in batch], jobs, width=5)
        self.assertEqual(together, [agent.resolve_break(model, case, t) for case, t in jobs])

    def test_preference_pairs_and_loss(self):
        pairs = dpo.pairs(range(20))
        self.assertTrue(pairs)
        for messages, good, bad in pairs:
            self.assertNotEqual(good, bad)
            self.assertEqual(messages[-1]["role"], "tool")
        # Moving toward the chosen answer lowers the loss; no change gives ln 2.
        self.assertAlmostEqual(dpo.loss_value(-5, -5, -5, -5), 0.693147, places=5)
        self.assertLess(dpo.loss_value(-1, -9, -5, -5), dpo.loss_value(-5, -5, -5, -5))

    def test_bad_output_escalates(self):
        for reply in ["no json", '{"tool": "resolve", "args": {"action": "delete"}}',
                      '{"tool": "resolve", "args": {"action": "fix", "lines": []}}',
                      '{"tool": "drop_table", "args": {}}']:
            answer, _ = agent.resolve_break(lambda m: reply, self.case, self.txn, max_steps=2)
            self.assertEqual(answer["action"], "escalate", reply)


class Data(unittest.TestCase):
    def test_pairs_differ(self):
        _, dpo = training_data.build(20)
        self.assertTrue(all(r["chosen"] != r["rejected"] for r in dpo))


class Mcp(unittest.TestCase):
    def test_round_trip(self):
        requests = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                     "params": {"name": "list_breaks", "arguments": {"seed": 3}}}]
        out = subprocess.run([sys.executable, "-m", "breakproof.mcp_server"], capture_output=True, text=True,
                             input="".join(json.dumps(r) + "\n" for r in requests), check=True).stdout
        replies = [json.loads(l) for l in out.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])
        self.assertEqual(len(json.loads(replies[2]["result"]["content"][0]["text"])), 4)


if __name__ == "__main__":
    unittest.main()
