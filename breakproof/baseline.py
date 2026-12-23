"""Rules-only solver: the bar a language model has to beat. It never reads documents."""
from .reconcile import expected_line, known_causes, open_breaks


def solve(case):
    out = {}
    by_id = {t["id"]: t for t in case["source"]}
    for txn_id in open_breaks(case):
        causes = known_causes(case, txn_id)
        if causes:
            out[txn_id] = {"action": "fix", "lines": [expected_line(case, by_id[txn_id])], "causes": causes}
        else:
            out[txn_id] = {"action": "escalate", "causes": ["unexplained"]}
    return out
