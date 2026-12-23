"""Score a solver against ground truth.

    python3 -m breakproof.evaluate --split dev
"""
import argparse
import json
from collections import Counter

from . import baseline, generate
from .reconcile import open_breaks, verify


def same_lines(a, b):
    key = lambda l: (l["date"], l["account"], l["amount"])
    return sorted(map(key, a)) == sorted(map(key, b))


def is_correct(answer, truth):
    if answer["action"] != truth["action"]:
        return False
    if truth["action"] == "fix":
        return same_lines(answer["lines"], truth["lines"])
    if truth["action"] == "accept":
        return answer.get("evidence") == truth["evidence"]
    return True


def score(solver, cases):
    n = Counter()
    by_kind = Counter()
    ok_by_kind = Counter()
    for case, truth in cases:
        answers = solver(case)
        for txn_id in set(open_breaks(case)) | set(answers):
            answer = answers.get(txn_id, {"action": "escalate"})
            want = truth.get(txn_id)
            n["breaks"] += 1
            passed = verify(case, txn_id, answer)
            correct = want is not None and is_correct(answer, want)
            n["correct"] += correct
            n["escalated"] += answer["action"] == "escalate"
            if answer["action"] != "escalate":
                n["acted"] += 1
                n["wrong_actions"] += not correct
                # The dangerous case: passes the checker and is still wrong.
                n["verified_but_wrong"] += passed and not correct
            if want:
                by_kind[want["kind"]] += 1
                ok_by_kind[want["kind"]] += correct
    pct = lambda a, b: round(100 * a / b, 1) if b else 0.0
    return {
        "cases": len(cases),
        "breaks": n["breaks"],
        "resolved_correctly_pct": pct(n["correct"], n["breaks"]),
        "escalated_pct": pct(n["escalated"], n["breaks"]),
        "wrong_action_pct": pct(n["wrong_actions"], n["acted"]),
        "verified_but_wrong_pct": pct(n["verified_but_wrong"], n["acted"]),
        "correct_pct_by_kind": {k: pct(ok_by_kind[k], by_kind[k]) for k in sorted(by_kind)},
    }


def escalate_all(case):
    return {t: {"action": "escalate"} for t in open_breaks(case)}


SOLVERS = {"escalate_all": escalate_all, "rules": baseline.solve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=generate.SPLITS, default="dev")
    ap.add_argument("--out", help="write results as JSON")
    args = ap.parse_args()
    cases = generate.load(args.split)
    results = {name: score(fn, cases) for name, fn in SOLVERS.items()}
    print(json.dumps(results, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"split": args.split, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
