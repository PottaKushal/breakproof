"""Build SFT conversations and DPO preference pairs from ground truth.

    python3 -m breakproof.training_data --cases 2000 --out data

Training uses its own seed namespace and dev wording; test wording stays unseen.
"""
import argparse
import json
import os

from .agent import SYSTEM
from .generate import make_case
from .reconcile import expected_line


def turn(name, **args):
    return {"role": "assistant", "content": json.dumps({"tool": name, "args": args})}


def conversation(case, txn_id, want):
    """An ideal trajectory: inspect, check the amount, search, then resolve."""
    from .tools import check_amount, get_break, search_documents
    txn = next(t for t in case["source"] if t["id"] == txn_id)
    query = f"{txn_id} {txn['account']}"
    hits = search_documents(case, query)
    final = {"action": want["action"]}
    if want["action"] == "fix":
        final["lines"] = want["lines"]
    if want["action"] == "accept":
        final["evidence"] = want["evidence"]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Resolve the break on {txn_id}."},
            turn("get_break", txn_id=txn_id),
            {"role": "tool", "content": json.dumps(get_break(case, txn_id))},
            turn("check_amount", txn_id=txn_id),
            {"role": "tool", "content": json.dumps(check_amount(case, txn_id))},
            turn("search_documents", query=query),
            {"role": "tool", "content": json.dumps(hits)},
            turn("resolve", **final)]


def rejected_answer(case, txn_id, want):
    """The tempting wrong answer, for preference training."""
    txn = next(t for t in case["source"] if t["id"] == txn_id)
    if want["action"] == "fix":
        return turn("resolve", action="escalate")
    # accept and escalate cases (the checker rejects the unexplained ones): "fixing" from the tables passes the checker but is wrong.
    return turn("resolve", action="fix", lines=[expected_line(case, txn)])


def build(n_cases):
    sft, dpo = [], []
    for seed in range(n_cases):
        case, truth = make_case(seed, "train")
        for txn_id, want in truth.items():
            chat = conversation(case, txn_id, want)
            sft.append({"messages": chat})
            dpo.append({"prompt": chat[:-1], "chosen": [chat[-1]],
                        "rejected": [rejected_answer(case, txn_id, want)]})
    return sft, dpo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=2000)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, rows in zip(("sft", "dpo"), build(args.cases)):
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
