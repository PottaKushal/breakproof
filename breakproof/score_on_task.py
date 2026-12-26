"""Score a slow model case by case, comparing with answers another model gave on the same breaks.

    python3 -m breakproof.score_on_task engine/engine model.bin tokens.bin traces_dpo.json --hours 7

Runs the C++ engine with int8 weights. It stops at the time limit and keeps what it has,
so a partial run still gives a result on the first cases.
"""
import argparse
import json
import subprocess
import time

from . import generate
from .agent import resolve_break
from .evaluate import same_lines, score
from .reconcile import open_breaks


def same_decision(a, b):
    if a["action"] != b["action"]:
        return False
    if a["action"] == "fix":
        return same_lines(a["lines"], b["lines"])
    return a.get("evidence") == b.get("evidence")


def run(model_for, cases, reference, seconds, report=print):
    """`model_for(case, txn_id)` returns the model to use. `reference` lists the other model's
    answers, one per break, in the order the breaks are visited."""
    done, start, at, agreed, result = {}, time.time(), 0, 0, None
    for count, (case, _) in enumerate(cases, 1):
        for txn_id in open_breaks(case):
            answer = resolve_break(model_for(case, txn_id), case, txn_id)[0]
            done.setdefault(case["case_id"], {})[txn_id] = answer
            agreed += same_decision(answer, reference[at])
            at += 1
        seen = cases[:count]
        theirs, i = {}, 0
        for c, _ in seen:
            for t in open_breaks(c):
                theirs.setdefault(c["case_id"], {})[t] = reference[i]
                i += 1
        result = {"cases": count, "same_decision": agreed, "breaks": at,
                  "this": score(lambda c: done.get(c["case_id"], {}), seen),
                  "reference": score(lambda c: theirs.get(c["case_id"], {}), seen),
                  "seconds": round(time.time() - start)}
        report(result)
        if time.time() - start > seconds:
            break
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("vocab")
    ap.add_argument("traces")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--hours", type=float, default=7)
    ap.add_argument("--probe", help="probe_int8.json from the GPU emulation, to compare one set of logits")
    ap.add_argument("--out", default="engine_int8_task.json")
    args = ap.parse_args()

    if args.probe:
        probe = json.load(open(args.probe))
        line = subprocess.run([args.engine, args.model, "--int8", "--logits"], capture_output=True, text=True,
                              input=" ".join(map(str, probe["ids"])) + "\n", check=True).stdout
        ours, theirs = [float(x) for x in line.split()], probe["logits"]
        top = lambda v: max(range(len(v)), key=v.__getitem__)
        print("PROBE same top token", top(ours) == top(theirs), "mean logit difference",
              round(sum(abs(a - b) for a, b in zip(ours, theirs)) / len(theirs), 4), flush=True)

    from .solvers import EngineModel
    # No output grammar: the float model it is compared with did not have one.
    model = EngineModel(args.engine, args.model, args.vocab, args.tokenizer, constrain=False, options=["--int8"])
    cases = [generate.make_case(s, "test") for s in generate.SPLITS["test"][:args.cases]]
    reference = [t["answer"] for t in json.load(open(args.traces))]

    def report(result):
        json.dump(result, open(args.out, "w"))
        short = lambda r: (r["resolved_correctly_pct"], r["escalated_pct"], r["wrong_action_pct"])
        print("ENGINE cases", result["cases"], "breaks", result["breaks"], "same", result["same_decision"],
              "int8", short(result["this"]), "float", short(result["reference"]), result["seconds"], "s",
              flush=True)

    run(lambda case, txn_id: model, cases, reference, args.hours * 3600, report)


if __name__ == "__main__":
    main()
