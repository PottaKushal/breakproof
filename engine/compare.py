"""Time the engine and llama.cpp on the same model, machine and thread count. Run from the root:

    python3 engine/compare.py model.bin tokens.bin model-f32.gguf llama-bench Qwen/Qwen3-1.7B

Also runs one real agent turn with constrained output, with and without speculation.
"""
import json
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, ".")
from breakproof import training_data  # noqa: E402
from breakproof.tools import SPECS  # noqa: E402

THREADS = str(os.cpu_count())
RUNS = 3


def engine(model, ids, *options):
    run = subprocess.run(["engine/engine", model, "--threads", THREADS, *options],
                         input=" ".join(map(str, ids)) + "\n", capture_output=True, text=True, check=True)
    m = re.search(r"prompt (\d+) tokens \(\d+ cached\) ([\d.]+)s, output (\d+) tokens ([\d.]+)s, (\d+) passes",
                  run.stderr)
    if not m:
        raise RuntimeError(run.stderr)
    row = {"prompt_tokens": int(m[1]), "read_s": float(m[2]), "output_tokens": int(m[3]),
           "write_s": float(m[4]), "passes": int(m[5])}
    kept = re.search(r"(\d+) of (\d+) drafted", run.stderr)
    if kept:
        row["draft_kept"], row["drafted"] = int(kept[1]), int(kept[2])
    return [int(x) for x in run.stdout.split()], row


def llama(bench, gguf, prompt, new):
    run = subprocess.run([bench, "-m", gguf, "-p", str(prompt), "-n", str(new), "-t", THREADS,
                          "-r", str(RUNS), "-o", "json"], capture_output=True, text=True, check=True)
    out = {}
    for row in json.loads(run.stdout):
        name = "read" if row["n_prompt"] else "write"
        out[name + "_tokens_per_s"] = round(row["avg_ts"], 2)
    return out


def main():
    model, tokens, gguf, bench, name = sys.argv[1:6]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    with open("ids.txt") as f:   # the prompt verify_hf.py used
        ids = [int(x) for x in f.read().split()]
    new = 24
    rows = [engine(model, ids, "--max", str(new))[1] for _ in range(RUNS)]
    ours = {"read_tokens_per_s": round(len(ids) / statistics.median(r["read_s"] for r in rows), 2),
            # the first output token comes out of reading the prompt
            "write_tokens_per_s": round((new - 1) / statistics.median(r["write_s"] for r in rows), 2)}
    print("BENCH", json.dumps({"threads": int(THREADS), "prompt_tokens": len(ids), "runs": RUNS,
                               "engine_f32": ours, "llama_cpp_f32": llama(bench, gguf, len(ids), new)}), flush=True)

    end = tok.convert_tokens_to_ids("<|im_end|>")
    case, truth = training_data.make_case(1, "train")
    txn, want = next((t, w) for t, w in truth.items() if w["action"] == "fix")
    chat = training_data.conversation(case, txn, want)[:-1]
    turn = tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False,
                                   return_tensors="pt", return_dict=True)["input_ids"][0].tolist()
    options = ["--vocab", tokens, "--json-tools", ",".join(s["name"] for s in SPECS),
               "--eos", str(end), "--max", "160"]
    plain, a = engine(model, turn, *options)
    fast, b = engine(model, turn, *options, "--speculate", "8")
    print("AGENT", json.dumps({"same_tokens": plain == fast, "plain": a, "speculative": b}), flush=True)
    print("OUTPUT", tok.decode(plain), flush=True)


if __name__ == "__main__":
    main()
