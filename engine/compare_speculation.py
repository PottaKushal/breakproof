"""Time speculative decoding settings on real agent turns. Run from the root:

    python3 engine/compare_speculation.py model.bin tokens.bin Qwen/Qwen3-1.7B

Every setting must produce the same tokens as plain decoding; only the time may differ.
"""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, ".")
from breakproof import training_data  # noqa: E402
from breakproof.tools import SPECS  # noqa: E402

SETTINGS = {"plain": [], "draft8_match1": ["--speculate", "8"],
            "draft4_match2": ["--speculate", "4", "--draft-match", "2"],
            "draft4_match3": ["--speculate", "4", "--draft-match", "3"]}
TURNS = 4


def main():
    model, tokens, name = sys.argv[1:4]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    prompts, seen, seed = [], set(), 0
    while len(prompts) < TURNS:   # the last call of a case, one per kind of action
        seed += 1
        case, truth = training_data.make_case(seed, "train")
        for txn, want in truth.items():
            if want["action"] not in seen and len(prompts) < TURNS:
                seen.add(want["action"])
                chat = training_data.conversation(case, txn, want)[:-1]
                prompts.append(tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False,
                                                       return_tensors="pt", return_dict=True)["input_ids"][0].tolist())
        if seed > 50:
            break
    stdin = "".join(" ".join(map(str, p)) + "\n" for p in prompts)
    options = ["--threads", str(os.cpu_count()), "--vocab", tokens, "--max", "160",
               "--json-tools", ",".join(s["name"] for s in SPECS),
               "--eos", str(tok.convert_tokens_to_ids("<|im_end|>"))]
    plain = None
    for label, extra in SETTINGS.items():
        run = subprocess.run(["engine/engine", model, *options, *extra], input=stdin,
                             capture_output=True, text=True, check=True)
        plain = plain or run.stdout
        rows = re.findall(r"output (\d+) tokens ([\d.]+)s, (\d+) passes(?:, (\d+) of (\d+) drafted)?", run.stderr)
        total = {"setting": label, "turns": len(rows), "same_tokens": run.stdout == plain,
                 "output_tokens": sum(int(r[0]) for r in rows), "write_s": round(sum(float(r[1]) for r in rows), 2),
                 "passes": sum(int(r[2]) for r in rows), "kept": sum(int(r[3] or 0) for r in rows),
                 "drafted": sum(int(r[4] or 0) for r in rows)}
        print("SPEC", json.dumps(total), flush=True)


if __name__ == "__main__":
    main()
