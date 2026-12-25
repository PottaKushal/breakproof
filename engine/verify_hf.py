"""Check the engine against Hugging Face on the same weights, on CPU. Run from the repository root:

    python3 engine/verify_hf.py                      # tiny random Qwen3, nothing to download
    python3 engine/verify_hf.py Qwen/Qwen3-1.7B      # the real model
"""
import gc
import json
import subprocess
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from export import export


def engine(path, ids, *options):
    run = subprocess.run(["engine/engine", path, *options], input=" ".join(map(str, ids)) + "\n",
                         capture_output=True, text=True, check=True)
    sys.stderr.write(run.stderr)
    return run.stdout.split()


def compare(model, ids, new_tokens):
    model.eval()
    export(model, "model.bin")   # stored weights, before any conversion
    model = model.float()        # same arithmetic precision as the engine
    with torch.no_grad():
        start = time.time()
        want = model(torch.tensor([ids])).logits[0, -1].float()
        print(f"hugging face float32: prompt {len(ids)} tokens {time.time() - start:.2f}s", flush=True)
        start = time.time()
        greedy = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                                max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                                pad_token_id=0)[0, len(ids):].tolist()
    print(f"hugging face float32: {new_tokens} tokens in {time.time() - start:.1f}s", flush=True)
    model.to("meta")   # the caller still holds a reference, so drop the weights themselves
    gc.collect()
    report = {}
    for mode in ([], ["--int8"], ["--int8-acts"]):
        got = torch.tensor([float(x) for x in engine("model.bin", ids, "--logits", *mode)])
        out = [int(x) for x in engine("model.bin", ids, "--max", str(new_tokens), *mode)]
        # Greedy output stays different after one different token, so also ask for each next token
        # given Hugging Face's own tokens so far. The cache makes every step after the first cheap.
        prefixes = "".join(" ".join(map(str, ids + greedy[:i])) + "\n" for i in range(len(greedy)))
        steps = subprocess.run(["engine/engine", "model.bin", "--max", "1", *mode], input=prefixes,
                               capture_output=True, text=True, check=True).stdout.split()
        report[mode[0][2:] if mode else "float32"] = {
            "same_next_token_given_the_same_history": sum(int(a) == b for a, b in zip(steps, greedy)),
            "max_logit_error": round((got - want).abs().max().item(), 4),
            "mean_logit_error": round((got - want).abs().mean().item(), 4),
            "same_tokens_before_first_difference": next(
                (i for i, (a, b) in enumerate(zip(out, greedy)) if a != b), min(len(out), len(greedy))),
            "of": new_tokens}
    return report


def show(label, report):
    for mode, row in report.items():
        print(label, mode, json.dumps(row), flush=True)


def main():
    subprocess.run(["sh", "engine/build.sh"], check=True)
    torch.manual_seed(0)
    if len(sys.argv) == 1:
        cfg = Qwen3Config(vocab_size=200, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=24, tie_word_embeddings=False)
        show("TINY", compare(Qwen3ForCausalLM(cfg), [5, 17, 3, 99, 42, 7, 7, 120], 8))
    else:
        tok = AutoTokenizer.from_pretrained(sys.argv[1])
        notes = " ".join(f"Entry {i}: the source shows {1000 + 37 * i} EUR but the report shows {1090 + 37 * i} USD."
                         for i in range(14))
        ids = tok.apply_chat_template([{"role": "user", "content": notes + " List three reasons two ledgers can disagree."}],
                                      add_generation_prompt=True, enable_thinking=False,
                                      return_tensors="pt", return_dict=True)["input_ids"][0].tolist()
        with open("ids.txt", "w") as f:  # for running another engine build on the same prompt
            print(*ids, file=f)
        model = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16)
        show("REAL", compare(model, ids, 24))


if __name__ == "__main__":
    main()
