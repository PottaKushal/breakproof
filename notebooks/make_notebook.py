"""Build a self-contained Colab notebook from the package in this repo."""
import base64, io, json, pathlib, tarfile

root = pathlib.Path(__file__).resolve().parent.parent
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in sorted((root / "breakproof").glob("*.py")):
        tar.add(f, arcname=f"breakproof/{f.name}")
blob = base64.b64encode(buf.getvalue()).decode()

unpack = f'''# BreakProof code, packed from the repository
import base64, io, tarfile
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}")), mode="r:gz").extractall(".", filter="data")
'''

run = '''import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from breakproof import agent, generate
from breakproof.evaluate import score, SOLVERS

assert torch.cuda.is_available(), "Runtime > Change runtime type > T4 GPU"
NAME, N_CASES = "Qwen/Qwen3-1.7B", 30
tok = AutoTokenizer.from_pretrained(NAME)
lm = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16, device_map="cuda").eval()

def model(messages):
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                  return_tensors="pt", return_dict=True).to(lm.device)
    with torch.no_grad():
        out = lm.generate(**enc, max_new_tokens=220, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

cases = [generate.make_case(s, "test") for s in generate.SPLITS["test"][:N_CASES]]
traces, start = [], time.time()

def untrained(case):
    answers = {}
    for t in agent.open_breaks(case):
        answers[t], messages = agent.resolve_break(model, case, t)
        traces.append({"case": case["case_id"], "txn": t, "answer": answers[t], "messages": messages[1:]})
        if len(traces) % 10 == 0:
            print(len(traces), "breaks,", round(time.time() - start), "s", flush=True)
    return answers

results = {"model": NAME, "untrained": score(untrained, cases), "rules": score(SOLVERS["rules"], cases),
           "reasons": {}}
for tr in traces:
    r = tr["answer"].get("reason", "resolved:" + tr["answer"]["action"])
    results["reasons"][r] = results["reasons"].get(r, 0) + 1
json.dump(traces, open("traces_untrained.json", "w"))
json.dump(results, open("untrained.json", "w"), indent=2)
print(json.dumps(results, indent=2))
print(json.dumps(traces[0], indent=1)[:3000])
'''

def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [cell(unpack), cell(run)]}
out = root / "notebooks" / "breakproof_untrained.ipynb"
out.write_text(json.dumps(nb))
print(out, out.stat().st_size)
