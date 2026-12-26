"""What can drive the agent loop in the demo: a scripted rules policy, or the C++ engine."""
import json
import subprocess
import threading

from .reconcile import expected_line, known_causes
from .tools import SPECS


def call(name, **args):
    return json.dumps({"tool": name, "args": args})


def rules_model(case, txn_id):
    """A fixed policy that uses the same tools as a model. It looks documents up for the
    reviewer but does not read them, so it can be wrong where a document matters."""
    account = next(t["account"] for t in case["source"] if t["id"] == txn_id)

    def reply(messages):
        turn = sum(m["role"] == "assistant" for m in messages)
        if turn == 0:
            return call("get_break", txn_id=txn_id)
        if turn == 1:
            return call("check_amount", txn_id=txn_id)
        if turn == 2:
            return call("search_documents", query=f"{txn_id} {account}")
        if known_causes(case, txn_id):
            txn = next(t for t in case["source"] if t["id"] == txn_id)
            return call("resolve", action="fix", lines=[expected_line(case, txn)])
        return call("resolve", action="escalate")

    return reply


class EngineModel:
    """A Qwen3 model running in engine/engine, with output limited to one tool call.

    The tokenizer needs `transformers`; the rules demo needs nothing outside the
    standard library.
    """

    def __init__(self, engine, model, vocab, tokenizer, speculate=4, max_tokens=220,
                 constrain=True, options=()):
        from transformers import AutoTokenizer  # optional dependency
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        names = ",".join(spec["name"] for spec in SPECS)
        grammar = ["--vocab", vocab, "--json-tools", names] if constrain else []
        self.process = subprocess.Popen(
            [engine, model, *grammar, *options, "--eos", str(end),
             "--max", str(max_tokens), "--speculate", str(speculate)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            stderr=subprocess.DEVNULL)
        self.lock = threading.Lock()

    def __call__(self, messages):
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                           return_tensors="pt", return_dict=True)["input_ids"][0].tolist()
        with self.lock:
            self.process.stdin.write(" ".join(map(str, ids)) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the engine stopped")
        return self.tok.decode([int(x) for x in line.split()], skip_special_tokens=True)
