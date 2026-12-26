"""LoRA fine-tune on ideal trajectories, then score on unseen test breaks. Needs a GPU (run on Colab).

Solvers are compared on the same breaks: the untrained model with a more explicit
prompt, the LoRA model with the original prompt, and the rules baseline.
"""
import json
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import agent, dpo, generate, training_data
from .evaluate import SOLVERS, score

NAME = "Qwen/Qwen3-1.7B"
TRAIN_CASES, EPOCHS, BATCH, LR = 200, 1, 4, 2e-4
EVAL_CASES, EVAL_WIDTH = 100, 12            # 400 test breaks, generated 12 at a time
DPO_SEEDS, DPO_BATCH, DPO_LR, DPO_BETA = range(200, 440), 2, 2e-5, 0.1

BETTER_PROMPT = agent.SYSTEM + """
Steps: 1) get_break. 2) check_amount. 3) search_documents with the transaction id and the source account.
4) resolve. For fix, "lines" is a list holding the "expected" object from get_break, never the report lines.
Example: {"tool": "resolve", "args": {"action": "fix", "lines": [{"date": "2026-03-04", "account": "R-CASH", "amount": 125000}]}}"""


def quantize_like_engine(model, block=32):
    """Round every weight matrix the way engine/engine.cpp does for --int8 (one scale per block of a
    row), then turn it back into floats, so the effect on the task can be measured on a GPU."""
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() != 2:
                continue
            x = p.float()
            cols = x.shape[1]
            blocks = torch.nn.functional.pad(x, (0, -cols % block)).view(x.shape[0], -1, block)
            top = blocks.abs().amax(-1, keepdim=True)
            step = torch.where(top > 0, top / 127, torch.ones_like(top))
            p.copy_((torch.round(blocks / step) * step).reshape(x.shape[0], -1)[:, :cols])


def main(run_prompt_baseline=True, seed=0, adapter=None, int8=False):
    """Train and score. With `adapter`, only score a saved adapter folder on the same test breaks."""
    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(NAME)
    lm = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16, device_map="cuda").eval()

    def encode(messages):
        return tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                       return_tensors="pt", return_dict=True)

    tok.padding_side = "left"   # batched generation continues from the last position
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def reply_batch(conversations):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for m in conversations]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = lm.generate(**enc, max_new_tokens=220, do_sample=False, use_cache=True, pad_token_id=pad)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def evaluate(label, n_cases, system):
        cases = [generate.make_case(s, "test") for s in generate.SPLITS["test"][:n_cases]]
        original, agent.SYSTEM = agent.SYSTEM, system
        done, traces, start = {}, [], time.time()
        chunk = 10  # score after every ten cases: free runtimes can stop at any time
        for first in range(0, len(cases), chunk):
            part = cases[first:first + chunk]
            jobs = [(case, t) for case, _ in part for t in agent.open_breaks(case)]
            for (case, t), (answer, messages) in zip(jobs, agent.resolve_many(reply_batch, jobs, EVAL_WIDTH)):
                done.setdefault(case["case_id"], {})[t] = answer
                traces.append({"txn": t, "answer": answer, "messages": messages[1:]})
            upto = first + len(part)
            # "alone" scores what the model proposed, before the checker could block it.
            checked = lambda c: done.get(c["case_id"], {})
            alone = lambda c: {t: a.get("proposed", a) for t, a in done.get(c["case_id"], {}).items()}
            for name, solver in (("checked", checked), ("alone", alone)):
                r = score(solver, cases[:upto])
                print("PARTIAL", label, name, upto, "cases", r["resolved_correctly_pct"], r["escalated_pct"],
                      r["wrong_action_pct"], round(time.time() - start), "s",
                      json.dumps(r["correct_pct_by_kind"], separators=(",", ":")), flush=True)
        agent.SYSTEM = original
        json.dump(traces, open(f"traces_{label}.json", "w"))
        solver = lambda case: done[case["case_id"]]
        alone = lambda case: {t: a.get("proposed", a) for t, a in done[case["case_id"]].items()}
        out = {"first30": score(solver, cases[:30]), "first30_alone": score(alone, cases[:30])}
        if n_cases > 30:
            out[f"first{n_cases}"] = score(solver, cases)
            out[f"first{n_cases}_alone"] = score(alone, cases)
        out["outcomes"] = {}
        for tr in traces:
            r = tr["answer"].get("reason", "resolved:" + tr["answer"]["action"])
            out["outcomes"][r] = out["outcomes"].get(r, 0) + 1
        print("RESULT", label, json.dumps(out), flush=True)
        return out

    if adapter:
        lm = PeftModel.from_pretrained(lm, adapter).eval()
        if not int8:
            return evaluate("adapter", EVAL_CASES, agent.SYSTEM)
        lm = lm.merge_and_unload()
        quantize_like_engine(lm)
        probe = encode([{"role": "system", "content": agent.SYSTEM},
                        {"role": "user", "content": "Resolve the break on T0001."}])["input_ids"]
        with torch.no_grad():   # kept to check the C++ engine's int8 output against this emulation
            logits = lm(probe.to(lm.device)).logits[0, -1].float().cpu().tolist()
        json.dump({"ids": probe[0].tolist(), "logits": logits}, open("probe_int8.json", "w"))
        return evaluate("int8", EVAL_CASES, agent.SYSTEM)

    results = {"model": NAME, "seed": seed}
    if run_prompt_baseline:
        results["better_prompt"] = evaluate("better_prompt", 30, BETTER_PROMPT)

    # One training example per assistant turn, encoded exactly as at inference.
    rows = []
    for chat in (r["messages"] for r in training_data.build(TRAIN_CASES)[0]):
        for i, m in enumerate(chat):
            if m["role"] == "assistant":
                prompt = encode(chat[:i])["input_ids"][0].tolist()
                target = tok(m["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
                rows.append((prompt + target, [-100] * len(prompt) + target))
    random.shuffle(rows)
    print(len(rows), "training turns, longest", max(len(r[0]) for r in rows), "tokens", flush=True)

    lm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                       "gate_proj", "up_proj", "down_proj"]))
    for p in lm.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    lm.gradient_checkpointing_enable()
    lm.enable_input_require_grads()
    lm.config.use_cache = False
    lm.train()
    opt = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad], lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    steps, start = EPOCHS * (len(rows) // BATCH), time.time()
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05,
                                                anneal_strategy="linear")
    step = 0
    for _ in range(EPOCHS):
        random.shuffle(rows)
        for b in range(len(rows) // BATCH):
            batch = rows[b * BATCH:(b + 1) * BATCH]
            width = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in batch], device=lm.device)
            labels = torch.tensor([l + [-100] * (width - len(l)) for _, l in batch], device=lm.device)
            mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in batch], device=lm.device)
            # Score only the answer tokens: full-sequence logits do not fit on a T4.
            with torch.autocast("cuda", dtype=torch.float16):
                body = lm.base_model.model
                hidden = body.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                wanted = labels[:, 1:] != -100
                logits = body.lm_head(hidden[:, :-1][wanted])
                loss = torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][wanted])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {round(time.time() - start)}s", flush=True)
    results["train"] = {"turns": len(rows), "epochs": EPOCHS, "steps": step,
                        "final_loss": round(loss.item(), 4), "minutes": round((time.time() - start) / 60, 1)}
    lm.eval()
    lm.config.use_cache = True
    lm.save_pretrained("lora_adapter")

    results["lora"] = evaluate("lora", EVAL_CASES, agent.SYSTEM)

    # DPO: prefer the right final decision over the tempting wrong one. The reference
    # is the model as it left fine-tuning, so its log probabilities are computed once, first.
    def encode_answer(prompt_ids, text):
        target = tok(text + "<|im_end|>", add_special_tokens=False)["input_ids"]
        return prompt_ids + target, [-100] * len(prompt_ids) + target

    def log_probs(examples):
        """Summed log probability of each answer."""
        width = max(len(i) for i, _ in examples)
        ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in examples], device=lm.device)
        labels = torch.tensor([l + [-100] * (width - len(l)) for _, l in examples], device=lm.device)
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in examples], device=lm.device)
        with torch.autocast("cuda", dtype=torch.float16):
            body = lm.base_model.model
            hidden = body.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            wanted = labels[:, 1:] != -100
            logits = body.lm_head(hidden[:, :-1][wanted])
        each = -torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][wanted], reduction="none")
        rows_of = wanted.nonzero()[:, 0]
        return torch.zeros(len(examples), device=lm.device).index_add(0, rows_of, each)

    examples = []
    for messages, good, bad in dpo.pairs(DPO_SEEDS):
        prompt = encode(messages)["input_ids"][0].tolist()
        examples.append((encode_answer(prompt, good), encode_answer(prompt, bad)))
    lm.eval()
    with torch.no_grad():
        reference = [(log_probs([c]).item(), log_probs([r]).item()) for c, r in examples]
    print(len(examples), "preference pairs", flush=True)

    lm.config.use_cache = False
    lm.train()
    for m in lm.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0   # the reference was computed without dropout
    opt = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad], lr=DPO_LR)
    start = time.time()
    for b in range(len(examples) // DPO_BATCH):
        picked = range(b * DPO_BATCH, (b + 1) * DPO_BATCH)
        chosen = log_probs([examples[i][0] for i in picked])
        rejected = log_probs([examples[i][1] for i in picked])
        ref = torch.tensor([reference[i] for i in picked], device=lm.device)
        margin = DPO_BETA * ((chosen - rejected) - (ref[:, 0] - ref[:, 1]))
        loss = -torch.nn.functional.logsigmoid(margin).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (b + 1) % 25 == 0:
            print(f"dpo step {b + 1}/{len(examples) // DPO_BATCH} loss {loss.item():.4f} "
                  f"{round(time.time() - start)}s", flush=True)
    results["dpo_train"] = {"pairs": len(examples), "beta": DPO_BETA, "lr": DPO_LR,
                            "minutes": round((time.time() - start) / 60, 1)}
    print("SUMMARY dpo_train", results["dpo_train"], flush=True)
    lm.eval()
    lm.config.use_cache = True
    lm.save_pretrained("dpo_adapter")
    results["dpo"] = evaluate("dpo", EVAL_CASES, agent.SYSTEM)

    cases = [generate.make_case(s, "test") for s in generate.SPLITS["test"][:EVAL_CASES]]
    results["rules"] = {"first30": score(SOLVERS["rules"], cases[:30]),
                        f"first{EVAL_CASES}": score(SOLVERS["rules"], cases)}
    json.dump(results, open("lora_results.json", "w"), indent=2)
    print("DONE", flush=True)

    keys = ["resolved_correctly_pct", "escalated_pct", "wrong_action_pct"]
    for name in [n for n in ("better_prompt", "lora", "dpo", "rules") if n in results]:
        for part, r in results[name].items():
            if part.startswith("first"):
                print("SUMMARY", name, part, " ".join(f"{k.split('_pct')[0]}={r[k]}" for k in keys))
    print("SUMMARY train", results["train"])
    for name in ("lora", "dpo"):
        for part, r in results[name].items():
            if part.startswith("first"):
                print("KINDS", name, part, ", ".join(f"{k} {v}" for k, v in r["correct_pct_by_kind"].items()))
        print("OUTCOMES", name, results[name]["outcomes"])
    return results
