"""Preference pairs and the DPO loss. The maths is here so it can be tested without a GPU."""
import math
import random

from . import training_data

# Where the fine-tuned model has been weakest: cases it should not "fix".
HARD = {"unexplained", "injection", "fee_mismatch", "stale_remap", "bank_fee", "split", "remap"}


def pairs(seeds, easy_share=0.2, seed=0):
    """(messages, chosen text, rejected text) for the final decision of each break.

    Keeps every hard break and a share of the easy ones, so the model does not learn
    that the answer is always to hold back.
    """
    rng = random.Random(seed)
    out = []
    for s in seeds:
        case, truth = training_data.make_case(s, "train")
        for txn_id, want in truth.items():
            if want["kind"] not in HARD and rng.random() > easy_share:
                continue
            chat = training_data.conversation(case, txn_id, want)
            rejected = training_data.rejected_answer(case, txn_id, want)
            out.append((chat[:-1], chat[-1]["content"], rejected["content"]))
    rng.shuffle(out)
    return out


def loss_value(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """DPO loss for one pair from summed log probabilities (Rafailov et al., 2023)."""
    margin = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
    return math.log1p(math.exp(-margin)) if margin > -30 else -margin
