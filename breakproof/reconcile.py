"""Deterministic reconciliation rules and the checker for proposed resolutions.

A case holds a source ledger (original currency) and a report ledger (USD).
All amounts are integer cents.
"""

TOLERANCE_CENTS = 1  # policy: a one-cent difference is rounding, not a break


def expected_line(case, txn):
    """What the report should show for a source transaction, from the reference tables."""
    rate = case["fx"][txn["date"]][txn["currency"]]
    return {"date": txn["date"], "account": case["mapping"][txn["account"]],
            "amount": round(txn["amount"] * rate)}


def is_clean(expected, lines):
    if len(lines) != 1:
        return False
    line = lines[0]
    return (line["date"] == expected["date"] and line["account"] == expected["account"]
            and abs(line["amount"] - expected["amount"]) <= TOLERANCE_CENTS)


def report_lines(case, txn_id):
    return [line for line in case["report"] if line["txn_id"] == txn_id]


def open_breaks(case):
    """Transaction ids whose report lines disagree with the reference tables."""
    return [t["id"] for t in case["source"]
            if not is_clean(expected_line(case, t), report_lines(case, t["id"]))]


def amount_source(case, txn, amount):
    """Which known calculation produces this report amount, or None."""
    expected = expected_line(case, txn)["amount"]
    if abs(amount - expected) <= TOLERANCE_CENTS:
        return "expected"
    if abs(amount + expected) <= TOLERANCE_CENTS:
        return "sign_flipped"
    for day, rates in case["fx"].items():
        if abs(amount - round(txn["amount"] * rates[txn["currency"]])) <= TOLERANCE_CENTS:
            return f"rate_of_{day}"
    return None


def known_causes(case, txn_id):
    """Mechanical errors that fully explain the report lines. Empty means unexplained."""
    txn = next(t for t in case["source"] if t["id"] == txn_id)
    good = expected_line(case, txn)
    lines = report_lines(case, txn_id)
    if not lines:
        return ["missing"]
    if len(lines) == 2 and is_clean(good, lines[:1]) and is_clean(good, lines[1:]):
        return ["duplicate"]
    if len(lines) != 1:
        return []
    line = lines[0]
    source = amount_source(case, txn, line["amount"])
    if source is None:
        return []
    causes = []
    if source != "expected":
        causes.append("sign_flip" if source == "sign_flipped" else "wrong_fx")
    if line["date"] != good["date"]:
        causes.append("timing")
    if line["account"] != good["account"]:
        causes.append("wrong_mapping")
    return causes


def verify(case, txn_id, resolution):
    """Can this resolution be checked against the data?

    Passing is necessary, not sufficient: the reference tables can be out of date,
    which only the documents reveal. Correctness is scored against ground truth.
    """
    txn = next(t for t in case["source"] if t["id"] == txn_id)
    action = resolution["action"]
    if action == "escalate":
        return True
    if action == "fix":
        # Matching the tables is not enough: a known error must explain what is there now.
        return bool(known_causes(case, txn_id)) and is_clean(expected_line(case, txn), resolution["lines"])
    if action == "accept":
        doc = next((d for d in case["documents"] if d["id"] == resolution.get("evidence")), None)
        return doc is not None and (txn_id in doc["text"] or txn["account"] in doc["text"])
    return False
