"""The tools a model may call. All are read-only; nothing here changes a ledger."""
import math
import re
from collections import Counter

from .reconcile import amount_source, expected_line, report_lines


def _words(text):
    return re.findall(r"[a-z0-9-]+", text.lower())


def search_documents(case, query, top=5):
    """BM25 over the case's documents."""
    docs = [(d, Counter(_words(d["text"]))) for d in case["documents"]]
    if not docs:
        return []
    avg = sum(sum(c.values()) for _, c in docs) / len(docs)
    scored = []
    for doc, counts in docs:
        total = 0.0
        for w in set(_words(query)):
            df = sum(w in c for _, c in docs)
            if not counts[w]:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            tf = counts[w]
            total += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * sum(counts.values()) / avg))
        if total:
            scored.append((total, doc["id"], doc["text"]))
    return [{"id": i, "text": t} for _, i, t in sorted(scored, reverse=True)[:top]]


def _txn(case, txn_id):
    for t in case["source"]:
        if t["id"] == txn_id:
            return t
    raise ValueError(f"unknown transaction {txn_id}")


def get_break(case, txn_id):
    """Source transaction, expected line and what the report actually shows."""
    txn = _txn(case, txn_id)
    return {"source": txn, "expected": expected_line(case, txn),
            "report": report_lines(case, txn_id)}


def check_amount(case, txn_id):
    """Compare report amounts with the expected one. difference_cents = report total - expected."""
    txn = _txn(case, txn_id)
    expected = expected_line(case, txn)["amount"]
    amounts = [l["amount"] for l in report_lines(case, txn_id)]
    if not amounts:
        verdict = "no report line"
    elif len(amounts) == 1:
        verdict = amount_source(case, txn, amounts[0]) or "not explained by any rate"
    elif all(amount_source(case, txn, a) == "expected" for a in amounts):
        verdict = "expected amount repeated"
    elif abs(sum(amounts) - expected) <= 1:
        verdict = "parts adding up to expected"
    else:
        verdict = "not explained by any rate"
    return {"expected_amount": expected, "report_amounts": amounts,
            "difference_cents": sum(amounts) - expected, "report_amount_is": verdict}


def get_rates(case, currency):
    return {day: rates[currency] for day, rates in case["fx"].items()}


def get_mapping(case, account):
    return {account: case["mapping"][account]}


TOOLS = {"get_break": get_break, "check_amount": check_amount, "search_documents": search_documents,
         "get_rates": get_rates, "get_mapping": get_mapping}

SPECS = [
    {"name": "get_break", "description": get_break.__doc__, "args": {"txn_id": "string"}},
    {"name": "check_amount", "description": check_amount.__doc__, "args": {"txn_id": "string"}},
    {"name": "search_documents", "description": "Search policy notes and bank advices.", "args": {"query": "string"}},
    {"name": "get_rates", "description": "Exchange rates to USD by day.", "args": {"currency": "string"}},
    {"name": "get_mapping", "description": "Reporting account for a source account.", "args": {"account": "string"}},
    {"name": "resolve", "description": "Finish: fix (give lines), accept (give evidence document id) or escalate.",
     "args": {"action": "fix|accept|escalate", "lines": "list", "evidence": "string"}},
]
