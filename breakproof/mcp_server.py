"""Minimal Model Context Protocol server over stdio (standard library only).

    python3 -m breakproof.mcp_server

Exposes the read-only tools and the checker, so any MCP client can reconcile a case.
"""
import json
import sys

from . import generate
from .reconcile import open_breaks, verify
from .tools import TOOLS

CASE_ARG = {"seed": {"type": "integer"}}


def tool(name, description, props):
    props = {**CASE_ARG, **props}
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": props, "required": list(props)}}


S = {"type": "string"}
LISTED = [
    tool("list_breaks", "Transactions that do not reconcile.", {}),
    tool("get_break", "Source transaction, expected line and report lines.", {"txn_id": S}),
    tool("check_amount", "How the report amount relates to the expected one.", {"txn_id": S}),
    tool("search_documents", "Search policy notes and bank advices.", {"query": S}),
    tool("get_rates", "Exchange rates to USD by day.", {"currency": S}),
    tool("get_mapping", "Reporting account for a source account.", {"account": S}),
    tool("check_resolution", "Check a proposed resolution. Never changes data.",
         {"txn_id": S, "resolution": {"type": "object"}}),
]


def call(name, args):
    args = dict(args)
    case, _ = generate.make_case(args.pop("seed"))  # ground truth is never exposed
    if name == "list_breaks":
        return open_breaks(case)
    if name == "check_resolution":
        return {"passes_checker": verify(case, args["txn_id"], args["resolution"])}
    return TOOLS[name](case, **args)


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None  # notification
    reply = {"jsonrpc": "2.0", "id": mid}
    if method == "initialize":
        reply["result"] = {"protocolVersion": msg["params"].get("protocolVersion", "2025-06-18"),
                           "capabilities": {"tools": {}},
                           "serverInfo": {"name": "breakproof", "version": "0.1"}}
    elif method == "tools/list":
        reply["result"] = {"tools": LISTED}
    elif method == "tools/call":
        try:
            out = call(msg["params"]["name"], msg["params"].get("arguments", {}))
            reply["result"] = {"content": [{"type": "text", "text": json.dumps(out)}]}
        except Exception as err:  # report to the client rather than crash
            reply["result"] = {"content": [{"type": "text", "text": str(err)}], "isError": True}
    elif method == "ping":
        reply["result"] = {}
    else:
        reply["error"] = {"code": -32601, "message": f"unknown method {method}"}
    return reply


def main():
    for raw in sys.stdin:
        try:
            out = handle(json.loads(raw))
        except json.JSONDecodeError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if out is not None:
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
