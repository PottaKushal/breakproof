"""HTTP API and demo page for the agent. Standard library only.

    python3 -m breakproof.server                  # http://127.0.0.1:8000, rules policy
    python3 -m breakproof.server --engine engine/engine --model model.bin \\
        --vocab tokens.bin --tokenizer Qwen/Qwen3-1.7B

Guardrails, all in code:
  * nothing changes a ledger; a proposal is only recorded as approved or rejected by a person
  * only a proposal that passed the checker can be approved, and only once
  * requests are size-limited, strictly typed JSON; unknown fields are refused
  * the Host and Origin headers are checked, so another web page cannot drive the API
  * it listens on this machine only unless told otherwise
"""
import argparse
import json
import pathlib
import secrets
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import generate
from .agent import resolve_break
from .reconcile import expected_line, open_breaks, report_lines
from .solvers import EngineModel, rules_model

WEB = pathlib.Path(__file__).resolve().parent.parent / "web"
PAGES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
MAX_BODY, MAX_SEED, MAX_PROPOSALS = 2048, 1_000_000, 500


class Refused(Exception):
    def __init__(self, status, why):
        super().__init__(why)
        self.status = status


class App:
    """The API without HTTP, so it can be tested directly."""

    def __init__(self, model=None):
        self.model = model  # None means the rules policy
        self.proposals = OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def _seed(value):
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= MAX_SEED:
            raise Refused(400, f"seed must be a whole number from 0 to {MAX_SEED}")
        return value

    def case(self, seed):
        case, _ = generate.make_case(self._seed(seed))  # ground truth never leaves this function
        by_id = {t["id"]: t for t in case["source"]}
        return {"seed": seed, "transactions": len(case["source"]),
                "solver": "engine" if self.model else "rules",
                "breaks": [{"txn": by_id[t], "expected": expected_line(case, by_id[t]),
                            "report": report_lines(case, t)} for t in open_breaks(case)]}

    def resolve(self, body):
        seed, txn_id = self._seed(body.get("seed")), body.get("txn_id")
        case, _ = generate.make_case(seed)
        if set(body) != {"seed", "txn_id"} or txn_id not in open_breaks(case):
            raise Refused(400, "send seed and the txn_id of an open break")
        model = self.model or rules_model(case, txn_id)
        resolution, trace = resolve_break(model, case, txn_id)
        steps = []
        for message in trace[2:]:
            steps.append({"role": message["role"], "content": message["content"]})
        documents = {d["id"]: d["text"] for d in case["documents"]}
        proposal = {"id": secrets.token_hex(8), "seed": seed, "txn_id": txn_id, "resolution": resolution,
                    "evidence_text": documents.get(resolution.get("evidence")), "steps": steps,
                    "can_approve": resolution["action"] in ("fix", "accept"), "decision": None}
        with self.lock:
            self.proposals[proposal["id"]] = proposal
            while len(self.proposals) > MAX_PROPOSALS:
                self.proposals.popitem(last=False)
        return proposal

    def decide(self, body):
        if set(body) != {"proposal_id", "decision"} or body["decision"] not in ("approve", "reject"):
            raise Refused(400, "send proposal_id and decision (approve or reject)")
        with self.lock:
            proposal = self.proposals.get(str(body["proposal_id"]))
            if proposal is None:
                raise Refused(404, "no such proposal")
            if proposal["decision"]:
                raise Refused(409, "already decided")
            if body["decision"] == "approve" and not proposal["can_approve"]:
                raise Refused(409, "an escalation cannot be approved")
            proposal["decision"] = body["decision"]
            return {"proposal_id": proposal["id"], "decision": proposal["decision"]}


def handler(app, hosts):
    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "BreakProof", ""
        timeout = 30

        def send(self, status, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(data))),
                                ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                                ("Referrer-Policy", "no-referrer"),
                                ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def check_origin(self):
            if hosts is None:
                return
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host not in hosts or (origin and urlsplit(origin).netloc not in hosts):
                raise Refused(403, "unexpected Host or Origin")

        def answer(self, work):
            try:
                self.check_origin()
                work()
            except Refused as err:
                self.send(err.status, {"error": str(err)})
            except Exception:  # details go to the server log, not to the caller
                import traceback
                traceback.print_exc()
                self.send(500, {"error": "internal error"})

        def do_GET(self):
            def work():
                url = urlsplit(self.path)
                if url.path in PAGES:
                    name, kind = PAGES[url.path]
                    return self.send(200, (WEB / name).read_bytes(), kind)
                if url.path == "/health":
                    return self.send(200, {"ok": True})
                if url.path == "/api/case":
                    values = parse_qs(url.query).get("seed", [""])
                    if not (values[0].isascii() and values[0].isdigit() and len(values[0]) <= 7):
                        raise Refused(400, "seed must be a whole number")
                    return self.send(200, app.case(int(values[0])))
                raise Refused(404, "not found")
            self.answer(work)

        def do_POST(self):
            def work():
                route = {"/api/resolve": app.resolve, "/api/decide": app.decide}.get(self.path)
                if route is None:
                    raise Refused(404, "not found")
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise Refused(415, "send application/json")
                length = self.headers.get("Content-Length", "")
                if not length.isdigit() or int(length) > MAX_BODY:
                    raise Refused(413, "body missing or too large")
                try:
                    body = json.loads(self.rfile.read(int(length)))
                except ValueError:
                    raise Refused(400, "body is not JSON")
                if not isinstance(body, dict):
                    raise Refused(400, "body must be an object")
                self.send(200, route(body))
            self.answer(work)

    return Handler


def local_hosts(port, extra=()):
    return {f"127.0.0.1:{port}", f"localhost:{port}", *extra}


def main():
    ap = argparse.ArgumentParser(description="BreakProof API and demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--allow-host", action="append", default=[], help="another Host header to accept, host:port")
    ap.add_argument("--engine", default="engine/engine")
    ap.add_argument("--model", help="engine model file; without it the rules policy is used")
    ap.add_argument("--vocab")
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    model = None
    if args.model:
        if not (args.vocab and args.tokenizer):
            ap.error("--model needs --vocab and --tokenizer")
        model = EngineModel(args.engine, args.model, args.vocab, args.tokenizer)
    server = ThreadingHTTPServer((args.host, args.port), handler(App(model), local_hosts(args.port, args.allow_host)))
    print(f"BreakProof on http://{args.host}:{args.port} ({'engine' if model else 'rules'} solver)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
