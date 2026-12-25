"""The API's guardrails, over real HTTP."""
import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer

from breakproof import generate, server
from breakproof.reconcile import open_breaks


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.handler(server.App(), None))
        port = cls.httpd.server_address[1]
        quiet = server.handler(server.App(), server.local_hosts(port))
        quiet.log_message = lambda *args: None
        cls.httpd.RequestHandlerClass = quiet
        cls.port = port
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Content-Type": "application/json", **(headers or {})}
        if isinstance(body, dict):
            body = json.dumps(body)
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, data

    def json(self, *args, **kwargs):
        status, data = self.request(*args, **kwargs)
        return status, json.loads(data)

    def proposals(self, seeds=range(40)):
        for seed in seeds:
            for txn in open_breaks(generate.make_case(seed)[0]):
                status, proposal = self.json("POST", "/api/resolve", {"seed": seed, "txn_id": txn})
                self.assertEqual(status, 200)
                yield proposal

    def test_pages_and_case(self):
        for path in ("/", "/app.js", "/style.css", "/health"):
            self.assertEqual(self.request("GET", path)[0], 200, path)
        status, case = self.json("GET", "/api/case?seed=3")
        self.assertEqual((status, len(case["breaks"])), (200, 4))
        self.assertNotIn("kind", json.dumps(case))  # no ground truth

    def test_approval_happens_once_and_never_for_an_escalation(self):
        seen = set()
        for proposal in self.proposals():
            body = {"proposal_id": proposal["id"], "decision": "approve"}
            status, _ = self.json("POST", "/api/decide", body)
            self.assertEqual(status, 200 if proposal["can_approve"] else 409)
            if proposal["can_approve"]:
                self.assertEqual(self.json("POST", "/api/decide", body)[0], 409)
            seen.add(proposal["can_approve"])
            if seen == {True, False}:
                return
        self.fail("needed both kinds of proposal")

    def test_refusals(self):
        txn = open_breaks(generate.make_case(3)[0])[0]
        good = {"seed": 3, "txn_id": txn}
        cases = [
            (403, "GET", "/health", None, {"Host": "evil.example"}),
            (403, "POST", "/api/resolve", good, {"Origin": "http://evil.example"}),
            (415, "POST", "/api/resolve", good, {"Content-Type": "text/plain"}),
            (413, "POST", "/api/resolve", "x" * 5000, None),
            (400, "POST", "/api/resolve", "[1]", None),
            (400, "POST", "/api/resolve", "{", None),
            (400, "POST", "/api/resolve", dict(good, extra=1), None),
            (400, "POST", "/api/resolve", dict(good, seed=True), None),
            (400, "POST", "/api/resolve", dict(good, txn_id="T00003-99"), None),
            (400, "GET", "/api/case?seed=-1", None, None),
            (400, "GET", "/api/case?seed=99999999999", None, None),
            (404, "GET", "/../README.md", None, None),
            (404, "POST", "/api/decide", {"proposal_id": "none", "decision": "approve"}, None),
            (400, "POST", "/api/decide", {"proposal_id": "none", "decision": "force"}, None),
        ]
        for want, method, path, body, headers in cases:
            self.assertEqual(self.request(method, path, body, headers)[0], want, (method, path, body, headers))


if __name__ == "__main__":
    unittest.main()
