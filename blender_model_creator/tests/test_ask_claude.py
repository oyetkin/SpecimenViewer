"""Checks the conversation with Claude against a stand-in server on this computer. No key, no network, no cost.

    .venv/bin/python -m unittest discover tests

The stand-in replays prepared answers, so this proves that the requests are well formed for the real SDK and that limits,
errors and corrections are handled. It says nothing about how good Claude's answers are."""
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest

from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from lib import ask_claude                                                          # noqa: E402


class StandIn(http.server.BaseHTTPRequestHandler):
    """Answers like the Messages API. server.answers: list of dicts (sent as JSON text), or a stop reason, or an HTTP status."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, dict(self.headers), body))
        if "count_tokens" in self.path:
            return self.send(200, "application/json", json.dumps({"input_tokens": self.server.tokens}))
        a = self.server.answers.pop(0)
        if isinstance(a, int):
            return self.send(a, "application/json", json.dumps({"type": "error", "error": {"type": "error", "message": f"status {a}"}}))
        text, stop = (json.dumps(a), "end_turn") if isinstance(a, dict) else ("", a)
        usage = {"input_tokens": 100, "cache_creation_input_tokens": self.server.tokens, "cache_read_input_tokens": 0, "output_tokens": 1}
        events = [{"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                                                        "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
                  {"type": "content_block_stop", "index": 0},
                  {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 10000}},
                  {"type": "message_stop"}]
        self.send(200, "text/event-stream", "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events))

    def send(self, status, kind, text):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())

    def log_message(self, *a):
        pass


def serve(answers, tokens=20000):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    srv.answers, srv.seen, srv.tokens = list(answers), [], tokens
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


FINE = {"good_enough": True, "comments": "fine", "remove": [], "parts": []}


class Talk(unittest.TestCase):
    def talk(self, answers, usd=5.0, tokens=20000):
        srv = serve(answers, tokens)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        os.environ["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{srv.server_port}"
        self.addCleanup(os.environ.pop, "ANTHROPIC_BASE_URL", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = ask_claude.Conversation("test", "claude-opus-5-6", usd, tmp.name)
        c.client = c.client.with_options(max_retries=0)
        return c, srv

    def test_request_and_cost(self):
        c, srv = self.talk([{"parts": []}, FINE])
        pic = Image.new("RGB", (8, 8))
        self.assertEqual(c.find_parts([pic] * 12, "question"), {"parts": []})
        self.assertAlmostEqual(c.spent, (100 + 1.25 * 20000) * 5e-6 + 10000 * 25e-6)
        c.review([pic], "review", 1)
        path, head, body = srv.seen[-1]
        self.assertEqual([m["role"] for m in body["messages"]], ["user", "assistant", "user"])
        self.assertEqual(body["fallbacks"], "default")
        self.assertIn("server-side-fallback", {k.lower(): v for k, v in head.items()}["anthropic-beta"])
        self.assertEqual(body["output_config"]["format"]["schema"], ask_claude.REVIEW)
        self.assertEqual(sum(b["type"] == "image" for b in body["messages"][0]["content"]), 12)

    def test_answer_length_is_capped_by_the_money_left(self):
        c, srv = self.talk([FINE], usd=0.60)
        c.review([], "q", 1)
        asked = srv.seen[-1][2]["max_tokens"]
        self.assertLess(asked * 25e-6 + 23000 * 1.25 * 5e-6, 0.60)

    def test_stops_before_the_limit(self):
        c, srv = self.talk([FINE], usd=0.30)
        with self.assertRaises(ask_claude.OverBudget):
            c.review([], "q", 1)
        self.assertTrue(all("count_tokens" in s[0] for s in srv.seen))              # nothing that costs money was sent
        self.assertEqual(c.messages, [])

    def test_unusable_answer_is_asked_once_more(self):
        c, _ = self.talk(["schema_enforcement_failed", FINE])
        self.assertTrue(c.review([], "q", 1)["good_enough"])
        c, _ = self.talk(["refusal", "refusal"])
        with self.assertRaises(ask_claude.NoAnswer):
            c.review([], "q", 1)

    def test_errors_are_explained(self):
        for status, words in ((401, "CLAUDE_API_KEY"), (400, "status 400"), (529, "status 529")):
            c, _ = self.talk([status])
            with self.assertRaisesRegex(ask_claude.NoAnswer, words):
                c.review([], "q", 1)

    def test_review_changes_the_list(self):
        spec = {"parts": [{"name": "a", "v": 1}, {"name": "b", "v": 1}, {"name": "c", "v": 1}]}
        new, again = ask_claude.apply_review(spec, {"remove": ["a"], "parts": [{"name": "b", "v": 2}, {"name": "d", "v": 2}]})
        self.assertEqual([(p["name"], p["v"]) for p in new["parts"]], [("c", 1), ("b", 2), ("d", 2)])
        self.assertEqual(again, {"b", "d"})


if __name__ == "__main__":
    unittest.main()
