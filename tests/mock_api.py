"""
FILE: tests/mock_api.py
WHAT IT DOES: A tiny local stand-in for the OpenAI-compatible LLM and embedding APIs, for tests only.
  It is NOT a language model; nothing it produces is a result. Traces made with it are marked TEST DATA.
FLOW POSITION: Used by tests/test_pipeline.py.
"""
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"reviewer_rejects": False, "supervisor_bad": False, "rogue_tool": False, "planner_bad_once": True, "chat_calls": 0, "rate_limit_once": True}


def embed(text, dim=128):
    v = [0.0] * dim
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    return v


def reply(messages):
    system, user = messages[0]["content"], messages[-1]["content"]
    if len(messages) > 2:
        user = messages[1]["content"]
    if "REPORT WRITER" in system:
        # one bullet copied from the first passage, one with an invented number that must be dropped
        passage = re.search(r"\[E1\] (.*?)(?:\n\n\[E2\]|\n</evidence>)", user, re.S).group(1)
        sentence = next((s for s in re.split(r"(?<=\.)\s+", " ".join(passage.split("\n")[1:])) if len(s) > 20), "The filing discusses this.")
        return json.dumps({"points": [{"text": sentence[:300], "evidence": [1]},
                                      {"text": "Revenue was 424242 crore.", "evidence": [1]}]})
    if "REPORT REVIEWER" in system:
        return '{"unsupported": [1]}' if STATE["reviewer_rejects"] else '{"unsupported": []}'
    if "SUPERVISOR" in system:
        if STATE["supervisor_bad"]:
            return "not json"
        return '{"assignments":[{"agent":"research","task":"find risks"},{"agent":"figures","task":"get revenue"}]}'
    if "FIGURES ANALYST" in system:
        tool = "search_filings" if STATE["rogue_tool"] else "lookup_metric"
        company = "Globex" if "Globex" in user.split("Your task")[0] else "Acme"
        return '{"steps":[{"tool":"%s","args":{"company":"%s","metric":"revenue","fy":2025}}]}' % (tool, company)
    if "FILINGS RESEARCHER" in system or "COMMENTARY ANALYST" in system:
        if "at most 60 words" in system:
            return "The passages describe key risks [E1]."
        return '{"steps":[{"tool":"search_filings","args":{"query":"key risks"}}]}'
    if "REVIEWER" in system:
        if STATE["reviewer_rejects"]:
            return '{"supported": false, "unsupported_claims": ["made-up cause"]}'
        return '{"supported": true, "unsupported_claims": []}'
    if "PLANNER" in system:
        if STATE["planner_bad_once"]:
            STATE["planner_bad_once"] = False
            return "sure! here is the plan: {broken"
        return '{"steps":[{"tool":"search_filings","args":{"query":"revenue risks"}}]}'
    if "WRITER" in system:
        note = re.search(r"TOOL RESULTS:\n(.*)\n", user).group(1)
        if "HALLUCINATE" in user.split("TOOL RESULTS")[0]:
            return "Revenue was 424242 crore [E1]."
        return f"{note} [E1]" if "passages" not in note else "The filings discuss this topic [E1]."
    return "OK"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            out = {"data": [{"index": i, "embedding": embed(t)} for i, t in enumerate(body["input"])]}
        else:
            STATE["chat_calls"] += 1
            if STATE["rate_limit_once"]:
                STATE["rate_limit_once"] = False
                self.send_response(429)
                self.send_header("retry-after", "1")
                self.end_headers()
                return
            out = {"model": "mock", "choices": [{"message": {"content": reply(body["messages"])}}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"
