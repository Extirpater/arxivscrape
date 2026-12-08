#!/usr/bin/env python3
"""Tiny HTTP proxy: forwards everything to the vLLM server and logs chat-completion request bodies.

Usage: python3 capture_proxy.py <listen_port> <upstream_base> <capture.jsonl>
"""
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

PORT, UP, OUT = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
lock = threading.Lock()
fout = open(OUT, "ab")
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _forward(self, method):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) if method == "POST" else None
        if method == "POST" and self.path.endswith("/chat/completions") and body:
            with lock:
                fout.write(body.replace(b"\n", b" ") + b"\n")
        r = session().request(method, UP + self.path, data=body,
                              headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                              timeout=600)
        self.send_response(r.status_code)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(r.content)))
        self.end_headers()
        self.wfile.write(r.content)

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
