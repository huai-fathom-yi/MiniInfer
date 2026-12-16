"""Loopback HTTP demo. Only the worker thread may touch the model or its KV pool."""
import json
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Full, Queue
from threading import Thread

from .runtime import build, encode, load, parser


class Worker:
    def __init__(self, engine, tokenizer, stops, limit):
        self.engine = engine
        self.tok = tokenizer
        self.stops = stops
        self.limit = limit
        self.inbox = Queue(maxsize=64)
        self.jobs = {}

    def submit(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        limit = payload.get("max_new_tokens", self.limit)
        if type(limit) is not int or not 1 <= limit <= self.limit:
            raise ValueError(f"max_new_tokens must be in [1, {self.limit}]")
        future = Future()
        self.inbox.put_nowait((payload.get("prompt"), limit, future))
        return future

    def tick(self):
        # Bound queued work even when clients arrive faster than generation.
        while len(self.jobs) < self.engine.batch_size * 2:
            try:
                prompt, limit, future = self.inbox.get(block=not self.jobs)
            except Empty:
                break
            try:
                req = self.engine.submit(encode(self.tok, prompt), limit, self.stops)
                self.jobs[req.key] = future
            except (ValueError, TypeError) as exc:
                future.set_exception(exc)
                if not self.jobs:
                    return
        for req in self.engine.step():
            text = self.tok.decode(req.output, skip_special_tokens=True)
            self.jobs.pop(req.key).set_result(dict(text=text, finish_reason=req.reason,
                                                   output_tokens=len(req.output)))

    def run(self):
        while True:
            try:
                self.tick()
            except Exception:
                import traceback
                traceback.print_exc()
                for key in list(self.engine.pool.tables):
                    self.engine.pool.release(key)
                self.engine.waiting.clear()
                self.engine.active.clear()
                for future in self.jobs.values():
                    future.set_exception(RuntimeError("generation failed"))
                self.jobs.clear()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/generate":
            return self.reply(404, {"error": "unknown endpoint"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "expected application/json"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("expected 1 to 65536 bytes")
            payload = json.loads(self.rfile.read(size))
            result = self.server.worker.submit(payload).result()
        except (ValueError, TypeError) as exc:
            return self.reply(400, {"error": str(exc)})
        except Full:
            return self.reply(503, {"error": "queue full"})
        except RuntimeError:
            return self.reply(500, {"error": "generation failed"})
        self.reply(200, result)


def main():
    p = parser("Local MiniInfer JSON endpoint")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    model, tok, stops = load(args)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.worker = Worker(build(model, args), tok, stops, args.max_new_tokens)
        Thread(target=server.worker.run, daemon=True).start()
        print(f"POST http://127.0.0.1:{args.port}/generate", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
