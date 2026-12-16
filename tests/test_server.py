from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from threading import Thread
import unittest

from miniinfer.engine import Engine
from miniinfer.server import Handler, Worker
from tests.test_engine import tiny


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1, 2, 3]

    def decode(self, ids, **kwargs):
        return "回复"


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.worker = Worker(Engine(tiny(), block=4), Tokenizer(), [], 4)

    def test_validation_and_batching(self):
        with self.assertRaises(ValueError):
            self.worker.submit({"prompt": "hi", "max_new_tokens": 5})
        fail = self.worker.submit({"prompt": ""})
        self.worker.tick()
        with self.assertRaises(ValueError):
            fail.result(2)
        a = self.worker.submit({"prompt": "hello", "max_new_tokens": 1})
        b = self.worker.submit({"prompt": "hi", "max_new_tokens": 2})
        self.worker.tick()
        self.assertEqual(a.result(2)["output_tokens"], 1)
        self.assertFalse(b.done())
        self.worker.tick()
        self.assertEqual(b.result(2)["output_tokens"], 2)
        self.assertFalse(self.worker.jobs)

    def test_local_http(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.worker = self.worker
            http = Thread(target=server.handle_request, daemon=True)
            http.start()
            conn = HTTPConnection(*server.server_address, timeout=10)
            try:
                body = json.dumps({"prompt": "你好", "max_new_tokens": 1})
                conn.request("POST", "/generate", body, {"Content-Type": "application/json"})
                worker = Thread(target=self.worker.tick, daemon=True)
                worker.start()
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(json.loads(res.read())["text"], "回复")
                worker.join(2)
            finally:
                conn.close()
                http.join(2)
