"""Single-device, single-owner continuous batching with bounded KV admission."""
from collections import deque
from dataclasses import dataclass, field

import torch

from .cache import Pool


@dataclass
class Request:
    key: int
    prompt: list[int]
    limit: int
    stops: frozenset[int]
    reservation: int
    output: list[int] = field(default_factory=list)
    reason: str | None = None


class Engine:
    def __init__(self, model, *, mode="adaptive", block=16, budget=256 << 20,
                 batch_size=8, backend="torch"):
        if batch_size < 1 or backend not in ("torch", "triton"):
            raise ValueError("invalid batch size or backend")
        self.model = model.eval()
        self.pool = Pool(model, mode, block, budget)
        self.batch_size = batch_size
        self.triton = backend == "triton"
        if self.triton:
            dim = model.config.head_dim
            if (self.pool.device.type != "cuda" or block & (block - 1)
                    or dim & (dim - 1) or block * dim > 16384):
                raise ValueError("Triton requires CUDA and power-of-two block/head sizes "
                                 "with block * head_dim <= 16384")
            from . import kernels  # fail before accepting requests if unavailable
        self.waiting = deque()
        self.active = {}
        self.next_id = 0
        self.max_active = 0

    def submit(self, prompt, limit=32, stops=()):
        prompt = list(prompt)
        if not prompt or limit < 1:
            raise ValueError("non-empty prompt and positive limit required")
        if any(type(t) is not int or not 0 <= t < self.model.config.vocab_size for t in prompt):
            raise ValueError("invalid token ID")
        # The final prediction is returned, never fed back into attention.
        length = len(prompt) + limit - 1
        if length > self.model.config.max_position_embeddings:
            raise ValueError("context exceeds model limit")
        reservation = self.pool.reserve(length)
        if reservation > self.pool.budget:
            raise ValueError(f"needs at least {reservation} KV bytes")
        req = Request(self.next_id, prompt, limit, frozenset(stops), reservation)
        self.next_id += 1
        self.waiting.append(req)
        return req

    @torch.inference_mode()
    def forward(self, keys, rows):
        """Append one equal-width chunk per key and return the last logits."""
        if len(keys) != len(rows) or not rows or len({len(row) for row in rows}) != 1:
            raise ValueError("each key needs an equally wide row")
        ids = torch.tensor(rows, device=self.pool.device, dtype=torch.long)
        batch = self.pool.begin(keys, len(rows[0]), self.triton)
        logits = self.model(ids, cache=batch)[:, -1]
        self.pool.finish(keys)
        return logits

    def step(self):
        """One prefill chunk or one decode token per active request."""
        reserved = sum(req.reservation for req in self.active.values())
        while self.waiting and len(self.active) < self.batch_size:
            if reserved + self.waiting[0].reservation > self.pool.budget:
                break
            req = self.waiting.popleft()
            self.active[req.key] = req
            reserved += req.reservation
        self.max_active = max(self.max_active, len(self.active))
        groups = {}
        for req in self.active.values():
            start = self.pool.lengths.get(req.key, 0)
            room = self.pool.block - start % self.pool.block
            row = req.prompt[start:start + room] if start < len(req.prompt) else req.output[-1:]
            groups.setdefault(len(row), []).append((req, row))
        done = []
        for group in groups.values():
            keys = [req.key for req, _ in group]
            logits = self.forward(keys, [row for _, row in group])
            for (req, _), token in zip(group, logits.argmax(-1).tolist()):
                if self.pool.lengths[req.key] < len(req.prompt):
                    continue
                if token in req.stops:
                    req.reason = "stop"
                else:
                    req.output.append(token)
                    if len(req.output) == req.limit:
                        req.reason = "length"
                if req.reason:
                    self.pool.release(req.key)
                    del self.active[req.key]
                    done.append(req)
        return done

    def run(self):
        while self.active or self.waiting:
            self.step()
