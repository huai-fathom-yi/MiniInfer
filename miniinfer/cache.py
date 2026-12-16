"""GPU/CPU KV pages. The budget covers live page payloads, including scales."""
from dataclasses import dataclass
import math

import torch

MODES = ("float", "int8", "int4", "fixed", "adaptive")


def pack(x, bits):
    """Symmetric per-token, per-head quantization. Low nibble comes first."""
    if bits not in (4, 8) or (bits == 4 and x.size(-1) % 2):
        raise ValueError("expected INT8 or even-width INT4")
    limit = 2 ** (bits - 1) - 1
    x = x.float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / limit
    q = (x / scale).round().clamp(-limit, limit).to(torch.int8)
    if bits == 4:
        u = (q + 8).to(torch.uint8)
        q = u[..., ::2] | (u[..., 1::2] << 4)
    return q, scale


def unpack(data, scale, dtype):
    if scale is None:
        return data
    if data.dtype == torch.uint8:
        u = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
        data = u.to(torch.int8) - 8
    return (data.float() * scale).to(dtype)


@dataclass
class Page:
    data: torch.Tensor   # [layers, 2, kv_heads, block, head_dim or head_dim/2]
    scale: torch.Tensor | None = None
    bits: int = 0         # 0 means model dtype

    @property
    def nbytes(self):
        return self.data.nbytes + (0 if self.scale is None else self.scale.nbytes)

    def compress(self, bits):
        x = unpack(self.data, self.scale, torch.float32)
        self.data, self.scale = pack(x, bits)
        self.bits = bits

    def read(self, layer, dtype):
        scales = None if self.scale is None else self.scale[layer]
        return unpack(self.data[layer], scales, dtype)


class Pool:
    """A request owns ordered physical page IDs. Only the last page can be open."""

    def __init__(self, net, mode="adaptive", block=16, budget=256 << 20):
        if mode not in MODES or block < 1 or budget <= 0:
            raise ValueError("invalid cache configuration")
        c = net.config
        self.shape = (c.num_hidden_layers, 2, c.num_key_value_heads, block, c.head_dim)
        weight = net.model.embed_tokens.weight
        self.device, self.dtype = weight.device, weight.dtype
        self.mode, self.block, self.budget = mode, block, budget
        rows = math.prod(self.shape[:-1])
        self.sizes = {0: rows * c.head_dim * weight.element_size(),
                      8: rows * (c.head_dim + 4), 4: rows * (c.head_dim // 2 + 4)}
        if mode != "float" and self.sizes[8] >= self.sizes[0]:
            raise ValueError("head_dim too small to benefit from INT8")
        self.pages = {}     # insertion order is allocation age
        self.tables = {}
        self.lengths = {}
        self.free = []
        self.used = self.peak = 0
        self.conversions = {8: 0, 4: 0}

    def reserve(self, tokens):
        """Upper bound needed for progress, including a writable tail per request."""
        if tokens <= 0:
            raise ValueError("empty context")
        count = (tokens + self.block - 1) // self.block
        cold = {"float": 0, "fixed": 8, "adaptive": 4, "int4": 4, "int8": 8}[self.mode]
        hot = min(count, 2 if self.mode == "fixed" else 1)
        return hot * self.sizes[0] + (count - hot) * self.sizes[cold]

    def release(self, key):
        for pid in self.tables.pop(key, []):
            self.used -= self.pages.pop(pid).nbytes
            self.free.append(pid)
        self.lengths.pop(key, None)

    def _convert(self, pid, bits):
        page = self.pages[pid]
        before = page.nbytes
        page.compress(bits)
        self.used += page.nbytes - before
        self.conversions[bits] += 1

    def _make_room(self, required):
        if self.used + required <= self.budget:
            return
        if self.mode == "adaptive":
            # A partial tail is never compressed. First exhaust FP -> INT8,
            # then trade additional precision for space on the oldest INT8 pages.
            protected = {ids[-1] for key, ids in self.tables.items()
                         if self.lengths[key] % self.block}
            for source, target in ((0, 8), (8, 4)):
                for pid, page in self.pages.items():
                    if pid not in protected and page.bits == source:
                        self._convert(pid, target)
                        if self.used + required <= self.budget:
                            return
        raise MemoryError("KV budget exceeded; reduce context or increase budget")

    def begin(self, keys, width, triton=False):
        if not keys or len(set(keys)) != len(keys) or width < 1:
            raise ValueError("need distinct requests and nonempty tokens")
        starts = [self.lengths.get(key, 0) for key in keys]
        if any(n % self.block + width > self.block for n in starts):
            raise ValueError("split input at page boundaries")
        self._make_room(sum(n % self.block == 0 for n in starts) * self.sizes[0])
        for key, n in zip(keys, starts):
            if n % self.block == 0:
                page = Page(torch.empty(self.shape, dtype=self.dtype, device=self.device))
                pid = self.free.pop() if self.free else len(self.pages)
                self.pages[pid] = page
                self.tables.setdefault(key, []).append(pid)
                self.used += page.nbytes
            self.lengths[key] = n + width
        self.peak = max(self.used, self.peak)
        return Batch(self, keys, starts, width, triton)

    def finish(self, keys):
        for key in keys:
            if self.lengths[key] % self.block:
                continue
            ids = self.tables[key]
            if self.mode in ("int8", "int4"):
                self._convert(ids[-1], int(self.mode[3:]))
            elif self.mode == "fixed" and len(ids) > 1:
                self._convert(ids[-2], 8)

    def histogram(self):
        return {label: sum(p.bits == b for p in self.pages.values())
                for b, label in [(0, "float"), (8, "int8"), (4, "int4")]}


class Batch:
    """Snapshot for one forward pass; no allocation or eviction between layers."""

    def __init__(self, pool, keys, starts, width, triton):
        self.pool = pool
        self.starts, self.width = starts, width
        self.rows = [[pool.pages[i] for i in pool.tables[k]] for k in keys]
        self.ends = [n + width for n in starts]
        self.max_len = max(self.ends)
        self.positions = (torch.tensor(starts, device=pool.device)[:, None]
                          + torch.arange(width, device=pool.device))
        self.meta = None
        if triton and width == 1:
            from .kernels import page_table
            self.meta = page_table(self.rows, self.ends, pool.device)
        else:
            # True means visible to scaled_dot_product_attention.
            self.visible = (torch.arange(self.max_len, device=pool.device)
                            <= self.positions[:, None, :, None])

    def attend(self, layer, q, k, v, groups):
        pool = self.pool
        for i, pages in enumerate(self.rows):
            start = self.starts[i] % pool.block
            dest = pages[-1].data[layer, :, :, start:start + self.width]
            dest[0].copy_(k[i])
            dest[1].copy_(v[i])
        if self.meta is not None:
            from .kernels import paged_attention
            return paged_attention(q, self.meta, layer, pool.shape, groups)
        # Portable reference path: unpack one layer at a time and pad on the right.
        kv = q.new_zeros((len(self.rows), 2, k.size(1), self.max_len, k.size(-1)))
        for i, pages in enumerate(self.rows):
            for j, page in enumerate(pages):
                start = j * pool.block
                count = min(pool.block, self.ends[i] - start)
                kv[i, :, :, start:start + count].copy_(page.read(layer, pool.dtype)[:, :, :count])
        keys, values = kv.unbind(dim=1)
        return torch.nn.functional.scaled_dot_product_attention(
            q, keys.repeat_interleave(groups, 1), values.repeat_interleave(groups, 1),
            attn_mask=self.visible)
