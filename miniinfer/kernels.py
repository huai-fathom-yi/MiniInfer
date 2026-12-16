"""Optional fused CUDA decode. One program per (request, query head)."""
import torch
import triton
import triton.language as tl


def page_table(rows, ends, device):
    # The Batch owns strong references to the tensors throughout the launch.
    count = max(map(len, rows))
    meta = []
    for pages, length in zip(rows, ends):
        row = []
        for page in pages:
            size = page.data.size(-2)
            row.append([page.data.data_ptr(), page.scale.data_ptr() if page.bits else 0,
                        page.bits, min(length, size)])
            length -= size
        row.extend([[0, 0, 0, 0]] * (count - len(row)))
        meta.append(row)
    return torch.tensor(meta, dtype=torch.int64, device=device)


@triton.jit
def _read(ptr, scale, bits, row, col, valid, D: tl.constexpr, FP: tl.constexpr):
    if bits == 0:
        raw = ptr.to(tl.pointer_type(FP))
        x = tl.load(raw + row * D + col, valid, other=0.).to(tl.float32)
    else:
        s = tl.load(scale.to(tl.pointer_type(tl.float32)) + row, valid, other=0.)
        if bits == 8:
            data = ptr.to(tl.pointer_type(tl.int8))
            q = tl.load(data + row * D + col, valid, other=0).to(tl.float32)
        else:
            packed = ptr.to(tl.pointer_type(tl.uint8))
            u = tl.load(packed + row * (D // 2) + col // 2, valid, other=0)
            q = ((u.to(tl.int32) >> (4 * (col % 2))) & 15).to(tl.float32) - 8.
        x = q * s
    return x


@triton.jit
def _decode(Q, TABLE, OUT, layer, pages, H: tl.constexpr, G: tl.constexpr,
            S: tl.constexpr, D: tl.constexpr, FP: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.arange(0, S)
    d = tl.arange(0, D)
    off = (b * H * G + h) * D + d
    q = tl.load(Q + off).to(tl.float32)
    acc = tl.zeros((D,), dtype=tl.float32)
    denom = 0.
    maximum = -float("inf")
    # Online softmax rescales earlier contributions when the maximum increases.
    for i in range(0, pages):
        entry = TABLE + (b * pages + i) * 4
        n = tl.load(entry + 3)
        if n > 0:
            ptr = tl.load(entry)
            scale = tl.load(entry + 1)
            bits = tl.load(entry + 2)
            row = (layer * 2 * H + h // G) * S + t[:, None]
            valid = t[:, None] < n
            k = _read(ptr, scale, bits, row, d[None, :], valid, D, FP)
            score = tl.sum(k * q[None, :], 1) * (1.0 / tl.sqrt(float(D)))
            score = tl.where(t < n, score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 0))
            decay = tl.exp(maximum - new_max)
            p = tl.exp(score - new_max)
            v = _read(ptr, scale, bits, row + H * S, d[None, :], valid, D, FP)
            acc = acc * decay + tl.sum(v * p[:, None], 0)
            denom = denom * decay + tl.sum(p, 0)
            maximum = new_max
    tl.store(OUT + off, acc / denom)


def paged_attention(q, meta, layer, shape, groups):
    _, _, heads, block, dim = shape
    q = q.contiguous()
    result = torch.empty_like(q)
    fp = {torch.float32: tl.float32, torch.float16: tl.float16,
          torch.bfloat16: tl.bfloat16}[q.dtype]
    with torch.cuda.device(q.device):
        _decode[(q.size(0), q.size(1))](q, meta, result, layer, meta.size(1),
                                      heads, groups, block, dim, fp)
    return result
