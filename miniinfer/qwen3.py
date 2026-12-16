"""Qwen3-0.6B: full causal reference and incremental paged forward."""
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        # 每个 token 独立计算，平方前升精度，避免半精度溢出。
        z = x.float()
        mean_square = z.square().mean(dim=-1, keepdim=True)
        return self.weight * (z * torch.rsqrt(mean_square + self.eps)).to(x.dtype)


def rope_table(length, dim, theta, device, dtype):
    # 第 i 对通道的角速度为 theta ** (-2i / dim)。
    exponent = torch.arange(0, dim, 2, device=device).float() / dim
    freq = 1.0 / (theta ** exponent)
    angles = torch.outer(torch.arange(length, device=device).float(), freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, k, d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        if h % k or d % 2:
            raise ValueError("GQA 要求头数整除，RoPE 要求偶数头维度")
        self.groups = h // k
        self.dim = d
        self.q_proj = nn.Linear(c.hidden_size, h * d, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, k * d, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, k * d, bias=False)
        self.q_norm = RMSNorm(d, c.rms_norm_eps)
        self.k_norm = RMSNorm(d, c.rms_norm_eps)
        self.o_proj = nn.Linear(h * d, c.hidden_size, bias=False)

    def forward(self, x, table, future, cache=None, layer=0):
        batch, length, _ = x.shape
        shape = (batch, length, -1, self.dim)
        q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        q, k = rotate(q, *table), rotate(k, *table)

        if cache is not None:
            context = cache.attend(layer, q, k, v, self.groups)
            return self.o_proj(context.transpose(1, 2).reshape(batch, length, -1))

        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        scores = (q @ k.transpose(-2, -1)) * self.dim ** -0.5
        scores = scores.masked_fill(future, -torch.inf)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        context = (probs @ v).transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(context)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, table, future, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), table, future, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        # 名称与参考模型的 state_dict 对齐，严格检查缺失和多余参数。
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.model.layers = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.model.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, ids, cache=None):
        x = self.model.embed_tokens(ids)
        length = ids.size(1)
        if cache is None:
            table = rope_table(length, self.config.head_dim, self.config.rope_theta,
                               x.device, x.dtype)
            future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        else:
            # The position of the next token is the length BEFORE this append.
            cos, sin = rope_table(cache.max_len, self.config.head_dim,
                                  self.config.rope_theta, x.device, x.dtype)
            table = (cos[cache.positions][:, None], sin[cache.positions][:, None])
            future = None
        for i, layer in enumerate(self.model.layers):
            x = layer(x, table, future, cache, i)
        if cache is not None:
            x = x[:, -1:]
        return self.lm_head(self.model.norm(x))
