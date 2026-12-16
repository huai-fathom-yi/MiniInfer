"""Shared checkpoint loader and command-line configuration."""
import argparse

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from .cache import MODES
from .engine import Engine
from .qwen3 import Qwen3


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--backend", choices=["torch", "triton"], default="torch")
    p.add_argument("--mode", choices=MODES, default="adaptive")
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--budget-mib", type=float, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=64)
    return p


def load(args):
    default = "float32" if args.device == "cpu" else "bfloat16"
    dtype = getattr(torch, args.dtype or default)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ref = Qwen3ForCausalLM.from_pretrained(args.model, dtype=dtype, use_safetensors=True)
    c = ref.config
    if (c.model_type != "qwen3" or c.attention_bias or c.rope_scaling
            or c.use_sliding_window or c.hidden_act != "silu"):
        raise ValueError("requires dense Qwen3 with standard RoPE and full attention")
    with torch.device("meta"):
        model = Qwen3(c)
    model.load_state_dict(ref.state_dict(), strict=True, assign=True)
    eos = ref.generation_config.eos_token_id
    return model.to(args.device).eval(), tokenizer, [eos] if isinstance(eos, int) else eos


def encode(tokenizer, prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False)


def build(model, args):
    return Engine(model, mode=args.mode, block=args.block, backend=args.backend,
                  budget=int(args.budget_mib * 2**20), batch_size=args.batch_size)


def main():
    p = parser("Generate one or more replies with MiniInfer")
    p.add_argument("prompts", nargs="+")
    args = p.parse_args()
    model, tok, stops = load(args)
    engine = build(model, args)
    jobs = [engine.submit(encode(tok, prompt), args.max_new_tokens, stops)
            for prompt in args.prompts]
    engine.run()
    for job in jobs:
        print(tok.decode(job.output, skip_special_tokens=True))
    print(f"Peak live KV: {engine.pool.peak / 2**20:.2f} MiB, "
          f"conversions: {engine.pool.conversions}, max active: {engine.max_active}")


if __name__ == "__main__":
    main()
