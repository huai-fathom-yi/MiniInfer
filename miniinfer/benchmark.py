"""Matched-history fidelity and timing benchmark for the single-device engine."""
import json
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn.functional import kl_div, log_softmax

from .cache import MODES, Pool
from .engine import Engine
from .runtime import load, parser


def prompts(tok, size, batch):
    # Fixed context lengths and deterministic text; no external dataset.
    questions = ["Explain how a KV cache saves work during decoding.",
                 "请说明为什么量化会影响注意力分数。"]
    context = "Each transformer layer stores keys and values for every previous token. "
    rows = []
    for i in range(batch):
        text = questions[i % len(questions)]
        prefix = tok.encode(context, add_special_tokens=False)
        suffix = tok.encode(text, add_special_tokens=False)
        ids = prefix * (size // len(prefix) + 1) + suffix
        rows.append(ids[-size:])
    return rows


@torch.inference_mode()
def trial(model, args, rows, mode, budget, teacher=None):
    engine = Engine(model, mode=mode, budget=budget, block=args.block,
                    backend=args.backend, batch_size=len(rows))
    pool = engine.pool
    keys = list(range(len(rows)))
    steps = args.max_new_tokens
    if len(rows) * pool.reserve(len(rows[0]) + steps - 1) > budget:
        raise ValueError(f"{mode}: increase budget for these lengths")
    cuda = pool.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    outputs, predictions = [], []
    start = time.perf_counter()
    for pos in range(0, len(rows[0]), args.block):
        logits = engine.forward(keys, [row[pos:pos + args.block] for row in rows])
    predictions.append(logits.argmax(-1).tolist())  # synchronize on generated IDs
    outputs.append(logits)
    first = time.perf_counter()
    for i in range(steps - 1):
        ids = predictions[-1] if teacher is None else teacher[i]
        logits = engine.forward(keys, [[t] for t in ids])
        predictions.append(logits.argmax(-1).tolist())
        outputs.append(logits)
    if cuda:
        torch.cuda.synchronize()
    end = time.perf_counter()
    result = dict(mode=mode, budget_bytes=budget, kv_bytes=pool.used,
                  peak_kv_bytes=pool.peak, pages=pool.histogram(),
                  conversions=pool.conversions,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                  ttft_ms=1000 * (first - start),
                  tpot_ms=1000 * (end - first) / (steps - 1),
                  output_tok_s=len(rows) * steps / (end - start))
    return result, torch.stack(outputs).float().cpu(), predictions


def main():
    p = parser("KV benchmark (budget applies only to adaptive runs)")
    p.set_defaults(batch_size=2, max_new_tokens=16, budget_mib=14)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if min(args.prompt_tokens, args.repeats, args.batch_size, args.block) < 1 or args.max_new_tokens < 2:
        p.error("positive sizes and at least two output tokens required")
    model, tok, _ = load(args)
    rows = prompts(tok, args.prompt_tokens, args.batch_size)
    length = args.prompt_tokens + args.max_new_tokens - 1
    if length > model.config.max_position_embeddings:
        p.error("context exceeds model limit")
    full = Pool(model, "float", args.block).reserve(length) * len(rows)
    report = dict(model=model.config.model_type, layers=model.config.num_hidden_layers,
                  device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  dtype=str(model.lm_head.weight.dtype), torch=str(torch.__version__),
                  transformers=version("transformers"), backend=args.backend,
                  block=args.block, prompt_tokens=args.prompt_tokens, batch_size=len(rows),
                  output_tokens=args.max_new_tokens, repeats=args.repeats, results=[])
    teacher = None
    for mode in MODES:
        budget = int(args.budget_mib * 2**20) if mode == "adaptive" else full
        trial(model, args, rows, mode, budget, teacher)  # warmup including JIT
        runs = []
        for _ in range(args.repeats):
            result, scores, tokens = trial(model, args, rows, mode, budget, teacher)
            runs.append(result)
        if mode == "float":
            teacher = tokens
            ref = log_softmax(scores, dim=-1)
        for metric in ("ttft_ms", "tpot_ms", "output_tok_s"):
            result[metric] = round(statistics.median(r[metric] for r in runs), 3)
        result["top1_agreement"] = (torch.tensor(tokens) == torch.tensor(teacher)).float().mean().item()
        result["kl_nats"] = kl_div(log_softmax(scores, dim=-1), ref,
                                   log_target=True, reduction="none").sum(-1).mean().item()
        report["results"].append(result)
        print(json.dumps(result))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
