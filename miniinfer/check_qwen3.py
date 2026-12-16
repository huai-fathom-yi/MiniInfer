"""默认离线小模型。传入模型目录或仓库 ID 可检查真实权重。"""
import sys
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .qwen3 import Qwen3
from .decode import greedy
from .engine import Engine


@torch.inference_mode()
def check(source=None):
    torch.manual_seed(42)
    if source:
        ref = Qwen3ForCausalLM.from_pretrained(
            source, dtype=torch.float32, attn_implementation="eager")
    else:
        c = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=96,
                        num_hidden_layers=3, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16, rope_theta=1000000,
                        tie_word_embeddings=True, rms_norm_eps=1e-6)
        c._attn_implementation = "eager"
        ref = Qwen3ForCausalLM(c)
    ref.eval()
    with torch.device("meta"):
        net = Qwen3(ref.config)
    net.load_state_dict(ref.state_dict(), strict=True, assign=True)
    net.eval()
    ids = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
    print(source or "tiny random", ref.dtype, ids.device)

    def trace(model):
        outputs = {}
        def save(name):
            def hook(module, args, out):
                outputs[name] = out[0] if isinstance(out, tuple) else out
            return hook
        handles = [m.register_forward_hook(save(n)) for n, m in model.named_modules()
                   if n in ("model.embed_tokens", "model.norm", "lm_head")
                   or (n.startswith("model.layers.") and n.count(".") == 2)]
        try:
            if model is ref:
                model(ids, use_cache=False)
            else:
                model(ids)
        finally:
            for handle in handles:
                handle.remove()
        return outputs

    expected, actual = trace(ref), trace(net)
    for name, y in expected.items():
        x = actual[name]
        print(name, tuple(x.shape), "max_abs", (x - y).abs().max().item())
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
    changed = ids.clone()
    changed[:, -1] = 9
    torch.testing.assert_close(net(changed)[:, :-1], actual["lm_head"][:, :-1])
    print("causality OK")
    # Cross a page boundary on the same teacher-forced prefix.
    engine = Engine(net, block=2, mode="float")
    for start, end in [(0, 2), (2, 3), (3, 4)]:
        cached = engine.forward([0, 1], ids[:, start:end].tolist())
        target = expected["lm_head"][:, end - 1]
        print("cached length", end, "max_abs", (cached - target).abs().max().item())
        torch.testing.assert_close(cached, target, atol=2e-4, rtol=1e-4)

    def step(tokens, state):
        logits = net(torch.tensor([tokens]))
        return logits[0, -1].argmax().item(), None

    print("greedy IDs", greedy([1, 2, 3], step, 4, set()))


if __name__ == "__main__":
    check(*sys.argv[1:])
