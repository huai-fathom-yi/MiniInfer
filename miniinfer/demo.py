import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .decode import greedy


@torch.inference_mode()
def main():
    name = "Qwen/Qwen3-0.6B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    question = " ".join(sys.argv[1:]) or "What is a KV cache?"
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False
    )
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)

    def run(cached):
        def step(tokens, state):
            x = torch.tensor([tokens], device=device)
            result = model(input_ids=x, past_key_values=state, use_cache=cached)
            return result.logits[0, -1].argmax().item(), result.past_key_values
        return greedy(ids, step, 32, stops, cached)

    full = run(False)
    incremental = run(True)
    print(tokenizer.decode(full, skip_special_tokens=True))
    if full != incremental:
        raise AssertionError((full, incremental))
    print("Matched token IDs:", len(full))


if __name__ == "__main__":
    main()
