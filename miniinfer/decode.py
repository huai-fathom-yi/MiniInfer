def greedy(prompt, step, limit, eos, cached=False):
    """step returns (next token ID, updated cache). Single request only."""
    history = list(prompt)
    if not history:
        raise ValueError("empty prompt")
    state = None
    output = []
    for _ in range(limit):
        inputs = history[-1:] if cached and output else history[:]
        token, state = step(inputs, state if cached else None)
        if token in eos:
            break
        output.append(token)
        history.append(token)
    return output
