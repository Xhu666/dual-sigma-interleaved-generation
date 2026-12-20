import math


def learning_rate(step, total_steps, warmup, peak):
    if step <= warmup:
        return peak * step / max(warmup, 1)
    fraction = (step - warmup) / max(total_steps - warmup, 1)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)
