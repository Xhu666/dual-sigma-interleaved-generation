"""Independent, strict replay of the serialized Nelder–Mead reference traces."""

import math


class TraceError(ValueError):
    def __init__(self, position, expected, actual):
        self.position = position
        super().__init__(f"position {position}: expected {expected}, got {actual!r}")


def check_trace(sequence, atol=1e-10):
    """Validate each emitted value and use the recorded state for the next step."""
    pos = 0

    def take():
        nonlocal pos
        if pos == len(sequence):
            raise TraceError(pos, "another object", "end of sequence")
        pos += 1
        return sequence[pos - 1]

    def symbol(expected):
        item = take()
        if item != expected:
            raise TraceError(pos - 1, expected, item)

    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    def scalar(expected=None):
        x = take()
        if not number(x) or (expected is not None and abs(x - expected) > atol):
            raise TraceError(pos - 1, expected if expected is not None else "finite scalar", x)
        return x

    def point(expected=None):
        p = take()
        if not isinstance(p, list) or len(p) != 2 or not all(map(number, p)):
            raise TraceError(pos - 1, "2-D point", p)
        if expected is not None and math.dist(p, expected) > atol:
            raise TraceError(pos - 1, expected, p)
        return p

    symbol("<BOS>")
    a, b = scalar(), scalar()
    if b <= 0:
        raise TraceError(2, "b > 0", b)
    points = [point() for _ in range(3)]
    (x, y), (u, v), (s, t) = points
    if (u - x) * (t - y) == (s - x) * (v - y):
        raise TraceError(5, "non-collinear triangle", points)
    epsilon, budget = scalar(), scalar()
    if epsilon < 0:
        raise TraceError(6, "non-negative tolerance", epsilon)
    if type(budget) is not int or budget < 0:
        raise TraceError(7, "non-negative integer budget", budget)

    def value(p):
        x, y = p
        return scalar((a - x) ** 2 + b * (x * x - y) ** 2)

    def trial(predicted):
        p = point(predicted)
        return p, value(p)

    vertices = [(p, value(p)) for p in points]
    steps = 0
    while True:
        i, j, k = sorted(range(3), key=lambda idx: vertices[idx][1])
        (best, low), (second, mid), (worst, high) = (vertices[idx] for idx in (i, j, k))
        if low <= epsilon or steps == budget:
            symbol("RETURN")
            point(best)
            scalar(low)
            symbol("<EOS>")
            if pos != len(sequence):
                raise TraceError(pos, "end of sequence", sequence[pos])
            return

        steps += 1
        total = [x + y for x, y in zip(best, second)]
        symbol("REFLECT")
        r, fr = trial([s - w for s, w in zip(total, worst)])
        if fr < low:
            symbol("EXPAND")
            e, fe = trial([2 * x - s / 2 for x, s in zip(r, total)])
            if fe < fr:
                symbol("ACCEPT_EXPAND")
                vertices[k] = e, fe
                continue
        elif fr >= mid:
            if fr < high:
                symbol("CONTRACT_OUT")
                contracted = trial([s / 4 + x / 2 for s, x in zip(total, r)])
                success = contracted[1] <= fr
            else:
                symbol("CONTRACT_IN")
                contracted = trial([s / 4 + w / 2 for s, w in zip(total, worst)])
                success = contracted[1] < high
            if success:
                symbol("ACCEPT_CONTRACT")
                vertices[k] = contracted
            else:
                symbol("SHRINK")
                vertices[j] = trial([s / 2 for s in total])
                vertices[k] = trial([(x + w) / 2 for x, w in zip(best, worst)])
            continue

        symbol("ACCEPT_REFLECT")
        vertices[k] = r, fr
