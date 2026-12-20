"""Deterministic 2-D Nelder–Mead traces. Each point is a single vector object."""

PREFIX = 8
ACTIONS = ("REFLECT", "EXPAND", "CONTRACT_OUT", "CONTRACT_IN", "SHRINK",
           "ACCEPT_REFLECT", "ACCEPT_EXPAND", "ACCEPT_CONTRACT")


def objective(a, b, point):
    x, y = point
    return (x - a) ** 2 + b * (y - x * x) ** 2


def midpoint(p, q):
    return [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]


def solve(prefix):
    """Emit instructions before evaluations, then name the accepted proposal."""
    _, a, b, p1, p2, p3, epsilon, budget = prefix
    sequence = list(prefix)
    points = [p1, p2, p3]
    values = [objective(a, b, p) for p in points]
    sequence.extend(values)

    def evaluate(p):
        value = objective(a, b, p)
        sequence.extend((p, value))
        return value

    for step in range(budget + 1):
        # Replacement inherits the original vertex index, including on ties.
        i, j, k = sorted(range(3), key=values.__getitem__)
        if values[i] <= epsilon or step == budget:
            sequence.extend(("RETURN", points[i], values[i], "<EOS>"))
            return sequence
        m = midpoint(points[i], points[j])
        sequence.append("REFLECT")
        r = [2 * c - w for c, w in zip(m, points[k])]
        fr = evaluate(r)
        chosen, value, accept = r, fr, "ACCEPT_REFLECT"
        if fr < values[i]:
            sequence.append("EXPAND")
            e = [2 * x - c for x, c in zip(r, m)]
            fe = evaluate(e)
            if fe < fr:
                chosen, value, accept = e, fe, "ACCEPT_EXPAND"
        elif fr >= values[j]:
            outside = fr < values[k]
            sequence.append("CONTRACT_OUT" if outside else "CONTRACT_IN")
            c = midpoint(m, r if outside else points[k])
            fc = evaluate(c)
            if (fc <= fr if outside else fc < values[k]):
                chosen, value, accept = c, fc, "ACCEPT_CONTRACT"
            else:
                sequence.append("SHRINK")
                for index in (j, k):
                    points[index] = midpoint(points[i], points[index])
                    values[index] = evaluate(points[index])
                continue
        sequence.append(accept)
        points[k], values[k] = chosen, value
