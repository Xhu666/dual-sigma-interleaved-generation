import torch


def xyz_positions(coord, slots, device):
    indices = coord.flatten().nonzero().flatten()
    n = indices.numel()
    if slots is None or not n:
        return indices.to(device), None
    if n > slots:
        raise ValueError(f"{n} XYZ targets exceed capacity {slots}")
    # Each row transforms independently. Use a valid source row for masked padding.
    positions = indices[:1].expand(slots).clone()
    positions[:n] = indices
    valid = torch.arange(slots) < n
    return positions.to(device), valid.to(device)
