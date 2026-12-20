"""Train a split-sigma Nelder-Mead model with validation-driven LR reductions."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from simplex.data import Batches, SAMPLING, shared_scale, training_rows, validation_rows
from simplex.evaluate import evaluate, validation_nll
from simplex.joint_mixed import PAD, PREFIX, SplitSigmaDecoder
from simplex.runtime import check_memory, setup


SIZES = {
    "333k": dict(width=96, ff_width=314, layers=3, heads=4),
    "1m": dict(width=160, ff_width=605, layers=3, heads=4),
    "3.16m": dict(width=240, ff_width=1008, layers=4, heads=6),
    "10m": dict(width=352, ff_width=1456, layers=6, heads=8),
    "31.6m": dict(width=512, ff_width=2112, layers=9, heads=8),
}
PLATEAU = dict(mode="min", factor=0.5, patience=1, threshold=0.01,
               threshold_mode="abs", cooldown=0, min_lr=3e-5, eps=0.0)
EARLY_STOP = dict(patience=5, min_delta=0.001)
PEAK_LR = 6e-4
TRAIN_SAMPLES = 100_000


def train_epoch(model, optimizer, data, cfg, epoch, step, elapsed):
    model.train()
    device = cfg["device"]
    micro = cfg["micro_batch_size"]
    totals = torch.zeros(2, device=device)
    records = []
    start = perf_counter()
    for tokens, values in data.batches(cfg["batch_size"], seed=cfg["seed"] + epoch):
        step += 1
        # Only warmup writes a per-step LR. Never undo a plateau reduction.
        if step <= cfg["warmup"]:
            optimizer.param_groups[0]["lr"] = cfg["lr"] * step / cfg["warmup"]
        tokens, values = tokens.to(device), values.to(device)
        count = tokens[:, PREFIX:].ne(PAD).sum()
        optimizer.zero_grad(set_to_none=True)
        for t, x in zip(tokens.split(micro), values.split(micro)):
            loss = model.teacher_forced(t, x)[0].sum()
            # Normalize all micro-batches by the full batch's target count.
            (loss / count).backward()
            totals[0] += loss.detach()
        totals[1] += count
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        optimizer.step()
        if step % 25 == 0:
            check_memory(device)
        if step in (1, cfg["warmup"]) or step % 250 == 0 or step % cfg["steps_per_epoch"] == 0:
            total, targets = totals.tolist()
            seconds = perf_counter() - start
            if not math.isfinite(total):
                raise FloatingPointError(f"Non-finite training NLL at step {step}. Try a lower --lr.")
            row = dict(epoch=epoch, step=step, targets=int(targets), joint_nll=total / targets,
                       lr=optimizer.param_groups[0]["lr"], seconds=elapsed + seconds)
            records.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    return step, total / targets, seconds, records


def update_stopping(state, epoch, val, lr_used, cfg):
    """Select every new minimum, but require material progress to reset patience."""
    if val < state["best_nll"]:
        state.update(best_nll=val, best_epoch=epoch)
    # Only legacy checkpoints counted patience exclusively at a positive LR floor.
    legacy = "floor_bad_epochs" in state
    counter = "floor_bad_epochs" if legacy else "early_bad_epochs"
    if (("continuation" not in cfg and lr_used > cfg["plateau"]["min_lr"]) or
            state["best_nll"] <= state["anchor"] - cfg["early_stop"]["min_delta"]):
        state["anchor"] = state["best_nll"]
        state[counter] = 0
    else:
        state[counter] += 1
    return state[counter] >= cfg["early_stop"]["patience"]


def save_checkpoint(path, contents):
    pending = path.with_suffix(".pt.tmp")
    torch.save(contents, pending)
    pending.replace(path)


def write_history(out, history, progress):
    # Rebuild from completed epochs so a mid-epoch interrupt cannot duplicate steps.
    with (out / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (out / "train.jsonl").open("w", encoding="utf-8") as log:
        for row in progress:
            print(json.dumps(row, allow_nan=False), file=log)


def train(size, lr, micro_batch, device, output, resume):
    setup(device)
    step, epoch, elapsed = 0, 0, 0.
    history, progress = [], []
    stopping = dict(best_nll=math.inf, best_epoch=0, anchor=math.inf, early_bad_epochs=0)
    if resume:
        if output or lr is not None:
            raise ValueError("--resume uses the original directory and learning rate.")
        out = resume
        saved = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if not {"optimizer", "scheduler", "stopping"} <= saved.keys():
            raise ValueError("Use a run directory from this ReduceLROnPlateau trainer for --resume.")
        if not (out / "best.pt").is_file():
            raise FileNotFoundError("Restore best.pt alongside last.pt before resuming.")
        cfg = saved["config"]
        if size and size != cfg["size"]:
            raise ValueError("Requested size differs from the checkpoint.")
        size = cfg["size"]
        step, epoch, elapsed = saved["step"], saved["epoch"], saved["train_seconds"]
        stopping, history, progress = saved["stopping"], saved["history"], saved["progress"]
    else:
        size = size or "333k"
        out = output or Path("work") / size
        lr = PEAK_LR if lr is None else lr
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("--lr must be finite and positive.")
        cfg = dict(size=size, **SIZES[size], split_sigma=True, seed=46, training_seed=43,
                   training_samples=TRAIN_SAMPLES, validation_seed=44, sampling=SAMPLING,
                   batch_size=64, micro_batch_size=64, optimizer="AdamW", lr=lr,
                   warmup=100, weight_decay=0.01, clip=1.0, precision="fp32",
                   scheduler="ReduceLROnPlateau", monitor="val_nll", plateau=PLATEAU,
                   early_stop=EARLY_STOP)
    counter = "floor_bad_epochs" if "floor_bad_epochs" in stopping else "early_bad_epochs"
    if stopping[counter] >= cfg["early_stop"]["patience"]:
        raise SystemExit("Early stopping already reached. Evaluate best.pt with python -m simplex.evaluate.")
    if micro_batch is not None:
        if not 1 <= micro_batch <= cfg["batch_size"]:
            raise ValueError("--micro-batch must be between 1 and 64.")
        cfg["micro_batch_size"] = micro_batch
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    cfg.update(device=device, torch=str(torch.__version__), cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name() if device == "cuda" else None)
    print(f"Preparing {size} on {cfg['gpu'] or device}, output {out}", flush=True)
    torch.manual_seed(cfg["seed"])
    with (Path(__file__).parent / "data" / "short-train.jsonl").open(encoding="utf-8") as data_file:
        rows = [json.loads(line)["sequence"] for line in data_file]
    if not resume:
        cfg["scale"] = shared_scale(rows)
    data = Batches(rows, cfg["scale"])
    del rows
    validation = validation_rows()
    valid_batches = Batches(validation, cfg["scale"])
    cfg["validation_samples"] = len(validation)
    cfg["steps_per_epoch"] = sum(math.ceil(len(t) / cfg["batch_size"]) for t, _ in data.groups)
    model = SplitSigmaDecoder(**{k: cfg[k] for k in SIZES[size]}).to(device)
    cfg["parameters"] = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **cfg["plateau"])
    if resume:
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        del saved
    check_memory(device)
    if not resume:
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cfg), flush=True)
    while True:
        # Follow the selected 3.16M trajectory, including the optimizer reset.
        if size == "3.16m" and epoch in (33, 37) and not cfg.get("continuation", {}).get("policy_changed_after"):
            if epoch == 33 and "continuation" not in cfg:
                save_checkpoint(out / "epoch-33.pt", dict(state=model.state_dict(), config=cfg, epoch=epoch))
                optimizer.state.clear()
                cfg["continuation"] = dict(epoch=33, step=step, adamw_moments="reset", independent_patience_from=34)
                cfg["early_stop"] = dict(patience=8, min_delta=.001)
                stopping.update(anchor=stopping["best_nll"], early_bad_epochs=0)
            if epoch == 37:
                cfg["continuation"]["policy_changed_after"] = 37
            floor = 1e-6 if epoch == 33 else 0.
            cfg["plateau"] = dict(cfg["plateau"], min_lr=floor, eps=0.)
            scheduler.min_lrs = [floor]
            scheduler.default_min_lr = floor
            scheduler.eps = 0.
            (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        epoch += 1
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        step, loss, seconds, records = train_epoch(model, optimizer, data, cfg, epoch, step, elapsed)
        elapsed += seconds
        progress.extend(records)
        start = perf_counter()
        val = validation_nll(model, valid_batches, device)
        val_seconds = perf_counter() - start
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite validation NLL at epoch {epoch}")
        lr_used = optimizer.param_groups[0]["lr"]
        scheduler.step(val)
        next_lr = optimizer.param_groups[0]["lr"]
        stop = update_stopping(stopping, epoch, val, lr_used, cfg)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        history.append(dict(epoch=epoch, step=step, train_nll=loss, val_nll=val, lr=lr_used,
                            next_lr=next_lr, lr_bad_epochs=scheduler.num_bad_epochs, **stopping,
                            train_seconds=seconds, validation_seconds=val_seconds,
                            micro_batch_size=cfg["micro_batch_size"], peak_cuda_mib=peak))
        print(f"Epoch {epoch} | train {loss:.6f} | val {val:.6f} | "
              f"LR {lr_used:.3g} -> {next_lr:.3g} | train {seconds:.1f}s | "
              f"best epoch {stopping['best_epoch']} | early stop patience "
              f"{stopping[counter]}/{cfg['early_stop']['patience']}", flush=True)
        weights = dict(epoch=epoch, config=cfg, state=model.state_dict())
        checkpoint = dict(**weights, step=step, train_seconds=elapsed,
                          optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          stopping=stopping, history=history, progress=progress)
        if stopping["best_epoch"] == epoch:
            save_checkpoint(out / "best.pt", weights)
            save_checkpoint(out / "best-training.pt", checkpoint)
        save_checkpoint(out / "last.pt", checkpoint)
        write_history(out, history, progress)
        if stop and (size != "3.16m" or epoch > 33):
            break

    print(f"Early stop at epoch {epoch}. Evaluating epoch {stopping['best_epoch']}.", flush=True)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["state"])
    evaluate(model, cfg, best["epoch"], validation, out / "validation", device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=str.lower, choices=("333k", "1m", "3.16m"), help="Default 333k, inferred on resume.")
    parser.add_argument("--lr", type=float, help="Peak LR after 100 warmup steps, default 6e-4.")
    parser.add_argument("--micro-batch", type=int, help="Split each batch of 64 to save VRAM.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, help="New output directory, default work/SIZE.")
    parser.add_argument("--resume", type=Path, help="Run directory containing last.pt and best.pt.")
    train(**vars(parser.parse_args()))
