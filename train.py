"""Train one run of the study and write its run record to results/<run id>/ (invariant 3).

Example: python train.py --run-id S1 --model standard --width 0.125 --epochs 30 --lr 0.05
The flags and their defaults are the contract of experiments.sh; test_defaults_are_frozen keeps the defaults fixed.
The recipe is D-005: cross-entropy, SGD with Nesterov momentum, linear warmup then cosine decay, bfloat16 on CUDA.
"""

import argparse
import csv
import io
import json
import math
import os
import platform
import random
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

import data
import models
from evaluate import evaluate_run  # train.evaluate below is the validation pass of one epoch

ROOT = Path(__file__).resolve().parent
# git archive writes the commit it exports into this line (export-subst in .gitattributes); a checkout keeps it as is.
EXPORTED_COMMIT = "$Format:%H$"
# S standard CNN, R residual CNN, T transfer learning; then the step and optional variant, seed or trial (README).
RUN_ID = re.compile(r"[SRT][0-9](-[a-z0-9.]+)*")
# Settings that exist for one model only, with their defaults; for the other model they are stored as null.
MODEL_SETTINGS = {"standard": {"dropout": 0.0}, "residual": {"se": False, "shortcuts": True}}
HISTORY_COLUMNS = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]
METRICS_KEYS = [
    "best_epoch", "best_val_acc", "best_val_loss", "train_acc_at_best", "gap_at_best", "last_val_acc", "n_params",
    "train_seconds", "diverged",
]


def run_id(text):
    """Accept only run IDs of the naming scheme; the ID is also the name of the record directory."""
    if not RUN_ID.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a run ID such as S1, S3-t4 or S6-noaug-s0")
    return text


def finite(text):
    """A float flag; NaN and infinity are refused here, since the run record (JSON) could not store them later."""
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number")
    return value


def parse_args(argv=None):
    """Parse and check the command line; for a search trial, draw the learning rate and weight decay."""
    # Without allow_abbrev=False, a mistyped --wid would silently be taken as --width.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    switch = argparse.BooleanOptionalAction  # a flag with a --no- form, such as --augment and --no-augment
    run = parser.add_argument_group("run")
    run.add_argument("--run-id", type=run_id, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--toy", action="store_true", help="use MAMe_toy_dataset.csv, for smoke tests")
    run.add_argument("--workers", type=int, default=8, help="data loader processes")
    run.add_argument("--data-dir", type=Path, default=data.DATA_DIR)
    run.add_argument("--out-dir", type=Path, default=ROOT / "results")

    model = parser.add_argument_group("model")
    model.add_argument("--model", choices=sorted(MODEL_SETTINGS), required=True)
    model.add_argument("--width", type=finite, required=True, help="width multiplier: w (standard) or k (residual)")
    model.add_argument("--dropout", type=finite, help="standard only (default: 0)")
    model.add_argument("--se", action=switch, help="squeeze-and-excitation, residual only (default: False)")
    model.add_argument("--shortcuts", action=switch, help="residual only (default: True)")
    model.add_argument("--batch-norm", action=switch, default=True, help="batch normalization")

    inputs = parser.add_argument_group("data")
    inputs.add_argument("--augment", action=switch, default=False, help="augment the training images")

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument("--epochs", type=int, required=True)
    optimization.add_argument("--lr", type=finite, help="peak learning rate; required unless --trial")
    optimization.add_argument("--weight-decay", type=finite, help="(default: 0)")
    optimization.add_argument("--batch-size", type=int, default=128)
    optimization.add_argument("--momentum", type=finite, default=0.9)
    optimization.add_argument("--warmup-epochs", type=int, default=5)
    optimization.add_argument("--amp", action=switch, default=True, help="mixed precision")

    search = parser.add_argument_group("search", "trial N draws lr and weight decay log-uniformly from the ranges")
    search.add_argument("--trial", type=int)
    search.add_argument("--lr-range", type=finite, nargs=2, metavar=("LO", "HI"))
    search.add_argument("--wd-range", type=finite, nargs=2, metavar=("LO", "HI"))

    args = parser.parse_args(argv)

    # build_model would refuse it, but only after start_run has written the record and burned the run ID.
    if args.width <= 0:
        parser.error(f"--width {args.width} must be positive")

    # Otherwise a short run would record a warmup and a cosine decay that never ran.
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error(f"--warmup-epochs {args.warmup_epochs} must be at least 0 and smaller than --epochs {args.epochs}")

    # A run ID part s<N> or t<N> names the seed or the trial; a mismatch would record the wrong run silently.
    for part in args.run_id.split("-")[1:]:
        match = re.fullmatch(r"([st])([0-9]+)", part)
        if match:
            flag = {"s": "seed", "t": "trial"}[match[1]]
            if getattr(args, flag) != int(match[2]):
                parser.error(f"run ID {args.run_id} needs --{flag} {match[2]}")

    settings = MODEL_SETTINGS[args.model]
    for name in ("dropout", "se", "shortcuts"):
        if name in settings:
            if getattr(args, name) is None:
                setattr(args, name, settings[name])
        elif getattr(args, name) is not None:
            parser.error(f"--{name} does not apply to the {args.model} model")

    if args.trial is None:
        if args.lr is None:
            parser.error("give --lr, or --trial with --lr-range and --wd-range")
        if args.lr_range or args.wd_range:
            parser.error("--lr-range and --wd-range need --trial")
        if args.weight_decay is None:
            args.weight_decay = 0.0
    else:
        if args.lr is not None or args.weight_decay is not None:
            parser.error("--trial draws the learning rate and weight decay; do not give --lr or --weight-decay")
        if not (args.lr_range and args.wd_range):
            parser.error("--trial needs --lr-range and --wd-range")
        rng = random.Random(args.trial)  # trial k always draws the same values, for both models
        args.lr = math.exp(rng.uniform(*map(math.log, args.lr_range)))
        args.weight_decay = math.exp(rng.uniform(*map(math.log, args.wd_range)))
    return args


def write_atomic(path, text):
    """Write to <name>.tmp and rename it, so a run stopped at any moment never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def git_info(repo=ROOT):
    """Commit of the code and whether it has changes outside results/ that are not committed.

    A copy made by git archive has no .git: it records the commit it was exported from, and dirty is None, because
    whether its files were changed since is unknown."""
    if not (Path(repo) / ".git").exists() and not EXPORTED_COMMIT.startswith("$"):
        return {"commit": EXPORTED_COMMIT, "dirty": None}

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"cannot read the git commit of {repo}; runs start from a git checkout") from error

    # Without this check, a copy without .git inside another repository would record that repository's commit.
    if Path(git("rev-parse", "--show-toplevel").strip()) != Path(repo).resolve():
        raise RuntimeError(f"{repo} is not the top directory of a git checkout")
    # The pathspec is relative to cwd: "." is the whole repository, ":!results" leaves out the run records.
    changes = git("status", "--porcelain", "--", ".", ":!results")
    return {"commit": git("rev-parse", "HEAD").strip(), "dirty": changes != ""}


def environment():
    """Versions and hardware of this run."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def portable(value):
    """A path inside the repository relative to it, so records from the laptop and the cluster read the same."""
    if not isinstance(value, Path):
        return value
    path = Path(os.path.abspath(value))  # abspath, not resolve: a data/ symlink stays inside the repository
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def start_run(args, argv):
    """Create the record directory with config.json and meta.json; refuse a run ID that already has a record."""
    run_dir = args.out_dir / args.run_id
    if (run_dir / "config.json").exists():
        sys.exit(f"{run_dir} already holds a run record; give the repeated run a new ID such as {args.run_id}-v2")
    config = {key: portable(value) for key, value in vars(args).items()}
    start_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = {**git_info(), "argv": argv, **environment(), "start_time": start_time}
    run_dir.mkdir(parents=True, exist_ok=True)  # experiments.sh creates it already, for the SLURM output
    write_atomic(run_dir / "meta.json", json.dumps(meta, indent=2, allow_nan=False) + "\n")
    write_atomic(run_dir / "config.json", json.dumps(config, indent=2, allow_nan=False) + "\n")
    return run_dir


def save_history(run_dir, rows):
    """Rewrite history.csv with one row per finished epoch."""
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(run_dir / "history.csv", text.getvalue())


def finish_run(run_dir, metrics):
    """Write metrics.json, the last file of a record: it exists only for a finished run."""
    missing = [key for key in METRICS_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"metrics.json lacks {missing}")
    # allow_nan=False: a NaN would make the file invalid JSON, so it fails here instead of in evaluate.py or figures.py.
    write_atomic(run_dir / "metrics.json", json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def save_checkpoint(model, path):
    """Save the weights only (no optimizer state; there is no resume) to <name>.tmp and rename it, like write_atomic."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def learning_rate(step, steps_per_epoch, args):
    """Learning rate of iteration `step`, counted from 0 over the run: linear warmup, then cosine decay to 0 (D-005)."""
    warmup = args.warmup_epochs * steps_per_epoch
    if step < warmup:
        return args.lr * (step + 1) / warmup  # step + 1, so that the first iteration does not have a learning rate of 0
    progress = (step - warmup) / (args.epochs * steps_per_epoch - warmup)  # 0 after the warmup, 1 at the end of the run
    return args.lr * 0.5 * (1 + math.cos(math.pi * progress))


def train_epoch(model, loader, optimizer, args, device, amp, first_step):
    """One pass over the training set; return its mean loss and accuracy and the learning rate of its last iteration."""
    model.train()
    # The sums stay on the device, so the GPU is not stopped to read a number after every batch.
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    seen = 0
    for batch, (images, labels) in enumerate(loader):
        lr = learning_rate(first_step + batch, len(loader), args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        # bfloat16 has the exponent range of float32, so unlike float16 it needs no gradient scaling.
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # Weighted by the batch size, so a smaller last batch counts as much as its images (a mean over samples).
        loss_sum += loss.detach() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum()
        seen += len(labels)
    return loss_sum.item() / seen, correct.item() / seen, lr


@torch.no_grad()
def evaluate(model, loader, device, amp):
    """Mean loss and accuracy over a split, in evaluation mode (no dropout, fixed batch norm statistics)."""
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    seen = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(images)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum")
        correct += (logits.argmax(dim=1) == labels).sum()
        seen += len(labels)
    return loss_sum.item() / seen, correct.item() / seen


def main():
    argv = sys.argv[1:]
    args = parse_args(argv)
    run_dir = start_run(args, argv)
    torch.manual_seed(args.seed)  # seeds the CPU and every GPU
    torch.backends.cudnn.benchmark = True  # the input size never changes, so cuDNN picks its fastest kernels once
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"  # on the CPU the run stays in float32

    shared = dict(workers=args.workers, seed=args.seed, data_dir=args.data_dir, toy=args.toy)
    train_loader = data.make_loader("train", args.batch_size, augment=args.augment, shuffle=True, **shared)
    val_loader = data.make_loader("val", args.batch_size, **shared)  # never augmented
    model = models.build_model(
        args.model, args.width, dropout=args.dropout, se=args.se, shortcuts=args.shortcuts, batch_norm=args.batch_norm
    ).to(device)
    n_params = models.count_parameters(model)
    # Weight decay on all parameters, batch norm and biases included: the plain PyTorch way (D-005).
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum, nesterov=True, weight_decay=args.weight_decay
    )
    print(f"{args.run_id}: {n_params} parameters, {len(train_loader)} batches per epoch, on {device}", flush=True)

    history, best, diverged = [], None, False
    save_history(run_dir, history)  # the header, so that even a run that fails in its first epoch has a history
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        first_step = (epoch - 1) * len(train_loader)
        train_loss, train_acc, lr = train_epoch(model, train_loader, optimizer, args, device, amp, first_step)
        val_loss, val_acc = evaluate(model, val_loader, device, amp)
        # A learning rate that is too high (a search trial) makes a loss inf or NaN; no later epoch can recover.
        # The last step of an epoch can break the weights after a finite training loss, so validation is checked too.
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            diverged = True
            print(f"epoch {epoch}: training loss {train_loss}, val loss {val_loss}, the run diverged", flush=True)
            break
        if best is None or val_acc > best["val_acc"]:  # strictly higher: on a tie the earlier epoch stays (D-007)
            best = dict(epoch=epoch, train_acc=train_acc, val_loss=val_loss, val_acc=val_acc)
            save_checkpoint(model, run_dir / "best.pt")
        seconds = round(time.perf_counter() - epoch_start, 1)
        row = dict(
            epoch=epoch, lr=lr, train_loss=train_loss, train_acc=train_acc, val_loss=val_loss, val_acc=val_acc,
            seconds=seconds,
        )
        history.append(row)
        save_history(run_dir, history)
        print(
            f"epoch {epoch}/{args.epochs}  lr {lr:.4g}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}  {seconds:.0f} s",
            flush=True,
        )

    best = best or dict.fromkeys(["epoch", "train_acc", "val_loss", "val_acc"])  # null if no epoch finished
    finish_run(run_dir, {
        "best_epoch": best["epoch"],
        "best_val_acc": best["val_acc"],
        "best_val_loss": best["val_loss"],  # the validation loss of the best epoch, not the lowest one
        "train_acc_at_best": best["train_acc"],
        "gap_at_best": None if best["epoch"] is None else best["train_acc"] - best["val_acc"],
        "last_val_acc": history[-1]["val_acc"] if history else None,
        "n_params": n_params,
        "train_seconds": round(time.perf_counter() - start, 1),
        "diverged": diverged,
    })
    # Every run evaluates its best checkpoint on the validation split, plain and mirror-averaged (D-006, D-007).
    if (run_dir / "best.pt").exists():  # a run that diverged in its first epoch has none
        evaluate_run(run_dir, data_dir=args.data_dir, loader=val_loader, device=device)


if __name__ == "__main__":
    main()
