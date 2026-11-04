"""Train one run of the study and write its run record to results/<run id>/ (invariant 3).

Example: python train.py --run-id S1 --model standard --width 0.125 --epochs 30 --lr 0.05
The flags and their defaults are the contract of experiments.sh; test_defaults_are_frozen keeps the defaults fixed.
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
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision

import data

ROOT = Path(__file__).resolve().parent
# S standard CNN, R residual CNN, T transfer learning; then the step and optional variant, seed or trial (README).
RUN_ID = re.compile(r"[SRT][0-9](-[a-z0-9.]+)*")
# Settings that exist for one model only, with their defaults; for the other model they are stored as null.
MODEL_SETTINGS = {"standard": {"dropout": 0.0}, "residual": {"se": False, "shortcuts": True}}
HISTORY_COLUMNS = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]
METRICS_KEYS = [
    "best_epoch", "best_val_acc", "best_val_loss", "train_acc_at_best", "gap_at_best", "last_val_acc", "n_params",
    "train_seconds",
]


def run_id(text):
    """Accept only run IDs of the naming scheme; the ID is also the name of the record directory."""
    if not RUN_ID.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a run ID such as S1, S3-t4 or S6-noaug-s0")
    return text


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
    model.add_argument("--width", type=float, required=True, help="width multiplier: w (standard) or k (residual)")
    model.add_argument("--dropout", type=float, help="standard only (default: 0)")
    model.add_argument("--se", action=switch, help="squeeze-and-excitation, residual only (default: False)")
    model.add_argument("--shortcuts", action=switch, help="residual only (default: True)")
    model.add_argument("--batch-norm", action=switch, default=True, help="batch normalization")

    inputs = parser.add_argument_group("data")
    inputs.add_argument("--augment", action=switch, default=False, help="augment the training images")

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument("--epochs", type=int, required=True)
    optimization.add_argument("--lr", type=float, help="peak learning rate; required unless --trial")
    optimization.add_argument("--weight-decay", type=float, help="(default: 0)")
    optimization.add_argument("--batch-size", type=int, default=128)
    optimization.add_argument("--momentum", type=float, default=0.9)
    optimization.add_argument("--warmup-epochs", type=int, default=5)
    optimization.add_argument("--amp", action=switch, default=True, help="mixed precision")

    search = parser.add_argument_group("search", "trial N draws lr and weight decay log-uniformly from the ranges")
    search.add_argument("--trial", type=int)
    search.add_argument("--lr-range", type=float, nargs=2, metavar=("LO", "HI"))
    search.add_argument("--wd-range", type=float, nargs=2, metavar=("LO", "HI"))

    args = parser.parse_args(argv)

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
    """Commit of the code and whether it has changes outside results/ that are not committed."""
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
    write_atomic(run_dir / "meta.json", json.dumps(meta, indent=2) + "\n")
    write_atomic(run_dir / "config.json", json.dumps(config, indent=2) + "\n")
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
    write_atomic(run_dir / "metrics.json", json.dumps(metrics, indent=2) + "\n")


def main():
    argv = sys.argv[1:]
    args = parse_args(argv)
    run_dir = start_run(args, argv)
    raise NotImplementedError(f"run record started in {run_dir}; the training loop is the next step (WP-23)")


if __name__ == "__main__":
    main()
