"""Evaluate the best checkpoint of a run and write eval_<split>.json to its record.

Example: python evaluate.py --run-id S5-w0.5-s1               (validation; train.py already does this after every run)
         python evaluate.py --run-id S5-w0.5-s1 --split test  (once per final model, after the models are fixed)
"""

import argparse
import csv
import io
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

import data
import models

ROOT = Path(__file__).resolve().parent
# The keys of config.json that rebuild the network (models.build_model).
MODEL_KEYS = ("model", "width", "dropout", "se", "shortcuts", "batch_norm")


def load_model(run_dir, config, device):
    """Rebuild the network of a run record from its config.json and load the weights of its best epoch."""
    checkpoint = run_dir / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} is missing; a diverged run has no checkpoint to evaluate")
    model = models.build_model(**{key: config[key] for key in MODEL_KEYS})
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader, device, amp):
    """Log-probabilities of every image, plain and averaged with its mirror image, and the labels.

    Mirror averaging takes the mean of the two softmax probabilities; in log space that is
    logaddexp(a, b) - log 2, which stays finite where a probability underflows to 0.
    """
    plain, mirror, labels = [], [], []
    for images, batch_labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):  # as in train.py's validation
            log_probs = F.log_softmax(model(images).float(), dim=1)
            flipped = F.log_softmax(model(torch.flip(images, dims=[3])).float(), dim=1)  # dims=[3]: left-right
        plain.append(log_probs.cpu())
        mirror.append((torch.logaddexp(log_probs, flipped) - math.log(2)).cpu())
        labels.append(batch_labels)
    return torch.cat(plain), torch.cat(mirror), torch.cat(labels)


def scores(log_probs, labels, class_names):
    """The metrics of one set of predictions; the confusion matrix has a row per true class."""
    predictions = log_probs.argmax(dim=1)
    n_classes = len(class_names)
    confusion = torch.zeros(n_classes, n_classes, dtype=torch.long)
    confusion.index_put_((labels, predictions), torch.ones_like(labels), accumulate=True)
    correct = confusion.diag().double()
    support = confusion.sum(dim=1).double()  # images per true class
    predicted = confusion.sum(dim=0).double()  # images per predicted class
    # Every class has images in the real splits; a stand-in batch of a test may not, and its recall is then null.
    present = support > 0
    recall = correct / support
    # F1 = 2 precision recall / (precision + recall) = 2 TP / (2 TP + FP + FN); a class never predicted has F1 0.
    f1 = 2 * correct / (support + predicted)
    return {
        "accuracy": correct.sum().item() / len(labels),
        "mean_class_accuracy": recall[present].mean().item(),  # the paper's metric; on a balanced split = accuracy
        "macro_f1": f1[present | (predicted > 0)].mean().item(),
        "loss": F.nll_loss(log_probs, labels).item(),  # the mean cross-entropy over the images
        "recall": {name: value if has_images else None
                   for name, value, has_images in zip(class_names, recall.tolist(), present.tolist())},
        "confusion": confusion.tolist(),
    }


def evaluate_run(run_dir, split="val", *, data_dir=None, workers=8, loader=None, device=None):
    """Evaluate best.pt of the run record in run_dir on one split and write eval_<split>.json.

    The test split is evaluated once per final model, after the models are fixed, so that it decides nothing: it goes
    through data.split_rows, which refuses it until TEST_UNLOCKED exists, and eval_test.json is claimed before the
    evaluation and never overwritten.
    The data directory, the toy flag and the batch size come from config.json unless given.
    """
    run_dir = Path(run_dir)
    if split not in ("val", "test"):
        raise ValueError(f"evaluate.py evaluates the val or test split, not {split!r}")
    out = run_dir / f"eval_{split}.json"
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if data_dir is None:  # a --data-dir given by hand counts from the current directory, as in train.py
        data_dir = Path(config["data_dir"])
        data_dir = data_dir if data_dir.is_absolute() else ROOT / data_dir  # config.json stores it relative to ROOT
    if split == "test":
        rows = data.split_rows("test", data_dir, toy=config["toy"])  # PermissionError until TEST_UNLOCKED exists
        try:
            if (run_dir / "test_predictions.csv").exists():
                raise FileExistsError
            out.open("x").close()  # the claim: of two jobs started at the same moment, only one creates the file
        except FileExistsError:
            # The claim is empty until the very end, so an empty file is a job that still runs or was killed
            # (scancel, a time limit): the test was not evaluated, but only a person can tell the two cases apart.
            if out.exists() and out.stat().st_size == 0:
                raise FileExistsError(f"{out} is empty: an evaluation is running or was killed; delete it and "
                                      f"test_predictions.csv only if no job is running") from None
            raise FileExistsError(f"{run_dir} already holds its test evaluation; the test is evaluated once") from None
    try:
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(run_dir, config, device)
        if loader is None:
            loader = data.make_loader(split, config["batch_size"], workers=workers, data_dir=data_dir,
                                      toy=config["toy"])
        _, class_names = data.read_metadata(data_dir, toy=config["toy"])
        plain, mirror, labels = predict(model, loader, device, config["amp"] and device.type == "cuda")
        metrics_file = run_dir / "metrics.json"
        metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
        result = {
            "run_id": run_dir.name,
            "split": split,
            "best_epoch": metrics.get("best_epoch"),
            "n_images": len(labels),
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "class_names": class_names,
            "plain": scores(plain, labels, class_names),
            "mirror": scores(mirror, labels, class_names),  # mirror-image test-time averaging
        }
        if split == "test":
            # The loader keeps the order of split_rows (no shuffling), so prediction i belongs to image i.
            if labels.tolist() != [label for _, label in rows]:
                raise RuntimeError("the loader's labels do not follow the order of data.split_rows")
            text = io.StringIO()
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(["image", "label", "prediction", "prediction_mirror"])
            predictions = zip(rows, plain.argmax(1).tolist(), mirror.argmax(1).tolist())
            for (path, label), plain_class, mirror_class in predictions:
                names = (class_names[label], class_names[plain_class], class_names[mirror_class])
                writer.writerow([Path(path).name, *names])
            write_atomic(run_dir / "test_predictions.csv", text.getvalue())
        # Last, so eval_test.json has content only for a finished test evaluation; NaN is no valid JSON and refused.
        write_atomic(out, json.dumps(result, indent=2, allow_nan=False) + "\n")
    except BaseException:
        if split == "test":
            out.unlink()  # free the claim of a failed evaluation, so it can be started again
            (run_dir / "test_predictions.csv").unlink(missing_ok=True)
        raise
    return result


def write_atomic(path, text):
    """Write to <name>.tmp and rename it, as train.write_atomic does (train.py imports this module), so a stopped
    job never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results", help="directory of the run records")
    parser.add_argument("--data-dir", type=Path, help="(default: the data_dir of config.json)")
    parser.add_argument("--workers", type=int, default=8, help="data loader processes")
    args = parser.parse_args()
    try:
        result = evaluate_run(args.out_dir / args.run_id, args.split, data_dir=args.data_dir, workers=args.workers)
    except (FileNotFoundError, FileExistsError, PermissionError) as error:
        sys.exit(str(error))
    for variant in ("plain", "mirror"):
        s = result[variant]
        print(f"{args.run_id} {args.split} {variant}: accuracy {s['accuracy']:.4f}, "
              f"mean per-class accuracy {s['mean_class_accuracy']:.4f}, macro-F1 {s['macro_f1']:.4f}, "
              f"loss {s['loss']:.4f}")


if __name__ == "__main__":
    main()
