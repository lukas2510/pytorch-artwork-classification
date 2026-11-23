"""Figures and tables of the report, made from the run records in results/ alone: no images, no GPU.
The architecture diagram is drawn from the networks that models.py builds, on the CPU.

Examples:
  python figures.py report
  python figures.py index
  python figures.py curves candidates "Standard CNN=S5-w0.5-s*" "Residual CNN=R5-k2-s*"
  python figures.py ablation standard-ablations "Final=S5-w0.5-s*" "No augmentation=S6-noaug-s*"
  python figures.py trials search-trials "Standard=S3-t*" "Residual=R3-t*"
  python figures.py results test-results "S5-w0.5=S5-w0.5-s*" "R5-k2=R5-k2-s*" --split test
  python figures.py confusion confusion-standard "S5-w0.5-s*" --split test --variant mirror
  python figures.py welch welch-finals "S5-w0.5=S5-w0.5-s*" "R5-k2=R5-k2-s*" \\
      --metric test.mirror.mean_class_accuracy --metric test.plain.mean_class_accuracy
  python figures.py baselines baselines "S5-w0.5=S5-w0.5-s*" "R5-k2=R5-k2-s*" --variant mirror --variant plain
  python figures.py timing timing "Standard CNN=S5-w0.5-s*" "Residual CNN=R5-k2-s*"
  python figures.py architecture architecture
A group is LABEL=PATTERN[,PATTERN...], where a pattern is a run ID or a glob such as S6-noaug-s*;
a pattern that matches no finished run stops the script, so a missing run never goes unnoticed.
Figures are vector PDFs sized for the IEEEtran page; tables are written as Markdown and LaTeX. All go to figures/.
"""

import argparse
import csv
import fnmatch
import json
import math
import re
import statistics
import sys
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats
import torch
from torch import nn

import models

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
# Group colours in a fixed order, chosen to stay apart under colour blindness; the first group is always blue.
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, SECONDARY, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# Widths of the IEEEtran two-column page in inches: \columnwidth = 252pt and \textwidth = 516pt (figure*) of
# \documentclass[conference,a4paper]{IEEEtran}, in TeX points of 1/72.27 in. A figure made at one of them is
# included at its own size, so the 8 pt text in the file is 8 pt on paper, the size of the captions.
COLUMN_WIDTH, FULL_WIDTH = 252 / 72.27, 516 / 72.27
# The class groups of the error analysis, a partition of the 29 classes by their names alone, fixed before the
# test evaluation; the confusion matrix lists the classes in this order.
CLASS_GROUPS = {
    "prints": ["Engraving", "Etching", "Hand-colored engraving", "Hand-colored etching", "Lithograph",
               "Wood engraving", "Woodblock", "Woodcut"],
    "drawing and painting": ["Graphite", "Pen and brown ink", "Oil on canvas"],
    "textiles": ["Silk and metal thread", "Woven fabric"],
    "metals": ["Bronze", "Gold", "Iron", "Silver", "Steel"],
    "ceramics": ["Ceramic", "Clay", "Faience", "Porcelain"],
    "stone": ["Limestone", "Marble"],
    "wood": ["Polychromed wood", "Wood"],
    "other": ["Albumen photograph", "Glass", "Ivory"],
}
# The ImageNet-pretrained baselines of the MAMe paper at 256x256, mean per-class test accuracy (%) as published:
# Parés et al., arXiv:2007.13693 v3, Table 4, page 11, row R65k, column FS (fixed shape). One number per model, the
# checkpoint of lowest validation loss; the paper gives no spread. Highest first; test_basics.py checks the values.
PAPER_BASELINES = {"EfficientNet-B3": 85.11, "ResNet50": 84.29, "EfficientNet-B0": 83.73, "ResNet18": 83.33,
                   "VGG11": 81.35, "VGG16": 81.20, "DenseNet121": 73.14}
# Unit, scale and decimals of the metrics that are fractions; any other metric is shown as it is, with 3 decimals.
UNITS = {key: (" (%)", 100, 1) for key in
         ("best_val_acc", "train_acc_at_best", "last_val_acc", "accuracy", "mean_class_accuracy", "macro_f1")}
UNITS["gap_at_best"] = (" (points)", 100, 1)
# A training loss within 5% of ln 29, the loss of a uniform guess over the 29 classes, is chance level (collapsed).
COLLAPSED_LOSS = 0.95 * math.log(29)
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
    "axes.edgecolor": SECONDARY, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
    "legend.frameon": False, "pdf.fonttype": 42,  # embed the fonts as TrueType, so the text stays text
})


def read_json(path):
    """A JSON file of a record; an error names the file (an empty eval_test.json is an evaluation that is still
    running or was killed, see evaluate.py)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} cannot be read as JSON ({error}); if it is empty, an evaluation is running "
                         "or was killed") from None


def read_history(run_dir):
    """history.csv of a run, one dict of floats per finished epoch."""
    with open(Path(run_dir) / "history.csv", newline="", encoding="utf-8") as f:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]


def collapsed(history):
    """Whether the training loss of the last finished epoch is at chance level (COLLAPSED_LOSS); None without one."""
    return history[-1]["train_loss"] >= COLLAPSED_LOSS if history else None


def read_run(run_id, results=RESULTS):
    """The record of one finished run: config, metrics, history (one dict of floats per epoch) and evaluations."""
    run_dir = Path(results) / run_id
    if not (run_dir / "metrics.json").is_file():
        raise FileNotFoundError(f"{run_dir} holds no finished run (no metrics.json)")
    return {
        "run_id": run_id,
        "config": read_json(run_dir / "config.json"),
        "metrics": read_json(run_dir / "metrics.json"),
        "history": read_history(run_dir),
        "eval": {path.stem[len("eval_"):]: read_json(path) for path in sorted(run_dir.glob("eval_*.json"))},
    }


def expand(patterns, results=RESULTS):
    """The run IDs that the patterns name, in order; a pattern that names no run record is an error."""
    names = sorted(path.name for path in Path(results).iterdir() if path.is_dir()) if Path(results).is_dir() else []
    run_ids = []
    for pattern in patterns:
        matches = fnmatch.filter(names, pattern)
        if not matches:
            raise FileNotFoundError(f"no run record in {results} matches {pattern!r}")
        run_ids += [run_id for run_id in matches if run_id not in run_ids]
    return run_ids


def parse_group(text):
    """'LABEL=PATTERN[,PATTERN...]' from the command line as (label, [patterns])."""
    label, sep, patterns = text.rpartition("=")  # the last "=", so a label may contain one ("Standard w=1")
    if not sep or not label or not patterns:
        raise argparse.ArgumentTypeError(f"{text!r} is not LABEL=PATTERN[,PATTERN...]")
    return label, patterns.split(",")


def read_groups(groups, results=RESULTS):
    """[(label, [patterns])] as [(label, [run records])]."""
    return [(label, [read_run(run_id, results) for run_id in expand(patterns, results)]) for label, patterns in groups]


def mean_std(values):
    """Mean and sample standard deviation (n - 1 in the denominator); no standard deviation for a single run."""
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def metric(run, name):
    """A number of a run: a key of metrics.json such as best_val_acc, or SPLIT.VARIANT.KEY of an evaluation,
    such as test.plain.mean_class_accuracy or val.mirror.accuracy."""
    split, _, rest = name.partition(".")
    try:
        if not rest:
            value = run["metrics"][name]
        else:
            if split not in run["eval"]:
                raise FileNotFoundError(f"{run['run_id']} has no eval_{split}.json")
            variant, key = rest.split(".")
            value = run["eval"][split][variant][key]
    except (KeyError, ValueError, TypeError):  # a name that is no key of the records, or too long or short
        raise ValueError(f"{run['run_id']} has no metric {name!r}; use a key of metrics.json or "
                         "SPLIT.VARIANT.KEY of eval_*.json, such as test.plain.mean_class_accuracy") from None
    if value is None:  # a diverged run (train.py writes null)
        raise ValueError(f"{run['run_id']} has no {name}; it diverged")
    return value


def mean_cell(mean, std, scale=100, digits=1):
    """'71.3 ± 0.8' for a fraction in percent (or points), the mean of a single run without ± ."""
    text = f"{scale * mean:.{digits}f}"
    return text if std is None else f"{text} ± {scale * std:.{digits}f}"


# Every cell of every table written in this process, as {key: LaTeX text}; `report` writes them to values.tex,
# so that the report quotes a number with \val{key} instead of typing it.
VALUES = {}
TEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
               "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": "$<$", ">": "$>$"}


def tex(text):
    """A cell as LaTeX text mode: special characters escaped, ± and a leading minus sign set as math, and a number
    of power() as a power of ten (4.2e-3 as 4.2 × 10^-3), which a reader of the PDF should not have to decode."""
    if number := re.fullmatch(r"(\d(?:\.\d+)?)e(-?\d+)", text):
        return rf"${number[1]}\times10^{{{number[2]}}}$"
    text = re.sub(r"[\\&%$#_{}~^<>]", lambda match: TEX_ESCAPES[match[0]], text).replace("±", r"$\pm$")
    return re.sub(r"^-(?=\d)", "$-$", text)  # -0.46 with a minus sign, not a hyphen


def slug(label):
    """A label as part of a value key: lowercase, every run of other characters one hyphen, a dot kept inside a
    number or run ID ("S5-w0.5, final" is s5-w0.5-final, "Val. accuracy (%)" is val-accuracy)."""
    key = re.sub(r"(?:[^a-z0-9.]|\.(?![a-z0-9]))+", "-", label.lower()).strip("-")
    if not key:  # "±" or "%" alone: a key part of nothing would let two values share a key
        raise ValueError(f"the label {label!r} gives an empty value key; name it with a letter or digit")
    return key


def write_table(name, header, rows, out=FIGURES, align=None, keys=None):
    """Write a table as figures/<name>.md and figures/<name>.tex (a bare booktabs tabular), record each non-empty
    cell in VALUES under <name>/<row>/<column>, and return the Markdown. A row is named by the slug of its first
    cell or by its entry in keys; align is the LaTeX column alignment, by default the first column left and the
    others right."""
    keys = keys or [slug(row[0]) for row in rows]
    align = align or "l" + "r" * (len(header) - 1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    markdown = "\n".join(lines) + "\n"
    (out / f"{name}.md").write_text(markdown, encoding="utf-8")
    body = [" & ".join(tex(cell) for cell in row) + r" \\" for row in rows]
    latex = "\n".join([
        r"\begin{tabular}{@{}" + align + "@{}}", r"\toprule",  # @{}: no space outside the first and last column
        " & ".join(tex(cell) for cell in header) + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
    ]) + "\n"
    (out / f"{name}.tex").write_text(latex, encoding="utf-8")
    if len(set(keys)) < len(rows):
        raise ValueError(f"two rows of table {name} have the same label, so their values would share a key")
    columns = [slug(column) for column in header]
    if len(set(columns)) < len(columns):
        raise ValueError(f"two columns of table {name} have the same label, so their values would share a key")
    if any(key.startswith(f"{name}/") for key in VALUES):
        raise ValueError(f"table {name} is written twice, so its values would overwrite each other")
    for row_key, row in zip(keys, rows):
        for column, text in zip(columns, row):
            key = f"{name}/{row_key}/{column}"
            if not re.fullmatch(r"[a-z0-9./-]+", key):
                raise ValueError(f"{key!r} is no value key: name tables in lowercase letters, digits, . and -")
            if key in VALUES:  # never overwrite a value silently
                raise ValueError(f"the value {key} is written twice")
            if text:  # an empty cell is no value, so \val of it stops the report's build
                VALUES[key] = tex(text)
    return markdown


def write_values(out=FIGURES):
    r"""figures/values.tex: one \setval{key}{text} line per value in VALUES, sorted by key."""
    lines = [f"\\setval{{{key}}}{{{text}}}" for key, text in sorted(VALUES.items())]
    (Path(out) / "values.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def curves(name, groups, results=RESULTS, out=FIGURES, wide=False, train_loss_only=False):
    """Learning curves, loss and accuracy per epoch, training dashed and validation solid, one colour per group,
    one column wide, or the full text width if wide (for many groups or long labels).
    With train_loss_only, one panel with the training loss alone, solid, for a figure about the training loss.

    A group of several runs (seeds) is drawn as the mean per epoch with a band of ± one standard deviation;
    its runs must have the same epochs. A run that did not train is not part of the mean: it is drawn on its own,
    a diverged run with a cross at its last finished epoch and "diverged" in its legend entry, a collapsed one (at
    chance level) with "collapsed" in its legend entry. A run without a finished epoch
    cannot be drawn and is refused. Returns the per-epoch means and standard deviations it drew.
    Records in VALUES, under <name>/<group>/<quantity>, what the text says about each group's runs that trained
    (curve_values), so that the report quotes the curves with \\val instead of reading numbers off them.
    """
    if len(groups) > len(COLOURS):
        raise ValueError(f"at most {len(COLOURS)} groups per figure; split it into several")
    fig, axes = plt.subplots(1, 1 if train_loss_only else 2, figsize=(FULL_WIDTH if wide else COLUMN_WIDTH, 2.6),
                             layout="constrained")
    axes = [axes] if train_loss_only else list(axes)
    drawn = {}
    handles = []
    groups = read_groups(groups, results)
    for _, runs in groups:
        for run in runs:
            if not run["history"]:
                raise ValueError(f"{run['run_id']} has no finished epoch (history.csv is empty), so there is no curve")
    columns = (("loss", 1, axes[0]),) if train_loss_only else (("loss", 1, axes[0]), ("acc", 100, axes[1]))
    phases = (("train", "-"),) if train_loss_only else (("train", "--"), ("val", "-"))
    sizes = set()  # the numbers of runs behind a mean ± SD band
    for (label, runs), colour in zip(groups, COLOURS):
        alone = [run for run in runs if run["metrics"]["diverged"] or collapsed(run["history"])]
        runs = [run for run in runs if run not in alone]
        if runs:
            epochs = [row["epoch"] for row in runs[0]["history"]]
            for run in runs:
                if [row["epoch"] for row in run["history"]] != epochs:
                    raise ValueError(f"{run['run_id']} and {runs[0]['run_id']} of group {label!r} "
                                     "differ in their epochs")
            marker = "o" if len(epochs) == 1 else None  # a single epoch would be a line of length 0, invisible
            for quantity, scale, ax in columns:
                for phase, style in phases:
                    column = f"{phase}_{quantity}"
                    pairs = [mean_std([run["history"][i][column] for run in runs]) for i in range(len(epochs))]
                    mean = [scale * m for m, _ in pairs]
                    drawn[(label, column)] = pairs
                    ax.plot(epochs, mean, style, color=colour, marker=marker, markersize=3)
                    if len(runs) > 1:
                        std = [scale * s for _, s in pairs]
                        ax.fill_between(epochs, [m - s for m, s in zip(mean, std)],
                                        [m + s for m, s in zip(mean, std)], color=colour, alpha=0.2, linewidth=0)
            handles.append(Line2D([], [], color=colour, label=label))
            if len(runs) > 1:
                sizes.add(len(runs))
            curve_values(name, label, runs)  # runs that trained; a group with none has no values
        for run in alone:  # a diverged run has fewer epochs than the others, a collapsed one stays at chance level
            last = len(run["history"])
            diverged = run["metrics"]["diverged"]
            for quantity, scale, ax in columns:
                for phase, style in phases:
                    values = [scale * row[f"{phase}_{quantity}"] for row in run["history"]]
                    ax.plot(range(1, last + 1), values, style, color=colour)
                    if diverged:
                        ax.plot(last, values[-1], "X", color=colour, markersize=5)  # the last epoch before it diverged
            if diverged:
                handles.append(Line2D([], [], color=colour, marker="X", linestyle="", markersize=5,
                                      label=f"{label}: {run['run_id']} diverged after epoch {last}"))
            else:
                handles.append(Line2D([], [], color=colour, label=f"{label}: {run['run_id']} collapsed"))
    if not train_loss_only:
        handles += [Line2D([], [], color=SECONDARY, linestyle="--", label="training"),
                    Line2D([], [], color=SECONDARY, label="validation")]
    if sizes:  # said once here, not in every label
        handles.append(Patch(color=SECONDARY, alpha=0.2, linewidth=0,
                             label=f"mean ± 1 SD of {' or '.join(map(str, sorted(sizes)))} runs"))
    axes[0].set(xlabel="Epoch", ylabel="Training cross-entropy loss" if train_loss_only else "Cross-entropy loss")
    if not train_loss_only:
        axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)")
    last = max(len(run["history"]) for _, runs in groups for run in runs)
    for ax in axes:
        # at most 5 whole-epoch ticks: no epoch 1.5 on a short run, no labels running into each other in a column
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if last == 1:  # else matplotlib labels the ticks of a zero-width axis 0.945, 0.960, ...
            ax.set(xlim=(0.5, 1.5), xticks=[1])
        else:  # epochs count from 1, so the axis starts there and shows no tick at an epoch 0 that does not exist
            ax.set_xlim(1, last)
    legend = fitted_legend(fig, handles)
    # the panels keep their height of about 2 inches however many rows the legend needs
    fig.set_figheight(2.2 + legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi)
    save(fig, name, out)
    return drawn


def curve_values(name, label, runs):
    """The values of one group of a curves figure, over its runs that trained (neither diverged nor collapsed, as
    curves passes them): the settings they share (parameters, learning rate, weight decay), the best validation
    accuracy and its epoch, the epoch of the lowest validation loss, and the accuracies and losses of the last epoch.
    Numbers are mean ± SD over the runs (mean_cell), epochs the range over the runs ("15 to 21"), as the analysis
    notes read them."""
    def shared(values, text):  # a setting only if all runs share it, else no value and \val stops the build
        return text(values[0]) if len(set(values)) == 1 else None

    def epochs(values):
        return str(min(values)) if min(values) == max(values) else f"{min(values)} to {max(values)}"

    last = [run["history"][-1] for run in runs]
    values = {
        "params": shared([run["metrics"]["n_params"] for run in runs], lambda n: f"{n:,}"),
        "lr": shared([run["config"]["lr"] for run in runs], lambda lr: f"{lr:.3g}"),
        "weight-decay": shared([run["config"]["weight_decay"] for run in runs], power),
        "best-val-acc": mean_cell(*mean_std([run["metrics"]["best_val_acc"] for run in runs])),
        "best-epoch": epochs([run["metrics"]["best_epoch"] for run in runs]),
        "lowest-val-loss-epoch": epochs([int(min(run["history"], key=lambda row: row["val_loss"])["epoch"])
                                         for run in runs]),
        "last-train-acc": mean_cell(*mean_std([row["train_acc"] for row in last])),
        "last-val-acc": mean_cell(*mean_std([row["val_acc"] for row in last])),
        "last-train-loss": mean_cell(*mean_std([row["train_loss"] for row in last]), scale=1, digits=3),
        "last-val-loss": mean_cell(*mean_std([row["val_loss"] for row in last]), scale=1, digits=3),
    }
    for quantity, text in values.items():
        key = f"{name}/{slug(label)}/{quantity}"
        if not re.fullmatch(r"[a-z0-9./-]+", key):
            raise ValueError(f"{key!r} is no value key: name figures in lowercase letters, digits, . and -")
        if key in VALUES:  # two groups whose labels give the same slug, or a figure written twice
            raise ValueError(f"the value {key} is written twice")
        if text is not None:
            VALUES[key] = tex(text)


def fitted_legend(fig, handles):
    """A legend above the panels with as many columns as fit in the width of the figure, measured, not guessed."""
    renderer = fig.canvas.get_renderer()
    for ncol in range(len(handles), 0, -1):
        legend = fig.legend(handles=handles, loc="outside upper center", ncol=ncol)
        if legend.get_window_extent(renderer).width <= fig.bbox.width or ncol == 1:
            return legend
        legend.remove()


def ablation(name, groups, results=RESULTS, out=FIGURES):
    """Ablation table: best validation accuracy and train-validation gap at the best epoch, mean ± SD over seeds,
    and the difference of the mean validation accuracy to the first group, to two decimals, so that its margin to
    the 1.3-point threshold of the selection rules can be read. The first group is the reference: the final
    configuration of an ablation, the larger model of a size rule (which may be the one the rule rejects), so the
    header names the first row, not the final."""
    header = ["Configuration", "Runs", "Val. accuracy (%)", "Gap at best (points)", "Difference to first row (points)"]
    rows, means = [], []
    for label, runs in read_groups(groups, results):
        accuracy = mean_std([metric(run, "best_val_acc") for run in runs])
        gap = mean_std([metric(run, "gap_at_best") for run in runs])
        means.append(accuracy[0])
        difference = "" if len(means) == 1 else f"{100 * (accuracy[0] - means[0]):+.2f}"
        rows.append([label, str(len(runs)), mean_cell(*accuracy), mean_cell(*gap), difference])
    return write_table(name, header, rows, out)


def trials(name, groups, results=RESULTS, out=FIGURES):
    """Joint table of the random searches of several models, one group of trials per model: trial N draws the same
    learning rate and weight decay in every model (train.py seeds it with random.Random(N)), so there is one row per
    trial number with lr and wd from config.json, which must agree across the models, their product, and the best
    validation accuracy of each model. Each model's chosen trial, the highest best validation accuracy among the
    trials that trained, is marked with *; the value of that cell in values.tex is the number alone. A trial
    that diverged or collapsed shows "did not train"."""
    groups = read_groups(groups, results)
    header = ["Trial", "lr", "wd", "lr × wd", *[f"{label} (%)" for label, _ in groups]]
    by_trial = {}  # "t8" (of S3-t8) -> {label: run}
    for label, runs in groups:
        for run in runs:
            trial = run["run_id"].rsplit("-", 1)[1]
            if label in by_trial.setdefault(trial, {}):
                raise ValueError(f"{label!r} has two runs of trial {trial}")
            by_trial[trial][label] = run
    trained = {run["run_id"]: not run["metrics"]["diverged"] and not collapsed(run["history"])
               for _, runs in groups for run in runs}
    chosen = {max((run for run in runs if trained[run["run_id"]]), key=lambda run: metric(run, "best_val_acc"),
                  default={"run_id": None})["run_id"] for _, runs in groups}
    rows, numbers = [], {}
    for trial in sorted(by_trial, key=lambda trial: int(re.sub(r"\D", "", trial) or 0)):
        runs = [by_trial[trial].get(label) for label, _ in groups]
        settings = {(run["config"]["lr"], run["config"]["weight_decay"]) for run in runs if run}
        if None in runs or len(settings) > 1:
            raise ValueError(f"trial {trial} needs one run per model with the same lr and wd, as random.Random(N) "
                             f"draws them: {sorted(run['run_id'] for run in runs if run)} differ or are missing")
        (lr, wd), = settings
        row = [trial, f"{lr:#.3g}", power(wd), power(lr * wd)]
        for run, column in zip(runs, header[4:]):
            if not trained[run["run_id"]]:
                row.append("did not train")
                continue
            number = mean_cell(metric(run, "best_val_acc"), None)
            numbers[f"{name}/{slug(trial)}/{slug(column)}"] = number
            row.append(number + ("*" if run["run_id"] in chosen else ""))
        rows.append(row)
    markdown = write_table(name, header, rows, out)
    VALUES.update(numbers)  # the * marks the table cell, not the number the text quotes
    return markdown


def power(value):
    """A small number as '4.2e-3', two significant digits, for the Markdown tables (tex() sets it as a power of ten);
    0 as '0'."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return "0" if value == 0 else f"{mantissa}e{int(exponent)}"


def welch(name, groups, metric_names=("best_val_acc",), results=RESULTS, out=FIGURES):
    """Welch's t-test (unequal variances, two-sided) between two groups of runs, as a table; returns t, df, p.
    metric_names holds one metric for both groups, or one per group, such as test.mirror.mean_class_accuracy
    against test.plain.mean_class_accuracy: each final model in the variant chosen on validation."""
    if len(groups) != 2:
        raise ValueError("the Welch t-test compares exactly two groups")
    if len(metric_names) not in (1, 2):
        raise ValueError("give one metric for both groups or one per group")
    metric_a, metric_b = metric_names if len(metric_names) == 2 else metric_names * 2
    split_a, _, key = metric_a.rpartition(".")
    split_b, _, key_b = metric_b.rpartition(".")
    # only the variant may differ: the same key of the same split (test.mirror.x against test.plain.x)
    if key_b != key or split_a.partition(".")[0] != split_b.partition(".")[0]:
        raise ValueError(f"{metric_a} and {metric_b} are different quantities; compare a metric with itself")
    (label_a, runs_a), (label_b, runs_b) = read_groups(groups, results)
    if len(runs_a) < 2 or len(runs_b) < 2:
        raise ValueError("the Welch t-test needs at least two runs per group, for their variance")
    shared = {run["run_id"] for run in runs_a} & {run["run_id"] for run in runs_b}
    if shared:
        raise ValueError(f"the two groups share runs: {sorted(shared)}")
    a, b = [metric(run, metric_a) for run in runs_a], [metric(run, metric_b) for run in runs_b]
    if statistics.variance(a) == statistics.variance(b) == 0:
        raise ValueError(f"the Welch t-test is undefined: {key} is the same in every run of each group")
    test = stats.ttest_ind(a, b, equal_var=False)
    result = {"t": float(test.statistic), "df": float(test.df), "p": float(test.pvalue)}
    unit, scale, digits = UNITS.get(key, ("", 1, 3))
    header = ["Group", "Runs", f"Mean ± SD{unit}", "t", "df", "p"]  # the metrics are in the command, not the table
    # p cut, not rounded, after four decimals: a p below 0.05 never shows as 0.0500, so the text reads it right
    p = "< 0.001" if result["p"] < 0.001 else f"{Decimal(result['p']).quantize(Decimal('0.0001'), ROUND_DOWN)}"
    rows = [[label_a, str(len(a)), mean_cell(*mean_std(a), scale, digits), f"{result['t']:.2f}", f"{result['df']:.1f}",
             p],
            [label_b, str(len(b)), mean_cell(*mean_std(b), scale, digits), "", "", ""]]
    write_table(name, header, rows, out)
    # the difference of the means, first group minus second, from the unrounded values: a value for the text, not a
    # column, so that the table fits one column; in points for a percentage, to two decimals as the ablation tables
    result["difference"] = statistics.mean(a) - statistics.mean(b)
    VALUES[f"{name}/difference"] = tex(f"{scale * result['difference']:+.{max(digits, 2)}f}")
    return result


def results_table(name, groups, split="val", results=RESULTS, out=FIGURES):
    """Accuracy, mean per-class accuracy and macro-F1 of eval_<split>.json, mean ± SD over the runs of each group,
    one row per group and variant (plain, and mirror for the mirror-image test-time averaging); the number of runs
    goes into the caption, so that the table fits one column."""
    header = ["Model", "Accuracy (%)", "Mean class acc. (%)", "Macro-F1 (%)"]
    rows = []
    for label, runs in read_groups(groups, results):
        for variant in ("plain", "mirror"):
            cells = [mean_cell(*mean_std([metric(run, f"{split}.{variant}.{key}") for run in runs]))
                     for key in ("accuracy", "mean_class_accuracy", "macro_f1")]
            rows.append([f"{label}, {variant}", *cells])
    return write_table(name, header, rows, out)


def baselines(name, groups, variants, results=RESULTS, out=FIGURES):
    """The pretrained baselines of the MAMe paper as published, then our groups trained from scratch: the mean
    per-class test accuracy, mean ± SD over the runs of each group in its variant (one per group, the headline
    variant of each final), named in the row. A description, not a test: the paper gives one number per model.
    Also writes the values <name>/<row>/minus-<baseline> and <name>/<row>/standard-error of each group."""
    if len(variants) != len(groups):
        raise ValueError(f"give one --variant per group: {len(groups)} groups, {len(variants)} variants")
    header = ["Model", "Training", "Mean class acc. (%)"]
    rows = [[model, "ImageNet-pretrained", f"{accuracy:.2f}"] for model, accuracy in PAPER_BASELINES.items()]
    distances = {}
    for (label, runs), variant in zip(read_groups(groups, results), variants):
        values = [metric(run, f"test.{variant}.mean_class_accuracy") for run in runs]
        # to 2 decimals, the precision the paper publishes, so that the two can be read side by side
        rows.append([f"{label}, {variant}", "from scratch", mean_cell(*mean_std(values), digits=2)])
        # values for the text, in points to 2 decimals: the mean minus each published value, and the sampling noise
        # of one such number, the standard error of one run's mean per-class accuracy on this test split (binomial
        # in each class, from its recall and size), the mean over the runs
        row = slug(rows[-1][0])
        for model, accuracy in PAPER_BASELINES.items():
            distances[f"{name}/{row}/minus-{slug(model)}"] = f"{100 * statistics.mean(values) - accuracy:+.2f}"
        errors = []
        for run in runs:
            counts = metric(run, f"test.{variant}.confusion")
            recalls = [(class_row[i] / sum(class_row), sum(class_row)) for i, class_row in enumerate(counts)]
            errors.append(math.sqrt(sum(r * (1 - r) / size for r, size in recalls)) / len(recalls))
        distances[f"{name}/{row}/standard-error"] = f"{100 * statistics.mean(errors):.2f}"
    markdown = write_table(name, header, rows, out, align="llr")
    VALUES.update({key: tex(text) for key, text in distances.items()})  # after the table, which owns its name
    return markdown


def timing(name, groups, results=RESULTS):
    """The compute of each group on the hardware it ran on, as values <name>/<group>/<quantity> for the report:
    the median epoch time over all epochs of its runs (history.csv; the median, so that the cuDNN autotuning
    of epoch 1 does not count) and the mean training time per run (train_seconds of metrics.json).
    Returns {label: (seconds per epoch, seconds per run)}."""
    times = {}
    for label, runs in read_groups(groups, results):
        epoch = statistics.median(row["seconds"] for run in runs for row in run["history"])
        per_run = statistics.mean(run["metrics"]["train_seconds"] for run in runs)
        times[label] = epoch, per_run
        for quantity, text in (("seconds-per-epoch", f"{epoch:.1f}"), ("minutes-per-run", f"{per_run / 60:.1f}")):
            key = f"{name}/{slug(label)}/{quantity}"
            if not re.fullmatch(r"[a-z0-9./-]+", key):
                raise ValueError(f"{key!r} is no value key: name tables in lowercase letters, digits, . and -")
            if key in VALUES:  # two groups whose labels give the same slug
                raise ValueError(f"the value {key} is written twice")
            VALUES[key] = tex(text)
    return times


def summed_confusion(runs, split, variant):
    """The class names and the confusion counts of eval_<split>.json summed over the runs, as in the records:
    one row per true class, one column per predicted class."""
    names, total = None, None
    for run in runs:
        if split not in run["eval"]:
            raise FileNotFoundError(f"{run['run_id']} has no eval_{split}.json")
        evaluation = run["eval"][split]
        if names is not None and evaluation["class_names"] != names:
            raise ValueError(f"{run['run_id']} lists other classes than {runs[0]['run_id']}")
        names, counts = evaluation["class_names"], evaluation[variant]["confusion"]
        total = counts if total is None else [[x + y for x, y in zip(row, add)] for row, add in zip(total, counts)]
    return names, total


def confusion(name, patterns, split="val", variant="plain", results=RESULTS, out=FIGURES):
    """The confusion matrix of the summed counts of the runs (one run or the seeds of a model) in the order of
    CLASS_GROUPS, each row divided by its class's images (the test set is unbalanced), so the diagonal is the
    per-class recall. The colour scale is the square root of the fraction, so that confusions of a few percent stay
    visible. Also writes the tables <name>-top, the 10 largest off-diagonal counts, <name>-groups, per class
    group the mean recall of its classes and the share of its errors predicted inside the group, and <name>-recall,
    the recall of each class (the diagonal) with its group.
    Returns the class names in that order and the fractions."""
    runs = [read_run(run_id, results) for run_id in expand(patterns, results)]
    names, counts = summed_confusion(runs, split, variant)
    order = [names.index(class_name) for group in CLASS_GROUPS.values() for class_name in group if class_name in names]
    if len(order) != len(names):
        raise ValueError(f"the classes of CLASS_GROUPS are not those of the records: {sorted(names)}")
    names = [names[i] for i in order]
    counts = [[counts[i][j] for j in order] for i in order]
    images = [max(sum(row), 1) for row in counts]  # a class without images: fractions of 0
    fractions = [[count / n for count in row] for row, n in zip(counts, images)]

    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 5.6), layout="constrained")
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    image = ax.imshow(fractions, cmap=blues, norm=PowerNorm(0.5, vmin=0, vmax=1), aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel=f"Predicted class ({variant})", ylabel="True class")
    ax.grid(False)
    ax.tick_params(length=0)
    sizes = [len(group) for group in CLASS_GROUPS.values()]
    ends = [sum(sizes[:i + 1]) for i in range(len(sizes))]
    for end in ends[:-1]:  # a line between two class groups
        ax.axhline(end - 0.5, color=SECONDARY, linewidth=0.6)
        ax.axvline(end - 0.5, color=SECONDARY, linewidth=0.6)
    groups_axis = ax.secondary_yaxis("right")  # the group names to the right of their rows
    groups_axis.set_yticks([end - size / 2 - 0.5 for end, size in zip(ends, sizes)], list(CLASS_GROUPS))
    groups_axis.tick_params(length=0)
    groups_axis.spines["right"].set_visible(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Fraction of the true class (square-root scale)")
    save(fig, name, out)

    # ties broken by the order of class_names in the records, true class first
    cells = sorted((-counts[i][j], order[i], order[j], i, j) for i in range(len(names)) for j in range(len(names))
                   if i != j)
    top = [[names[i], names[j], str(-count), f"{100 * -count / images[i]:.1f}"] for count, _, _, i, j in cells[:10]]
    # the variant in the first header, as every table that shows a final in plain or both variants
    header = [f"True class ({variant})", "Predicted class", "Images", "Share (%)"]
    write_table(f"{name}-top", header, top, out, align="llrr",
                keys=[str(rank) for rank in range(1, len(top) + 1)])  # rows named by rank: a class can occur twice
    rows, start = [], 0
    for group, size in zip(CLASS_GROUPS, sizes):
        members = range(start, start + size)
        start += size
        recall = statistics.mean(fractions[i][i] for i in members)
        errors = sum(sum(counts[i]) - counts[i][i] for i in members)
        inside = sum(counts[i][j] for i in members for j in members if i != j)
        share = f"{100 * inside / errors:.1f}" if errors else ""
        rows.append([group, str(size), f"{100 * recall:.1f}", share])
    write_table(f"{name}-groups", [f"Class group ({variant})", "Classes", "Mean recall (%)", "In-group errors (%)"],
                rows, out)
    group_of = {class_name: group for group, members in CLASS_GROUPS.items() for class_name in members}
    write_table(f"{name}-recall", [f"Class ({variant})", "Group", "Recall (%)"],
                [[class_name, group_of[class_name], f"{100 * fractions[i][i]:.1f}"] for i, class_name in enumerate(names)],
                out, align="llr")
    return names, fractions


def layer_sizes(network):
    """The side of the feature maps after each layer of a sequential network for one 256 x 256 image (None if flat)."""
    x, sizes = torch.zeros(1, 3, 256, 256), []
    with torch.no_grad():
        for layer in network.eval():
            x = layer(x)
            sizes.append(x.shape[-1] if x.dim() == 4 else None)
    return sizes


def standard_rows(network):
    """Of the standard CNN built at w = 1: a (label, feature-map size, downsampling below) row per block, the head."""
    sizes, body, head, convs = layer_sizes(network), [], [], []
    for i, layer in enumerate(network):
        if isinstance(layer, nn.Conv2d):
            convs.append(layer)
        elif isinstance(layer, nn.MaxPool2d):  # a block ends with its pooling, at the size of its convolutions
            kernel, channels = convs[-1].kernel_size[0], convs[-1].out_channels
            body.append((f"{len(convs)}× conv {kernel}×{kernel}, {channels}w", sizes[i - 1], "max-pool"))
            convs = []
        elif isinstance(layer, nn.Flatten):
            head.append(f"flatten, {sizes[i - 1]}×{sizes[i - 1]}×{channels}w")
        elif isinstance(layer, nn.Linear):
            hidden = any(isinstance(later, nn.Dropout) for later in network[i + 1:i + 3])
            head.append(f"FC {layer.out_features}w, dropout" if hidden else f"FC {layer.out_features}")
    return body, head


def residual_rows(network):
    """Of the residual CNN built at k = 1: a (label, feature-map size, downsampling below) row for the stem and for
    each stage, the head. A stage starts after the stem and wherever a block changes the stride or the width."""
    sizes, body, head = layer_sizes(network), [], []
    for i, layer in enumerate(network):
        if isinstance(layer, nn.Conv2d):
            kernel = layer.kernel_size[0]
            body.append({"label": f"conv {kernel}×{kernel}, {layer.out_channels}k", "size": sizes[i], "below": None})
        elif isinstance(layer, nn.MaxPool2d):
            body[-1]["below"] = "max-pool"
        elif isinstance(layer, models.BasicBlock):
            first = layer.branch[0]
            stride = first.stride[0]
            if "blocks" not in body[-1] or stride != 1 or first.in_channels != first.out_channels:
                if stride != 1:
                    body[-1]["below"] = f"stride {stride}"
                body.append({"blocks": 0, "below": None})
            body[-1]["blocks"] += 1
            body[-1]["size"] = sizes[i]  # a stage runs at the size of its output
            body[-1]["label"] = f"{body[-1]['blocks']} basic blocks, {first.out_channels}k"
        elif isinstance(layer, nn.AdaptiveAvgPool2d):
            head.append("global average pool")
        elif isinstance(layer, nn.Linear):
            head.append(f"FC {layer.out_features}")
    return [(row["label"], row["size"], row["below"]) for row in body], head


def architecture(name, out=FIGURES):
    """The two networks side by side, one row per feature-map size, and the basic block of the residual CNN.

    Everything is read from models.py: the networks are built at w = k = 1, where each channel count is its base
    width (32w, 64k), and one 256 x 256 image passes through them to measure the size of the feature maps of each row;
    the basic block is drawn from the layers of a BasicBlock with squeeze-and-excitation and a projection.
    """
    network = models.build_model("residual", 1, se=True)
    standard, standard_head = standard_rows(models.build_model("standard", 1, dropout=0.5))
    residual, residual_head = residual_rows(network)
    if [row[1] for row in standard] != [row[1] for row in residual]:
        raise ValueError("the rows of the two networks no longer have the same feature-map sizes; redraw the diagram")
    # Coordinates in TeX points, y downwards; a row is a box of 12 pt and a gap of 11 pt for its arrow and its label.
    width, pitch, box_height = 252, 23, 12
    columns = {"standard": (28, 130), "residual": (144, 248)}
    rows = 1 + len(standard) + len(standard_head)  # the input, the body, the head of the longer head
    inset = 12 + pitch * (rows - 1) + box_height + 12  # top of the basic block
    height = inset + 50
    fig = plt.figure(figsize=(width / 72.27, height / 72.27))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    conv_style, plain_style, se_style = ("#dce8f8", COLOURS[0]), ("#f2f1ec", SECONDARY), ("#fbe3d8", COLOURS[1])

    def box(left, right, top, label, style, box_h=box_height):
        ax.add_patch(FancyBboxPatch((left, top), right - left, box_h, boxstyle="round,pad=0,rounding_size=2",
                                    facecolor=style[0], edgecolor=style[1], linewidth=0.6))
        ax.text((left + right) / 2, top + box_h / 2, label, ha="center", va="center", linespacing=1.0)

    def arrow(start, end, label=None):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 0.6,
                                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5})
        if label:
            ax.text(start[0] + 3, (start[1] + end[1]) / 2, label, va="center", color=SECONDARY)

    def top(row):
        return 12 + pitch * row

    ax.text(sum(columns["standard"]) / 2, 5, "Standard CNN, width w", ha="center", va="center", weight="bold")
    ax.text(sum(columns["residual"]) / 2, 5, "Residual CNN, width k", ha="center", va="center", weight="bold")
    box(columns["standard"][0], columns["residual"][1], top(0), "input image, 3×256×256", plain_style)
    for (left, right), body, head in ((columns["standard"], standard, standard_head),
                                      (columns["residual"], residual, residual_head)):
        centre = (left + right) / 2
        arrow((centre, top(0) + box_height), (centre, top(1)))
        for row, (label, _, below) in enumerate(body, start=1):
            box(left, right, top(row), label, conv_style)
            arrow((centre, top(row) + box_height), (centre, top(row + 1)), below)
        # the head starts below the body and ends in the last row, so that both outputs line up
        head_rows = list(range(len(body) + 1, len(body) + len(head))) + [rows - 1]
        for row, label in zip(head_rows, head):
            box(left, right, top(row), label, plain_style)
        for upper, lower in zip(head_rows, head_rows[1:]):
            arrow((centre, top(upper) + box_height), (centre, top(lower)))
    for row, (_, size, _) in enumerate(standard, start=1):
        ax.text(12, top(row) + box_height / 2, f"{size}²", ha="center", va="center", color=SECONDARY)

    # The basic block: its branch, one box per convolution with its batch norm and ReLU, and SE; then the addition of
    # the shortcut and the ReLU that BasicBlock.forward applies after it.
    blocks = [layer for layer in network if isinstance(layer, models.BasicBlock)]
    parts = []
    for layer in blocks[0].branch:
        if isinstance(layer, nn.Conv2d):
            parts.append([f"conv {layer.kernel_size[0]}×{layer.kernel_size[0]}", []])
        elif isinstance(layer, (nn.BatchNorm2d, nn.ReLU)):
            parts[-1][1].append("BN" if isinstance(layer, nn.BatchNorm2d) else "ReLU")
        elif isinstance(layer, models.SqueezeExcitation):
            parts.append(["SE", None])
    projection = next(block.projection for block in blocks if isinstance(block.projection, nn.Sequential))
    kernel = projection[0].kernel_size[0]
    projection_label = f"{kernel}×{kernel} conv" + (" and BN" if isinstance(projection[-1], nn.BatchNorm2d) else "")
    ax.text(4, inset + 4, "Basic block of the residual CNN", va="center", weight="bold")
    shortcut, line, split, left = inset + 20, inset + 38, 16, 24
    ax.text(5, line, "x", ha="center", va="center", style="italic")
    arrow((10, line), (left, line))
    for label, details in parts:
        right = left + (46 if details is not None else 22)
        box(left, right, line - 10, label + ("\n" + ", ".join(details) if details else ""),
            conv_style if details is not None else se_style, box_h=20)
        left = right + 10
        arrow((right, line), (left, line))
    add = left + 5
    ax.add_patch(Circle((add, line), 5, facecolor="white", edgecolor=SECONDARY, linewidth=0.6))
    ax.text(add, line, "+", ha="center", va="center")
    box(add + 15, add + 43, line - 6, "ReLU", plain_style)
    arrow((add + 5, line), (add + 15, line))
    arrow((add + 43, line), (add + 61, line))
    ax.plot([split, split, add], [line, shortcut, shortcut], color=SECONDARY, linewidth=0.6)
    arrow((add, shortcut), (add, line - 5))
    ax.text((split + add) / 2, shortcut - 2, f"identity, or {projection_label}", ha="center", va="bottom",
            color=SECONDARY)
    save(fig, name, out)


def save(fig, name, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # metadata without a date, so the same records always give the same file
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def cell(value, digits=4):
    """A value of a record as a table cell: floats with a few significant digits, null as an empty cell."""
    return "" if value is None else f"{value:.{digits}g}" if isinstance(value, float) else str(value)


def index(results=RESULTS):
    """One Markdown row per run record, finished or not, with its main settings and results."""
    header = ["run", "model", "width", "aug", "dropout", "se", "shortcuts", "bn", "epochs", "batch", "lr", "wd",
              "best epoch", "best val", "gap", "last val", "val mirror", "params", "diverged", "collapsed", "state"]
    rows = []
    for run_dir in sorted(path for path in Path(results).iterdir() if (path / "config.json").is_file()):
        config = read_json(run_dir / "config.json")
        finished = (run_dir / "metrics.json").is_file()
        m = read_json(run_dir / "metrics.json") if finished else {}
        val = run_dir / "eval_val.json"
        mirror = read_json(val)["mirror"]["accuracy"] if val.is_file() else None
        history = read_history(run_dir) if (run_dir / "history.csv").is_file() else []
        rows.append([run_dir.name, config["model"], cell(config["width"]), cell(config["augment"]),
                     cell(config["dropout"]), cell(config["se"]), cell(config["shortcuts"]), cell(config["batch_norm"]),
                     cell(config["epochs"]), cell(config["batch_size"]), cell(config["lr"], 3),
                     cell(config["weight_decay"], 3),
                     cell(m.get("best_epoch")), cell(m.get("best_val_acc")), cell(m.get("gap_at_best")),
                     cell(m.get("last_val_acc")), cell(mirror), cell(m.get("n_params")), cell(m.get("diverged")),
                     cell(collapsed(history)), "finished" if finished else "unfinished"])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


# What `python figures.py report` makes for the report, one command line per entry, written as on the shell; add or
# remove entries here. Each entry makes a figure or table the report includes or values it quotes with \val; a curves
# entry whose figure the report leaves out is there for its values (parameters, epochs, accuracies of the text).
# Test numbers only once the final models were fixed.
REPORT = [
    # The two networks, drawn from models.py
    ["architecture", "architecture"],
    # Underfitting and overfitting
    ["curves", "standard-memorizes", "S1, w = 1/8=S1", "S2, w = 1=S2"],
    ["curves", "residual-memorizes", "R1, k = 1/8=R1", "R2, k = 2=R2"],
    # Refinement: search, capacity check, the candidates and their size rule
    ["curves", "residual-search", "R3-t6, chosen trial=R3-t6", "R2, no regularization=R2"],
    ["curves", "residual-capacity", "R4, k = 1=R4", "R3-t6, k = 2=R3-t6"],
    ["curves", "standard-candidates", "S5-w1, w = 1=S5-w1-s*", "S5-w0.5, w = 0.5=S5-w0.5-s*"],
    ["curves", "residual-candidates", "R5-k2, k = 2=R5-k2-s*", "R5-k1, k = 1=R5-k1-s*"],
    ["ablation", "standard-rule", "S5-w1, w = 1=S5-w1-s*", "S5-w0.5, w = 0.5=S5-w0.5-s*"],
    ["ablation", "residual-rule", "R5-k2, k = 2=R5-k2-s*", "R5-k1, k = 1=R5-k1-s*"],
    ["trials", "search-trials", "Standard=S3-t1,S3-t2,S3-t3,S3-t4,S3-t5,S3-t6,S3-t7,S3-t8",
     "Residual=R3-t1,R3-t2,R3-t3,R3-t4,R3-t5,R3-t6,R3-t7,R3-t8"],
    ["curves", "standard-steps", "Underfitting, S1-w0.03125-aug=S1-w0.03125-aug", "Overfitting, S2=S2",
     "Search, S3-t8=S3-t8", "Final, S5-w0.5=S5-w0.5-s*", "--wide"],
    ["curves", "residual-steps", "Underfitting, R1-k0.03125=R1-k0.03125", "Overfitting, R2=R2",
     "Search, R3-t6=R3-t6", "Final, R5-k2=R5-k2-s*", "--wide"],
    # Ablations
    ["ablation", "standard-ablations", "S5-w0.5, final=S5-w0.5-s*", "No augmentation=S6-noaug-s*",
     "No dropout=S6-nodrop-s*", "No weight decay=S6-nowd-s*", "No batch normalization=S6-nobn-s*"],
    ["ablation", "residual-ablations", "R5-k2, final=R5-k2-s*", "No augmentation=R6-noaug-s*",
     "No weight decay=R6-nowd-s*", "No squeeze-and-excitation=R6-nose-s*", "No shortcuts=R6-noshort-s*",
     "No batch normalization, 3 seeds=R6-nobn-s*", "No batch normalization, seeds 1 and 2=R6-nobn-s1,R6-nobn-s2"],
    ["curves", "residual-ablations-regularization", "R5-k2, final=R5-k2-s*", "No augmentation=R6-noaug-s*",
     "No weight decay=R6-nowd-s*"],
    ["curves", "residual-ablations-architecture", "R5-k2, final=R5-k2-s*", "No squeeze-and-excitation=R6-nose-s*",
     "No shortcuts=R6-noshort-s*", "No batch normalization=R6-nobn-s*", "--wide"],
    ["curves", "residual-shortcuts", "R5-k2, with shortcuts=R5-k2-s*", "R6-noshort, without shortcuts=R6-noshort-s*",
     "--train-loss-only"],
    # Batch-size check of the finals after the test evaluation, validation only: the change of each final at 64 and
    # 256 against 128, and the lead of the residual over the standard final at each size
    ["ablation", "standard-batch-size", "S5-w0.5, batch 128=S5-w0.5-s*", "S7-b64, batch 64=S7-b64-s*",
     "S7-b256, batch 256=S7-b256-s*"],
    ["ablation", "residual-batch-size", "R5-k2, batch 128=R5-k2-s*", "R7-b64, batch 64=R7-b64-s*",
     "R7-b256, batch 256=R7-b256-s*"],
    ["ablation", "batch-lead-128", "S5-w0.5=S5-w0.5-s*", "R5-k2=R5-k2-s*"],
    ["ablation", "batch-lead-64", "S7-b64=S7-b64-s*", "R7-b64=R7-b64-s*"],
    ["ablation", "batch-lead-256", "S7-b256=S7-b256-s*", "R7-b256=R7-b256-s*"],
    # On validation: the per-class recall of the final and of its ablation without squeeze-and-excitation
    ["confusion", "val-confusion-r5-k2", "R5-k2-s*", "--split", "val", "--variant", "plain"],
    ["confusion", "val-confusion-r6-nose", "R6-nose-s*", "--split", "val", "--variant", "plain"],
    # Validation results of the four candidates, where the headline variant of each final was chosen
    ["results", "val-results", "S5-w1=S5-w1-s*", "S5-w0.5=S5-w0.5-s*", "R5-k2=R5-k2-s*", "R5-k1=R5-k1-s*",
     "--split", "val"],
    # Test results of the four candidates, seeds 1 to 3, and the Welch tests fixed before the test evaluation
    ["results", "test-results", "S5-w1=S5-w1-s*", "S5-w0.5=S5-w0.5-s*", "R5-k2=R5-k2-s*", "R5-k1=R5-k1-s*",
     "--split", "test"],
    ["welch", "welch-finals", "S5-w0.5, mirror=S5-w0.5-s*", "R5-k2, plain=R5-k2-s*",
     "--metric", "test.mirror.mean_class_accuracy", "--metric", "test.plain.mean_class_accuracy"],
    ["welch", "welch-11m", "S5-w1, plain=S5-w1-s*", "R5-k2, plain=R5-k2-s*",
     "--metric", "test.plain.mean_class_accuracy"],
    ["welch", "welch-2.8m", "S5-w0.5, plain=S5-w0.5-s*", "R5-k1, plain=R5-k1-s*",
     "--metric", "test.plain.mean_class_accuracy"],
    ["welch", "welch-quarter-size", "R5-k1, plain=R5-k1-s*", "S5-w1, plain=S5-w1-s*", "--metric", "test.plain.mean_class_accuracy"],
    # The finals in their headline variants next to the pretrained baselines of the MAMe paper
    ["baselines", "baselines", "S5-w0.5=S5-w0.5-s*", "R5-k2=R5-k2-s*", "--variant", "mirror", "--variant", "plain"],
    # Time per epoch and per run of the finals on the GPU of their runs, for the setup chapter
    ["timing", "timing", "Standard CNN=S5-w0.5-s*", "Residual CNN=R5-k2-s*"],
    ["timing", "bench", "Standard CNN=S0-bench", "Residual CNN=R0-bench"],  # the epoch timed before the study
    # Error analysis of the finals in their headline variants, the sum over their three seeds
    ["confusion", "confusion-standard", "S5-w0.5-s*", "--split", "test", "--variant", "mirror"],
    ["confusion", "confusion-residual", "R5-k2-s*", "--split", "test", "--variant", "plain"],
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS, help="directory of the run records, as in train.py")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES, help="directory of the figures and tables")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="print one row per run record")
    commands.add_parser("report", help="make everything in REPORT, and values.tex")
    for command in ("curves", "ablation", "results", "welch", "baselines", "trials", "timing"):
        sub = commands.add_parser(command)
        sub.add_argument("name", help="file name of the output, without extension")
        sub.add_argument("groups", type=parse_group, nargs="+", metavar="LABEL=PATTERN[,PATTERN...]")
        if command == "curves":
            sub.add_argument("--wide", action="store_true", help="the full text width instead of one column")
            sub.add_argument("--train-loss-only", action="store_true", help="one panel with the training loss alone")
        if command == "results":
            sub.add_argument("--split", choices=["val", "test"], default="val")
        if command == "welch":
            sub.add_argument("--metric", action="append", help="a key of metrics.json or SPLIT.VARIANT.KEY of "
                             "eval_*.json (default: best_val_acc); give it twice for one metric per group")
        if command == "baselines":
            sub.add_argument("--variant", action="append", choices=["plain", "mirror"], required=True,
                             help="the test variant of each group, once per group in their order")
    sub = commands.add_parser("architecture", help="draw both networks from models.py")
    sub.add_argument("name", help="file name of the output, without extension")
    sub = commands.add_parser("confusion")
    sub.add_argument("name", help="file name of the output, without extension")
    sub.add_argument("patterns", nargs="+", metavar="PATTERN", help="the runs whose counts are summed")
    sub.add_argument("--split", choices=["val", "test"], default="val")
    sub.add_argument("--variant", choices=["plain", "mirror"], default="plain")
    return parser.parse_args(argv)


def run(args, echo=True):
    """Run one command; echo prints its table or result."""
    if args.command == "index":
        print(index(args.out_dir), end="")
    elif args.command == "report":
        (Path(args.figures_dir) / "values.tex").unlink(missing_ok=True)  # a failed run leaves no stale values
        VALUES.clear()
        for command in REPORT:
            try:
                run(parse_args(["--out-dir", str(args.out_dir), "--figures-dir", str(args.figures_dir), *command]),
                    echo=False)
            except (FileNotFoundError, ValueError) as error:
                raise type(error)(f"{command[0]} {command[1]}: {error}") from None
        write_values(args.figures_dir)
        print(f"{len(REPORT)} commands run and {len(VALUES)} values written to {args.figures_dir}")
    elif args.command == "architecture":
        architecture(args.name, args.figures_dir)
    elif args.command == "curves":
        curves(args.name, args.groups, args.out_dir, args.figures_dir, args.wide, args.train_loss_only)
    elif args.command in ("ablation", "results", "baselines"):
        if args.command == "ablation":
            markdown = ablation(args.name, args.groups, args.out_dir, args.figures_dir)
        elif args.command == "results":
            markdown = results_table(args.name, args.groups, args.split, args.out_dir, args.figures_dir)
        else:
            markdown = baselines(args.name, args.groups, args.variant, args.out_dir, args.figures_dir)
        if echo:
            print(markdown, end="")
    elif args.command == "trials":
        markdown = trials(args.name, args.groups, args.out_dir, args.figures_dir)
        if echo:
            print(markdown, end="")
    elif args.command == "timing":
        times = timing(args.name, args.groups, args.out_dir)
        if echo:
            for label, (epoch, per_run) in times.items():
                print(f"{label}: {epoch:.1f} s per epoch (median), {per_run / 60:.1f} min per run (mean)")
    elif args.command == "welch":
        result = welch(args.name, args.groups, args.metric or ["best_val_acc"], args.out_dir, args.figures_dir)
        if echo:
            print(f"difference = {result['difference']:+.4g}, t = {result['t']:.3f}, df = {result['df']:.2f}, "
                  f"p = {result['p']:.4g}")
    else:
        confusion(args.name, args.patterns, args.split, args.variant, args.out_dir, args.figures_dir)


def main(argv=None):
    args = parse_args(argv)
    VALUES.clear()  # each command records its own tables only
    try:
        run(args)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"figures.py: {error}")


if __name__ == "__main__":
    main()
