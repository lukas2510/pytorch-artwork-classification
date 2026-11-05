"""Figures and tables of the report, made from the run records in results/ alone: no images, no GPU (REP-6).

Examples:
  python figures.py index
  python figures.py curves final "Standard CNN=S5-s*" "Residual CNN=R5-s*"
  python figures.py ablation standard-ablations "Final=S5-s*" "No augmentation=S6-noaug-s*" "No dropout=S6-nodrop-s*"
  python figures.py confusion S5-s0 --split test
  python figures.py welch final-models "Standard CNN=S5-s*" "Residual CNN=R5-s*"
A group is LABEL=PATTERN[,PATTERN...], where a pattern is a run ID or a glob such as S6-noaug-s*;
a pattern that matches no finished run stops the script, so a missing run never goes unnoticed.
Figures are vector PDFs sized for a printed page; tables are written as Markdown and LaTeX. All go to figures/.
"""

import argparse
import csv
import fnmatch
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
# Group colours in a fixed order, chosen to stay apart under colour blindness; the first group is always blue.
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, SECONDARY, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# The full text width of an A4 page with 2.5 cm margins is 16 cm, about 6.3 inches; a figure made at this width
# is printed at its own size, so 8 pt in the file is 8 pt on paper.
TEXT_WIDTH = 6.3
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


def write_table(name, header, rows, out=FIGURES):
    """Write a table as figures/<name>.md and figures/<name>.tex (booktabs), and return the Markdown."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    markdown = "\n".join(lines) + "\n"
    (out / f"{name}.md").write_text(markdown, encoding="utf-8")

    def tex(cell):
        return cell.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace(" ± ", r" $\pm$ ")

    body = [" & ".join(tex(cell) for cell in row) + r" \\" for row in rows]
    latex = "\n".join([
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
        " & ".join(tex(cell) for cell in header) + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
    ]) + "\n"
    (out / f"{name}.tex").write_text(latex, encoding="utf-8")
    return markdown


def curves(name, groups, results=RESULTS, out=FIGURES):
    """Learning curves, loss and accuracy per epoch, training dashed and validation solid, one colour per group.

    A group of several runs (seeds) is drawn as the mean per epoch with a band of ± one standard deviation;
    its runs must have the same epochs. A run that diverged is not part of the mean: it is drawn on its own,
    with a cross at its last finished epoch and "diverged" in its legend entry. A run without a finished epoch
    cannot be drawn and is refused. Returns the per-epoch means and standard deviations it drew.
    """
    if len(groups) > len(COLOURS):
        raise ValueError(f"at most {len(COLOURS)} groups per figure; split it into several")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), layout="constrained")
    drawn = {}
    handles = []
    groups = read_groups(groups, results)
    for _, runs in groups:
        for run in runs:
            if not run["history"]:
                raise ValueError(f"{run['run_id']} has no finished epoch (history.csv is empty), so there is no curve")
    columns = (("loss", 1, axes[0]), ("acc", 100, axes[1]))
    sizes = set()  # the numbers of runs behind a mean ± SD band
    for (label, runs), colour in zip(groups, COLOURS):
        diverged = [run for run in runs if run["metrics"]["diverged"]]
        runs = [run for run in runs if not run["metrics"]["diverged"]]
        if runs:
            epochs = [row["epoch"] for row in runs[0]["history"]]
            for run in runs:
                if [row["epoch"] for row in run["history"]] != epochs:
                    raise ValueError(f"{run['run_id']} and {runs[0]['run_id']} of group {label!r} "
                                     "differ in their epochs")
            marker = "o" if len(epochs) == 1 else None  # a single epoch would be a line of length 0, invisible
            for quantity, scale, ax in columns:
                for phase, style in (("train", "--"), ("val", "-")):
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
        for run in diverged:  # alone, since it has fewer epochs than the others
            last = len(run["history"])
            for quantity, scale, ax in columns:
                for phase, style in (("train", "--"), ("val", "-")):
                    values = [scale * row[f"{phase}_{quantity}"] for row in run["history"]]
                    ax.plot(range(1, last + 1), values, style, color=colour)
                    ax.plot(last, values[-1], "X", color=colour, markersize=5)  # the last epoch before it diverged
            handles.append(Line2D([], [], color=colour, marker="X", linestyle="", markersize=5,
                                  label=f"{label}: {run['run_id']} diverged after epoch {last}"))
    handles += [Line2D([], [], color=SECONDARY, linestyle="--", label="training"),
                Line2D([], [], color=SECONDARY, label="validation")]
    if sizes:  # said once here, not in every label
        handles.append(Patch(color=SECONDARY, alpha=0.2, linewidth=0,
                             label=f"mean ± 1 SD of {' or '.join(map(str, sorted(sizes)))} runs"))
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # no epoch 1.5 on a short run
    if max(len(run["history"]) for _, runs in groups for run in runs) == 1:
        for ax in axes:  # else matplotlib labels the ticks of a zero-width axis 0.945, 0.960, ...
            ax.set(xlim=(0.5, 1.5), xticks=[1])
    fitted_legend(fig, handles)
    save(fig, name, out)
    return drawn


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
    and the difference of the mean validation accuracy to the first group, the final configuration."""
    header = ["Configuration", "Runs", "Val. accuracy (%)", "Gap at best (points)", "Difference to final (points)"]
    rows, means = [], []
    for label, runs in read_groups(groups, results):
        accuracy = mean_std([metric(run, "best_val_acc") for run in runs])
        gap = mean_std([metric(run, "gap_at_best") for run in runs])
        means.append(accuracy[0])
        difference = "" if len(means) == 1 else f"{100 * (accuracy[0] - means[0]):+.1f}"
        rows.append([label, str(len(runs)), mean_cell(*accuracy), mean_cell(*gap), difference])
    return write_table(name, header, rows, out)


def welch(name, groups, metric_name="best_val_acc", results=RESULTS, out=FIGURES):
    """Welch's t-test (unequal variances) of one metric between two groups of runs, as a table; returns t, df, p."""
    if len(groups) != 2:
        raise ValueError("the Welch t-test compares exactly two groups")
    (label_a, runs_a), (label_b, runs_b) = read_groups(groups, results)
    if len(runs_a) < 2 or len(runs_b) < 2:
        raise ValueError("the Welch t-test needs at least two runs per group, for their variance")
    shared = {run["run_id"] for run in runs_a} & {run["run_id"] for run in runs_b}
    if shared:
        raise ValueError(f"the two groups share runs: {sorted(shared)}")
    a, b = [metric(run, metric_name) for run in runs_a], [metric(run, metric_name) for run in runs_b]
    if statistics.variance(a) == statistics.variance(b) == 0:
        raise ValueError(f"the Welch t-test is undefined: {metric_name} is the same in every run of each group")
    test = stats.ttest_ind(a, b, equal_var=False)
    result = {"t": float(test.statistic), "df": float(test.df), "p": float(test.pvalue)}
    key = metric_name.rpartition(".")[2]
    unit, scale, digits = UNITS.get(key, ("", 1, 3))
    header = ["Group", "Runs", f"{metric_name}{unit}", "t", "df", "p"]
    rows = [[label_a, str(len(a)), mean_cell(*mean_std(a), scale, digits), f"{result['t']:.2f}", f"{result['df']:.1f}",
             f"{result['p']:.3g}"],
            [label_b, str(len(b)), mean_cell(*mean_std(b), scale, digits), "", "", ""]]
    write_table(name, header, rows, out)
    return result


def confusion(run_id, split="val", variant="plain", results=RESULTS, out=FIGURES):
    """The confusion matrix of an evaluation, each row divided by its class's images (the test set is unbalanced),
    so the diagonal is the per-class recall; the counts stay in eval_<split>.json.
    The colour scale is the square root of the fraction, so that confusions of a few percent stay visible."""
    run = read_run(run_id, results)
    if split not in run["eval"]:
        raise FileNotFoundError(f"{run_id} has no eval_{split}.json")
    evaluation = run["eval"][split]
    names, counts = evaluation["class_names"], evaluation[variant]["confusion"]
    fractions = [[count / max(sum(row), 1) for count in row] for row in counts]  # a class without images: 0
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 5.6), layout="constrained")
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    image = ax.imshow(fractions, cmap=blues, norm=PowerNorm(0.5, vmin=0, vmax=1))
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.grid(False)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Fraction of the true class (square-root scale)")
    save(fig, f"confusion-{run_id}-{split}-{variant}", out)
    return fractions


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
    """One Markdown row per run record, finished or not, with its main settings and results (wp13-design.md)."""
    header = ["run", "model", "width", "aug", "dropout", "se", "shortcuts", "bn", "epochs", "lr", "wd", "best epoch",
              "best val", "gap", "last val", "val mirror", "params", "diverged", "collapsed", "state"]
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
                     cell(config["epochs"]), cell(config["lr"], 3), cell(config["weight_decay"], 3),
                     cell(m.get("best_epoch")), cell(m.get("best_val_acc")), cell(m.get("gap_at_best")),
                     cell(m.get("last_val_acc")), cell(mirror), cell(m.get("n_params")), cell(m.get("diverged")),
                     cell(collapsed(history)), "finished" if finished else "unfinished"])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS, help="directory of the run records, as in train.py")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES, help="directory of the figures and tables")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="print one row per run record")
    for command in ("curves", "ablation", "welch"):
        sub = commands.add_parser(command)
        sub.add_argument("name", help="file name of the output, without extension")
        sub.add_argument("groups", type=parse_group, nargs="+", metavar="LABEL=PATTERN[,PATTERN...]")
        if command == "welch":
            sub.add_argument("--metric", default="best_val_acc",
                             help="a key of metrics.json or SPLIT.VARIANT.KEY of eval_*.json (default: best_val_acc)")
    sub = commands.add_parser("confusion")
    sub.add_argument("run_id")
    sub.add_argument("--split", choices=["val", "test"], default="val")
    sub.add_argument("--variant", choices=["plain", "mirror"], default="plain")
    args = parser.parse_args(argv)

    try:
        if args.command == "index":
            print(index(args.out_dir), end="")
        elif args.command == "curves":
            curves(args.name, args.groups, args.out_dir, args.figures_dir)
        elif args.command == "ablation":
            print(ablation(args.name, args.groups, args.out_dir, args.figures_dir), end="")
        elif args.command == "welch":
            result = welch(args.name, args.groups, args.metric, args.out_dir, args.figures_dir)
            print(f"t = {result['t']:.3f}, df = {result['df']:.2f}, p = {result['p']:.4g}")
        else:
            confusion(args.run_id, args.split, args.variant, args.out_dir, args.figures_dir)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"figures.py: {error}")


if __name__ == "__main__":
    main()
