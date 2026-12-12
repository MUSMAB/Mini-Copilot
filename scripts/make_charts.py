"""Draw the report's charts from the result files. Writes PNGs to docs/img/.

Run from the repo root (it can be re-run at any time; orders that have not
finished yet are simply left out):
    .venv/bin/python scripts/make_charts.py

Charts:
    ngram_top1_by_n.png      top1 against n: word backoff, word add-k, char backoff
    ngram_top5_by_n.png      top5 against n, same series
    hybrid_weight_sweep.png  top1, top5 and valid against the n-gram weight w
    model_comparison.png     top1, top5 and valid of the best model of each kind

Where the numbers come from (nothing is typed in here):
    word n-gram, backoff and add-k   the two tables in notes.txt section 2.6.
                                     experiments/results/word-*gram_cv.json and
                                     ngram_cv_summary.csv are not used: add-k and
                                     backoff runs overwrote each other, and they
                                     do not match the notes (see docs/report.md).
    char n-gram, backoff             experiments/results/char/char-{n}gram_backoff_cv.json
                                     (the char-*gram_cv.json files directly in
                                     experiments/results/ come from the old, buggy
                                     beam search and are never read)
    AST                              experiments/results/ast_cv.json
    hybrid and filtered hybrid       experiments/results/hybrid_sweep/hybrid_sweep_summary.csv

Every point is a 5-fold CV mean; the bars are one standard deviation across the
5 fold scores (population std, as written by cross_validation.run_cv).
Needs matplotlib (listed in requirements.txt).
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
NOTES = ROOT / "notes.txt"
OUT_DIR = ROOT / "docs" / "img"

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is missing. Install it with: uv pip install --python .venv/bin/python matplotlib")

METRICS = ("top1", "top5", "edit_distance", "valid")

# One colour (and marker) per model, the same in every chart. The six colours
# are the first slots of a colour-blind-checked palette, in an order that keeps
# neighbouring colours apart. Light colours are always backed by a marker, a
# legend entry and a direct label.
MODELS = {
    "word_backoff": {"label": "Word n-gram, backoff", "color": "#2a78d6", "marker": "o", "line": "-"},
    "word_addk": {"label": "Word n-gram, add-k", "color": "#eb6834", "marker": "s", "line": "--"},
    "char": {"label": "Char n-gram, backoff", "color": "#1baf7a", "marker": "^", "line": "-."},
    "ast": {"label": "AST model", "color": "#6250d6", "marker": "D", "line": ":"},
    "hybrid": {"label": "Hybrid (rank fusion)", "color": "#e87ba4", "marker": "o", "line": "-"},
    "filtered": {"label": "Hybrid + syntax filter", "color": "#008300", "marker": "*", "line": "-"},
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#ffffff"


# ---------------------------------------------------------------- reading


def read_notes_table(header: str) -> dict[int, dict[str, tuple[float, float]]]:
    """Parse one 'n  top1  top5  edit distance  valid' table of notes.txt, each cell 'mean ± std'.

    Returns {n: {metric: (mean, std)}}. header is the section title printed above the table.
    """
    text = NOTES.read_text(encoding="utf-8")
    if header not in text:
        sys.exit(f"notes.txt no longer has the table titled '{header}'. Update HEADERS in make_charts.py.")
    cell = r"(\d\.\d+)\s*±\s*(\d\.\d+)"
    row = re.compile(rf"^\s*(\d+)\s+{cell}\s+{cell}\s+{cell}\s+{cell}\s*$")
    rows: dict[int, dict[str, tuple[float, float]]] = {}
    for line in text[text.index(header) :].splitlines()[1:]:
        m = row.match(line)
        if m:
            nums = [float(x) for x in m.groups()[1:]]
            rows[int(m.group(1))] = {metric: (nums[2 * i], nums[2 * i + 1]) for i, metric in enumerate(METRICS)}
        elif rows and not line.strip():
            break
    if len(rows) != 10:
        sys.exit(f"Expected 10 rows (n = 1..10) under '{header}' in notes.txt, found {len(rows)}.")
    return rows


def read_summary(path: Path) -> dict[str, tuple[float, float]]:
    """A cross-validation JSON as {metric: (mean, std)}."""
    data = json.loads(path.read_text())
    return {metric: (data[metric]["mean"], data[metric]["std"]) for metric in METRICS}


def read_char_results() -> dict[int, dict[str, tuple[float, float]]]:
    """Finished char orders from experiments/results/char/. A file that is still being written is skipped."""
    found = {}
    for path in sorted((RESULTS / "char").glob("char-*gram_backoff_cv.json")):
        n = int(re.search(r"char-(\d+)gram", path.name).group(1))
        try:
            found[n] = read_summary(path)
        except (json.JSONDecodeError, KeyError):
            print(f"  skipping {path.name}: not a finished result yet")
    return found


def read_hybrid_sweep() -> list[dict]:
    path = RESULTS / "hybrid_sweep" / "hybrid_sweep_summary.csv"
    if not path.exists():
        sys.exit(f"{path} is missing. It is written by scripts/run_hybrid_sweep.py.")
    with path.open(newline="", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append(
                {
                    "smoothing": r["smoothing"],
                    "weight": float(r["weight"]),
                    "filtered": r["filtered"] == "True",
                    **{m: (float(r[f"{m}_mean"]), float(r[f"{m}_std"])) for m in METRICS},
                }
            )
    return rows


# ---------------------------------------------------------------- drawing helpers


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b8b7b2")
    ax.tick_params(colors=INK_2)


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def plot_by_n(metric: str, word_backoff, word_addk, char, ast, title: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ast_mean, ast_std = ast[metric]
    ax.axhspan(ast_mean - ast_std, ast_mean + ast_std, color=MODELS["ast"]["color"], alpha=0.12, linewidth=0)
    ax.axhline(ast_mean, color=MODELS["ast"]["color"], linestyle=MODELS["ast"]["line"], linewidth=1.6)
    ax.text(0.65, ast_mean + ast_std + 0.004, f"AST {ast_mean:.3f}", color=INK, va="bottom", fontsize=9)

    series = [("word_backoff", word_backoff, -0.07), ("word_addk", word_addk, 0.07), ("char", char, 0.0)]
    end_labels = []  # (x, y, text) for the value written at the right end of each line
    for key, table, shift in series:
        if not table:
            continue
        style = MODELS[key]
        orders = sorted(table)
        label = style["label"]
        if key == "char":
            label += f" (orders finished: {', '.join(map(str, orders))})"
        ax.errorbar(
            [n + shift for n in orders],
            [table[n][metric][0] for n in orders],
            yerr=[table[n][metric][1] for n in orders],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["line"],
            linewidth=1.8,
            markersize=6,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            capsize=2.5,
            elinewidth=1,
            label=label,
        )
        last = orders[-1]
        end_labels.append([last + shift + 0.25, table[last][metric][0], f"{table[last][metric][0]:.3f}"])

    # Values at the line ends can be very close (the char line reaches the add-k line at n = 10), so push
    # neighbouring labels apart until they are at least min_gap apart. The order of the labels is kept.
    if end_labels:
        min_gap = 0.04 * max(y for _, y, _ in end_labels)
        end_labels.sort(key=lambda item: item[1])
        for _ in range(50):
            moved = False
            for lower, upper in zip(end_labels, end_labels[1:]):
                deficit = min_gap - (upper[1] - lower[1])
                if deficit > 1e-9:
                    lower[1] -= deficit / 2
                    upper[1] += deficit / 2
                    moved = True
            if not moved:
                break
        for x, y, text in end_labels:
            ax.text(x, y, text, color=INK, va="center", fontsize=9)

    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.6, 11.0)
    ax.set_ylim(0, None)
    style_axes(ax, title, "n (context length + 1)", ylabel)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.text(0.01, -0.02, "Points are 5-fold CV means; bars are one standard deviation across folds.", fontsize=8, color=INK_2)
    save(fig, name)


def plot_weight_sweep(rows: list[dict]) -> None:
    backoff = sorted((r for r in rows if r["smoothing"] == "backoff" and not r["filtered"]), key=lambda r: r["weight"])
    filtered = [r for r in rows if r["smoothing"] == "backoff" and r["filtered"]]
    weights = [r["weight"] for r in backoff]
    style = MODELS["hybrid"]
    line_styles = {"top1": ("-", "o", "top1"), "top5": ("--", "s", "top5"), "valid": (":", "^", "valid")}

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for x, text, align in ((1 / 3, "w < 1/3:\nAST's first\npick always wins", "right"), (2 / 3, "w > 2/3:\nn-gram's first\npick always wins", "left")):
        ax.axvline(x, color="#b8b7b2", linewidth=1, linestyle=(0, (2, 3)))
        ax.text(x + (0.006 if align == "left" else -0.006), 0.31, text, fontsize=8, color=INK_2, ha=align, va="bottom")
    for metric, (ls, marker, label) in line_styles.items():
        ax.errorbar(
            weights,
            [r[metric][0] for r in backoff],
            yerr=[r[metric][1] for r in backoff],
            color=style["color"],
            linestyle=ls,
            marker=marker,
            linewidth=2,
            markersize=6,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            capsize=2.5,
            elinewidth=1,
            label=f"{style['label']}: {label}",
        )
        ax.text(weights[-1] + 0.012, backoff[-1][metric][0], label, color=INK, va="center", fontsize=9)
    for r in filtered:
        for metric in ("top1", "top5", "valid"):
            ax.errorbar(
                [r["weight"]],
                [r[metric][0]],
                yerr=[r[metric][1]],
                color=MODELS["filtered"]["color"],
                marker="*",
                markersize=15,
                markeredgecolor=INK,
                markeredgewidth=0.6,
                linestyle="none",
                capsize=2.5,
                zorder=5,
                label=f"{MODELS['filtered']['label']} (w={r['weight']:g})" if metric == "top1" else None,
            )
            right = metric == "valid"
            ax.annotate(f"{r[metric][0]:.3f}", (r["weight"], r[metric][0]), textcoords="offset points", xytext=(15, 0) if right else (0, 12), ha="left" if right else "center", va="center", fontsize=9, color=INK)

    ax.set_xticks(weights)
    ax.set_xlim(weights[0] - 0.12, weights[-1] + 0.09)
    ax.set_ylim(0.3, 1.04)
    style_axes(ax, "Hybrid: effect of the n-gram weight w (backoff)", "w = weight of the word 10-gram in the rank fusion (AST gets 1 - w)", "5-fold CV mean")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.text(0.01, -0.24, "Bars are one standard deviation across folds. Valid = 1.000 for the filtered point is guaranteed by the filter.", fontsize=8, color=INK_2)
    save(fig, "hybrid_weight_sweep.png")


def plot_model_comparison(entries: list[tuple[str, str, dict]]) -> None:
    """entries are (model key, label, {metric: (mean, std)}); drawn as grouped bars per metric."""
    shown = ("top1", "top5", "valid")
    fig, ax = plt.subplots(figsize=(10, 5))
    group_width = 0.82
    bar_width = group_width / len(entries)
    for i, (key, label, scores) in enumerate(entries):
        xs = [g - group_width / 2 + bar_width * (i + 0.5) for g in range(len(shown))]
        means = [scores[m][0] for m in shown]
        stds = [scores[m][1] for m in shown]
        ax.bar(xs, means, width=bar_width * 0.88, color=MODELS[key]["color"], edgecolor=INK, linewidth=0.5, label=label, zorder=3)
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=4)
        for x, mean, std in zip(xs, means, stds):
            ax.text(x, mean + std + 0.012, f"{mean:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels(["top1\n(first suggestion correct)", "top5\n(right word is in the 5)", "valid\n(first suggestion keeps the code legal)"])
    ax.set_ylim(0, 1.1)
    style_axes(ax, "Best model of each kind, 5-fold CV", "", "5-fold CV mean")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.text(0.01, -0.2, "Bars are one standard deviation across folds. The filtered hybrid's valid = 1.000 is guaranteed by its filter.", fontsize=8, color=INK_2)
    save(fig, "model_comparison.png")


# ---------------------------------------------------------------- main


def main() -> None:
    print("Reading results...")
    word_addk = read_notes_table("WHAT CHANGING THE ORDER N DOES (WORD LEVEL, ADD K)")
    word_backoff = read_notes_table("THE SAME SWEEP WITH BACKOFF SMOOTHING (WORD LEVEL)")
    char = read_char_results()
    ast = read_summary(RESULTS / "ast_cv.json")
    sweep = read_hybrid_sweep()
    print(f"  char orders finished: {sorted(char) or 'none'}")

    # Consistency check: at w = 0.8 the fusion returns the n-gram's first pick, so the sweep's
    # backoff top1 must equal the word 10-gram backoff row of notes.txt.
    at_08 = next(r for r in sweep if r["smoothing"] == "backoff" and not r["filtered"] and abs(r["weight"] - 0.8) < 1e-9)
    if abs(at_08["top1"][0] - word_backoff[10]["top1"][0]) > 5e-4:
        print(f"  WARNING: notes.txt word 10-gram top1 {word_backoff[10]['top1'][0]} differs from the sweep's {at_08['top1'][0]:.4f}")

    print("Drawing charts...")
    plot_by_n("top1", word_backoff, word_addk, char, ast, "Top1 accuracy against n", "top1 (first suggestion is the next token)", "ngram_top1_by_n.png")
    plot_by_n("top5", word_backoff, word_addk, char, ast, "Top5 accuracy against n", "top5 (next token is in the 5 suggestions)", "ngram_top5_by_n.png")
    plot_weight_sweep(sweep)

    entries = []
    if char:
        best_n = max(char, key=lambda n: char[n]["top1"][0])
        entries.append(("char", f"Char n-gram n={best_n}, backoff", char[best_n]))
    best_word = max(word_backoff, key=lambda n: word_backoff[n]["top1"][0])
    entries.append(("word_backoff", f"Word n-gram n={best_word}, backoff", word_backoff[best_word]))
    entries.append(("ast", "AST model", ast))
    hybrid = next(r for r in sweep if r["smoothing"] == "backoff" and not r["filtered"] and abs(r["weight"] - 0.55) < 1e-9)
    filtered = next(r for r in sweep if r["filtered"])
    entries.append(("hybrid", "Hybrid, backoff, w=0.55", hybrid))
    entries.append(("filtered", "Hybrid + syntax filter, backoff, w=0.55", filtered))
    plot_model_comparison(entries)
    print("Done.")


if __name__ == "__main__":
    main()
