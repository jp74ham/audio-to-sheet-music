"""Chart reports from evaluate_validation.py, one bar per report.

Validation runs: python plot_results.py
Test reports:    python plot_results.py --pattern "test_*.json" --output model_results/charts_test
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Load every report matching the glob pattern, labelled by its path under the folder.
def load_reports(root, pattern):
    reports = {}
    for path in sorted(root.glob(pattern)):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "accuracy" in data and "events" in data:
            reports[path.relative_to(root).with_suffix("").as_posix()] = data
    if not reports:
        raise FileNotFoundError(f"No reports matching {pattern} under {root}")
    return reports


# Draw one group of bars per category, with one bar per run.
def grouped_bars(ax, categories, series, ylabel):
    width = 0.8 / len(series)
    x = np.arange(len(categories))
    for offset, (label, values) in enumerate(series.items()):
        bars = ax.bar(x + (offset - (len(series) - 1) / 2) * width, values, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def metric(report, group, name, field):
    value = report[group][name][field]
    return 0.0 if value is None else value


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("model_results"))
    parser.add_argument("--pattern", default="*/*.json",
                        help="glob under --results (default: validation reports in run folders)")
    parser.add_argument("--output", type=Path, default=Path("model_results/charts"))
    args = parser.parse_args()
    reports = load_reports(args.results, args.pattern)
    args.output.mkdir(parents=True, exist_ok=True)

    names = ["pitch", "dur", "alter", "rest"]
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped_bars(ax, names, {run: [metric(r, "accuracy", n, "value") for n in names]
                             for run, r in reports.items()}, "Frame accuracy")
    ax.set_title("Frame accuracy")
    save(fig, args.output / "accuracy.png")

    events = ["onset", "offset", "measure"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, field in zip(axes, ("precision", "recall", "f1")):
        grouped_bars(ax, events, {run: [metric(r, "events", e, field) for e in events]
                                  for run, r in reports.items()}, field)
        ax.set_title(f"Event {field}")
    save(fig, args.output / "events.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    losses = [r["mean_recording_loss"] for r in reports.values()]
    bars = ax.bar(list(reports), losses)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, max(losses) * 1.15)
    ax.set_ylabel("Mean recording loss (lower is better)")
    ax.set_title("Mean recording loss")
    ax.tick_params(axis="x", rotation=20)
    save(fig, args.output / "loss.png")


if __name__ == "__main__":
    main()
