"""Chart reports from evaluate_events.py, one bar per report.

Run: python plot_event_results.py model_results/5/events_report.json model_results/6/events_report.json
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def value(report, group, name, field):
    result = report[group]["overall"][name][field]
    return 0.0 if result is None else result


def grouped_bars(ax, categories, series, title):
    width = 0.8 / len(series)
    x = np.arange(len(categories))
    for offset, (label, values) in enumerate(series.items()):
        bars = ax.bar(x + (offset - (len(series) - 1) / 2) * width, values, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=1)
    ax.set_xticks(x, categories)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--labels", nargs="+", help="one label per report (default: parent folder)")
    parser.add_argument("--output", type=Path, default=Path("model_results/charts_events"))
    args = parser.parse_args()
    labels = args.labels or [path.parent.name for path in args.reports]
    if len(labels) != len(args.reports):
        parser.error("need one label per report")
    reports = {label: json.loads(path.read_text(encoding="utf-8"))
               for label, path in zip(labels, args.reports)}
    args.output.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, field in zip(axes, ("precision", "recall", "f1")):
        grouped_bars(ax, ["Note onset", "Onset + duration"],
                     {k: [value(r, "notes", "onset", field), value(r, "notes", "onset_duration", field)]
                      for k, r in reports.items()}, f"Note {field}")
    fig.tight_layout()
    fig.savefig(args.output / "notes.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    grouped_bars(axes[0], ["Duration", "Alteration"],
                 {k: [value(r, "notes", "matched_duration", "value"),
                      value(r, "notes", "matched_alter", "value")] for k, r in reports.items()},
                 "Accuracy on matched notes")
    names = ["Start F1", "Duration", "Time signature", "Exact count"]
    keys = [("start", "f1"), ("matched_duration", "value"),
            ("matched_time_signature", "value"), ("exact_measure_count", "value")]
    grouped_bars(axes[1], names,
                 {k: [value(r, "measures", n, f) for n, f in keys] for k, r in reports.items()},
                 "Measures")
    fig.tight_layout()
    fig.savefig(args.output / "measures.png", dpi=150)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
