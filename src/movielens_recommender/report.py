"""Write evaluation results as JSON, a Markdown table and a bar chart."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files without a display
import matplotlib.pyplot as plt


def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def markdown_table(summary: dict[str, dict[str, dict[str, float]]]) -> str:
    """One row per model, one column per metric, cells as 'mean (low to high)'."""
    metric_names = list(next(iter(summary.values())))
    lines = [
        "| model | " + " | ".join(metric_names) + " |",
        "|---|" + "---|" * len(metric_names),
    ]
    for model, metrics in summary.items():
        cells = [
            f"{m['mean']:.4f} ({m['ci_low']:.4f} to {m['ci_high']:.4f})" for m in metrics.values()
        ]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_metrics(
    summary: dict[str, dict[str, dict[str, float]]], k: int, title: str, path: Path
) -> None:
    """Grouped bars of precision, recall and NDCG at one k, with bootstrap error bars."""
    metric_names = [f"{name}@{k}" for name in ("precision", "recall", "ndcg")]
    models = list(summary)
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, model in enumerate(models):
        stats = [summary[model][metric] for metric in metric_names]
        means = [s["mean"] for s in stats]
        errors = [
            [s["mean"] - s["ci_low"] for s in stats],
            [s["ci_high"] - s["mean"] for s in stats],
        ]
        positions = [i + offset * width for i in range(len(metric_names))]
        ax.bar(positions, means, width, yerr=errors, capsize=3, label=model)
    ax.set_xticks([i + width * (len(models) - 1) / 2 for i in range(len(metric_names))])
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("mean over test users")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
