import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, confusion_matrix

from intentclf.metrics import classification_metrics, most_confused_pairs

TOP_CONFUSED = 15


def write_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: Sequence[str],
    out_dir: str | Path,
    model_name: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write metrics.json, report.md and confusion_matrix.png for one model's test predictions.

    The transformer and the baseline both go through this function, so their reports
    are directly comparable.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_ids = list(range(len(label_names)))

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    per_class = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=list(label_names),
        output_dict=True,
        zero_division=0,
    )
    per_class = {name: per_class[name] for name in label_names}

    metrics: dict[str, Any] = {
        "model": model_name,
        "n_test": len(y_true),
        **classification_metrics(y_true, y_pred),
        **(extra or {}),
        "most_confused": most_confused_pairs(cm, label_names, k=TOP_CONFUSED),
        "per_class": per_class,
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_markdown(metrics), encoding="utf-8")
    plot_confusion_matrix(cm, label_names, out_dir / "confusion_matrix.png", title=model_name)
    return metrics


def plot_confusion_matrix(
    cm: np.ndarray, label_names: Sequence[str], path: Path, title: str = ""
) -> None:
    # Row-normalise so the diagonal reads as per-class recall; raw counts would make
    # the colour scale depend on class frequency.
    row_sums = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)

    # Figure() rather than pyplot: no global state and no GUI backend, so it is safe
    # on headless CI machines and in containers.
    size = max(6.0, len(label_names) * 0.18)
    fig = Figure(figsize=(size, size))
    ax = fig.subplots()
    image = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    ticks = np.arange(len(label_names))
    ax.set_xticks(ticks, labels=label_names, rotation=90, fontsize=5)
    ax.set_yticks(ticks, labels=label_names, fontsize=5)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title(f"{title}: confusion matrix (row-normalised)" if title else "Confusion matrix")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def _markdown(metrics: dict[str, Any]) -> str:
    lines = [
        f"# Test report: {metrics['model']}",
        "",
        f"- Test examples: {metrics['n_test']}",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Macro-F1: {metrics['macro_f1']:.4f}",
        "",
        f"## {TOP_CONFUSED} most confused pairs",
        "",
        "| True intent | Predicted as | Count |",
        "|---|---|---:|",
    ]
    lines += [
        f"| {p['true']} | {p['predicted']} | {p['count']} |" for p in metrics["most_confused"]
    ]
    lines += [
        "",
        "## Per-class results (worst F1 first)",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    ranked = sorted(metrics["per_class"].items(), key=lambda item: item[1]["f1-score"])
    for name, row in ranked:
        lines.append(
            f"| {name} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1-score']:.3f} | {int(row['support'])} |"
        )
    return "\n".join(lines) + "\n"
