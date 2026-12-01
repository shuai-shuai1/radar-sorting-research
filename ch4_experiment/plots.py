"""Render plots in the original Baseline's class and color conventions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def save_loss_figure(history, path, title):
    epochs = [row["epoch"] for row in history]
    train_ce = [row["train"]["loss"] for row in history]
    valid_ce = [row["source_validation"]["loss"] for row in history]
    selection_ce = [row["testing_loader_mini"]["loss"] for row in history]
    selection_acc = [row["testing_loader_mini"]["accuracy"] for row in history]

    fig, loss_axis = plt.subplots(figsize=(8, 5))
    loss_axis.plot(epochs, train_ce, ".-", color="tab:blue", label="Train CE")
    loss_axis.plot(epochs, valid_ce, ".-", color="tab:orange", label="Source validation CE")
    loss_axis.plot(epochs, selection_ce, color="tab:green", label="Test-III selection CE")
    loss_axis.set(xlabel="Epoch", ylabel="Cross-entropy", title=title)
    loss_axis.grid(alpha=0.4)
    loss_axis.legend(loc="upper center")
    accuracy_axis = loss_axis.twinx()
    accuracy_axis.plot(epochs, selection_acc, color="tab:red", label="Test-III selection ACC")
    accuracy_axis.set(ylabel="Accuracy", ylim=(0, 1))
    accuracy_axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_confusion_figure(counts, accuracy, weighted_f1, path, title):
    counts = np.asarray(counts, dtype=np.int64)
    row_total = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts, row_total, out=np.zeros(counts.shape), where=row_total > 0)

    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(rates, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(image, ax=axis)
    axes_ticks = range(len(counts))
    axis.set(
        xlabel="Prediction", ylabel="Target", xticks=axes_ticks, yticks=axes_ticks,
        title=f"{title}\nACC {accuracy:.3%}  |  Weighted F1 {weighted_f1:.3%}",
    )
    for row, col in np.ndindex(counts.shape):
        color = "black" if rates[row, col] > 0.5 else "white"
        axis.text(col, row, str(counts[row, col]), ha="center", va="center",
                  color=color, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
