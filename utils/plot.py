
import numpy as np
from matplotlib.figure import Figure

def fig_curves(h):
    fig = Figure(figsize=(11, 4))
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(h["train_loss"], label="train", color="tab:blue")
    if h.get("val_loss"):
        ax1.plot(h["val_loss"], label="val", color="tab:red")
    ax1.set_title("Loss")
    ax1.set_xlabel("epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    if h.get("train_acc"):
        ax2.plot(h["train_acc"], label="train", color="tab:blue")
        if h.get("val_acc"):
            ax2.plot(h["val_acc"], label="val", color="tab:red")
        ax2.set_title("Accuracy (%)")
        ax2.set_xlabel("epoch")
        ax2.legend()
        ax2.grid(alpha=0.3)
    else:
        ax2.set_visible(False)
    fig.tight_layout()
    return fig


def fig_cm(cm, labels):
    cm = np.asarray(cm)
    n = cm.shape[0]
    fig = Figure(figsize=(5.5, 4.5) if n == 2 else (7, 6))
    ax = fig.subplots()
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    thr = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black",
                    fontsize=12 if n == 2 else 8)
    fig.tight_layout()
    return fig


def fig_roc(y_true, scores):
    order = np.argsort(-scores)
    y = y_true[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))

    fig = Figure(figsize=(5, 4.5))
    ax = fig.subplots()
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="navy", linestyle="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def fig_actual_predicted(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    fig = Figure(figsize=(5.5, 4.5))
    ax = fig.subplots()
    ax.scatter(y_true, y_pred, alpha=0.45, s=12)
    low = float(min(np.min(y_true), np.min(y_pred)))
    high = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual bike rentals")
    ax.set_ylabel("Predicted bike rentals")
    ax.set_title("Actual vs predicted")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_residuals(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    fig = Figure(figsize=(5.5, 4.5))
    ax = fig.subplots()
    ax.scatter(y_pred, y_true - y_pred, alpha=0.45, s=12)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted bike rentals")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("Residual plot")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig

