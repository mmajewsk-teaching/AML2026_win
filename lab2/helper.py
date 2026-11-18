import math

import matplotlib.pyplot as plt
import torch


def gray(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def hue_rotate(x, h):
    # rotate colours around the gray axis by angle h * 2π
    a = h * 2 * math.pi
    c, s, k = torch.cos(a), torch.sin(a), 1 / 3
    sq = math.sqrt(k)
    m = torch.stack([
        c + (1 - c) * k, k * (1 - c) - sq * s, k * (1 - c) + sq * s,
        k * (1 - c) + sq * s, c + k * (1 - c), k * (1 - c) - sq * s,
        k * (1 - c) - sq * s, k * (1 - c) + sq * s, c + k * (1 - c),
    ], dim=1).view(-1, 3, 3)
    return torch.einsum("nij,njhw->nihw", m, x)


def color_jitter(x, b=0.4, c=0.4, s=0.4, h=0.1, p=0.8):
    n = x.shape[0]
    u = lambda lo, hi: torch.empty(n, 1, 1, 1, device=x.device).uniform_(lo, hi)
    y = x * u(1 - b, 1 + b)
    m = gray(y).mean((2, 3), keepdim=True)
    y = (y - m) * u(1 - c, 1 + c) + m
    g = gray(y)
    y = (y - g) * u(1 - s, 1 + s) + g
    y = hue_rotate(y.clamp(0, 1), u(-h, h).view(n))
    apply = (torch.rand(n, 1, 1, 1, device=x.device) < p).float()
    return (apply * y + (1 - apply) * x).clamp(0, 1)


def plot_image_grid(rows, titles=None, row_labels=None, size=1.5):
    # rows: list of image batches (N, 3, H, W), uint8 or float in [0, 1]
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)), squeeze=False)
    for r, batch in enumerate(rows):
        for c, ax in enumerate(axes[r]):
            ax.imshow(batch[c].permute(1, 2, 0).cpu())
            ax.set_xticks([])
            ax.set_yticks([])
            if titles is not None:
                ax.set_title(titles[r][c], fontsize=9)
        if row_labels is not None:
            axes[r, 0].set_ylabel(row_labels[r])
    plt.tight_layout()
    plt.show()


def save_run(path, model, history):
    torch.save({"model": model.state_dict(), "history": history}, path)


def load_run(path, model):
    ckpt = torch.load(path, map_location=next(model.parameters()).device)
    model.load_state_dict(ckpt["model"])
    return ckpt["history"]


def plot_training_curves(history, steps_per_epoch):
    steps_x = [s / steps_per_epoch for s in range(len(history["step_loss"]))]
    smooth = 50
    loss_smooth = [sum(history["step_loss"][max(0, i - smooth):i + 1]) / (i + 1 - max(0, i - smooth))
                   for i in range(len(history["step_loss"]))]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    ax.plot(steps_x, history["step_loss"], color="C0", alpha=0.25, linewidth=0.8)
    ax.plot(steps_x, loss_smooth, color="C0", linewidth=2)
    ax.set_title("BYOL loss (raw and smoothed)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")

    ax = axes[1]
    ax.plot(history["eval_epoch"], history["knn"], color="C0", linewidth=2, marker="o", label="BYOL encoder")
    ax.axhline(history["knn"][0], color="gray", linestyle="--", linewidth=1.5, label="random encoder")
    ax.axhline(0.1, color="gray", linestyle=":", linewidth=1.5, label="chance")
    ax.set_title("kNN test accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    axes[0].plot(steps_x, history["lr"], color="C1", linewidth=2)
    axes[0].set_title("learning rate")
    axes[1].plot(steps_x, history["tau"], color="C2", linewidth=2)
    axes[1].set_title("EMA decay τ")
    axes[2].plot(history["eval_epoch"], history["std"], color="C3", linewidth=2, marker="o")
    axes[2].set_title("embedding std (0 = collapsed)")
    axes[2].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
