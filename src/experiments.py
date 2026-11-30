"""에포크별 loss 곡선 실험 보조 함수."""

import numpy as np

from losses import SoftmaxWithLoss
from network import TwoLayerNet
from optimizers import Adam, SGD
from training import evaluate, train


def split_train_val(x, y, val_ratio=0.1, seed=0):
    indices = np.random.default_rng(seed).permutation(len(x))
    n_val = int(len(x) * val_ratio)
    val_indices, train_indices = indices[:n_val], indices[n_val:]
    return (x[train_indices], y[train_indices]), (x[val_indices], y[val_indices])


def sample_learning_rates(n=10, low=1e-3, high=1e-2, seed=0):
    rng = np.random.default_rng(seed)
    return 10 ** rng.uniform(np.log10(low), np.log10(high), n)


def run_experiment(optimizer_name, lr, use_batchnorm, x_tr, y_tr, x_val, y_val,
                   epochs=10, batch_size=128, seed=0):
    optimizer_class = {"SGD": SGD, "Adam": Adam}.get(optimizer_name)
    if optimizer_class is None:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    lr = float(lr)
    model = TwoLayerNet(hidden_size=128, use_batchnorm=use_batchnorm, seed=seed)
    optimizer = optimizer_class(lr=lr)
    loss_history = train(
        model, SoftmaxWithLoss(), optimizer, x_tr, y_tr,
        epochs=epochs, batch_size=batch_size, seed=seed, verbose=False,
    )
    val_acc = evaluate(model, x_val, y_val)[0] / 100
    print(
        f"{optimizer_name} lr={lr:.4f} bn={use_batchnorm}  "
        f"loss {loss_history[0]:.4f} -> {loss_history[-1]:.4f}  val acc {val_acc:.4f}"
    )
    return {
        "optimizer": optimizer_name,
        "lr": lr,
        "use_batchnorm": use_batchnorm,
        "loss_history": loss_history,
        "val_acc": val_acc,
        "model": model,
    }


def format_rank(rank, result):
    return (
        f"Best-{rank} (val acc: {result['val_acc']:.4f}) | "
        f"optimizer: {result['optimizer']}, lr: {result['lr']:.4f}"
    )


def rank_results(results):
    return sorted(results, key=lambda result: result["val_acc"], reverse=True)


def plot_loss_curves(curves, title):
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    for label, history in curves.items():
        ax.plot(range(1, len(history) + 1), history, marker="o", label=label)
    ax.set(
        title=title, xlabel="Epoch", ylabel="Loss",
        xticks=range(1, max(map(len, curves.values())) + 1),
    )
    ax.set_ylim(bottom=0)
    ax.legend()
    plt.show()


def plot_search_grid(results, nrows=4, ncols=5):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(20, 14), sharex=True, sharey=True, squeeze=False,
    )
    for ax, result in zip(axes.flat, results):
        history = result["loss_history"]
        ax.plot(range(1, len(history) + 1), history, marker="o")
        ax.set_title(f"{result['optimizer']} lr={result['lr']:.4f}")
    axes[0, 0].set_xticks(range(1, max(len(r["loss_history"]) for r in results) + 1))
    axes[0, 0].set_ylim(bottom=0)
    for ax in axes[-1, :]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Loss")
    fig.tight_layout()
    plt.show()
