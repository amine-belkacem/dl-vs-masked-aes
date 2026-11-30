"""Neural networks for profiled attacks on ASCAD, rewritten in PyTorch.

Two reference shapes, rebuilt from their published descriptions (no code
copied: the original repositories are Keras, and one has no licence):

- ZaidCNN: the ASCAD "N0" network of Zaid, Bossuet, Habrard, Venelli,
  TCHES 2020, read from the authors' cnn_architecture.py:
  Conv1D(4 filters, kernel 1, SELU) -> BatchNorm -> AvgPool(2) -> Dense(10, SELU)
  -> Dense(10, SELU) -> Dense(256). He-uniform init. Trained with Adam, batch 50,
  50 epochs, one-cycle learning rate peaking at 5e-3.
- AscadMLP: the best MLP shape of the ASCAD paper (Benadjila et al.): 6 dense
  layers, 200 ReLU units on the 5 hidden ones, RMSprop lr 1e-5, batch 100,
  200 epochs (from the name of their released model file).

The networks never see a mask: they learn z = Sbox(p[2] XOR k[2]) directly
from the traces, i.e. they have to combine the two shares on their own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

N_CLASSES = 256


def _he_uniform(module: nn.Module) -> None:
    """Keras 'he_uniform': U(-sqrt(6 / fan_in), +sqrt(6 / fan_in)), biases at zero."""
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(module.bias)


class ZaidCNN(nn.Module):
    def __init__(self, n_samples: int = 700):
        super().__init__()
        if n_samples % 2:
            raise ValueError(f"n_samples must be even for the 2x pooling, got {n_samples}")
        self.features = nn.Sequential(
            nn.Conv1d(1, 4, kernel_size=1),
            nn.SELU(),
            # Keras BatchNormalization defaults: momentum 0.99 (torch: 0.01), epsilon 1e-3
            nn.BatchNorm1d(4, eps=1e-3, momentum=0.01),
            nn.AvgPool1d(2, stride=2),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4 * n_samples // 2, 10),
            nn.SELU(),
            nn.Linear(10, 10),
            nn.SELU(),
            nn.Linear(10, N_CLASSES),  # softmax is in the loss / at prediction time
        )
        self.apply(_he_uniform)
        # The authors give no initializer for the output layer, so Keras used its
        # default, glorot_uniform: U(+-sqrt(6 / (10 + 256))) = +-0.15, against
        # +-0.77 with he_uniform. With the larger weights the first logits are
        # far from uniform and the starting loss is above ln(256).
        nn.init.xavier_uniform_(self.classifier[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.unsqueeze(1)))


class AscadMLP(nn.Module):
    def __init__(self, n_samples: int = 700, width: int = 200, n_dense: int = 6):
        super().__init__()
        layers: list[nn.Module] = []
        size = n_samples
        for _ in range(n_dense - 1):
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        layers.append(nn.Linear(size, N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def one_cycle_lr(step: int, total_steps: int, max_lr: float, end_fraction: float = 0.2, scale: float = 0.1) -> float:
    """Learning rate of the one-cycle policy as implemented by Zaid et al. (clr.py, momentum off).

    With mid = int(total * (1 - end_fraction) / 2):
      steps 0..mid:         rises linearly from max_lr * scale to max_lr
      steps mid..2*mid:     falls back to max_lr * scale
      steps 2*mid..total:   falls linearly to max_lr * scale / 100
    With max_lr = 5e-3, scale = 0.1: 5e-4 -> 5e-3 -> 5e-4 -> 5e-6.
    """
    if not 0 <= step <= total_steps:
        raise ValueError(f"step {step} outside [0, {total_steps}]")
    mid = int(total_steps * (1.0 - end_fraction) / 2)
    if mid == 0:
        raise ValueError("too few steps for a one-cycle schedule")
    if step > 2 * mid:
        frac = (step - 2 * mid) / (total_steps - 2 * mid)
        return max_lr * (1.0 + frac * (1.0 - 100.0) / 100.0) * scale
    if step > mid:
        frac = 1.0 - (step - mid) / mid
    else:
        frac = step / mid
    return max_lr * (1.0 + frac * (scale * 100 - 1.0)) * scale


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    optimizer: str  # "adam_one_cycle" or "rmsprop"


ZAID_CONFIG = TrainConfig(epochs=50, batch_size=50, lr=5e-3, optimizer="adam_one_cycle")
ASCAD_MLP_CONFIG = TrainConfig(epochs=200, batch_size=100, lr=1e-5, optimizer="rmsprop")


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardise then min-max to [0, 1] (Zaid et al.), folded into one affine map per sample.

    Returns (offset, factor) such that scaled = (x - offset) * factor.
    """
    x = np.asarray(x, dtype=np.float64)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    standardised = (x - x.mean(axis=0)) / std
    lo, hi = standardised.min(axis=0), standardised.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    offset = x.mean(axis=0) + lo * std
    factor = 1.0 / (std * span)
    return offset.astype(np.float32), factor.astype(np.float32)


def train(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    config: TrainConfig,
    seed: int,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    log_every: int = 0,
    on_epoch_end=None,
) -> list[dict[str, float]]:
    """Train in place; returns one dict per epoch (train loss, val loss, val accuracy).

    on_epoch_end(model, record) may add entries to the epoch record (used to
    follow the guessing entropy on the validation traces during training).
    """
    generator = torch.Generator().manual_seed(seed)
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    n = xt.shape[0]
    steps_per_epoch = (n + config.batch_size - 1) // config.batch_size
    total_steps = steps_per_epoch * config.epochs

    if config.optimizer == "adam_one_cycle":
        opt = torch.optim.Adam(model.parameters(), lr=one_cycle_lr(0, total_steps, config.lr))
    elif config.optimizer == "rmsprop":
        # Keras RMSprop defaults: rho 0.9, epsilon 1e-7
        opt = torch.optim.RMSprop(model.parameters(), lr=config.lr, alpha=0.9, eps=1e-7)
    else:
        raise ValueError(f"unknown optimizer {config.optimizer!r}")
    loss_fn = nn.CrossEntropyLoss()

    history = []
    step = 0
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(n, generator=generator)
        total = 0.0
        for start in range(0, n, config.batch_size):
            idx = order[start : start + config.batch_size]
            if config.optimizer == "adam_one_cycle":
                for group in opt.param_groups:
                    group["lr"] = one_cycle_lr(step, total_steps, config.lr)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
            step += 1
        record = {"epoch": epoch + 1, "train_loss": total / n}
        if x_val is not None and y_val is not None:
            log_p = log_softmax_predict(model, x_val)
            yv = np.asarray(y_val, dtype=np.intp)
            record["val_loss"] = float(-log_p[np.arange(len(yv)), yv].mean())
            record["val_acc"] = float((log_p.argmax(axis=1) == yv).mean())
        if on_epoch_end is not None:
            on_epoch_end(model, record)
        history.append(record)
        if log_every and (epoch + 1) % log_every == 0:
            print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
    return history


@torch.no_grad()
def log_softmax_predict(model: nn.Module, x: np.ndarray, batch_size: int = 2000) -> np.ndarray:
    """log P(z | trace) for every trace, (N, 256), in eval mode."""
    model.eval()
    xt = torch.as_tensor(x, dtype=torch.float32)
    out = [torch.log_softmax(model(xt[i : i + batch_size]), dim=1) for i in range(0, xt.shape[0], batch_size)]
    return torch.cat(out).numpy().astype(np.float64)
