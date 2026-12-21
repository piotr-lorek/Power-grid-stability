"""A consumer-symmetric model and its augmentation baseline.

The three consumers of the star grid are interchangeable: reordering them does not change
stability. ``SymmetricNet`` (a Deep Sets network) is invariant to that reordering by
construction. ``fit_augmented_mlp`` reaches approximate invariance the other way, by training a plain
MLP on all six orderings of the training rows. Nothing here reads or writes files; every
function takes the arrays it needs. Inputs are the 11 raw features in the order of ``names``
(``data.raw_inputs``), as an array of original units.
"""

from __future__ import annotations

import copy
import itertools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from gridhybrid.config import AugmentedMLPConfig, PlainMLPConfig, SymmetricConfig, TrainingConfig, set_seeds

RAW_INPUTS = ("tau1", "tau2", "tau3", "tau4", "p2", "p3", "p4", "g1", "g2", "g3", "g4")
_KINDS = ("tau", "p", "g")               # per-consumer quantities
_CONSUMERS = (2, 3, 4)
_PRODUCER = ("tau1", "g1")
DEFAULT_THRESHOLD = 0.5                  # P(unstable) >= 0.5 -> class 1, as for the course MLP


def _check_names(names: Sequence[str]) -> tuple[str, ...]:
    expected = {f"{k}{i}" for k in _KINDS for i in _CONSUMERS} | set(_PRODUCER)
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError(f"input columns must be exactly {sorted(expected)}, got {list(names)} "
                         "(stab, stabf and p1 are never inputs)")
    return tuple(names)


def _layout(names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Column positions by name: ``consumers[j, k]`` for consumer j and quantity k (tau, p, g)
    and ``producer`` for (tau1, g1)."""
    names = _check_names(names)
    pos = {n: i for i, n in enumerate(names)}
    consumers = np.array([[pos[f"{k}{i}"] for k in _KINDS] for i in _CONSUMERS])
    producer = np.array([pos[n] for n in _PRODUCER])
    return consumers, producer


def _as_array(X) -> np.ndarray:
    return np.asarray(X, dtype=float)


# --- scaler and orderings -------------------------------------------------------------------

class ConsumerScaler:
    """Standardise without breaking the consumer symmetry.

    Mean and std of tau, p and g are pooled over the three consumers (population std, like
    ``StandardScaler``), so every consumer gets the same affine map. tau1 and g1 are scaled on
    their own. A zero std becomes 1. Fit on training rows only.
    """

    def __init__(self, names: Sequence[str] = RAW_INPUTS):
        self.names = _check_names(names)
        self._consumers, self._producer = _layout(self.names)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X) -> ConsumerScaler:
        X = _as_array(X)
        mean, std = np.zeros(X.shape[1]), np.ones(X.shape[1])
        groups = [self._consumers[:, k] for k in range(len(_KINDS))] + [[c] for c in self._producer]
        for cols in groups:
            values = X[:, cols]
            mean[cols], std[cols] = values.mean(), values.std()
        std[std == 0] = 1.0
        self.mean_, self.std_ = mean, std
        return self

    def transform(self, X) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("ConsumerScaler is not fitted")
        return (_as_array(X) - self.mean_) / self.std_


def consumer_permutations(X, names: Sequence[str] = RAW_INPUTS) -> list[np.ndarray]:
    """The six reorderings of the consumers (identity first). A consumer's tau, p and g move together."""
    X = _as_array(X)
    consumers, _ = _layout(names)
    out = []
    for order in itertools.permutations(range(len(_CONSUMERS))):
        P = X.copy()
        for target, source in enumerate(order):
            P[:, consumers[target]] = X[:, consumers[source]]
        out.append(P)
    return out


def augment_orderings(X, y, names: Sequence[str] = RAW_INPUTS) -> tuple[np.ndarray, np.ndarray]:
    """All six orderings stacked: ``6n`` rows, the labels repeated."""
    perms = consumer_permutations(X, names)
    return np.vstack(perms), np.tile(np.asarray(y), len(perms))


def flip_rate(predict: Callable[[np.ndarray], np.ndarray], X, names: Sequence[str] = RAW_INPUTS) -> float:
    """Share of rows whose predicted class changes under some reordering of the consumers.

    ``predict`` maps a raw feature array to class labels.
    """
    X = _as_array(X)
    base = np.asarray(predict(X))
    changed = np.zeros(len(X), dtype=bool)
    for P in consumer_permutations(X, names)[1:]:
        changed |= np.asarray(predict(P)) != base
    return float(changed.mean())


# --- networks -------------------------------------------------------------------------------

class SymmetricNet(nn.Module):
    """Deep Sets: ``rho([sum_i phi([tau_i, p_i, g_i, tau1, g1]), tau1, g1])`` -> logit.

    phi = Linear(5, w)-ReLU-Linear(w, w)-ReLU, rho = Linear(w+2, w)-ReLU-Linear(w, 1). Input
    columns are found by name. The output is a logit of shape ``(n, 1)``.
    """

    def __init__(self, width: int, names: Sequence[str] = RAW_INPUTS):
        super().__init__()
        consumers, producer = _layout(names)
        self.register_buffer("_consumers", torch.as_tensor(consumers), persistent=False)
        self.register_buffer("_producer", torch.as_tensor(producer), persistent=False)
        self.phi = nn.Sequential(nn.Linear(5, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(width + 2, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        consumers = x[:, self._consumers]                              # (n, 3 consumers, 3 quantities)
        producer = x[:, self._producer]                                # (n, 2)
        per_consumer = torch.cat([consumers, producer[:, None, :].expand(-1, consumers.shape[1], -1)], dim=2)
        pooled = self.phi(per_consumer).sum(dim=1)                     # (n, w), order-free
        return self.rho(torch.cat([pooled, producer], dim=1))


class PlainMLP(nn.Module):
    """ReLU MLP on the raw features, logit output ``(n, 1)``."""

    def __init__(self, in_dim: int, hidden: Sequence[int]):
        super().__init__()
        layers: list[nn.Module] = []
        width = in_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- training -------------------------------------------------------------------------------

@dataclass
class MinibatchResult:
    history: pd.DataFrame          # epoch, train_loss (mean over batches), val_loss
    best_epoch: int                # 1-based epoch whose weights the model holds afterwards
    runtime_s: float


def _tensor(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def train_minibatch(model: nn.Module, X_train, y_train, X_val, y_val, *, learning_rate: float,
                    batch_size: int, max_epochs: int, patience: int, seed: int) -> MinibatchResult:
    """Adam + BCE-with-logits, shuffled mini-batches, early stopping on validation loss.

    Training stops after ``patience`` epochs without a strictly lower validation loss, and the
    best weights are restored. ``model`` must return logits and is trained in place. Batch order
    comes from a private generator seeded with ``seed``: the global RNGs are not touched.
    """
    A, V = _tensor(X_train), _tensor(X_val)
    t, v = _tensor(y_train), _tensor(y_val)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    gen = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    rows, best_loss, best_epoch, best_state = [], float("inf"), 0, copy.deepcopy(model.state_dict())
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(A), generator=gen).split(batch_size):
            opt.zero_grad()
            loss = loss_fn(model(A[idx]).squeeze(1), t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(V).squeeze(1), v).item()
        rows.append((epoch, total / len(A), val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    history = pd.DataFrame(rows, columns=["epoch", "train_loss", "val_loss"])
    return MinibatchResult(history=history, best_epoch=best_epoch, runtime_s=time.perf_counter() - start)


@dataclass
class FittedNet:
    """A trained network with its scaler; works on raw (original-unit) feature arrays."""
    model: nn.Module
    scaler: ConsumerScaler
    history: pd.DataFrame
    best_epoch: int

    def predict_proba(self, X) -> np.ndarray:
        """P(unstable) for every row, as a 1-D float array."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(_tensor(self.scaler.transform(X))).squeeze(1)
        return torch.sigmoid(logits).numpy().astype(float)

    def predict(self, X, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
        """Class 1 (unstable) if P(unstable) >= ``threshold``."""
        return (self.predict_proba(X) >= threshold).astype(int)


def _fit(model: nn.Module, scaler: ConsumerScaler, X_train, y_train, X_val, y_val, cfg: TrainingConfig,
         seed: int, augment: bool) -> FittedNet:
    A, V = scaler.transform(X_train), scaler.transform(X_val)
    y_train = np.asarray(y_train)
    if augment:
        A, y_train = augment_orderings(A, y_train, scaler.names)
    res = train_minibatch(model, A, y_train, V, y_val, learning_rate=cfg.learning_rate,
                          batch_size=cfg.batch_size, max_epochs=cfg.max_epochs, patience=cfg.patience, seed=seed)
    return FittedNet(model=model, scaler=scaler, history=res.history, best_epoch=res.best_epoch)


def fit_symmetric(X_train, y_train, X_val, y_val, names: Sequence[str], cfg: SymmetricConfig,
                  seed: int) -> FittedNet:
    """Fit a ``SymmetricNet`` (scaler on the training rows, early stopping on the validation rows)."""
    set_seeds(seed)
    scaler = ConsumerScaler(names).fit(X_train)
    return _fit(SymmetricNet(cfg.width, names), scaler, X_train, y_train, X_val, y_val, cfg, seed, augment=False)


def fit_augmented_mlp(X_train, y_train, X_val, y_val, names: Sequence[str], cfg: AugmentedMLPConfig,
                      seed: int) -> FittedNet:
    """Fit a plain MLP on all six consumer orderings of the training rows (validation rows as given)."""
    set_seeds(seed)
    scaler = ConsumerScaler(names).fit(X_train)
    return _fit(PlainMLP(len(names), cfg.hidden), scaler, X_train, y_train, X_val, y_val, cfg, seed, augment=True)


def fit_plain_mlp(X_train, y_train, X_val, y_val, names: Sequence[str], cfg: PlainMLPConfig,
                  seed: int) -> FittedNet:
    """Control: the plain MLP of ``fit_augmented_mlp`` trained on the rows as given (no reordered copies)."""
    set_seeds(seed)
    scaler = ConsumerScaler(names).fit(X_train)
    return _fit(PlainMLP(len(names), cfg.hidden), scaler, X_train, y_train, X_val, y_val, cfg, seed, augment=False)
