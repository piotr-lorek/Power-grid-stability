"""Lab training loop (full batch, fixed epochs, no early stopping) plus I/O (M2).

The loop is the lab's ``train_mlp``: re-seed, build the model, Adam + BCELoss,
and per epoch one ``zero_grad -> loss -> backward -> step`` on all training
rows. The only addition is logging: after each step, train and validation BCE
are evaluated under ``torch.no_grad()`` on the updated weights. Logging never
influences training.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn

from gridhybrid.config import MLPConfig, set_seeds
from gridhybrid.mlp import MLP


@dataclass
class TrainResult:
    model: MLP
    history: pd.DataFrame        # epoch, train_loss, val_loss (end of epoch)
    runtime_s: float


def _tensor(x: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
              hidden: int, lr: float, betas: tuple[float, float], epochs: int, seed: int) -> TrainResult:
    """Train the lab MLP full batch for exactly ``epochs`` epochs."""
    A, V = _tensor(X_train), _tensor(X_val)
    t, v = _tensor(y_train).reshape(-1, 1), _tensor(y_val).reshape(-1, 1)

    start = time.perf_counter()
    set_seeds(seed)
    net = MLP(A.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=betas)
    loss_fn = nn.BCELoss()
    rows = []
    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss = loss_fn(net(A), t)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            rows.append((epoch, loss_fn(net(A), t).item(), loss_fn(net(V), v).item()))
    net.eval()
    history = pd.DataFrame(rows, columns=["epoch", "train_loss", "val_loss"])
    return TrainResult(model=net, history=history, runtime_s=time.perf_counter() - start)


def train_from_config(X_train, y_train, X_val, y_val, mlp_cfg: MLPConfig, seed: int,
                      hidden: int | None = None, lr: float | None = None) -> TrainResult:
    """Train with the lab settings from config; ``hidden``/``lr`` override for tuning."""
    if mlp_cfg.batch_size is not None or mlp_cfg.early_stopping:
        raise ValueError("only the lab set-up (full batch, no early stopping) is supported (D-08)")
    return train_mlp(X_train, y_train, X_val, y_val,
                     hidden=mlp_cfg.hidden_width if hidden is None else hidden,
                     lr=mlp_cfg.learning_rate if lr is None else lr,
                     betas=mlp_cfg.betas, epochs=mlp_cfg.epochs, seed=seed)


def predict_proba(model: MLP, X: np.ndarray) -> np.ndarray:
    """P(unstable) for every row, as a 1-D float array."""
    model.eval()
    with torch.no_grad():
        return model(_tensor(X)).numpy().ravel().astype(float)


def predict_label(p: np.ndarray, threshold: float) -> np.ndarray:
    """1 if p >= threshold (inclusive), else 0."""
    return (np.asarray(p) >= threshold).astype(int)


# --- Persistence with a freeze guard -----------------------------------------

def save_frozen_model(model: MLP, path: str | Path) -> None:
    """Save weights once. If a file exists, the new weights must be identical."""
    path = Path(path)
    state = model.state_dict()
    if path.exists():
        saved = torch.load(path, weights_only=True)
        same = saved.keys() == state.keys() and all(torch.equal(saved[k], state[k]) for k in state)
        if not same:
            raise RuntimeError(f"{path} is frozen and differs from the retrained weights")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_model(path: str | Path, in_dim: int, hidden: int) -> MLP:
    model = MLP(in_dim, hidden)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def library_versions() -> dict[str, str]:
    return {"python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}


def write_settings_json(path: str | Path, mlp_cfg: MLPConfig, extra: dict) -> None:
    settings = {**asdict(mlp_cfg), **extra, "library_versions": library_versions(),
                "loss_logging": "end of epoch, after the optimizer step, under no_grad"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2)


def predictions_frame(row_id: np.ndarray, y_true: np.ndarray, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """MLP output contract: row_id, y_true, p_unstable, y_pred."""
    return pd.DataFrame({"row_id": np.asarray(row_id), "y_true": np.asarray(y_true).astype(int),
                         "p_unstable": p, "y_pred": predict_label(p, threshold)})
