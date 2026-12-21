"""MLP tests: structure, reference-loop training, determinism, I/O contracts, metrics."""

import dataclasses
import random

import numpy as np
import pytest
import torch
from torch import nn

from gridhybrid.config import load_config
from gridhybrid.metrics import classification_metrics
from gridhybrid.mlp import MLP
from gridhybrid.train import predict_label, predictions_frame, save_frozen_model, train_from_config, train_mlp


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 15)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)
    return X[:80], y[:80], X[80:], y[80:]


def test_architecture_matches_course_set_up():
    net = MLP(15, 16)
    assert [n for n, _ in net.named_children()] == ["hidden", "output"]
    assert sum(p.numel() for p in net.parameters()) == 15 * 16 + 16 + 16 * 1 + 1  # 273
    out = net(torch.zeros(4, 15))
    assert out.shape == (4, 1) and ((out > 0) & (out < 1)).all()


def test_training_equals_plain_reference_loop(toy):
    """Our loop must give the same weights as a plain reference loop."""
    Xtr, ytr, Xva, yva = toy
    epochs, lr, seed = 30, 0.001, 42

    # --- reference loop (set_seed + train_mlp) ---
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    A = torch.tensor(Xtr, dtype=torch.float32)
    t = torch.tensor(ytr, dtype=torch.float32).reshape(-1, 1)
    ref = MLP(A.shape[1], 16)
    opt = torch.optim.Adam(ref.parameters(), lr=lr, betas=(0.9, 0.999))
    loss_fn = nn.BCELoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(ref(A), t).backward()
        opt.step()
    # ---------------------------------------------------------------------------

    ours = train_mlp(Xtr, ytr, Xva, yva, hidden=16, lr=lr, betas=(0.9, 0.999), epochs=epochs, seed=seed)
    for (k, a), (_, b) in zip(ref.state_dict().items(), ours.model.state_dict().items(), strict=True):
        assert torch.equal(a, b), k


def test_training_is_deterministic_and_logs_every_epoch(toy):
    Xtr, ytr, Xva, yva = toy
    a = train_mlp(Xtr, ytr, Xva, yva, hidden=16, lr=0.01, betas=(0.9, 0.999), epochs=25, seed=42)
    b = train_mlp(Xtr, ytr, Xva, yva, hidden=16, lr=0.01, betas=(0.9, 0.999), epochs=25, seed=42)
    assert a.history.equals(b.history)
    assert list(a.history.columns) == ["epoch", "train_loss", "val_loss"]
    assert a.history["epoch"].tolist() == list(range(1, 26))
    for k, v in a.model.state_dict().items():
        assert torch.equal(v, b.model.state_dict()[k])


def test_config_guard_rejects_non_course_setup(cfg, toy):
    bad = dataclasses.replace(cfg.mlp_baseline, batch_size=32)
    with pytest.raises(ValueError):
        train_from_config(*toy, bad, seed=42)


def test_threshold_is_inclusive_at_050():
    assert predict_label(np.array([0.5, 0.4999999, 0.81]), 0.5).tolist() == [1, 0, 1]


def test_predictions_frame_contract():
    f = predictions_frame(np.array([3, 7]), np.array([1, 0]), np.array([0.9, 0.5]), 0.5)
    assert list(f.columns) == ["row_id", "y_true", "p_unstable", "y_pred"]
    assert f["y_pred"].tolist() == [1, 1]


ATOL = 1e-4


def test_save_frozen_model_refuses_different_weights(tmp_path):
    path = tmp_path / "m.pt"
    torch.manual_seed(0)
    a = MLP(15, 16)
    save_frozen_model(a, path, ATOL)
    save_frozen_model(a, path, ATOL)     # identical: no-op
    torch.manual_seed(1)
    with pytest.raises(RuntimeError, match="--output-dir"):
        save_frozen_model(MLP(15, 16), path, ATOL)   # another seed: a real change


def _shifted_copy(model: MLP, delta: float) -> MLP:
    other = MLP(15, 16)
    other.load_state_dict({k: v + delta for k, v in model.state_dict().items()})
    return other


def test_save_frozen_model_accepts_rounding_noise_and_keeps_frozen_weights(tmp_path):
    """A retrain on another CPU differs by ~1e-7; the frozen weights must win."""
    path = tmp_path / "m.pt"
    torch.manual_seed(0)
    a = MLP(15, 16)
    save_frozen_model(a, path, ATOL)
    noisy = _shifted_copy(a, 1e-6)
    save_frozen_model(noisy, path, ATOL)
    frozen = torch.load(path, weights_only=True)
    assert all(torch.equal(noisy.state_dict()[k], frozen[k]) for k in frozen)


def test_save_frozen_model_refuses_shift_just_above_tolerance(tmp_path):
    path = tmp_path / "m.pt"
    torch.manual_seed(0)
    a = MLP(15, 16)
    save_frozen_model(a, path, ATOL)
    with pytest.raises(RuntimeError):
        save_frozen_model(_shifted_copy(a, 2 * ATOL), path, ATOL)
    frozen = torch.load(path, weights_only=True)    # the file is never overwritten
    assert all(torch.equal(a.state_dict()[k], frozen[k]) for k in frozen)


def test_freeze_tolerance_is_configured(cfg):
    assert 0 < cfg.mlp_freeze_atol <= 1e-3


def test_classification_metrics_hand_example():
    # class 1: TP=2, FP=1, FN=1 -> F1 = 2/3 ; class 0: TP=1, FP=1, FN=1 -> F1 = 1/2
    m = classification_metrics([1, 1, 1, 0, 0], [1, 1, 0, 0, 1])
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)


def test_runtime_only_changes_keep_existing_records(cfg, tmp_path):
    import json

    import pandas as pd

    from gridhybrid.train import write_log_keep_runtime, write_settings_json
    path = tmp_path / "m.json"
    write_settings_json(path, cfg.mlp_baseline, {"runtime_s": 1.0, "val": 0.5})
    write_settings_json(path, cfg.mlp_baseline, {"runtime_s": 2.0, "val": 0.5})   # runtime only: kept
    assert json.loads(path.read_text())["runtime_s"] == 1.0
    write_settings_json(path, cfg.mlp_baseline, {"runtime_s": 3.0, "val": 0.6})   # real change: rewritten
    assert json.loads(path.read_text())["runtime_s"] == 3.0
    log = tmp_path / "t.csv"
    write_log_keep_runtime(pd.DataFrame({"trial": [0], "f1": [0.8], "runtime_s": [0.1]}), log)
    write_log_keep_runtime(pd.DataFrame({"trial": [0], "f1": [0.8], "runtime_s": [0.9]}), log)
    assert pd.read_csv(log)["runtime_s"].tolist() == [0.1]


def test_settings_json_does_not_mention_the_extended_section(tmp_path):
    import json

    from gridhybrid.train import write_settings_json

    cfg = load_config()
    path = tmp_path / "settings.json"
    write_settings_json(path, cfg.mlp_baseline, {"val": 0.5})
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {
        *cfg.mlp_baseline.__dataclass_fields__, "val", "library_versions", "loss_logging"}
