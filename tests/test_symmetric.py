"""Symmetric net, consumer scaler, augmentation and mini-batch training."""

import itertools

import numpy as np
import pytest
import torch

from gridhybrid import symmetric
from gridhybrid.config import load_config
from gridhybrid.symmetric import (
    RAW_INPUTS,
    ConsumerScaler,
    PlainMLP,
    SymmetricNet,
    augment_orderings,
    consumer_permutations,
    count_parameters,
    fit_augmented_mlp,
    fit_plain_mlp,
    fit_symmetric,
    flip_rate,
    train_minibatch,
)

NAMES = RAW_INPUTS
IDX = {n: i for i, n in enumerate(NAMES)}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _random_X(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, len(NAMES)))


def _tensor(X):
    return torch.tensor(X, dtype=torch.float32)


def _row(tau=(1, 2, 3, 4), p=(-6, -1, -2), g=(10, 20, 30, 40)):
    """One raw row in NAMES order: tau1..tau4, p2..p4, g1..g4."""
    return np.array([[*tau, *p, *g]], dtype=float)


# --- names and leakage ---------------------------------------------------------------------

def test_default_names_match_the_config(cfg):
    assert tuple(NAMES) == cfg.data.raw_inputs
    assert not set(NAMES) & set(cfg.data.excluded_columns)


@pytest.mark.parametrize("bad", ["p1", "stab", "stabf"])
def test_leak_columns_are_rejected(bad):
    names = (*NAMES[:-1], bad)
    with pytest.raises(ValueError, match="input columns"):
        SymmetricNet(8, names=names)
    with pytest.raises(ValueError, match="input columns"):
        ConsumerScaler(names)


# --- scaler ---------------------------------------------------------------------------------

def test_consumer_scaler_hand_example():
    # tau consumers pooled: 1,2,3,3,4,5 -> mean 3, population var 10/6. Producer tau1: 0, 2 -> mean 1, std 1.
    X = np.array([[0, 1, 2, 3, -1, -1, -1, 0, 0, 0, 0],
                  [2, 3, 4, 5, -3, -3, -3, 0, 0, 0, 0]], dtype=float)
    scaler = ConsumerScaler(NAMES).fit(X)
    Z = scaler.transform(X)
    s = np.sqrt(10 / 6)
    np.testing.assert_allclose(Z[:, IDX["tau1"]], [-1, 1])
    np.testing.assert_allclose(Z[0, [IDX["tau2"], IDX["tau3"], IDX["tau4"]]], [-2 / s, -1 / s, 0], atol=1e-12)
    np.testing.assert_allclose(Z[1, [IDX["tau2"], IDX["tau3"], IDX["tau4"]]], [0, 1 / s, 2 / s], atol=1e-12)
    # p consumers pooled: -1,-1,-1,-3,-3,-3 -> mean -2, std 1
    np.testing.assert_allclose(Z[:, IDX["p2"]], [1, -1])
    # g is constant: std falls back to 1 instead of dividing by zero
    np.testing.assert_allclose(Z[:, IDX["g2"]], [0, 0])
    assert np.isfinite(Z).all()


def test_consumer_scaler_keeps_symmetry():
    X = _random_X(200, seed=1)
    scaler = ConsumerScaler(NAMES).fit(X)
    scaled_then_permuted = consumer_permutations(scaler.transform(X), NAMES)
    permuted_then_scaled = [scaler.transform(P) for P in consumer_permutations(X, NAMES)]
    for a, b in zip(scaled_then_permuted, permuted_then_scaled, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_consumer_scaler_uses_only_the_rows_it_is_fitted_on():
    X = _random_X(100, seed=2)
    a = ConsumerScaler(NAMES).fit(X[:50])
    b = ConsumerScaler(NAMES).fit(X[:50])
    np.testing.assert_array_equal(a.mean_, b.mean_)
    assert not np.allclose(a.mean_, ConsumerScaler(NAMES).fit(X).mean_)


# --- permutations and augmentation ----------------------------------------------------------

def test_consumer_permutations_swap_whole_consumers():
    X = _row()
    perms = consumer_permutations(X, NAMES)
    assert len(perms) == 6
    np.testing.assert_array_equal(perms[0], X)                     # identity first
    # consumers 2 and 3 exchanged, 4 fixed: their (tau, p, g) triples move together
    expected = _row(tau=(1, 3, 2, 4), p=(-1, -6, -2), g=(10, 30, 20, 40))
    assert sum(np.array_equal(P, expected) for P in perms) == 1


def test_permutation_moves_tau_p_g_of_a_consumer_together():
    # consumer j has tau = j, p = -j, g = 10 j (j = 2, 3, 4)
    X = np.array([[1.0, 2, 3, 4, -2, -3, -4, 10, 20, 30, 40]])
    for P in consumer_permutations(X, NAMES):
        for k in (2, 3, 4):
            j = P[0, IDX[f"tau{k}"]]
            assert P[0, IDX[f"p{k}"]] == -j and P[0, IDX[f"g{k}"]] == 10 * j
        assert P[0, IDX["tau1"]] == 1 and P[0, IDX["g1"]] == 10     # producer fixed


def test_consumer_permutations_cover_all_six_orderings():
    X = np.array([[1.0, 2, 3, 4, -2, -3, -4, 10, 20, 30, 40]])
    orders = {tuple(P[0, [IDX["tau2"], IDX["tau3"], IDX["tau4"]]]) for P in consumer_permutations(X, NAMES)}
    assert orders == set(itertools.permutations((2.0, 3.0, 4.0)))


def test_augmentation_has_6n_rows_and_the_right_columns():
    X = _random_X(7, seed=3)
    y = np.array([0, 1, 1, 0, 1, 0, 0])
    Xa, ya = augment_orderings(X, y, NAMES)
    assert Xa.shape == (42, 11) and ya.shape == (42,)
    np.testing.assert_array_equal(Xa[:7], X)
    np.testing.assert_array_equal(ya, np.tile(y, 6))
    producer = [IDX[c] for c in ("tau1", "g1")]
    np.testing.assert_array_equal(Xa[:, producer], np.tile(X[:, producer], (6, 1)))
    # the multiset of consumer values is unchanged in every row
    cons = [IDX[f"{k}{i}"] for k in ("tau", "p", "g") for i in (2, 3, 4)]
    np.testing.assert_allclose(np.sort(Xa[:, cons], axis=1), np.sort(np.tile(X[:, cons], (6, 1)), axis=1))


def test_augmented_fit_sees_only_6x_the_training_rows(cfg, monkeypatch):
    seen = {}
    real = symmetric.train_minibatch

    def spy(model, X_train, y_train, X_val, y_val, **kw):
        seen["train"], seen["val"] = len(X_train), len(X_val)
        return real(model, X_train, y_train, X_val, y_val, **kw)

    monkeypatch.setattr(symmetric, "train_minibatch", spy)
    X, y = _random_X(60, seed=4), np.arange(60) % 2
    fit_augmented_mlp(X[:40], y[:40], X[40:], y[40:], NAMES, cfg.extended.augmented_mlp, seed=0)
    assert seen == {"train": 240, "val": 20}


# --- invariance -----------------------------------------------------------------------------

def _wild_symmetric(seed=0):
    torch.manual_seed(seed)
    net = SymmetricNet(16, names=NAMES)
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(3.0)                      # make the output depend visibly on the input
    return net.eval()


def test_symmetric_net_is_exactly_permutation_invariant():
    net = _wild_symmetric()
    X = _random_X(64, seed=5)
    with torch.no_grad():
        base = net(_tensor(X))
        assert base.std() > 1e-3             # the test would be vacuous on a constant output
        for P in consumer_permutations(X, NAMES):
            torch.testing.assert_close(net(_tensor(P)), base, atol=1e-5, rtol=0)


def test_symmetric_net_flip_rate_is_zero():
    net = _wild_symmetric(seed=1)
    X = _random_X(300, seed=6)

    def predict(A):
        with torch.no_grad():
            return (net(_tensor(A)).numpy().ravel() >= 0).astype(int)

    assert 0.1 < predict(X).mean() < 0.9      # both classes occur
    assert flip_rate(predict, X, NAMES) == 0.0


def test_plain_mlp_is_not_invariant():
    torch.manual_seed(0)
    net = PlainMLP(11, (16, 16)).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(3.0)
    X = _random_X(64, seed=7)
    with torch.no_grad():
        outs = [net(_tensor(P)).numpy() for P in consumer_permutations(X, NAMES)]
    assert max(np.abs(o - outs[0]).max() for o in outs[1:]) > 1e-2

    def predict(A):
        with torch.no_grad():
            return (net(_tensor(A)).numpy().ravel() >= 0).astype(int)

    assert flip_rate(predict, X, NAMES) > 0.0


def test_flip_rate_hand_example():
    X = np.array([[1.0, 2, 3, 4, -2, -3, -4, 10, 20, 30, 40],
                  [1.0, 5, 5, 5, -1, -1, -1, 10, 10, 10, 10]])

    def by_tau2(A):                         # class 1 iff tau2 > 2.5: depends on the order
        return (A[:, IDX["tau2"]] > 2.5).astype(int)

    # row 0 changes under some reordering (tau2 in {2,3,4}); row 1 never does (all consumers equal)
    assert flip_rate(by_tau2, X, NAMES) == 0.5


# --- training -------------------------------------------------------------------------------

def test_early_stopping_restores_the_best_epoch():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 11))
    y_train = (X[:, 0] > 0).astype(int)
    Xv = rng.normal(size=(100, 11))
    y_val = (Xv[:, 0] <= 0).astype(int)      # opposite relation: validation loss rises as training fits
    torch.manual_seed(0)
    net = PlainMLP(11, (8,))
    res = train_minibatch(net, X, y_train, Xv, y_val, learning_rate=0.01, batch_size=50,
                          max_epochs=40, patience=3, seed=0)
    h = res.history
    assert res.best_epoch == int(np.argmin(h["val_loss"].to_numpy())) + 1
    assert len(h) == res.best_epoch + 3 < 40                 # stopped after `patience` worse epochs
    net.eval()
    with torch.no_grad():
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            net(_tensor(Xv)).squeeze(1), torch.tensor(y_val, dtype=torch.float32)).item()
    assert loss == pytest.approx(h["val_loss"].min(), abs=1e-5)


def test_training_does_not_disturb_the_global_rng():
    X = _random_X(100, seed=8)
    y = (X[:, 0] > 0).astype(int)
    torch.manual_seed(5)
    net = PlainMLP(11, (4,))
    t_state, n_state = torch.get_rng_state(), np.random.get_state()
    train_minibatch(net, X, y, X, y, learning_rate=0.01, batch_size=32, max_epochs=3, patience=2, seed=3)
    assert torch.equal(t_state, torch.get_rng_state())
    assert np.random.get_state()[1].tolist() == n_state[1].tolist()


def _small_problem(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(300, 11))
    y = (X[:, [IDX["tau2"], IDX["tau3"], IDX["tau4"]]].mean(axis=1) > 0).astype(int)
    return X[:200], y[:200], X[200:], y[200:]


def test_fit_symmetric_is_deterministic(cfg):
    Xt, yt, Xv, yv = _small_problem()
    small = type(cfg.extended.symmetric)(**{**cfg.extended.symmetric.__dict__, "width": 8, "max_epochs": 5})
    a = fit_symmetric(Xt, yt, Xv, yv, NAMES, small, seed=11)
    b = fit_symmetric(Xt, yt, Xv, yv, NAMES, small, seed=11)
    c = fit_symmetric(Xt, yt, Xv, yv, NAMES, small, seed=12)
    np.testing.assert_array_equal(a.predict_proba(Xv), b.predict_proba(Xv))
    assert not np.array_equal(a.predict_proba(Xv), c.predict_proba(Xv))
    assert a.history.equals(b.history)


def test_fitted_symmetric_model_is_invariant_and_learns(cfg):
    Xt, yt, Xv, yv = _small_problem(seed=1)
    small = type(cfg.extended.symmetric)(**{**cfg.extended.symmetric.__dict__, "width": 16, "max_epochs": 30})
    model = fit_symmetric(Xt, yt, Xv, yv, NAMES, small, seed=0)
    p = model.predict_proba(Xv)
    assert ((p >= 0) & (p <= 1)).all()
    assert (model.predict(Xv) == yv).mean() > 0.8
    for P in consumer_permutations(Xv, NAMES):
        np.testing.assert_allclose(model.predict_proba(P), p, atol=1e-5)
    assert flip_rate(model.predict, Xv, NAMES) == 0.0


def test_fit_augmented_mlp_is_deterministic(cfg):
    Xt, yt, Xv, yv = _small_problem(seed=2)
    small = type(cfg.extended.augmented_mlp)(**{**cfg.extended.augmented_mlp.__dict__, "hidden": (8,),
                                                "max_epochs": 3})
    a = fit_augmented_mlp(Xt, yt, Xv, yv, NAMES, small, seed=4)
    b = fit_augmented_mlp(Xt, yt, Xv, yv, NAMES, small, seed=4)
    np.testing.assert_array_equal(a.predict_proba(Xv), b.predict_proba(Xv))


def test_plain_mlp_control_uses_the_symmetric_nets_protocol(cfg):
    sym, plain = cfg.extended.symmetric, cfg.extended.plain_mlp
    assert (plain.learning_rate, plain.batch_size, plain.max_epochs, plain.patience) == (
        sym.learning_rate, sym.batch_size, sym.max_epochs, sym.patience)
    assert plain.hidden == cfg.extended.augmented_mlp.hidden


def test_fit_plain_mlp_trains_on_the_rows_as_given_and_is_deterministic(cfg, monkeypatch):
    Xt, yt, Xv, yv = _small_problem(seed=2)
    small = type(cfg.extended.plain_mlp)(**{**cfg.extended.plain_mlp.__dict__, "hidden": (8,), "max_epochs": 3})

    def no_copies(*args, **kwargs):
        raise AssertionError("the plain control must not see reordered copies")

    monkeypatch.setattr(symmetric, "augment_orderings", no_copies)
    a = fit_plain_mlp(Xt, yt, Xv, yv, NAMES, small, seed=4)
    b = fit_plain_mlp(Xt, yt, Xv, yv, NAMES, small, seed=4)
    np.testing.assert_array_equal(a.predict_proba(Xv), b.predict_proba(Xv))
    assert flip_rate(a.predict, Xv, NAMES) > 0.0          # no symmetry was built in or trained in


def test_parameter_counts_by_hand():
    # plain: 11*64+64 + 64*64+64 + 64+1 = 768 + 4160 + 65
    assert count_parameters(PlainMLP(len(NAMES), (64, 64))) == 4993
    # symmetric: phi 5*64+64 + 64*64+64 = 384 + 4160, rho 66*64+64 + 64+1 = 4288 + 65
    assert count_parameters(SymmetricNet(64)) == 8897
