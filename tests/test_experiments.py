import numpy as np
import pytest

from experiments import (
    format_rank,
    rank_results,
    run_experiment,
    sample_learning_rates,
    split_train_val,
)
from network import TwoLayerNet


@pytest.fixture
def samples():
    rng = np.random.default_rng(0)
    return rng.random((300, 784)), rng.integers(0, 10, 300)


def test_split_train_val_is_disjoint_and_deterministic():
    y = np.arange(100)
    x = y[:, None]
    (xa, ya), (xb, yb) = split_train_val(x, y)
    assert len(ya) == 90 and len(yb) == 10
    assert set(ya).isdisjoint(yb)
    assert set(ya) | set(yb) == set(y)
    assert np.array_equal(xa[:, 0], ya)
    assert np.array_equal(xb[:, 0], yb)
    (_, ya_again), (_, yb_again) = split_train_val(x, y)
    assert np.array_equal(ya, ya_again)
    assert np.array_equal(yb, yb_again)


def test_sample_learning_rates_range_and_seed():
    rates = sample_learning_rates()
    assert rates.shape == (10,)
    assert np.all((rates >= 1e-3) & (rates <= 1e-2))
    assert np.array_equal(rates, sample_learning_rates())


def test_run_experiment_is_reproducible(samples):
    x, y = samples
    args = ("Adam", 0.003, True, x[:240], y[:240], x[240:], y[240:])
    first = run_experiment(*args, epochs=2, batch_size=64)
    second = run_experiment(*args, epochs=2, batch_size=64)
    assert len(first["loss_history"]) == 2
    assert 0.0 <= first["val_acc"] <= 1.0
    assert first["loss_history"] == second["loss_history"]
    assert first["val_acc"] == second["val_acc"]


def test_batchnorm_flag_keeps_same_initial_weights():
    on = TwoLayerNet(seed=0, use_batchnorm=True)
    off = TwoLayerNet(seed=0)
    for key in ("W1", "b1", "W2", "b2"):
        assert np.array_equal(on.params[key], off.params[key])


def test_run_experiment_rejects_unknown_optimizer(samples):
    x, y = samples
    with pytest.raises(ValueError):
        run_experiment("RMSprop", 0.01, True, x, y, x, y, epochs=1)


def test_format_rank_matches_spec():
    result = {"val_acc": 0.98, "optimizer": "Adam", "lr": 0.0032}
    assert format_rank(1, result) == "Best-1 (val acc: 0.9800) | optimizer: Adam, lr: 0.0032"


def test_rank_results_sorts_by_val_acc():
    results = [{"val_acc": 0.5}, {"val_acc": 0.7}, {"val_acc": 0.7}]
    ranked = rank_results(results)
    assert [result["val_acc"] for result in ranked] == [0.7, 0.7, 0.5]
    assert ranked[0] is results[1] and ranked[1] is results[2]
