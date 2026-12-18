"""Regression tests for the partial-export path."""

import numpy as np
import pytest
from .local_run import qualify
from .reconstruct import estimate, decode
from .places import match_arrays
from . import reconstruct


def test_decoder_preserves_every_decision():
    class Reversed:
        def predict(self, X):
            return 20 * (0.5 - X[:, 1])

    rng = np.random.default_rng(3)
    p = rng.random((188, 126), dtype="f4")
    b = rng.random(p.shape) > 0.5
    result = estimate(Reversed(), p, b)
    assert np.array_equal(result >= 0.365, b)
    assert result.min() >= 0 and result.max() <= 1


def test_no_raw_scores_in_decoder_queries(monkeypatch):
    p = np.full((188, 126), 0.4, "f4")

    class Zero:
        def predict(self, X):
            return np.zeros(len(X))

    def fake(fit, v2, raw):
        assert fit == [0] and set(raw) == {0}
        return Zero()

    monkeypatch.setattr(reconstruct, "decoder", fake)
    a = decode([0], [1], {0: p, 1: p}, {0: p}, {1: p > 0.5})
    assert np.all(a[1] < 0.365)


def test_mask_validation_gate():
    report = dict(
        overlap_oof=True,
        method="mask",
        audit={"delta": 0.001},
        all_val={"delta": 0.003},
        threshold=0.38,
    )
    qualify(report)
    for override in [
        dict(method="v2"),
        dict(overlap_oof=False),
        dict(audit={"delta": -0.004}),
        dict(all_val={"delta": 0.00299}),
    ]:
        with pytest.raises(ValueError):
            qualify({**report, **override})


def test_fast_matcher_equivalence():
    rng = np.random.default_rng(66)
    a = rng.random((90, 128), dtype="f4")
    a = np.sqrt(a / a.sum(1, keepdims=True))
    xy = rng.random((90, 2)) * 600
    for b in [a.copy(), a[:, ::-1].copy()]:
        standard = match_arrays((xy, a), (xy + 5, b))
        fast = match_arrays((xy, a), (xy + 5, b), screen=True)
        assert all(np.array_equal(i, j) for i, j in zip(standard, fast))
