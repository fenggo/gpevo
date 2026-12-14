"""NumpyStandardScaler is bit-for-bit equivalent to sklearn's StandardScaler.

The GP training input must not change when the sklearn import is dropped: a
single different standardised value would change the fitted models and every
density/energy prediction.  These tests compare against sklearn when it is
available (dev dependency), and always check the numpy behaviour itself.
"""
from __future__ import annotations

import numpy as np
import pytest

from gpevo.uspexkit.utils import NumpyStandardScaler


def test_fit_transform_matches_sklearn_on_real_database():
    sklearn = pytest.importorskip("sklearn.preprocessing")
    path = "bt22/data/feature_mlp.csv"
    try:
        X = np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]
    except OSError:
        pytest.skip("bt22 training data not present")

    expected = sklearn.StandardScaler().fit_transform(X)
    actual = NumpyStandardScaler().fit_transform(X)
    assert np.array_equal(actual, expected)


def test_fit_transform_matches_sklearn_on_constant_and_tiny_columns():
    sklearn = pytest.importorskip("sklearn.preprocessing")
    X = np.array([[1.0, 5.0, 1e-16, -2.0],
                  [2.0, 5.0, 2e-16, -2.0],
                  [3.0, 5.0, 3e-16, -2.0]])
    expected = sklearn.StandardScaler().fit_transform(X)
    actual = NumpyStandardScaler().fit_transform(X)
    assert np.array_equal(actual, expected)
    # Truly constant columns get scale=1.0 -> transformed value 0.  The
    # 1e-16 column is near-constant but NOT collapsed by sklearn's error
    # bound, so it keeps a real std and must not be forced to 0 here.
    assert np.all(actual[:, [1, 3]] == 0.0)
    assert np.any(actual[:, 2] != 0.0)


def test_transform_matches_sklearn_for_a_single_query_row():
    sklearn = pytest.importorskip("sklearn.preprocessing")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]])
    query = np.array([[2.0, 3.0]])
    expected = sklearn.StandardScaler().fit(X).transform(query)
    actual = NumpyStandardScaler().fit(X).transform(query)
    assert np.array_equal(actual, expected)


def test_fit_returns_self_and_exposes_mean_and_scale():
    scaler = NumpyStandardScaler()
    assert scaler.fit(np.array([[1.0], [3.0]])) is scaler
    assert scaler.mean_[0] == 2.0
    assert np.isclose(scaler.scale_[0], 1.0)     # population std of [1, 3]


def test_production_modules_no_longer_import_sklearn_preprocessing():
    """The shared standardisation path must not need sklearn at import time."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    for rel in ("gpevo/uspexkit/core.py", "gpevo/tools/gpt.py",
                "gpevo/FunctionFolder/USPEX/src/gp_ml.py"):
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "sklearn.preprocessing" not in node.module, rel
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("sklearn.preprocessing")
                               for a in node.names), rel
