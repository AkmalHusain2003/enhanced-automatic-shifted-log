import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from EASLT.EASLT import AutomaticShiftedLogTransformer, _forward, _inverse


@pytest.mark.parametrize("beta,kind", [(0.0, "zero"), (1.5, "positive"), (-1.5, "negative")])
def test_each_log_branch_round_trips(beta, kind):
    x = np.linspace(-2.0, 5.0, 101)
    shift = 2.0 + 1e-8
    max_shifted = np.max(x + shift)
    y = _forward(x, kind, beta, shift, max_shifted)
    recovered = _inverse(y, kind, beta, shift, max_shifted)
    np.testing.assert_allclose(recovered, x, rtol=1e-11, atol=1e-11)


def test_identity_is_distinct_from_zero_beta_log():
    x = np.array([0.0, 1.0, 2.0])
    logged = _forward(x, "zero", 0.0, 0.0, 2.0)
    np.testing.assert_allclose(logged, np.log10(x + 1.0))
    assert not np.allclose(logged, x)


def test_domain_violation_is_explicit():
    with pytest.raises(ValueError, match="domain violation"):
        _forward(np.array([-3.0]), "zero", 0.0, 0.0, -3.0)


def _small_transformer(**kwargs):
    params = {"beta_range": (-2.0, 2.0), "cv": 3, "n_reference": 32,
              "min_improvement": 0.0, "random_state": 7}
    params.update(kwargs)
    return AutomaticShiftedLogTransformer(**params)


def test_round_trip_and_batch_independence():
    rng = np.random.default_rng(11)
    x = rng.lognormal(mean=0.2, sigma=0.8, size=(120, 2))
    transformer = _small_transformer().fit(x)
    whole = transformer.transform(x)
    pieces = np.vstack([transformer.transform(x[:37]), transformer.transform(x[37:])])
    np.testing.assert_allclose(whole, pieces, rtol=0, atol=0)
    recovered = transformer.inverse_transform(whole)
    np.testing.assert_allclose(recovered, x, rtol=1e-10, atol=1e-10)


def test_dataframe_schema_and_names_are_preserved():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"a": rng.exponential(size=80), "b": rng.normal(size=80)})
    transformer = _small_transformer().fit(frame)
    result = transformer.transform(frame)
    assert isinstance(result, pd.DataFrame)
    assert result.columns.tolist() == ["a", "b"]
    assert result.index.equals(frame.index)
    assert transformer.get_feature_names_out().tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="columns and order"):
        transformer.transform(frame[["b", "a"]])


def test_nan_positions_are_preserved():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
                  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0,
                  20.0, 21.0, 22.0, 23.0, 24.0])
    transformer = _small_transformer().fit(x)
    transformed = transformer.transform(x)
    assert np.isnan(transformed[2])
    recovered = transformer.inverse_transform(transformed)
    assert np.isnan(recovered[2])
    np.testing.assert_allclose(recovered[np.isfinite(x), 0], x[np.isfinite(x)], atol=1e-10)


def test_infinity_is_rejected():
    with pytest.raises(ValueError, match="infinities"):
        _small_transformer().fit(np.array([1.0, 2.0, np.inf]))


def test_winsorization_disables_inverse():
    x = np.linspace(0.0, 10.0, 80)
    transformer = _small_transformer(winsorize=True).fit(x)
    z = transformer.transform(x)
    with pytest.raises(ValueError, match="mathematically lossy"):
        transformer.inverse_transform(z)


def test_constant_feature_is_safe_and_reversible():
    x = np.full((30, 1), 4.2)
    transformer = _small_transformer().fit(x)
    z = transformer.transform(x)
    np.testing.assert_allclose(z, 0.0, atol=1e-14)
    np.testing.assert_allclose(transformer.inverse_transform(z), x)


def test_estimator_is_sklearn_cloneable():
    estimator = _small_transformer()
    cloned = clone(estimator)
    assert cloned.get_params() == estimator.get_params()


def test_fit_does_not_mutate_global_numpy_rng():
    np.random.seed(1234)
    expected = np.random.random(4)
    np.random.seed(1234)
    x = np.random.default_rng(9).exponential(size=100)
    _small_transformer().fit(x)
    actual = np.random.random(4)
    np.testing.assert_array_equal(actual, expected)
