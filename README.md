# Enhanced Automatic Shifted Log Transformer (EASLT)

EASLT is a scikit-learn-compatible, per-feature transformer that compares an
identity mapping with a family of shifted-log mappings using cross-validation.
The implementation prioritizes fixed fitted parameters, explicit logarithm
domains, and mathematically honest inverse-transform behavior.

> **Important:** normalizing a sample's shape does not prove that its population
> is Gaussian. Evaluate the transformation on held-out data and compare it with
> appropriate baselines such as Yeo-Johnson and Box-Cox.

## Installation

```bash
pip install EASLT
```

## Quick start

```python
import numpy as np
from EASLT import AutomaticShiftedLogTransformer

rng = np.random.default_rng(42)
X = np.column_stack([
    rng.exponential(scale=2.0, size=1000),
    rng.normal(size=1000),
    rng.lognormal(size=1000),
])

transformer = AutomaticShiftedLogTransformer(random_state=42)
X_transformed = transformer.fit_transform(X)
X_reconstructed = transformer.inverse_transform(X_transformed)

print(transformer.get_transformation_summary())
print(transformer.evaluate_transformation_quality(X))
```

For a pandas DataFrame, output remains a DataFrame with the same index and
column names. For NumPy input, output is a NumPy array. NaNs are preserved;
positive and negative infinity are rejected.

## Selection method

Each feature is evaluated independently. EASLT compares identity against
candidate shifted-log branches:


$$T_0(x) = \log_{10}(x + s + 1)$$

$$T_{\beta \gt 0}(x) = \log_{10}(x + s + \beta)$$

$$T_{\beta \lt 0}(x) = \log_{10}(M - (x + s) + |\beta| + 1)$$


where `s` and `M=max(x+s)` are estimated on the training fold and held fixed
when that fold's validation data are transformed. Beta zero is a genuine log
branch; identity is represented separately.

The hybrid objective combines four shape diagnostics: Wasserstein distance to
standard-normal quantiles, Anderson-Darling statistic, absolute skewness, and
absolute excess kurtosis. Their scales are calibrated against finite-sample
Gaussian reference samples. Beta is selected by shuffled K-fold validation and
is applied only if its mean validation loss improves on identity by at least
`min_improvement`.

The default weights are pragmatic starting values, not theoretically optimal
constants. They should be tested in sensitivity analyses for research use.
The default candidate interval is sampled at 81 evenly spaced beta values.

## Parameters

```python
AutomaticShiftedLogTransformer(
    objective="hybrid",
    objective_weights=None,
    beta_range=(-8.0, 8.0),
    cv=5,
    min_improvement=0.05,
    min_fold_fraction=0.6,
    winsorize=False,
    winsor_quantiles=(0.01, 0.99),
    standardize=True,
    random_state=None,
    n_reference=256,
    epsilon=1e-12,
)
```

- `objective_weights`: optional weights for `wasserstein`,
  `anderson_darling`, `skewness`, and `kurtosis`; normalized internally.
- `beta_range`: either `(minimum, maximum)` or an explicit finite candidate list.
- `cv`: number of shuffled validation folds.
- `min_improvement`: minimum reduction in calibrated hybrid loss.
- `min_fold_fraction`: minimum fraction of validation folds that must individually improve over identity.
- `winsorize`: disabled by default. When enabled, fitted quantile thresholds are
  reused at transform time. Winsorization is inherently lossy; therefore
  `inverse_transform` raises when it is enabled rather than returning a false
  claim of exact reconstruction.
- `standardize`: apply training-set mean/scale after the selected mapping.
- `n_reference`: number of Gaussian reference samples used for finite-sample
  calibration. Larger values improve calibration stability but cost more time.

Features with fewer than 20 finite observations, or constant features, are
left as identity mappings (standardization may still be applied). NaNs are
preserved. Infinities are rejected. A transform-time domain violation raises
an error; fitted shifts are never silently changed to accommodate a new batch.

## Inverse transformation

With `winsorize=False`, inverse transformation reverses the fitted branch and
training-set standardization. It is exact up to floating-point round-off,
subject to floating-point overflow limits. With `winsorize=True`, exact recovery
is mathematically impossible because multiple original values are mapped to
the same clipped boundary; inverse transformation is deliberately disabled.

## API changes in 1.0.0

This is a correctness-first API redesign. The previous Monte Carlo weight
search, heuristic normality classifier, automatic winsorization, transform-time
shift adjustment, output clipping, and silent inverse fallbacks have been
removed. The constructor is intentionally not backward-compatible with the
0.0.x API. The previous Monte Carlo score-variance heuristic was not a
statistically justified way to estimate objective weights.

## Research caveats

- The objective weights and `min_improvement` are tunable design choices, not
  universal statistical constants.
- K-fold selection reduces direct training-score overfitting but does not
  replace a final untouched test set or nested evaluation in a benchmark.
- The method is univariate. Independent nonlinear transforms do not generally
  preserve Pearson correlations.
- Compare against identity, Yeo-Johnson, Box-Cox (where its domain permits),
  and QuantileTransformer on held-out data before making performance claims.
