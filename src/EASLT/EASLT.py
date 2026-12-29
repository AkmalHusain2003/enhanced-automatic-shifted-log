"""Correctness-first implementation of the Enhanced Automatic Shifted Log Transformer.

The estimator selects a univariate shifted-log branch by cross-validated hybrid
normality loss. Fitted domain and scaling parameters are immutable at transform time, so transforming a batch never changes the learned mapping.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


def _as_2d_numeric(X):
    is_frame = isinstance(X, pd.DataFrame)
    if is_frame:
        frame = X.copy()
        try:
            values = frame.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("All input columns must be numeric.") from exc
        names = np.asarray(frame.columns, dtype=object)
        index = frame.index
    else:
        values = np.asarray(X, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2:
            raise ValueError("X must be a 1D or 2D numeric array.")
        names = None
        index = None
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("X must contain at least one row and one feature.")
    if np.isinf(values).any():
        raise ValueError("Input contains +inf or -inf. Replace infinities before fitting or transforming.")
    return values, is_frame, names, index


def _fit_shift(x, epsilon):
    """Smallest non-negative shift with a numerical safety margin."""
    xmin = float(np.min(x))
    return max(0.0, -xmin + max(epsilon, 1e-10))


def _forward(x, kind, beta, shift, max_shifted, epsilon=1e-12):
    """Apply one explicitly selected branch; never modifies fitted parameters."""
    x = np.asarray(x, dtype=float)
    shifted = x + shift
    if kind == "identity":
        return x.copy()
    if kind == "zero":
        arg = shifted + 1.0
    elif kind == "positive":
        arg = shifted + beta
    elif kind == "negative":
        arg = max_shifted - shifted + abs(beta) + 1.0
    else:
        raise ValueError(f"Unknown transformation kind: {kind}")
    if np.any(np.isfinite(arg) & (arg <= 0)):
        raise ValueError("Transformation domain violation: logarithm argument must be positive.")
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        out = np.log10(arg)
    if not np.isfinite(out[np.isfinite(x)]).all():
        raise ValueError("Transformation produced a non-finite value.")
    return out


def _inverse(y, kind, beta, shift, max_shifted):
    y = np.asarray(y, dtype=float)
    with np.errstate(over="raise", invalid="raise"):
        powered = np.power(10.0, y)
    if kind == "identity":
        return y.copy()
    if kind == "zero":
        return powered - 1.0 - shift
    if kind == "positive":
        return powered - beta - shift
    if kind == "negative":
        return max_shifted + abs(beta) + 1.0 - powered - shift
    raise ValueError("Unknown transformation kind: {}".format(kind))


def _shape_metrics(x):
    """Shape-only normality diagnostics (location/scale invariant)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8 or np.std(x) <= np.finfo(float).eps:
        return np.array([np.inf, np.inf, np.inf, np.inf], dtype=float)
    z = (x - np.mean(x)) / np.std(x, ddof=0)
    n = z.size
    probs = (np.arange(1, n + 1, dtype=float) - 0.5) / n
    gaussian_q = ndtri(probs)
    wasserstein = float(np.mean(np.abs(np.sort(z) - gaussian_q)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            ad = float(stats.anderson(z, dist="norm").statistic)
    except (ValueError, FloatingPointError, OverflowError):
        ad = np.inf
    skewness = float(abs(stats.skew(z, bias=False)))
    excess_kurtosis = float(abs(stats.kurtosis(z, fisher=True, bias=False)))
    return np.array([wasserstein, ad, skewness, excess_kurtosis])


class AutomaticShiftedLogTransformer(BaseEstimator, TransformerMixin):
    """Automatically select an identity or shifted-log transform per feature.

    Parameters
    ----------
    objective : {'hybrid'}, default='hybrid'
        Cross-validated normality objective. The current implementation uses
        Wasserstein distance to standard-normal quantiles, Anderson-Darling,
        absolute skewness and absolute excess kurtosis.
    objective_weights : dict or None
        Non-negative weights for the four objective components. Defaults to
        {'wasserstein': .35, 'anderson_darling': .35, 'skewness': .15,
        'kurtosis': .15}.
    beta_range : tuple or array-like, default=(-8, 8)
        Inclusive search interval when a tuple is supplied. A sequence is used
        as the exact candidate set. Beta zero is a distinct log branch.
    cv : int, default=5
        Number of shuffled folds used to select beta. Small datasets use fewer
        folds; fewer than 20 finite observations are left untransformed.
    min_improvement : float, default=0.05
        Minimum reduction in calibrated objective units required to apply a
        nonlinear transform.
    min_fold_fraction : float, default=0.6
        Minimum fraction of validation folds that must improve over identity.
    winsorize : bool, default=False
        If True, clip using fitted quantile limits. This is lossy, so
        inverse_transform intentionally raises rather than claiming exactness.
    winsor_quantiles : tuple, default=(0.01, 0.99)
        Lower and upper fitted quantiles used when winsorize=True.
    standardize : bool, default=True
        Standardize transformed values using training-set mean and scale.
    random_state : int or None
        Reproducible fold and Gaussian-reference simulation seed.
    n_reference : int, default=256
        Number of Gaussian reference samples used to calibrate objective scales.
    epsilon : float, default=1e-12
        Numerical tolerance.
    """

    def __init__(self, objective="hybrid", objective_weights=None,
                 beta_range=(-8.0, 8.0), cv=5, min_improvement=0.05,
                 min_fold_fraction=0.6, winsorize=False, winsor_quantiles=(0.01, 0.99),
                 standardize=True, random_state=None, n_reference=256,
                 epsilon=1e-12):
        self.objective = objective
        self.objective_weights = objective_weights
        self.beta_range = beta_range
        self.cv = cv
        self.min_improvement = min_improvement
        self.min_fold_fraction = min_fold_fraction
        self.winsorize = winsorize
        self.winsor_quantiles = winsor_quantiles
        self.standardize = standardize
        self.random_state = random_state
        self.n_reference = n_reference
        self.epsilon = epsilon

    def _validate_hyperparameters(self):
        if self.objective != "hybrid":
            raise ValueError("objective must be 'hybrid'.")
        if not isinstance(self.cv, int) or self.cv < 2:
            raise ValueError("cv must be an integer >= 2.")
        if not np.isfinite(self.min_improvement) or self.min_improvement < 0:
            raise ValueError("min_improvement must be finite and non-negative.")
        if not (0.5 <= self.min_fold_fraction <= 1.0):
            raise ValueError("min_fold_fraction must be in [0.5, 1.0].")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive.")
        if not isinstance(self.n_reference, int) or self.n_reference < 32:
            raise ValueError("n_reference must be an integer >= 32.")
        q = self.winsor_quantiles
        if len(q) != 2 or not (0 <= q[0] < q[1] <= 1):
            raise ValueError("winsor_quantiles must satisfy 0 <= lower < upper <= 1.")
        weights = self.objective_weights if self.objective_weights is not None else {
            "wasserstein": 0.35, "anderson_darling": 0.35,
            "skewness": 0.15, "kurtosis": 0.15}
        required = ("wasserstein", "anderson_darling", "skewness", "kurtosis")
        if set(weights) != set(required):
            raise ValueError("objective_weights must contain exactly: {}".format(", ".join(required)))
        vals = np.asarray([weights[k] for k in required], dtype=float)
        if not np.isfinite(vals).all() or np.any(vals < 0) or vals.sum() <= 0:
            raise ValueError("objective_weights must be finite, non-negative and not all zero.")
        self.objective_weights_ = vals / vals.sum()
        if isinstance(self.beta_range, tuple) and len(self.beta_range) == 2:
            lo, hi = map(float, self.beta_range)
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ValueError("beta_range tuple must be finite and increasing.")
            candidates = np.linspace(lo, hi, 81)
        else:
            candidates = np.asarray(list(self.beta_range), dtype=float)
            if candidates.ndim != 1 or candidates.size == 0 or not np.isfinite(candidates).all():
                raise ValueError("beta_range must be a finite non-empty 1D sequence or (min, max).")
        self.beta_candidates_ = np.unique(candidates)

    def _calibration(self, n, rng):
        """Finite-sample Gaussian medians and MAD scales for metric calibration."""
        samples = rng.standard_normal((self.n_reference, n))
        metrics = np.vstack([_shape_metrics(row) for row in samples])
        med = np.nanmedian(metrics, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(metrics - med), axis=0)
        mad = np.where(np.isfinite(mad) & (mad > self.epsilon), mad, 1.0)
        return med, mad

    def _loss(self, x, calibration):
        metrics = _shape_metrics(x)
        if not np.isfinite(metrics).all():
            return np.inf
        med, scale = calibration
        calibrated = (metrics - med) / scale
        return float(np.dot(self.objective_weights_, calibrated))

    @staticmethod
    def _branch(beta):
        if abs(float(beta)) <= 1e-14:
            return "zero"
        return "positive" if beta > 0 else "negative"

    def _fit_mapping(self, x, beta):
        shift = _fit_shift(x, self.epsilon)
        max_shifted = float(np.max(x + shift))
        kind = self._branch(beta)
        transformed = _forward(x, kind, float(beta), shift, max_shifted, self.epsilon)
        return kind, float(beta), shift, max_shifted, transformed

    def _select_feature(self, x, rng):
        n = len(x)
        if n < 20 or np.std(x) <= self.epsilon:
            return {"kind": "identity", "beta": None, "shift": 0.0,
                    "max_shifted": None, "cv_loss_identity": np.nan,
                    "cv_loss_selected": np.nan, "improvement": 0.0,
                    "selection": "identity_insufficient_or_constant"}

        n_splits = min(self.cv, max(2, n // 8))
        splitter = KFold(n_splits=n_splits, shuffle=True,
                         random_state=self.random_state)
        folds = list(splitter.split(x))
        # Reuse the same Gaussian reference calibration for equal fold sizes
        # across all features, avoiding feature-specific calibration noise.
        def calibration_for(size):
            if size not in self._calibration_cache_:
                self._calibration_cache_[size] = self._calibration(size, rng)
            return self._calibration_cache_[size]

        identity_losses = []
        for _, valid_idx in folds:
            valid = x[valid_idx]
            identity_losses.append(self._loss(valid, calibration_for(len(valid))))
        identity_loss = float(np.mean(identity_losses))

        best_loss = np.inf
        best_beta = None
        best_fold_losses = None
        for beta in self.beta_candidates_:
            fold_losses = []
            valid_candidate = True
            for train_idx, valid_idx in folds:
                train, valid = x[train_idx], x[valid_idx]
                try:
                    kind, b, shift, max_shifted, _ = self._fit_mapping(train, beta)
                    mapped = _forward(valid, kind, b, shift, max_shifted, self.epsilon)
                    loss = self._loss(mapped, calibration_for(len(valid)))
                except (ValueError, FloatingPointError, OverflowError):
                    valid_candidate = False
                    break
                if not np.isfinite(loss):
                    valid_candidate = False
                    break
                fold_losses.append(loss)
            if valid_candidate and fold_losses:
                candidate_loss = float(np.mean(fold_losses))
                if candidate_loss < best_loss:
                    best_loss, best_beta = candidate_loss, float(beta)
                    best_fold_losses = list(fold_losses)

        improvement = identity_loss - best_loss
        fold_improvements = (np.asarray(identity_losses) - np.asarray(best_fold_losses)
                             if best_fold_losses is not None else np.asarray([]))
        fold_fraction = (float(np.mean(fold_improvements > 0))
                         if fold_improvements.size else 0.0)
        if (best_beta is None or not np.isfinite(improvement)
                or improvement < self.min_improvement
                or fold_fraction < self.min_fold_fraction):
            return {"kind": "identity", "beta": None, "shift": 0.0,
                    "max_shifted": None, "cv_loss_identity": identity_loss,
                    "cv_loss_selected": identity_loss, "improvement": 0.0,
                    "fold_improvement_fraction": fold_fraction,
                    "selection": "identity_no_material_improvement"}

        kind, beta, shift, max_shifted, _ = self._fit_mapping(x, best_beta)
        return {"kind": kind, "beta": beta, "shift": shift,
                "max_shifted": max_shifted, "cv_loss_identity": identity_loss,
                "cv_loss_selected": best_loss, "improvement": improvement,
                "fold_improvement_fraction": fold_fraction,
                "selection": "cross_validated_shifted_log"}

    def fit(self, X, y=None):
        self._validate_hyperparameters()
        values, is_frame, names, _ = _as_2d_numeric(X)
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = names if is_frame else None
        self._input_was_dataframe_ = is_frame
        self.params_ = {}
        self.winsor_params_ = {}
        self.data_profiles_ = {}
        self._calibration_cache_ = {}
        rng = np.random.default_rng(self.random_state)

        for j in range(self.n_features_in_):
            x = values[:, j]
            finite = np.isfinite(x)
            clean = x[finite]
            if clean.size == 0:
                raise ValueError(f"Feature at column index {j} contains no finite observations.")
            if self.winsorize:
                lower, upper = np.quantile(clean, self.winsor_quantiles)
            else:
                lower, upper = -np.inf, np.inf
            clipped = np.clip(clean, lower, upper)
            selected = self._select_feature(clipped, rng)
            kind = selected["kind"]
            if kind == "identity":
                mapped = clipped.copy()
            else:
                mapped = _forward(clipped, kind, selected["beta"],
                                  selected["shift"], selected["max_shifted"], self.epsilon)
            is_constant = float(np.std(clipped, ddof=0)) <= self.epsilon
            mean = (float(mapped[0]) if is_constant else float(np.mean(mapped))) if self.standardize else 0.0
            scale = float(np.std(mapped, ddof=0)) if self.standardize else 1.0
            if not np.isfinite(scale) or scale <= self.epsilon:
                scale = 1.0
            self.params_[j] = dict(selected, mean=mean, scale=scale,
                                   winsor_lower=float(lower), winsor_upper=float(upper),
                                   n_samples=int(clean.size))
            self.data_profiles_[j] = {
                "n_samples": int(clean.size),
                "skewness": float(stats.skew(clean, bias=False)) if clean.size > 2 and np.std(clean) > self.epsilon else 0.0,
                "excess_kurtosis": float(stats.kurtosis(clean, fisher=True, bias=False)) if clean.size > 3 and np.std(clean) > self.epsilon else 0.0,
            }
        self.is_fitted_ = True
        return self

    def _check_fitted(self):
        if not getattr(self, "is_fitted_", False):
            raise ValueError("Transformer must be fitted before calling this method.")

    def _check_schema(self, values, names):
        if values.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {values.shape[1]} features; expected {self.n_features_in_}.")
        if self.feature_names_in_ is not None:
            if names is None:
                raise ValueError("This transformer was fitted with named DataFrame columns; transform must use a DataFrame.")
            if list(names) != list(self.feature_names_in_):
                raise ValueError("DataFrame columns and order must match the fitted feature names.")

    def transform(self, X):
        self._check_fitted()
        values, is_frame, names, index = _as_2d_numeric(X)
        self._check_schema(values, names)
        out = np.full(values.shape, np.nan, dtype=float)
        for j in range(self.n_features_in_):
            x = values[:, j]
            finite = np.isfinite(x)
            p = self.params_[j]
            clipped = np.clip(x[finite], p["winsor_lower"], p["winsor_upper"])
            if p["kind"] == "identity":
                mapped = clipped
            else:
                mapped = _forward(clipped, p["kind"], p["beta"], p["shift"],
                                  p["max_shifted"], self.epsilon)
            out[finite, j] = (mapped - p["mean"]) / p["scale"]
        if is_frame:
            return pd.DataFrame(out, index=index, columns=names)
        return out

    def inverse_transform(self, X):
        self._check_fitted()
        if self.winsorize:
            raise ValueError("inverse_transform is unavailable when winsorize=True: clipping is mathematically lossy.")
        values, is_frame, names, index = _as_2d_numeric(X)
        self._check_schema(values, names)
        out = np.full(values.shape, np.nan, dtype=float)
        for j in range(self.n_features_in_):
            z = values[:, j]
            finite = np.isfinite(z)
            p = self.params_[j]
            unscaled = z[finite] * p["scale"] + p["mean"]
            out[finite, j] = _inverse(unscaled, p["kind"], p["beta"],
                                      p["shift"], p["max_shifted"])
        if is_frame:
            return pd.DataFrame(out, index=index, columns=names)
        return out

    def get_feature_names_out(self, input_features=None):
        self._check_fitted()
        if input_features is None:
            if self.feature_names_in_ is not None:
                return self.feature_names_in_.astype(object, copy=True)
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        features = np.asarray(input_features, dtype=object)
        if features.shape != (self.n_features_in_,):
            raise ValueError("input_features must have length n_features_in_.")
        if self.feature_names_in_ is not None and not np.array_equal(features, self.feature_names_in_):
            raise ValueError("input_features must match feature_names_in_.")
        return features

    def get_transformation_summary(self):
        self._check_fitted()
        names = self.get_feature_names_out()
        summary = {}
        for j, name in enumerate(names):
            p = self.params_[j]
            summary[name] = {
                "method": p["kind"], "beta": p["beta"], "shift": p["shift"],
                "max_shifted": p["max_shifted"], "standardization_mean": p["mean"],
                "standardization_scale": p["scale"], "cv_loss_identity": p["cv_loss_identity"],
                "cv_loss_selected": p["cv_loss_selected"], "cv_improvement": p["improvement"],
                "fold_improvement_fraction": p.get("fold_improvement_fraction", 0.0),
                "selection": p["selection"], "winsor_lower": p["winsor_lower"],
                "winsor_upper": p["winsor_upper"],
            }
        return summary

    def evaluate_transformation_quality(self, X):
        self._check_fitted()
        original, _is_frame, _names, _ = _as_2d_numeric(X)
        transformed = self.transform(X)
        transformed_values = transformed.to_numpy() if isinstance(transformed, pd.DataFrame) else transformed
        report = {}
        rng = np.random.default_rng(self.random_state)
        for j, name in enumerate(self.get_feature_names_out()):
            mask = np.isfinite(original[:, j]) & np.isfinite(transformed_values[:, j])
            a, b = original[mask, j], transformed_values[mask, j]
            if len(a) < 8:
                report[name] = {"status": "insufficient_data"}
                continue
            calibration = self._calibration(len(a), rng)
            before = self._loss(a, calibration)
            after = self._loss(b, calibration)
            report[name] = {
                "original_hybrid_loss": before,
                "transformed_hybrid_loss": after,
                "improvement": before - after,
                "transformation_applied": self.params_[j]["kind"] != "identity",
                "shapiro_p_value_diagnostic_only": float(stats.shapiro(b[:5000]).pvalue) if len(b) >= 8 else np.nan,
            }
        return report
