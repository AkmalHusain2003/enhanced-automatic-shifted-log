# Preliminary synthetic benchmark (exploratory)

**Configuration:** 8 distributions × 3 independent repeats; 1,000 training and 1,000 held-out test observations per repeat; EASLT used 17 beta candidates, 3-fold selection, and 64 Gaussian reference samples. Seeds are deterministic. The CSV contains all method-level outcomes.

This is an engineering smoke benchmark, not a publication-grade statistical comparison. Three repeats are too few for stable confidence intervals or broad conclusions. It is nevertheless enough to expose obvious weaknesses before a release.

## Overall mean held-out metrics

Lower is better for each reported metric. Averages pool distinct distributions, so use per-distribution tables below as the more informative view. Box–Cox has only 12 applicable runs (the four strictly-positive distributions); other methods have 24 runs.

| Method | Runs | Wasserstein | Anderson–Darling | |Skewness| | |Excess kurtosis| | Median fit+transform (s) |
|---|---:|---:|---:|---:|---:|---:|
| box_cox | 12 | 0.0319 | 0.5667 | 0.0739 | 0.1569 | 0.0222 |
| easlt | 24 | 0.1324 | 12.5779 | 0.3859 | 1.0178 | 0.3449 |
| identity | 24 | 0.2177 | 28.9139 | 1.0192 | 4.1428 | 0.0000 |
| quantile_normal | 24 | 0.0415 | 0.9390 | 0.1274 | 0.7053 | 0.0026 |
| yeo_johnson | 24 | 0.1157 | 10.6487 | 0.0839 | 1.1510 | 0.0115 |

## Held-out Wasserstein by distribution

| Distribution | box_cox | easlt | identity | quantile_normal | yeo_johnson |
|---|---:|---:|---:|---:|---:|
| bimodal | — | 0.2661 | 0.3044 | 0.0524 | 0.3044 |
| exponential | 0.0346 | 0.1723 | 0.3241 | 0.0395 | 0.1134 |
| gamma | 0.0356 | 0.0582 | 0.2221 | 0.0533 | 0.0588 |
| gaussian | — | 0.0247 | 0.0247 | 0.0315 | 0.0261 |
| lognormal | 0.0314 | 0.1751 | 0.3868 | 0.0397 | 0.0808 |
| student_t | — | 0.1274 | 0.1237 | 0.0423 | 0.1261 |
| uniform | — | 0.1578 | 0.1552 | 0.0369 | 0.1560 |
| weibull | 0.0259 | 0.0773 | 0.2002 | 0.0369 | 0.0600 |

## Held-out Anderson–Darling by distribution

| Distribution | box_cox | easlt | identity | quantile_normal | yeo_johnson |
|---|---:|---:|---:|---:|---:|
| bimodal | — | 47.989 | 53.490 | 1.308 | 53.607 |
| exponential | 0.625 | 14.455 | 50.139 | 0.880 | 6.406 |
| gamma | 0.699 | 1.704 | 22.507 | 1.538 | 1.607 |
| gaussian | — | 0.331 | 0.331 | 0.505 | 0.371 |
| lognormal | 0.586 | 14.303 | 69.062 | 0.919 | 3.242 |
| student_t | — | 6.899 | 6.499 | 0.944 | 6.742 |
| uniform | — | 11.758 | 11.394 | 0.658 | 11.472 |
| weibull | 0.357 | 3.184 | 17.890 | 0.759 | 1.742 |

## Observations

- EASLT completed all 24 runs. Its median fit-plus-transform time was 0.345 s at n=1,000 on this execution environment.
- EASLT's maximum held-out round-trip absolute error was 6.162e-15; this confirms numerical reversibility for these tested non-winsorized cases, not universal correctness.
- On the positive-skewed exponential, lognormal, and Weibull samples, Yeo–Johnson had lower mean held-out Wasserstein distance than EASLT. Gamma was approximately tied.
- QuantileTransformer-to-normal was strongest on several shape metrics, as expected from a flexible non-parametric mapping. It is not an apples-to-apples parametric comparison and should be treated as a reference upper-bound baseline.
- EASLT did not improve the held-out Gaussian sample over identity, which is desirable. It also did not consistently improve heavy-tailed, uniform, or bimodal data.
- Box–Cox was marked not applicable for distributions whose generated train or test samples were not strictly positive; this is a domain restriction, not an algorithm failure.

## Release implication

**Do not claim EASLT outperforms Yeo–Johnson or QuantileTransformer based on this run.** The current evidence is not sufficient to justify a scientifically strong v1.0.0 release. If v1.0.0 is published now, describe it as a stable API release with known performance limitations, not as a validated superior normalizer. A stronger release gate should require more repeats, larger sample sizes, confidence intervals, and a pre-specified aggregate score.

Raw results: [`preliminary_1000x3.csv`](preliminary_1000x3.csv).
