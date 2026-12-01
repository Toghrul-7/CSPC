# PW3 – Data, Distributions, Testing, Causation

Data: Heart Disease (Cleveland), Kaggle/UCI (303 patients, 14 columns; cite the Kaggle/UCI page you downloaded it from); `chemicals_cancer.csv` (synthetic, 1000 patients).
Scripts: `session1.py`, `session2_heart.py`, `session2_chemicals.py`.

## Session 1
- Shape (303, 14). Four continuous columns: age, chol, trestbps, thalach (`distributions.png`).
- Shapes: age is roughly bell-shaped, slightly left-skewed; chol is right-skewed with a long tail (outliers up to 564); trestbps is moderately right-skewed; thalach is slightly left-skewed (few very low values).
- Normality (Shapiro-Wilk + skewness + Q-Q plot, `qqplots.png`):

| variable | Shapiro p | skew | excess kurtosis | verdict |
|---|---|---|---|---|
| age | 0.006 | -0.21 | -0.53 | approximately normal (Shapiro rejects only because n=303 is sensitive; skew small, Q-Q nearly straight) |
| chol | 6e-9 | 1.13 | 4.40 | not normal (strong skew, heavy right tail) |
| trestbps | 2e-6 | 0.70 | 0.85 | not normal (right-skewed) |
| thalach | 7e-5 | -0.53 | -0.07 | not normal strictly, mild left skew; close to normal |

## Session 2 – Heart
- thalach is not strictly normal overall, and the healthy group fails Shapiro (p=0.0005) while the disease group passes (p=0.35). Because of that I used the non-parametric **Mann-Whitney U** as the main test, and checked with Welch t-test.
- Mann-Whitney: U=5806.5, p=1.9e-13. Welch: t=-7.86, p=9.1e-14. Both agree: the groups differ very significantly. Patients with heart disease reach a lower max heart rate.
- Means ± uncertainty (`thalach_means.png`): disease 139.3 (SEM 1.92, 95% CI 135.5–143.1), healthy 158.4 (SEM 1.50, 95% CI 155.4–161.3). The intervals do not overlap, so the plot agrees with the test.
- age vs thalach (`age_vs_thalach.png`): Pearson r=-0.394 (p=1e-12), Spearman rho=-0.392. Moderate negative relationship, max heart rate falls by about 1 bpm per year of age.
- Bonus: target proportions 0: 54.1%, 1: 45.9%, Shannon entropy 0.995 bit (max 1). Almost perfectly balanced, so the class is about as hard to guess as a coin flip. For comparison, sex: 68%/32%, entropy 0.905 bit, a bit more predictable.

## Session 2 – Chemicals
- Naive (all 1000 patients): benzene r=0.385, cadmium r=0.880. At face value **cadmium** looks like the cause.
- Third variable: pollution_index correlates with cadmium (r=0.982) and with malignancy (r=0.895), but not with benzene (r=0.054). Age is not related to malignancy (r=-0.03).
- Controlling for pollution:
  - partial correlation (pollution removed from both variables): benzene r=0.755 (p~1e-185), cadmium r=0.013 (p=0.69).
  - Within pollution quintiles, benzene stays at r=0.67–0.74 in every bin, cadmium drops to 0.19–0.31. In the band 40<pollution<60: benzene 0.70, cadmium 0.32. Cadmium does not reach 0 inside the band only because pollution still varies inside it and cadmium follows pollution almost 1:1; the partial correlation removes that fully.
- Conclusion: **benzene** is the real cause. Cadmium only looked guilty because both cadmium and malignancy follow the pollution index (confounder). Once pollution is held fixed, cadmium's association vanishes, while benzene's gets stronger (0.39 → 0.76) because pollution was adding noise to it. Plot: `chemicals_confounding.png`.
