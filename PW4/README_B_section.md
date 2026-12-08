# PW4 – Session B: Wine chemistry (unsupervised)

Data: UCI Wine (Forina et al.), shipped with scikit-learn (`load_wine`). 178 wines from one region of Italy, three cultivars, 13 chemical measurements (alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, colour intensity, hue, OD280/OD315, proline). The cultivar label is set aside until B6.

## B1 – Scales
Largest ranges / standard deviations: proline (range 1402, SD 315), then magnesium (SD 14), alcalinity of ash (SD 3.3). Smallest: nonflavanoid phenols (SD 0.12), hue (0.23), ash (0.27). The numerical scales differ by a factor of ~2500 only because of the units.

## B2 – PCA on raw data
PC1 explains **99.8 %** of the variance and its loading on **proline is 0.9998** (all others < 0.02). PCA maximises variance and does not rescale, so the measurement with the largest numbers (proline, in the hundreds) dominates automatically. This PC1 is just "proline" and an artefact of units, so I do **not** accept it as "the main chemical difference between the wines".

## B3 – Scaled PCA (`figures/B_scree.png`, `results/B_loadings.csv`)
| | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 |
|---|---|---|---|---|---|---|---|---|
| EVR | 0.362 | 0.192 | 0.111 | 0.071 | 0.066 | 0.049 | 0.042 | 0.027 |
| cumulative | 0.362 | 0.554 | 0.665 | 0.736 | 0.802 | 0.851 | 0.893 | 0.920 |

**8 components** are needed for 90 %; the PC1–PC2 plane keeps only **55.4 %**.
- PC1 positive: flavanoids (0.42), total phenols (0.40), OD280/OD315 (0.38), proanthocyanins, hue, proline. Negative: nonflavanoid phenols (-0.30), malic acid, alcalinity of ash. So PC1 = phenolic richness (rich in phenols/flavanoids vs. acidic with nonflavanoid phenols).
- PC2 positive: colour intensity (0.53), alcohol (0.48), proline (0.37), ash, magnesium. Negative: hue (-0.28), OD280. So PC2 = intense, strong, dark wine vs. pale wine.
- By eye, the single-colour scatter (`figures/B_pca_plain.png`) shows **3 groups**.

## B4 – K-Means (`figures/B_elbow.png`)
(a) With k=3, n_init=1 the inertia depends on the random start: 1277.93, 1278.76, 1277.93, 1277.93, 1279.97, 1278.76, 1282.46, 1278.76. K-Means only finds a local minimum of the inertia. `n_init=10` runs 10 starts and keeps the lowest inertia, so the result is stable.
(b) Inertia for k=1..10: 2314, 1659, 1278, 1181, 1110, 1045, 996, 945, 913, 865. The big drops are 1→2 (-655) and 2→3 (-381); after k=3 each step gains only ~100 or less. **I choose k=3** (elbow). Inertia cannot be minimised directly because it always decreases with k (k=178 would give 0, one cluster per wine) and says nothing about meaningful groups.

## B5 – Clusters (k=3, `results/B_centres.csv`, `figures/B_pca_clusters.png`)
Sizes: 65, 51, 62.
- **Cluster 0 (65):** light, low-alcohol wines (alcohol 12.25, colour 2.97, proline 510), moderate phenols.
- **Cluster 1 (51):** dark, acidic, phenol-poor wines (malic acid 3.31, colour 7.23, hue 0.69, flavanoids 0.82, OD280 1.70).
- **Cluster 2 (62):** strong, rich wines (alcohol 13.68, proline 1100, flavanoids 3.00, OD280 3.16, low malic acid).

## B6 – The reveal (`results/B_agreement.csv`)
| K-Means on | agreement |
|---|---|
| scaled data | **0.9663** |
| raw data | 0.7022 |
| first 2 PCs (scaled) | **0.9663** |

Scaled: only 6 of 178 wines are in the "wrong" cluster. Raw: K-Means uses Euclidean distance, which on raw data is almost only proline (see B2/B1), so it splits the wines by proline alone and mixes cultivars. The 2-PC version equals the scaled one: the 55 % of variance kept in PC1–PC2 contains the structure that separates the cultivars; the remaining components are mostly noise for this question. Without ever seeing the cultivars, K-Means recovers them at 97 %: the three grape varieties have clearly different chemistry (phenols/flavanoids, colour, alcohol, proline).

## Bonus – what do labels buy you?
Stratified split (test 25 %): scaler+KNN(5) test accuracy **0.9333**; scaler+PCA(2)+KNN(5) **0.9333**. The unsupervised agreement (0.966) is higher, but the comparison is not fair: the agreement is computed on all 178 wines that the clustering was fitted on (no held-out test set), and the cluster-to-cultivar mapping is chosen after seeing the labels. The supervised accuracy is measured on 45 unseen wines (one wine = 2.2 points), so the difference is within noise.
