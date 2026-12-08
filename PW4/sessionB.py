import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

# ---------------- B1 ----------------
wine = load_wine(as_frame=True)
X = wine.data; cultivar = wine.target          # cultivar is NOT used until B6
print(wine.DESCR[:1500])
desc = X.describe().T
print(desc[["mean", "std", "min", "max"]].assign(range=desc["max"] - desc["min"]).sort_values("std", ascending=False))

# ---------------- B2: PCA on raw data ----------------
pca_raw = PCA().fit(X)
print("\nRAW explained variance ratio:", pca_raw.explained_variance_ratio_.round(4))
load_raw = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("RAW PC1 loadings:\n", load_raw.round(4))

# ---------------- B3: scale, PCA ----------------
scaler = StandardScaler(); Z = scaler.fit_transform(X)
print("\nZ mean (max abs):", np.abs(Z.mean(axis=0)).max().round(6), " Z std:", Z.std(axis=0).round(3)[:3], "...")
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_; cum = np.cumsum(evr)
print(pd.DataFrame({"EVR": evr, "cumulative": cum}, index=[f"PC{i+1}" for i in range(13)]).round(4))
print("components for 90%:", int(np.argmax(cum >= 0.9)) + 1, "| PC1+PC2:", cum[1].round(4))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(range(1, 14), evr, label="per component"); ax.plot(range(1, 14), cum, "o-", color="red", label="cumulative")
ax.axhline(0.9, ls="--", color="gray"); ax.set_xlabel("component"); ax.set_ylabel("explained variance ratio"); ax.legend()
plt.tight_layout(); plt.savefig("figures/B_scree.png", dpi=150); plt.close()
load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("\nLoadings PC1 sorted:\n", load["PC1"].sort_values().round(3))
print("Loadings PC2 sorted:\n", load["PC2"].sort_values().round(3))
load.round(4).to_csv("results/B_loadings.csv")
scores = pca.transform(Z)
plt.figure(figsize=(6, 5)); plt.scatter(scores[:, 0], scores[:, 1], s=20)
plt.xlabel(f"PC1 ({evr[0]:.1%})"); plt.ylabel(f"PC2 ({evr[1]:.1%})"); plt.title("Wines, one colour")
plt.tight_layout(); plt.savefig("figures/B_pca_plain.png", dpi=150); plt.close()

# ---------------- B4: K-Means ----------------
print("\n(a) k=3, n_init=1, inertia vs random_state:")
for rs in range(8):
    print(rs, round(KMeans(3, n_init=1, random_state=rs).fit(Z).inertia_, 3))
inert = [KMeans(k, n_init=10, random_state=0).fit(Z).inertia_ for k in range(1, 11)]
print("(b) inertia k=1..10:", np.round(inert, 1))
plt.figure(figsize=(6, 4.5)); plt.plot(range(1, 11), inert, "o-"); plt.axvline(3, ls="--", color="gray")
plt.xlabel("k"); plt.ylabel("inertia"); plt.tight_layout(); plt.savefig("figures/B_elbow.png", dpi=150); plt.close()

# ---------------- B5: clusters ----------------
km = KMeans(3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z)
print("\ncluster sizes:", np.bincount(km.labels_), "inertia", round(km.inertia_, 2))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
print(centres.T.round(2))
centres.round(3).to_csv("results/B_centres.csv", index_label="cluster")
plt.figure(figsize=(6, 5)); plt.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", s=20)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("K-Means (k=3) on scaled data")
plt.tight_layout(); plt.savefig("figures/B_pca_clusters.png", dpi=150); plt.close()

# ---------------- B6: reveal ----------------
def agreement(labels):
    t = pd.crosstab(cultivar, labels); return t, t.max(axis=0).sum() / len(cultivar)
versions = {
    "scaled data": Z,
    "raw data": X.values,
    "first 2 PCs (scaled)": scores[:, :2],
}
rows = []
for name, M in versions.items():
    lab = KMeans(3, n_init=10, random_state=0).fit(M).labels_
    t, a = agreement(lab); print(f"\n{name}: agreement = {a:.4f}\n", t)
    rows.append({"version": name, "agreement": round(a, 4)})
pd.DataFrame(rows).to_csv("results/B_agreement.csv", index=False)

# ---------------- Bonus: what do labels buy you? ----------------
Xtr, Xte, ytr, yte = train_test_split(X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)
for name, m in {"scaler+KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
                "scaler+PCA2+KNN": make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5))}.items():
    print(name, "test accuracy:", round(m.fit(Xtr, ytr).score(Xte, yte), 4))
