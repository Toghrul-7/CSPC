import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
df = pd.read_csv("Heart_disease_cleveland_new.csv")
print(df.shape); print(df.head())
cont = df[["age","chol","trestbps","thalach"]]
print(cont.describe())
fig, axes = plt.subplots(2,2,figsize=(10,8))
for ax,col in zip(axes.ravel(),cont.columns):
    ax.hist(cont[col],bins=25,edgecolor="black"); ax.set_title(col); ax.set_xlabel(col); ax.set_ylabel("count")
plt.tight_layout(); plt.savefig("distributions.png",dpi=150)
fig, axes = plt.subplots(2,2,figsize=(10,8))
for ax,col in zip(axes.ravel(),cont.columns):
    stats.probplot(cont[col],dist="norm",plot=ax); ax.set_title(f"Q-Q plot: {col}")
plt.tight_layout(); plt.savefig("qqplots.png",dpi=150)
for col in cont.columns:
    x=cont[col]; W,p=stats.shapiro(x)
    print(f"{col:9s} W={W:.4f} p={p:.3g} skew={stats.skew(x):.2f} exkurt={stats.kurtosis(x):.2f}")
