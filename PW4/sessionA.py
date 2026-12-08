import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance

# ---- choices made after looking at the sweeps (see README) ----
K_CHOSEN = 7
DEPTH_CHOSEN = 5
THRESHOLD = 0.5

os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
rmse = lambda a, b: np.sqrt(mean_squared_error(a, b))
def adj_r2(r2, n, p): return 1 - (1 - r2) * (n - 1) / (n - p - 1)

# ================= A2 clean and look =================
df = pd.read_csv("data/concrete.csv")
print("shape:", df.shape)
print("duplicates:", df.duplicated().sum(), "| missing values:\n", df.isna().sum().to_string())
df = df.drop_duplicates().reset_index(drop=True)
print("after cleaning:", df.shape)
X = df.drop(columns="strength"); y = df["strength"]
print(df.describe().T[["mean", "std", "min", "max"]].round(2))
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(df.cement, df.strength, s=8, alpha=.5); ax[0].set_xlabel("cement (kg/m3)"); ax[0].set_ylabel("strength (MPa)")
ax[1].scatter(df.age, df.strength, s=8, alpha=.5); ax[1].set_xscale("log"); ax[1].set_xlabel("age (days, log)"); ax[1].set_ylabel("strength (MPa)")
plt.tight_layout(); plt.savefig("figures/A_strength_scatter.png", dpi=150); plt.close()

# ================= A3 split =================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("train/test sizes:", len(X_train), len(X_test))

# ================= A4 linear regression =================
lin = LinearRegression().fit(X_train, y_train)
terms = " ".join(f"{c:+.4f}*{n}" for c, n in zip(lin.coef_, X.columns))
print(f"\nstrength = {lin.intercept_:.3f} {terms}")
pt, pe = lin.predict(X_train), lin.predict(X_test)
r2_tr = r2_score(y_train, pt)
lin_tab = pd.DataFrame([{"train RMSE": rmse(y_train, pt), "test RMSE": rmse(y_test, pe),
    "test MAE": mean_absolute_error(y_test, pe), "train R2": r2_tr,
    "train adj R2": adj_r2(r2_tr, len(X_train), X.shape[1]), "test R2": r2_score(y_test, pe)}])
print(lin_tab.round(3).to_string(index=False))
lin_tab.round(4).to_csv("results/A_linear.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(X_test["age"], y_test - pe, s=12, alpha=.6); ax.axhline(0, color="red")
ax.set_xscale("log"); ax.set_xlabel("age (days, log)"); ax.set_ylabel("residual (MPa)")
plt.tight_layout(); plt.savefig("figures/A_residuals_age.png", dpi=150); plt.close()

# ================= A5 polynomial =================
rows = []
for d in [1, 2, 3, 4]:
    m = make_pipeline(PolynomialFeatures(degree=d, include_bias=False), StandardScaler(), LinearRegression()).fit(X_train, y_train)
    p = m[0].n_output_features_; a, b = m.predict(X_train), m.predict(X_test)
    r2a = r2_score(y_train, a)
    rows.append({"degree": d, "p": p, "train RMSE": rmse(y_train, a), "test RMSE": rmse(y_test, b),
                 "train R2": r2a, "train adj R2": adj_r2(r2a, len(X_train), p), "test R2": r2_score(y_test, b)})
poly_tab = pd.DataFrame(rows); print("\n", poly_tab.round(3).to_string(index=False))
poly_tab.round(4).to_csv("results/A_poly.csv", index=False)

# ================= A6 classification =================
y_class = (df["strength"] >= 40).astype(int)
print("\nclass proportions:", y_class.value_counts(normalize=True).round(3).to_dict())
Xc_train, Xc_test, c_train, c_test = train_test_split(X, y_class, test_size=0.2, random_state=42, stratify=y_class)

# --- KNN sweep ---
Ks = [1, 3, 5, 7, 15, 25, 51, 101]; rows = []
for K in Ks:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K)).fit(Xc_train, c_train)
    rows.append({"K": K, "train acc": m.score(Xc_train, c_train), "test acc": m.score(Xc_test, c_test)})
knn_tab = pd.DataFrame(rows); print(knn_tab.round(3).to_string(index=False))
knn_tab.round(4).to_csv("results/A_knn_sweep.csv", index=False)
plt.figure(figsize=(6, 4.5)); plt.plot(Ks, knn_tab["train acc"], "o-", label="train"); plt.plot(Ks, knn_tab["test acc"], "s-", label="test")
plt.xscale("log"); plt.xlabel("K"); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout(); plt.savefig("figures/A_knn_sweep.png", dpi=150); plt.close()

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN)).fit(Xc_train, c_train)
knn_raw = KNeighborsClassifier(n_neighbors=K_CHOSEN).fit(Xc_train, c_train)
print(f"\nK={K_CHOSEN}: test acc with scaler {knn.score(Xc_test, c_test):.4f} | without {knn_raw.score(Xc_test, c_test):.4f}")
sp = []
for rs in range(5):
    a, b, c, d = train_test_split(X, y_class, test_size=0.2, random_state=rs, stratify=y_class)
    sp.append({"random_state": rs,
               "KNN scaled": make_pipeline(StandardScaler(), KNeighborsClassifier(K_CHOSEN)).fit(a, c).score(b, d),
               "KNN unscaled": KNeighborsClassifier(K_CHOSEN).fit(a, c).score(b, d),
               "tree": DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH_CHOSEN, random_state=0).fit(a, c).score(b, d)})
sp = pd.DataFrame(sp); print(sp.round(4).to_string(index=False))
print("mean:", sp.drop(columns="random_state").mean().round(4).to_dict()); print("std :", sp.drop(columns="random_state").std().round(4).to_dict())
sp.round(4).to_csv("results/A_five_splits.csv", index=False)

# --- tree sweep ---
depths = [1, 2, 3, 4, 5, 6, 8, None]; rows = []
for dpt in depths:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=dpt, min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
    rows.append({"max_depth": dpt, "leaves": t.get_n_leaves(), "train acc": t.score(Xc_train, c_train), "test acc": t.score(Xc_test, c_test)})
tree_tab = pd.DataFrame(rows); print("\n", tree_tab.round(3).to_string(index=False))
tree_tab.round(4).to_csv("results/A_tree_sweep.csv", index=False)
xs = [d if d is not None else tree_tab["max_depth"].dropna().max() + 4 for d in depths]
plt.figure(figsize=(6, 4.5)); plt.plot(xs, tree_tab["train acc"], "o-", label="train"); plt.plot(xs, tree_tab["test acc"], "s-", label="test")
plt.xlabel("max_depth (last point = None)"); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout(); plt.savefig("figures/A_tree_sweep.png", dpi=150); plt.close()
tree = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH_CHOSEN, min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
print(f"\nchosen tree depth={tree.get_depth()} leaves={tree.get_n_leaves()}")
print(export_text(tree, feature_names=list(X.columns), max_depth=2))

# ================= A7 metrics and thresholds =================
def metrics(name, model, thr=0.5):
    pr = (model.predict_proba(Xc_test)[:, 1] >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, pr).ravel()
    return {"model": name, "threshold": thr, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": accuracy_score(c_test, pr), "precision": precision_score(c_test, pr, zero_division=0),
            "recall": recall_score(c_test, pr), "F1": f1_score(c_test, pr)}
final = pd.DataFrame([metrics(f"KNN K={K_CHOSEN}", knn), metrics(f"tree depth={DEPTH_CHOSEN}", tree)])
print("\n", final.round(3).to_string(index=False))
final.round(4).to_csv("results/A_metrics.csv", index=False)
thr_tab = pd.DataFrame([metrics(f"tree depth={DEPTH_CHOSEN}", tree, t) for t in [0.3, 0.5, 0.7, 0.9]])
print("\n", thr_tab.round(3).to_string(index=False)); thr_tab.round(4).to_csv("results/A_thresholds.csv", index=False)

# ================= A8 importance =================
std_pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
pk = permutation_importance(knn, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
pt_ = permutation_importance(tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
imp = pd.DataFrame({"raw coef": lin.coef_, "std coef": std_pipe[-1].coef_, "tree importance": tree.feature_importances_,
                    "perm KNN": pk.importances_mean, "perm KNN std": pk.importances_std,
                    "perm tree": pt_.importances_mean, "perm tree std": pt_.importances_std}, index=X.columns)
print("\n", imp.round(4).to_string()); imp.round(5).to_csv("results/A_importance.csv", index_label="feature")
print("ranking raw |coef| :", list(imp["raw coef"].abs().sort_values(ascending=False).index))
print("ranking std |coef| :", list(imp["std coef"].abs().sort_values(ascending=False).index))
fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
imp["std coef"].sort_values().plot.barh(ax=ax[0], title="standardised coefficient (MPa / SD)")
imp["tree importance"].sort_values().plot.barh(ax=ax[1], title="tree importance")
imp["perm KNN"].sort_values().plot.barh(ax=ax[2], xerr=imp["perm KNN std"][imp["perm KNN"].sort_values().index], title="permutation importance (KNN, F1 drop)")
plt.tight_layout(); plt.savefig("figures/A_importance.png", dpi=150); plt.close()

# ================= Bonus: physics features =================
def bonus(Xa):
    m = LinearRegression().fit(Xa.loc[X_train.index], y_train)
    return m.predict(Xa.loc[X_test.index])
X1 = X.copy(); X1["age"] = np.log(X1["age"])
X2 = X1.copy(); X2["water"] = X["water"] / (X["cement"] + X["slag"] + X["ash"]); X2 = X2.rename(columns={"water": "w_b", "age": "log_age"})
X1 = X1.rename(columns={"age": "log_age"})
bon = pd.DataFrame([{"model": "linear, raw features", "p": 8, "test R2": r2_score(y_test, lin.predict(X_test))},
                    {"model": "linear, log(age)", "p": X1.shape[1], "test R2": r2_score(y_test, bonus(X1))},
                    {"model": "linear, log(age) + w/b", "p": X2.shape[1], "test R2": r2_score(y_test, bonus(X2))}])
print("\n", bon.round(4).to_string(index=False)); bon.round(4).to_csv("results/A_bonus.csv", index=False)
