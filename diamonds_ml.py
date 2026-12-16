"""BMM4111: one dataset, three machine-learning tasks.

Run from the folder containing diamonds.csv. Outputs go to results/.
"""

# %% Setup and data audit
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, RobustScaler

SEED = 42
ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(ROOT / "diamonds.csv")
assert len(df) >= 1000 and len(df.columns) == 10
FEATURES = ["carat", "color", "clarity", "depth", "table", "x", "y", "z"]
NUM = ["carat", "depth", "table", "x", "y", "z"]
CAT = ["color", "clarity"]
assert set(FEATURES).isdisjoint({"cut", "price"})

audit = {
    "shape": list(df.shape),
    "missing_cells": int(df.isna().sum().sum()),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "zero_dimensions": (df[["x", "y", "z"]] == 0).sum().astype(int).to_dict(),
    "dimensions_above_20_mm": (df[["x", "y", "z"]] > 20).sum().astype(int).to_dict(),
    "class_counts": df["cut"].value_counts().astype(int).to_dict(),
    "price_range": [int(df.price.min()), int(df.price.max())],
}
(OUT / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
print("DATA AUDIT:", json.dumps(audit, ensure_ascii=False))
# Remove exact repeated observations before the split: otherwise copies of a
# row may appear in both training and test sets. This removes 146 of 53,940.
df = df.drop_duplicates().reset_index(drop=True)
audit["rows_after_exact_dedup"] = len(df)
(OUT / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
print("Rows after exact de-duplication:", len(df))

# %% Split first; learn fill values and scales inside each training fold
# A zero dimension or a dimension above 20 mm is marked invalid by a fixed,
# documented domain rule. No statistic from the held-out set is used here.
X = df[FEATURES].copy()
for col in ["x", "y", "z"]:
    X.loc[(X[col] <= 0) | (X[col] > 20), col] = np.nan

indices = np.arange(len(df))
train_idx, test_idx = train_test_split(indices, test_size=0.20,
                                       random_state=SEED, stratify=df["cut"])
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]

def preprocessing():
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", RobustScaler())])
    categorical = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric, NUM),
                              ("categorical", categorical, CAT)],
                             sparse_threshold=0)

# %% Classification: majority baseline, linear model and two ANN architectures
# Numeric target codes avoid a scikit-learn 1.8 early-stopping error on string
# labels; the encoder is fitted on the training classes only.
label_encoder = LabelEncoder().fit(df["cut"].iloc[train_idx])
y_cls = pd.Series(label_encoder.transform(df["cut"]), index=df.index)
cls_models = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": Pipeline([("prep", preprocessing()),
                                     ("model", LogisticRegression(max_iter=400))]),
    "ANN 16 neurons": Pipeline([("prep", preprocessing()),
                                ("model", MLPClassifier(hidden_layer_sizes=(16,),
                                    early_stopping=True, max_iter=120, random_state=SEED))]),
    "ANN 32-16 neurons": Pipeline([("prep", preprocessing()),
                                   ("model", MLPClassifier(hidden_layer_sizes=(32, 16),
                                       early_stopping=True, max_iter=120, random_state=SEED))]),
}
cv_cls = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
cls_rows = []
fitted_cls = {}
for name, candidate in cls_models.items():
    # The pipeline is refit within each training fold; the test set is never in CV.
    cv_f1 = cross_val_score(candidate, X_train, y_cls.iloc[train_idx],
                            cv=cv_cls, scoring="f1_macro", n_jobs=1)
    fitted = clone(candidate).fit(X_train, y_cls.iloc[train_idx])
    fitted_cls[name] = fitted
    pred_train = fitted.predict(X_train)
    pred_test = fitted.predict(X_test)
    cls_rows.append({
        "model": name, "cv_f1_macro_mean": cv_f1.mean(), "cv_f1_macro_sd": cv_f1.std(),
        "train_f1_macro": f1_score(y_cls.iloc[train_idx], pred_train, average="macro"),
        "test_f1_macro": f1_score(y_cls.iloc[test_idx], pred_test, average="macro"),
        "test_accuracy": accuracy_score(y_cls.iloc[test_idx], pred_test),
        "test_precision_macro": precision_score(y_cls.iloc[test_idx], pred_test, average="macro", zero_division=0),
        "test_recall_macro": recall_score(y_cls.iloc[test_idx], pred_test, average="macro", zero_division=0),
    })
cls_table = pd.DataFrame(cls_rows)
cls_table.to_csv(OUT / "classification_metrics.csv", index=False)
print("\nCLASSIFICATION\n", cls_table.round(3).to_string(index=False))

# Only training-fold CV chooses the final model; test scores are reported afterwards.
winner_cls = cls_table.loc[cls_table.model != "Majority baseline"].sort_values(
    "cv_f1_macro_mean", ascending=False).iloc[0]["model"]
pred_winner = fitted_cls[winner_cls].predict(X_test)
report = classification_report(y_cls.iloc[test_idx], pred_winner,
                               target_names=label_encoder.classes_, zero_division=0)
(OUT / "classification_report.txt").write_text(f"Chosen by CV: {winner_cls}\n\n{report}")
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_cls.iloc[test_idx], pred_winner,
                                         ax=ax, cmap="Blues", xticks_rotation=30,
                                         display_labels=label_encoder.classes_)
ax.set_title(f"Test confusion matrix: {winner_cls}")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close(fig)

# %% Regression: mean baseline, ridge regression, boosted trees
y_reg = df["price"]
reg_models = {
    "Mean baseline": DummyRegressor(strategy="mean"),
    "Ridge": Pipeline([("prep", preprocessing()), ("model", Ridge(alpha=10.0))]),
    "HistGradientBoosting": Pipeline([("prep", preprocessing()),
                                      ("model", HistGradientBoostingRegressor(
                                          max_iter=120, max_leaf_nodes=31, random_state=SEED))]),
}
cv_reg = KFold(n_splits=3, shuffle=True, random_state=SEED)
reg_rows = []
fitted_reg = {}
for name, candidate in reg_models.items():
    # sklearn returns negative RMSE so the positive loss is obtained by negating.
    cv_rmse = -cross_val_score(candidate, X_train, y_reg.iloc[train_idx],
                               cv=cv_reg, scoring="neg_root_mean_squared_error", n_jobs=1)
    fitted = clone(candidate).fit(X_train, y_reg.iloc[train_idx])
    fitted_reg[name] = fitted
    row = {"model": name, "cv_rmse_mean": cv_rmse.mean(), "cv_rmse_sd": cv_rmse.std()}
    for split, x_split, y_true in [("train", X_train, y_reg.iloc[train_idx]),
                                    ("test", X_test, y_reg.iloc[test_idx])]:
        y_pred = fitted.predict(x_split)
        row.update({f"{split}_mae": mean_absolute_error(y_true, y_pred),
                    f"{split}_mse": mean_squared_error(y_true, y_pred),
                    f"{split}_rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
                    f"{split}_r2": r2_score(y_true, y_pred),
                    f"{split}_mape_pct": np.mean(np.abs((y_true - y_pred) / y_true)) * 100})
    reg_rows.append(row)
reg_table = pd.DataFrame(reg_rows)
reg_table.to_csv(OUT / "regression_metrics.csv", index=False)
print("\nREGRESSION\n", reg_table.round(2).to_string(index=False))
winner_reg = reg_table.loc[reg_table.model != "Mean baseline"].sort_values(
    "cv_rmse_mean").iloc[0]["model"]
reg_prediction = fitted_reg[winner_reg].predict(X_test)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_reg.iloc[test_idx], reg_prediction, alpha=.18, s=5)
ax.plot([y_reg.min(), y_reg.max()], [y_reg.min(), y_reg.max()], color="darkred")
ax.set(xlabel="Actual price ($)", ylabel="Predicted price ($)",
       title=f"Test predictions: {winner_reg}")
fig.tight_layout()
fig.savefig(OUT / "actual_vs_predicted.png", dpi=160)
plt.close(fig)

# %% Clustering: only the eight shared features; never cut or price
# Entire feature matrix may be used to discover groups: there is no target/test
# score in this unsupervised task. The median and scaling are fit on X alone.
cluster_prep = preprocessing().fit(X)
X_cluster = cluster_prep.transform(X)
sampling_rng = np.random.default_rng(SEED)
sample_idx = sampling_rng.choice(len(df), size=1800, replace=False)
cluster_rows = []
for k in range(2, 7):
    km = MiniBatchKMeans(n_clusters=k, random_state=SEED, n_init=10,
                         batch_size=2048).fit(X_cluster)
    sample_labels = km.predict(X_cluster[sample_idx])
    score = silhouette_score(X_cluster[sample_idx], sample_labels)
    cluster_rows.append({"k": k, "silhouette_sample_1800": score,
                         "inertia": km.inertia_})
cluster_table = pd.DataFrame(cluster_rows)
cluster_table.to_csv(OUT / "cluster_selection.csv", index=False)
best_k = int(cluster_table.sort_values("silhouette_sample_1800", ascending=False).iloc[0].k)
km_final = MiniBatchKMeans(n_clusters=best_k, random_state=SEED, n_init=10,
                           batch_size=2048).fit(X_cluster)
labels = km_final.labels_
profile = X.copy().assign(cluster=labels).groupby("cluster")[NUM].median()
profile.insert(0, "count", np.bincount(labels, minlength=best_k))
for col in CAT:
    profile[f"common_{col}"] = X.assign(cluster=labels).groupby("cluster")[col].agg(
        lambda s: s.mode().iloc[0])
profile.to_csv(OUT / "cluster_profile.csv")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(cluster_table.k, cluster_table.silhouette_sample_1800, marker="o")
ax.set(xlabel="Number of clusters (k)", ylabel="Silhouette on fixed 1800-row sample")
fig.tight_layout()
fig.savefig(OUT / "silhouette_by_k.png", dpi=160)
plt.close(fig)
projection = PCA(n_components=2, random_state=SEED).fit_transform(X_cluster[sample_idx])
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(projection[:, 0], projection[:, 1], c=labels[sample_idx],
           s=5, alpha=.5, cmap="tab10")
ax.set(xlabel="PCA component 1", ylabel="PCA component 2",
       title="Clusters projected from eight input features")
fig.tight_layout()
fig.savefig(OUT / "clusters_pca.png", dpi=160)
plt.close(fig)
print("\nCLUSTER SELECTION\n", cluster_table.round(3).to_string(index=False))
print("\nCLUSTER PROFILE (features only)\n", profile.round(2).to_string())
print("\nSelected by CV: classification=", winner_cls,
      "; regression=", winner_reg, "; silhouette k=", best_k)
