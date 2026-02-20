"""
ml_pipeline.py
--------------
Four ML tasks on processed simulation data:
  1. Regression          — predict heat transfer coefficient
  2. Anomaly Detection   — flag failed/diverged simulation runs
  3. Clustering          — discover flow regime groups
  4. Feature Importance  — identify key physics drivers
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, IsolationForest, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.decomposition import PCA
from data_processor import DataProcessor


class MLPipeline:

    def __init__(self, df: pd.DataFrame):
        self.df           = df.copy()
        self.feature_cols = DataProcessor.FEATURE_COLS
        self.target_col   = DataProcessor.TARGET_COL
        self.models       = {}

    def train_regression(self):
        print("\n🤖 [1/4] Regression — Predicting Heat Transfer Coefficient")
        X = self.df[self.feature_cols]
        y = self.df[self.target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        for name, m in [
            ("RandomForest",     RandomForestRegressor(n_estimators=100, n_jobs=-1)),
            ("GradientBoosting", GradientBoostingRegressor(n_estimators=100)),
        ]:
            m.fit(X_train, y_train)
            preds = m.predict(X_test)
            print(f"  {name:22s} | RMSE={np.sqrt(mean_squared_error(y_test, preds)):.4f} | R²={r2_score(y_test, preds):.4f}")
            if name == "RandomForest":
                self.models["regression"] = m
                self._plot_actual_vs_pred(y_test, preds, name, r2_score(y_test, preds))

    def detect_anomalies(self):
        print("\n🚨 [2/4] Anomaly Detection — Isolation Forest")
        X = self.df[self.feature_cols + ["nusselt_number", "pressure_drop"]].values
        iso = IsolationForest(contamination=0.03, random_state=42, n_jobs=-1)
        labels = iso.fit_predict(X)
        self.df["anomaly"] = labels
        self.models["anomaly"] = iso
        n_anom = (labels == -1).sum()
        print(f"  Detected {n_anom} anomalies ({n_anom/len(self.df)*100:.1f}% of batch)")
        self._plot_anomalies(X, labels, n_anom)

    def cluster_runs(self, k: int = 4):
        print(f"\n🔵 [3/4] Clustering — K-Means (k={k})")
        X = StandardScaler().fit_transform(self.df[self.feature_cols])
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        self.df["cluster"] = km.fit_predict(X)
        self.models["cluster"] = km
        sil = silhouette_score(X, self.df["cluster"], sample_size=2000)
        print(f"  Silhouette score: {sil:.4f}")
        self._plot_clusters(X, k)

    def feature_importance(self):
        print("\n📌 [4/4] Feature Importance — RandomForest")
        rf = self.models.get("regression")
        imp = pd.Series(rf.feature_importances_, index=self.feature_cols).sort_values()
        fig, ax = plt.subplots(figsize=(6, 4))
        imp.plot(kind="barh", ax=ax, color="#2980b9", edgecolor="black")
        ax.set(title="Feature Importance for Heat Transfer Coefficient", xlabel="Importance Score")
        plt.tight_layout(); plt.show()
        print(imp[::-1].to_string())

    def run_all(self):
        self.train_regression()
        self.detect_anomalies()
        self.cluster_runs()
        self.feature_importance()
        return self.models

    # ── Private plot helpers ──────────────────────────────────────────────────
    def _plot_actual_vs_pred(self, y_test, preds, name, r2):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, preds, alpha=0.3, s=10, color="#3498db")
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        ax.plot(lims, lims, "r--", lw=1.5)
        ax.set(xlabel="Actual", ylabel="Predicted", title=f"{name} | R²={r2:.3f}")
        plt.tight_layout(); plt.show()

    def _plot_anomalies(self, X, labels, n_anom):
        X2 = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = np.where(labels == -1, "#e74c3c", "#95a5a6")
        ax.scatter(X2[:, 0], X2[:, 1], c=colors, s=8, alpha=0.5)
        ax.scatter([], [], c="#e74c3c", label=f"Anomaly (n={n_anom})", s=20)
        ax.scatter([], [], c="#95a5a6", label="Normal", s=20)
        ax.set(title="Anomaly Detection (PCA projection)", xlabel="PC1", ylabel="PC2")
        ax.legend(); plt.tight_layout(); plt.show()

    def _plot_clusters(self, X, k):
        X2 = PCA(n_components=2).fit_transform(X)
        fig, ax = plt.subplots(figsize=(6, 4))
        scatter = ax.scatter(X2[:, 0], X2[:, 1], c=self.df["cluster"], cmap="tab10", s=8, alpha=0.5)
        plt.colorbar(scatter, ax=ax, label="Cluster")
        ax.set(title=f"K-Means Clusters (k={k}) — PCA Projection", xlabel="PC1", ylabel="PC2")
        plt.tight_layout(); plt.show()
