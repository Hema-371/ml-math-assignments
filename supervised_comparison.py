"""Week 03: supervised prediction comparison.  Run: python supervised_comparison.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes, load_wine
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

SEED = 42
OUT = Path(__file__).parent / "outputs"


def classification():
    print("=== PART A: Classification (wine dataset) ===")
    data = load_wine()
    X, y = data.data, data.target
    print(f"Features: {X.shape[1]} chemical measurements; target: cultivar {[str(n) for n in data.target_names]}")
    print(f"Rows: {X.shape[0]}; class counts: {np.bincount(y).tolist()}")

    # Held-out test set is set aside first and touched only once, at the end.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"Development rows: {len(y_dev)}, held-out test rows: {len(y_test)}")

    models = {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    }
    print("\n5-fold cross-validation accuracy on development data (scaler fitted inside each fold):")
    scores = {}
    for name, model in models.items():
        s = cross_val_score(model, X_dev, y_dev, cv=5, scoring="accuracy")
        scores[name] = s.mean()
        print(f"  {name:26s} mean = {s.mean():.4f}  std = {s.std():.4f}")

    # Select among the real models only (the baseline is just a reference point).
    candidates = [n for n in scores if not n.startswith("Baseline")]
    best = max(candidates, key=scores.get)
    print(f"\nSelected model (best validation accuracy): {best}")
    final = models[best].fit(X_dev, y_dev)
    pred = final.predict(X_test)
    print(f"Held-out test accuracy: {accuracy_score(y_test, pred):.4f}")
    print("Confusion matrix (rows = true class, columns = predicted):")
    print(confusion_matrix(y_test, pred))
    print("Example predictions (category labels):",
          [str(data.target_names[i]) for i in pred[:5]])

    # Sensitivity check: what happens if scaling is skipped?
    raw = cross_val_score(KNeighborsClassifier(n_neighbors=5), X_dev, y_dev, cv=5).mean()
    print(f"\nObservation check: KNN WITHOUT scaling, CV accuracy = {raw:.4f} "
          f"(with scaling = {scores['KNN (k=5)']:.4f})")


def regression():
    print("\n\n=== PART B: Regression ===")
    # B1: scikit-learn diabetes teaching data
    data = load_diabetes()
    X, y = data.data, data.target
    print("B1. Diabetes teaching dataset")
    print(f"Features: {list(data.feature_names)} (already standardised by scikit-learn)")
    print(f"Target: disease progression one year after baseline (number), rows = {len(y)}")
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)
    models = {
        "Dummy (predict mean)": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "Polynomial degree 2": make_pipeline(PolynomialFeatures(2), StandardScaler(), LinearRegression()),
        "Polynomial degree 3": make_pipeline(PolynomialFeatures(3), StandardScaler(), LinearRegression()),
    }
    print("\n5-fold cross-validation on development split (R^2, MAE):")
    cv_r2 = {}
    for name, model in models.items():
        r2 = cross_val_score(model, X_dev, y_dev, cv=5, scoring="r2")
        mae = -cross_val_score(model, X_dev, y_dev, cv=5, scoring="neg_mean_absolute_error")
        cv_r2[name] = r2.mean()
        print(f"  {name:22s} R2 = {r2.mean():7.4f}   MAE = {mae.mean():6.2f}")
    best = max(cv_r2, key=cv_r2.get)
    print(f"\nSelected model (best validation R2): {best}")
    final = models[best].fit(X_dev, y_dev)
    pred = final.predict(X_test)
    print(f"Held-out test R2 = {r2_score(y_test, pred):.4f}, MAE = {mean_absolute_error(y_test, pred):.2f}")
    print("Example predictions (numbers):", np.round(pred[:5], 1).tolist())
    for name in ("Polynomial degree 2", "Polynomial degree 3"):
        m = models[name].fit(X_dev, y_dev)
        print(f"  {name}: train R2 = {r2_score(y_dev, m.predict(X_dev)):.4f}, "
              f"test R2 = {r2_score(y_test, m.predict(X_test)):.4f}")

    # B2: small synthetic dataset (self-created, 15 rows), y = 2x + 5 + noise
    print("\nB2. Small synthetic dataset (15 rows): y = 2*x + 5 + noise")
    rng = np.random.default_rng(SEED)
    xs = np.linspace(0, 10, 15)
    ys = 2 * xs + 5 + rng.normal(0, 1.5, size=15)
    Xs = xs.reshape(-1, 1)
    Xs_dev, Xs_test, ys_dev, ys_test = train_test_split(Xs, ys, test_size=0.27, random_state=SEED)
    print(f"Development rows: {len(ys_dev)}, test rows: {len(ys_test)}")
    syn = {
        "Dummy (predict mean)": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Polynomial degree 5": make_pipeline(PolynomialFeatures(5), StandardScaler(), LinearRegression()),
    }
    for name, m in syn.items():
        m.fit(Xs_dev, ys_dev)
        print(f"  {name:22s} train R2 = {r2_score(ys_dev, m.predict(Xs_dev)):7.4f}   "
              f"test R2 = {r2_score(ys_test, m.predict(Xs_test)):9.4f}")

    # Plot synthetic fits
    grid = np.linspace(0, 10, 200).reshape(-1, 1)
    plt.figure(figsize=(8, 5))
    plt.scatter(Xs_dev, ys_dev, label="development rows")
    plt.scatter(Xs_test, ys_test, marker="s", color="black", label="held-out rows")
    for name, style in (("Linear regression", "-"), ("Polynomial degree 5", "--")):
        plt.plot(grid, syn[name].predict(grid), style, label=name)
    plt.xlabel("x")
    plt.ylabel("y (numeric)")
    plt.title("Synthetic regression: linear vs degree-5 polynomial")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "synthetic_regression.png", dpi=150)
    print("\nPlot saved to outputs/synthetic_regression.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    classification()
    regression()
