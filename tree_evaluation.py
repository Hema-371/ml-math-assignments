"""Week 04: evaluation and decision trees.  Run: python tree_evaluation.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEED = 42
OUT = Path(__file__).parent / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    data = load_wine()
    X, y = data.data, data.target
    names = [str(n) for n in data.target_names]

    print("=== Split strategy ===")
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"Dataset: wine, {len(y)} rows, 13 features, classes {names}")
    print(f"Stratified 75/25 split -> development {len(y_dev)} rows, held-out test {len(y_test)} rows")
    print(f"Class counts  development: {np.bincount(y_dev).tolist()}  test: {np.bincount(y_test).tolist()}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("Development folds: StratifiedKFold(5, shuffle=True, random_state=42)")

    print("\n=== 1. Compare depths 1, 3, 5 (cross-validation on development folds) ===")
    for d in (1, 3, 5):
        tree = DecisionTreeClassifier(max_depth=d, random_state=SEED)
        s = cross_val_score(tree, X_dev, y_dev, cv=cv, scoring="f1_macro")
        print(f"  max_depth={d}: macro F1 mean = {s.mean():.4f}  std = {s.std():.4f}")

    print("\n=== 2. Shallow vs unrestricted tree: training vs development score ===")
    for label, depth in (("shallow (depth 1)", 1), ("unrestricted (None)", None)):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        tr_scores, dev_scores = [], []
        for tr, va in cv.split(X_dev, y_dev):
            tree.fit(X_dev[tr], y_dev[tr])
            tr_scores.append(tree.score(X_dev[tr], y_dev[tr]))
            dev_scores.append(tree.score(X_dev[va], y_dev[va]))
        print(f"  {label:20s} train accuracy = {np.mean(tr_scores):.4f}   "
              f"validation accuracy = {np.mean(dev_scores):.4f}")

    print("\n=== 3. Grid search: max_depth x min_samples_leaf (development folds only) ===")
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [1, 2, 3, 4, 5, None], "min_samples_leaf": [1, 3, 5, 10]},
        cv=cv, scoring="f1_macro")
    grid.fit(X_dev, y_dev)
    results = grid.cv_results_
    order = np.argsort(results["rank_test_score"])
    print("  Top 5 candidates (macro F1):")
    for i in order[:5]:
        print(f"    {results['params'][i]}  mean = {results['mean_test_score'][i]:.4f}")
    print(f"  Selected: {grid.best_params_}  (CV macro F1 = {grid.best_score_:.4f})")

    print("\n=== 4. Held-out test evaluation of the selected tree (used once) ===")
    best = grid.best_estimator_  # already refit on all development rows
    pred = best.predict(X_test)
    print(f"Test accuracy = {(pred == y_test).mean():.4f}")
    print(f"Test macro F1 = {f1_score(y_test, pred, average='macro'):.4f}")
    cm = confusion_matrix(y_test, pred)
    print("\nConfusion matrix (rows = true class, columns = predicted class):")
    header = " " * 20 + "".join(f"pred {n:<9s}" for n in names)
    print(header)
    for n, row in zip(names, cm):
        print(f"  true {n:12s}  " + "".join(f"{v:<14d}" for v in row))
    print("\nPer-class scores:")
    print(classification_report(y_test, pred, target_names=names, digits=4))

    wrong = np.where(pred != y_test)[0]
    print(f"Mistakes: {len(wrong)} of {len(y_test)}")
    for i in wrong:
        print(f"  test row {i}: true = {names[y_test[i]]}, predicted = {names[pred[i]]}")

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(best, feature_names=list(data.feature_names), class_names=names,
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title(f"Selected decision tree {grid.best_params_}")
    fig.tight_layout()
    fig.savefig(OUT / "selected_tree.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), names, rotation=20)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Held-out confusion matrix")
    for r in range(3):
        for c in range(3):
            ax.text(c, r, cm[r, c], ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    print("\nPlots saved to outputs/selected_tree.png and outputs/confusion_matrix.png")

    print("\n=== 5. Regression metrics on a small numeric example ===")
    actual = np.array([3.0, 5.0, 7.0, 9.0, 11.0])
    predicted = np.array([2.5, 5.5, 6.0, 10.0, 11.0])
    err = predicted - actual
    print(f"  actual    = {actual.tolist()}")
    print(f"  predicted = {predicted.tolist()}")
    print(f"  errors    = {err.tolist()}")
    print(f"  MAE  = {mean_absolute_error(actual, predicted):.4f}   (hand: {np.mean(np.abs(err)):.4f})")
    print(f"  MSE  = {mean_squared_error(actual, predicted):.4f}   (hand: {np.mean(err**2):.4f})")
    print(f"  RMSE = {np.sqrt(mean_squared_error(actual, predicted)):.4f}")
    print(f"  R2   = {r2_score(actual, predicted):.4f}")
    # One large error: MSE/RMSE react much more than MAE
    bad = predicted.copy()
    bad[-1] = 21.0
    print(f"  After one big miss (last prediction 11 -> 21): MAE = "
          f"{mean_absolute_error(actual, bad):.4f}, RMSE = {np.sqrt(mean_squared_error(actual, bad)):.4f}")
    # Edge case: constant target makes R2 undefined
    const = np.array([4.0, 4.0, 4.0])
    print(f"  Edge case, constant target: R2 = {r2_score(const, np.array([4.0, 4.0, 4.0])):.1f} "
          f"for a perfect fit; with errors sklearn returns "
          f"{r2_score(const, np.array([3.0, 4.0, 5.0])):.1f} (R2 is not meaningful here)")


if __name__ == "__main__":
    main()
